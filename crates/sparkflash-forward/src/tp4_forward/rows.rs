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

//! The multi-row (speculative verify) decode step: up to [`R_MAX`] consecutive positions through
//! every layer with one pass over the weights. Row r is position p0 + r.
//!
//! Every stage is the M = 1 stage's arithmetic per row: the batched kernels are
//! kernels/opt_rows_sm121.cu and the t8 GEMV instantiations, written expression for expression
//! against the single-row kernels, and the stages without a batched form (the compressor seam, the
//! indexer select, the Engram gather and gate) run the M = 1 code once per row with the layer's
//! buffer views pointed at that row. The two collectives are one NCCL group of per-row reduces, so
//! each element is summed in the single-row order.
//!
//! Only the opt fast path is served (opt seams, GEMV, rope, attention, router, fused MoE with the
//! rank-split shared expert); [`RowsState::open`] refuses any other configuration.
//!
//! A row past the accepted prefix leaves state behind (its KV window row, its compressor ring row,
//! its compressed store row): every one of those is addressed by position, so the next step that
//! decodes that position overwrites it before anything reads it. [`DeviceLayer::rewind_rows`] only
//! moves the position counters.

use super::*;
use crate::layer_device::DeviceSpan;
use sparkflash_kernels::cuda_driver::{Kernel, Module};
use sparkflash_kernels::mxfp8_gemv_launch::{OptArgs, OptKind, launch_opt, launch_opt_split};

/// A scored head's answer: each row's pick (id, value), then each scored row's whole vocabulary
/// of raw logits in row order.
pub(super) type HeadScored = (Vec<(u32, f32)>, Vec<Vec<f32>>);

/// Pending rank-sum source left by a direct exchange round so the consuming mHC post kernel folds
/// every rank's contribution directly without an intermediate `opt_sum_ranks_bf16` launch.
#[derive(Clone, Copy)]
pub(super) struct RankSum {
    pub gather: u64,
    pub own: u64,
    pub rank: u32,
    pub world: u32,
}

impl RankSum {
    #[cfg_attr(not(feature = "rdma"), allow(dead_code))]
    pub const ALREADY_SUMMED: Self = Self {
        gather: 0,
        own: 0,
        rank: 0,
        world: 0,
    };
}

/// The widest verify step. The t8 GEMV takes the rows eight to a block, the router eight to a block
/// row, the Engram wkv eight to a weight pass, the head four to a block ([HEAD_ROWS]) and the MoE
/// dedup plan all their 384 routed rows; every row's arithmetic is the single-row kernel's. Several
/// sequences' steps fill it: the more rows a step holds, the more of them share the experts they
/// read, and the step's fixed part (the dense weights, the head, the collectives) is spread over
/// more of them.
pub(crate) const R_MAX: usize = 64;
/// The most nodes a D1 tree step verifies (root included).
pub(super) const TREE_NODES: usize = 15;
/// A D1 tree step's compressed-group scratch past its first group `(p0 + 1) / ratio`: the
/// isolated index keys of the nodes' extra ancestors at `+ 0..16`, then each non-root node's
/// completed group at `+ 16 + orig` (`orig < TREE_NODES`).
const TREE_GROUP_SLOTS: usize = 16 + TREE_NODES;
// The Engram post takes a step's live rows as one 64-bit launch word.
const _: () = assert!(R_MAX <= 64);

/// Whether a bulk prompt chunk computes each row to an exact step's bits (`prefill.row_invariant`,
/// Laguna's chunks keep an exact step's bits, D250): its projections keep the row GEMV's and its all-reduce sums in a step's rank order, a
/// step's rows at a time, so a prompt resumed from a kept prefix (whose suffix may run as exact
/// steps) and the same prompt prefilled whole agree to the bit (NUMERICS §1 item 2). The chunk's
/// other bodies (the grouped experts, the attention) compute a row the same at every row count
/// already. Only a stated stack whose chunks stay whole honours it; the rows state refuses it
/// elsewhere ([RowsState::open_with]).
pub(crate) fn row_invariant_chunks() -> bool {
    sparkflash_model::active_profile()
        .prefill
        .row_invariant
        .unwrap_or(false)
}

/// The layer whose routed experts to dump for issue #20 WS4, read from
/// `SPARKFLASH_MOE_IDS_DUMP=<layer>` (a layer number, e.g. `20`; unset dumps nothing).
///
/// The step's per-row expert ids are what a *price* would go on, and the one thing the plan-stat
/// instrument cannot report: it counts the union a call pays for (`SPARKFLASH_MOE_PLAN_STATS`),
/// not which row brought which expert. `workspace.moe_ids` already holds them, so this is a gated
/// host copy in `rows_moe_routed` and nothing else: one line a row, for the first
/// [`MOE_IDS_DUMPS`] steps that reach the named layer.
#[must_use]
pub(super) fn moe_ids_dump_layer_from(value: Option<&str>) -> Option<usize> {
    value.and_then(|text| text.trim().parse::<usize>().ok())
}

/// Whether a step is worth the id dump: at least two rows.
///
/// The segment count is not the test. A lone sequence's speculative step installs no segment
/// table (`begin_rows_queued`, not `begin_rows_segments`), so a c1 step has zero segments, and
/// its rows are exactly the single-stream question this dump exists to answer.
#[must_use]
pub(super) fn moe_ids_dumpable(_segments: usize, n: usize) -> bool {
    n >= 2
}

/// [moe_ids_dump_layer_from] over the profile (`diagnostics.moe_ids_dump`).
///
/// `rows_moe_routed` runs once a routed layer (forty times a step), so this is the profile's
/// once-installed table rather than an environment lookup a layer.
#[must_use]
fn moe_ids_dump_layer() -> Option<usize> {
    moe_ids_dump_layer_from(
        sparkflash_model::active_profile()
            .diagnostics
            .moe_ids_dump
            .as_deref(),
    )
}

/// Counts the steps the dump has printed, capped by [`MOE_IDS_DUMPS`].
static MOE_IDS_DUMPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// How many steps the dump prints. One was not enough: the first step a run takes is the boot
/// warm-up's, so a one-shot dump described the warm-up and never the client step a price is about.
const MOE_IDS_DUMPS: usize = 48;

/// The same guard for the step's segment table, which is where a row's lane and draft depth come
/// from: `row_tab` is only uploaded when the KV cache is off, so the ids dump's own `lane`/`depth`
/// fields are empty in serving and this half is what supplies them.
static MOE_SEGS_DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The rows one opt_rows_lm_head block serves (its OR_LM_ROWS, staged in shared memory).
const HEAD_ROWS: usize = 4;

/// [launch_opt] with up to `gemv_rows` tokens kept on the t8 GEMV (each token's bits the
/// single-row kernel's); more are a bulk chunk, for the tensor-core GEMMs.
fn decode_concat_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var_os("SPARKFLASH_DECODE_CONCAT").is_some_and(|v| v == "0" || v == "off")
    })
}

fn decode_concat_n16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var_os("SPARKFLASH_DECODE_CONCAT_N16").is_some_and(|v| v == "0" || v == "off")
    })
}

fn decode_n8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var_os("SPARKFLASH_DECODE_N8").is_some_and(|v| v == "0" || v == "off")
    })
}

fn parse_wave_col_step(var: &str, default: u32) -> u32 {
    match std::env::var(var).ok().and_then(|s| s.parse::<u32>().ok()) {
        Some(8) => 8,
        Some(16) => 16,
        Some(32) => 32,
        _ => default,
    }
}

/// Column tile width (`32`, `16`, or `8`) for `wo_b` (`cols = 5120`; default `32` on GB10).
/// Bit-identical across tile widths.
fn decode_wob_n() -> u32 {
    static STEP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STEP.get_or_init(|| parse_wave_col_step("SPARKFLASH_DECODE_WOB_N", 32))
}

/// Column tile width (`32`, `16`, or `8`) for `wq_b` (`cols = 8192` / `[wq_b; indexer_wq_b]`;
/// default `32` on GB10). Bit-identical across tile widths.
fn decode_wqb_n() -> u32 {
    static STEP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STEP.get_or_init(|| parse_wave_col_step("SPARKFLASH_DECODE_WQB_N", 32))
}

/// Column tile width (`32`, `16`, or `8`) for `shared_down` (`cols = 5120`, `fp8a_f32o`;
/// default `32` on GB10). Bit-identical across tile widths.
fn decode_shdn_n() -> u32 {
    static STEP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STEP.get_or_init(|| parse_wave_col_step("SPARKFLASH_DECODE_SHDN_N", 32))
}

pub(super) fn launch_opt_rows(
    cuda: &Cuda,
    kind: OptKind,
    args: &OptArgs,
    gemv_rows: usize,
) -> Result<(), String> {
    if args.tokens as usize <= gemv_rows {
        launch_opt_split(cuda, kind, args)
    } else {
        launch_opt(cuda, kind, args)
    }
}

/// The mix table's coefficient rows (pre 4, post 4, comb 16).
pub(super) const MIX_ROWS: usize = 24;
/// Steps of more rows than this take the staged Engram wkv kernel (at 8 rows or fewer the plain
/// kernel is already at the weight stream's DRAM rate and the staging only costs).
const ENGRAM_STAGED_FROM: usize = 8;
/// opt_rows_mhc_seam's per-row scratch: 80 blocks x 32 partial words.
const SEAM_PARTIAL_FLOATS: usize = 80 * 32;
/// The transport sequence range the rows head's argmax gather uses.
const ROWS_GATHER_SEQ: u64 = u64::MAX - 0xC_0000;
/// The most ranks the device gathers carve a slot for.
pub(super) const GATHER_WORLD: usize = 8;
/// The DSpark tap slots a row's tap buffer holds (`[rows][SP_TAPS][dim]` f32).
const SP_TAPS: usize = 3;

/// A split bulk chunk's rows on this rank ([DeviceLayer::sp_rows]): it posts and seams rows
/// `first .. first + count`, block `rank` of the chunk padded to `world * part` rows.
#[derive(Clone, Copy)]
pub(super) struct SpRows {
    pub(super) first: usize,
    pub(super) count: usize,
    pub(super) part: usize,
}

/// The seam row split's kernels (decode-math Proposal 2, diagnostics.seam_row_split): a split
/// seam reads only its rank's six rows of the mix plane and its tail leaves those six mixes (and
/// the stream's sum of squares) behind the rows its sublayer exchanges; the post after the
/// exchange gathers the four ranks' mixes and maps them itself.
pub(super) struct SeamRowSplit {
    /// opt_rows_mhc_partials_split_rb{1, 2, 4}: a standalone split seam's partials.
    partials: [Kernel; 3],
    /// opt_rows_mhc_tail_split: a split seam's tail.
    tail: Kernel,
    /// opt_rows_mhc_post_partials_ranks_split_rb{1, 2}: the post of a split seam, then a split seam.
    post_split: [Kernel; 2],
    /// opt_rows_mhc_post_partials_ranks_splitin_rb{1, 2}: the post of a split seam, then a whole one.
    post_whole: [Kernel; 2],
}

/// The f32 values a row of a split seam leaves behind its exchanged rows (six mixes, the
/// stream's sum of squares, one pad): kernels/opt_rows_sm121.cu's OR_S_SPLIT_FLOATS.
const SEAM_SPLIT_FLOATS: usize = 8;

pub(super) struct RowsKernels {
    _modules: Vec<Module>,
    pub(super) seam: Kernel,
    /// opt_rows_mhc_partials_rb{1, 2, 4} and opt_rows_mhc_tail: opt_rows_mhc_seam in two launches,
    /// bit-identical to it, the partials sharing each fn_w read across 1, 2 or 4 rows and every
    /// row's tail on its own 1024-thread block (None under SPARKFLASH_SEAM_SPLIT=0).
    pub(super) seam_split: Option<([Kernel; 3], Kernel)>,
    /// opt_rows_mhc_post_partials_rb{1, 2, 4}: opt_rows_mhc_post fused into the seam partials
    /// (zero extra stream round-trip and one fewer launch/PDL barrier per seam).
    post_seam_split: Option<[Kernel; 3]>,
    /// Rank-sum-fused variants of opt_rows_mhc_post and opt_rows_mhc_post_partials_rb{1, 2}.
    pub(super) post_ranks: Option<Kernel>,
    pub(super) post_partials_ranks: Option<[Kernel; 2]>,
    /// The seam row split's kernels (diagnostics.seam_row_split; None when it is off).
    pub(super) seam_row_split: Option<SeamRowSplit>,
    pub(super) post: Kernel,
    pub(super) kv: Kernel,
    kv_rope: Option<Kernel>,
    attn: Kernel,
    /// opt_rows_attn_{scores, softmax, values}: opt_rows_attn in three kernels for 16 heads a
    /// rank, bit-identical to it (None under SPARKFLASH_ATTN_SPLIT=0).
    attn_split: Option<[Kernel; 3]>,
    attn_values_rope: Option<Kernel>,
    pub(super) inv_rope: Kernel,
    lm_head: Kernel,
    pub(super) fold: Kernel,
    /// opt_rows_argmax_pick and opt_rows_store_u32: the device side of the argmax gathers.
    pub(super) pick: Kernel,
    pub(super) store: Kernel,
    /// opt_rows_topc: a row's slice statistics for the truncated sampler.
    topc: Kernel,
    /// opt_rows_embed_own and opt_rows_embed_stream: the rows' embedding streams from device ids;
    /// opt_rows_embed_table: the same from the whole table on this rank.
    pub(super) embed_own: Kernel,
    embed_stream: Kernel,
    embed_table: Kernel,
    /// opt_rows_engram_wkv (8 outputs a block), and opt_rows_engram_wkv_s (16 a block, activations
    /// staged in shared memory) for steps of more than ENGRAM_STAGED_FROM rows; None in an older
    /// cubin or with SPARKFLASH_ENGRAM_STAGED=0. Both give the same bits.
    engram_wkv: Kernel,
    engram_wkv_staged: Option<Kernel>,
    /// opt_bulk_engram_embed and opt_rows_engram_post (opt_misc): the rows' Engram entries
    /// re-quantised, and the narrow, gate, widen and write of every live row, each in one launch
    /// and bit-identical to the single-row launches.
    engram_embed: Kernel,
    engram_post: Kernel,
    pub(super) rank_permute: Kernel,
    /// opt_rows_hostw_{bf16w, bf16w_f32o, f32w_f32o}, by hostw_gemv_launch::Mode.
    hostw: [Kernel; 3],
    /// opt_rows_hostw_{bf16w, f32w}_f32o_ring: the compressor's projections of every lane's rows
    /// into their rings in one launch each (none in an older cubin, or SPARKFLASH_ROWS_RING=0).
    hostw_ring: Option<[Kernel; 2]>,
    /// D24: multi-row + fused dual wkv/wgate BF16->F32 projection and 8-CTA split-K weights_proj.
    hostw_mr: Option<Kernel>,
    hostw_weights_f32: Option<Kernel>,
    /// A step's completed compressor groups, every lane's at once (none in an older cubin, or
    /// SPARKFLASH_ROWS_GROUPS=0).
    groups: Option<GroupKernels>,
    prefetch_l2: Kernel,
    /// opt_rows_prologue_bf16, opt_rows_shared_swiglu and fused opt_rmsnorm_quant_bf16.
    prologue: Kernel,
    swiglu: Kernel,
    pub(super) swiglu_fp8: Option<Kernel>,
    pub(super) rmsnorm_quant: Option<Kernel>,
    /// opt_rows_hc_pre_collapse: hc_pre_collapse_bf16 over a grid of rows in one launch.
    pub(super) hc_collapse: Kernel,
    /// D1 Speculative Token-Tree kernels (from opt_rows_sm121).
    tree: Option<TreeKernels>,
    /// D3 Mid-Network Funnel Verification kernels (from opt_rows_sm121).
    funnel: Option<FunnelKernels>,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct TreeKernels {
    kv: Kernel,
    kv_rope: Kernel,
    attn_scores: Kernel,
    attn_values: Kernel,
    attn_values_rope: Kernel,
    commit_kv: Kernel,
    commit_rows: Kernel,
    idx_extra: Kernel,
    remap_selected: Kernel,
}

#[derive(Clone, Copy)]
pub(super) struct FunnelKernels {
    scores: Kernel,
    compact: Kernel,
}

#[derive(Clone)]
pub(super) struct TreeMeta {
    orig_node: [usize; 16],
    depths: [usize; 16],
    parents: [usize; 16],
    anc_orig: [u32; 256],
}

impl Default for TreeMeta {
    fn default() -> Self {
        Self {
            orig_node: [0; 16],
            depths: [0; 16],
            parents: [0; 16],
            anc_orig: [0; 256],
        }
    }
}

pub(super) struct TreeScratch {
    k: TreeKernels,
    kv_codes: u64,
    kv_scales: u64,
    seam_wkv: u64,
    seam_wgate: u64,
    anc: sparkflash_kernels::cuda_driver::HostMapped,
    row_tab: sparkflash_kernels::cuda_driver::HostMapped,
    win_nodes: sparkflash_kernels::cuda_driver::HostMapped,
    remap_buf: sparkflash_kernels::cuda_driver::HostMapped,
    remap_cursor: Cell<usize>,
    meta: std::cell::RefCell<TreeMeta>,
}

#[derive(Clone, Copy)]
pub(super) struct ActiveTree {
    pub(super) k: TreeKernels,
    pub(super) p0: usize,
    pub(super) n_nodes: usize,
    pub(super) kv_codes: u64,
    pub(super) kv_scales: u64,
    pub(super) seam_wkv: u64,
    pub(super) seam_wgate: u64,
    pub(super) anc_ptr: u64,
    pub(super) row_tab_ptr: u64,
    pub(super) remap_ptr: u64,
}

pub(super) struct FunnelScratch {
    k: FunnelKernels,
    edges: sparkflash_kernels::cuda_driver::HostMapped,
    kept_map: sparkflash_kernels::cuda_driver::HostMapped,
}

/// D24's fused host-weight projections, off by default. The measured A/B/A on `.80` put the
/// multi-row form `-7.1%` behind the per-row launches (`75.00` against `80.70 tok/s`): its K loop
/// stages each row's activations with one dependent scalar load a block, which costs `~135 us` a
/// row on the compressor pair. A corrected form (scripts/probes/gb10-hostw-multirow.cu) is
/// bit-identical but saves only `~0.1 ms/step`, because per-row launches already read the shared
/// tile from L2. See docs/next-optimization-levers.md, "Audited: D24".
fn rows_hostw_mr_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("SPARKFLASH_HOSTW_MR").is_some_and(|v| v == "1" || v == "on")
    })
}

fn rows_hostw_weights_mr_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(
        || match std::env::var("SPARKFLASH_HOSTW_WEIGHTS_MR").as_deref() {
            Ok("1") | Ok("on") => true,
            Ok("0") | Ok("off") => false,
            _ => true,
        },
    )
}

fn rows_group_fused_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var_os("SPARKFLASH_GROUP_FUSED").is_some_and(|v| v == "0" || v == "off")
    })
}

/// opt_misc's kernels for a rows step's completed compressor groups ([DeviceLayer::rows_groups]).
#[derive(Clone, Copy)]
pub(super) struct GroupKernels {
    /// opt_rows_group_pool: the groups' softmax pools from their lanes' rings.
    pool: Kernel,
    /// opt_k_norm_rows: the index keys' norm, a thread a group.
    k_norm: Kernel,
    /// opt_rows_group_keys: the keys' FP4 round trip into their lanes' key rows.
    keys: Kernel,
    /// opt_rows_group_append: the roped latents into their lanes' compressed stores.
    append: Kernel,
    /// opt_rows_group_fused: fuses pool + norm + wk_proj + k_norm + RoPE + keys + append.
    fused: Option<Kernel>,
}

/// The compressor ratios a step's group tables cover (the model's distinct ratios above one).
const GROUP_SLOTS: usize = 2;

/// The step a decoder layer's skipped rows come in ([DeviceLayer::stair_rows]): a rows step's.
pub(super) const STAIR_ALIGN: usize = R_MAX;

/// The byte offset of the group tables in the row table buffer: after the rows and the pieces.
const GROUP_TAB_AT: usize = R_MAX * 16 + R_MAX * 8;

/// The per-row device buffers, each `[R_MAX][natural width]`.
#[derive(Clone, Copy)]
pub(super) struct RowsBuffers {
    pub(super) stream: u64,
    pub(super) hc_rows: u64,
    pub(super) normed: u64,
    pub(super) pre_mix: u64,
    pub(super) attn_mix: u64,
    pub(super) ffn_mix: u64,
    pub(super) act_codes: u64,
    pub(super) act_scales: u64,
    pub(super) q_lora: u64,
    pub(super) q_normed: u64,
    pub(super) q_codes: u64,
    pub(super) q_scales: u64,
    pub(super) q: u64,
    pub(super) kv_latent: u64,
    pub(super) kv_rotated: u64,
    pub(super) attn_body: u64,
    pub(super) attn_lo: u64,
    pub(super) o_codes: u64,
    pub(super) o_scales: u64,
    pub(super) attn_out: u64,
    pub(super) reduced: u64,
    pub(super) seam_row: u64,
    pub(super) ffn_codes: u64,
    pub(super) ffn_scales: u64,
    pub(super) ffn_x: u64,
    pub(super) moe_ids: u64,
    pub(super) moe_weights: u64,
    pub(super) scores: u64,
    pub(super) delta_f32: u64,
    pub(super) delta_bf16: u64,
    pub(super) moe_reduced: u64,
    pub(super) shared_gate: u64,
    pub(super) shared_swiglu: u64,
    pub(super) shared_out: u64,
    pub(super) selected: u64,
    /// The split attention's scores `[R_MAX][16][640]` f32, probabilities `[R_MAX][640][16]` f32
    /// and sums `[R_MAX][16]` f32.
    attn_scores: u64,
    attn_probs: u64,
    attn_ssum: u64,
    pub(super) masks: u64,
    pub(super) seam_partials: u64,
    pub(super) seam_row_buf: u64,
    pub(super) seam_tickets: u64,
    pub(super) engram_codes: u64,
    pub(super) engram_scales: u64,
    pub(super) engram_kv: u64,
    /// The split Engram wkv's per-rank slices, `[world][rows][out_width / world]`.
    pub(super) engram_slices: u64,
    /// The indexer's per-row weights (bf16, then scaled f32) and query (bf16, then the f32 round
    /// trip), for ref_select to read row by row.
    pub(super) idx_weights_bf16: u64,
    pub(super) idx_weights_f32: u64,
    pub(super) idx_query: u64,
    pub(super) idx_q_f32: u64,
    pub(super) lm_hidden: u64,
    pub(super) lm_normed: u64,
    pub(super) lm_block_max: u64,
    pub(super) lm_block_arg: u64,
    pub(super) lm_value: u64,
    pub(super) lm_index: u64,
    /// `[GATHER_WORLD][values R_MAX | indices R_MAX]`: each rank's argmax fold, exchanged in place.
    pub(super) argmax_gather: u64,
    /// The verify head's picks, `[ids rows | values rows]`.
    pub(super) lm_picks: u64,
    /// `[R_MAX]` u32: a prompt chunk's token ids, for the device embedding gather.
    pub(super) row_ids: u64,
    /// `[R_MAX][2]` u64: a step over several lanes' rows, row r's lane offset and position
    /// ([DeviceLayer::upload_row_table]), then `[R_MAX][2]` u32: the select's pieces
    /// ([select_pieces]), then GROUP_SLOTS `[R_MAX][2]` u64 group tables: a completed compressor
    /// group's lane offset and first position, per ratio.
    row_tab: u64,
    /// A step's completed compressor groups, `[R_MAX]` of each: the pooled (later the roped and
    /// widened) latent f32, the narrowed and the normed latent bf16, the index key f32 and bf16.
    group_f32: u64,
    group_bf16: u64,
    group_normed: u64,
    group_key_f32: u64,
    group_key_bf16: u64,
    /// The head's raw logits `[R_MAX][vocab slice]` f32, for the truncated sampler.
    pub(super) logits: u64,
    /// `[GATHER_WORLD][R_MAX][TOPC_WORDS]` u32: each rank's opt_rows_topc slots, exchanged in place.
    topc_gather: u64,
    /// `[GATHER_WORLD][R_MAX][dim]` bf16: each rank's owned embedding rows, exchanged in place.
    pub(super) embed_gather: u64,
}

/// The run-scope state of the multi-row step: its kernels and row buffers.
pub(super) struct RowsState {
    pub(super) kernels: RowsKernels,
    pub(super) b: RowsBuffers,
    allocations: Vec<Deviceptr>,
    /// Widths the buffers were carved for.
    q_cols: usize,
    lora_cols: usize,
    kv_cols: usize,
    lo_cols: usize,
    pub(super) shared_local: usize,
    pub(super) mask_bytes: usize,
    engram_inner: usize,
    engram_out: usize,
    gathers: Cell<u64>,
    /// A bulk chunk's FFN post of this layer, left for the next layer's attention seam to fuse
    /// (opt_bulk_mhc_post_partials): the stream rows of the chunk are stale until it runs.
    post_pending: Cell<Option<usize>>,
    /// Un-summed exchange output waiting to be folded by the next mHC post / post-seam kernel.
    pending_sum: Cell<Option<RankSum>>,
    /// Where the next seam launched leaves its six mixes when it splits (the slot behind the rows
    /// its sublayer exchanges; diagnostics.seam_row_split), set by its caller.
    split_behind: Cell<Option<u64>>,
    /// The hc_base and hc_scale of the split seam whose mixes ride behind the rows in exchange:
    /// the post after the exchange maps them.
    mixes_behind: Cell<Option<[u64; 2]>>,
    /// The segments whose row table `b.row_tab` holds (empty: none).
    row_tab_for: std::cell::RefCell<Vec<super::lanes::Seg>>,
    /// The ratio of each group table the row table holds (0: none).
    group_ratios: Cell<[usize; GROUP_SLOTS]>,
    /// The DSpark tap capture (spec mode): opt_draft_taps, the `[R_MAX][3][dim]` f32 tap buffer,
    /// and the target layers in tap order. Before each target layer the rows' streams are
    /// hc-averaged into their tap slot.
    pub(super) taps: Option<(Kernel, u64, Vec<usize>)>,
    /// The DFly2 drafter's selection capture (super::dfly2): a u32 copy kernel, the
    /// `[3][R_MAX][selected_stride]` buffer, and the layers whose seams it runs before (each the
    /// layer after a paired one, whose selections the selected buffer still holds then). Steps
    /// over R_MAX rows are not captured. On a stated stack (super::stated_dfly2) the layers are
    /// the paired ones themselves: the tap runs after each one's attention, keeping a pass of at
    /// most R_MAX rows' picks and counts (`[3][R_MAX]` i32 after the selections).
    pub(super) dfly2_sel: Option<(Kernel, u64, [usize; 3])>,
    /// DFlash 2 target-layer capture for a stated stack: `(q4d_capture, features, target_layers, feature_width)`.
    pub(super) dflash_tap: Option<(Kernel, Deviceptr, Vec<usize>, usize)>,
    /// A DFlare drafter's tap sink on a block-residual stack (doc 09 Inkling D): every row's
    /// stream as each tap layer starts on it, and its normed output after the last layer.
    pub(super) dflare_tap: Option<sparkflash_ops::dflare::TapSink>,
    /// The side stream the all-reduce windows' L2 prefetches run on (SPARKFLASH_L2_PREFETCH=0: none).
    side: Option<sparkflash_kernels::cuda_driver::SideStream>,
    /// The most rows a step takes: R_MAX, or a bulk prefill chunk's capacity.
    pub(super) cap: usize,
    /// The bulk prefill's kernels and chunk scratch (a state opened above R_MAX rows).
    pub(super) bulk: Option<super::bulk::BulkState>,
    /// Paired bulk chunks (DeviceLayer::prefill_layers_paired): this chunk's all-reduces run on
    /// the device's collective stream and mark `ar_done`, and the run's stream waits on it only at
    /// the result's first reader (`ar_pending`), so the other chunk's launches queued between run
    /// under the collective. `post_after_ar`: the FFN post the last all-reduce feeds when no seam
    /// fuses it, left for after that wait.
    pub(super) overlap: Cell<bool>,
    ar_done: Option<sparkflash_kernels::cuda_driver::StreamEvent>,
    ar_pending: Cell<bool>,
    post_after_ar: Cell<bool>,
    /// A bulk state's place in the routed-expert rows the interleaved states share (None: its own).
    pub(super) moe_way: Option<super::bulk::MoeWay>,
    /// The decoder staircase of the chunk begun on this state ([DeviceLayer::stair_rows]): its
    /// first position and the position from which decoder layer 0 has rows the prompt keeps
    /// (the prompt's end less [super::batch::decoder_warm], below zero for a short prompt). None:
    /// every layer runs every row. Each begin clears it; the batch sets it for a bulk chunk.
    pub(super) stair_from: Cell<Option<(usize, isize)>>,
    /// Rows carved ahead of ffn_x, attn_out and delta_bf16 (zero, and never written but by a
    /// staircase gather), so a split chunk's collectives can place row `skip` of the chunk at row
    /// 0 of those buffers ([super::batch::stair_room]).
    pub(super) stair_room: usize,
    /// The head's per-row noise when one step's rows sample under several requests' samplers:
    /// `[R_MAX][4]` u32 for opt_rows_lm_head, then `[R_MAX][4]` for opt_rows_topc.
    pub(super) head_params: sparkflash_kernels::cuda_driver::HostMapped,
    /// A stack with a grouped-query block: the shared body's kernels and rows (None without one).
    pub(super) grouped: Option<GroupedRows>,
    /// A stack with a Gated DeltaNet block: the shared body's kernels and rows (None without one).
    pub(super) recurrent: Option<RecurrentRows>,
    /// A stack whose layout states its wiring: the stated walk's rows (None for the release).
    pub(super) stated: Option<super::stated::StatedRows>,
    /// D1 Speculative Token-Tree scratch & active descriptor (decode state only).
    pub(super) tree: Option<TreeScratch>,
    pub(super) active_tree: Cell<Option<ActiveTree>>,
    /// D3 Mid-Network Funnel Verification scratch (decode state only).
    pub(super) funnel: Option<FunnelScratch>,
    /// When set to `Some(layer)`, forces `ffn_post_defers` to return `false` on `layer` so that
    /// `b.stream` holds the finished post-FFN hidden state (with no pending deferred sum or
    /// `mixes_behind`) before `funnel_step_at` inspects and compacts active rows.
    pub(super) funnel_flush_layer: Cell<Option<usize>>,
}

/// A grouped-query block's body on the rows path ([sparkflash_ops::roles::GqaLayer]): the shared
/// attention's kernels, taking at most [R_MAX] rows a launch so the split partials stay
/// [R_MAX] rows; the norm its heads take where a layer has q/k gains; this rank's shape; and the
/// f32 rows the body works in, as many as the state's rows.
#[derive(Debug, Clone, Copy)]
pub(super) struct GroupedRows {
    pub(super) attention: sparkflash_ops::roles::GqaAttention,
    pub(super) norm: sparkflash_ops::roles::Norm,
    /// The widest layer's shape, which the rows are carved for.
    pub(super) shape: sparkflash_ops::roles::GqaShape,
    /// The full layers' and the sliding layers' shapes, each with its uploaded frequency table
    /// where its rotary is YaRN's ([Self::layer_shape]).
    pub(super) kinds: (
        Option<sparkflash_ops::roles::GqaShape>,
        Option<sparkflash_ops::roles::GqaShape>,
    ),
    pub(super) rows: sparkflash_ops::roles::GqaRows,
    /// A stack with a sparse grouped-query block: the mean-pooled indexer and its scratch.
    pub(super) index: Option<(
        sparkflash_ops::roles::MeanPoolIndexer,
        sparkflash_ops::roles::MeanPoolRows,
    )>,
}

/// The rows a mean-pooled indexer's score, pick and attention launch takes: a row's pool scores
/// are a window's worth of floats, so the scratch holds this many rows, not a pass's. Every row's
/// pick reads only its own scores, so the cut moves no bits.
const MEAN_POOL_CHUNK: usize = 128;

/// The sparse grouped-query blocks: the grouped-query layers that run an indexer.
pub(super) fn sparse_grouped_layers() -> Vec<usize> {
    let values = crate::plan::description().values();
    values
        .gqa_layers
        .iter()
        .copied()
        .filter(|layer| values.index_source_layers.contains(layer))
        .collect()
}

/// The mean-pooled indexer's shape, for a stack with a sparse grouped-query block (doc 09 Q3).
///
/// # Errors
/// A sparse block in a stack whose layout states no mean pool, or an indexer of no heads, no
/// width or no budget, each by name.
pub(super) fn mean_pool_geometry() -> Result<Option<sparkflash_ops::roles::MeanPoolGeometry>, String>
{
    let values = crate::plan::description().values();
    let Some(&layer) = sparse_grouped_layers().first() else {
        return Ok(None);
    };
    let what = "rows sparse grouped-query attention";
    if !values.stated().index_mean_pool {
        return Err(format!(
            "{what}: grouped-query block {layer} runs an indexer and the layout states no pool \
             arithmetic (sparse_indexer.pool)"
        ));
    }
    let geometry = values
        .gqa
        .ok_or_else(|| format!("{what}: the stack states no grouped-query geometry"))?;
    let (heads, head_dim, pool) = (
        values.index_n_heads,
        values.index_head_dim,
        values.stated().index_pool,
    );
    let budget = values.index_topk.checked_div(pool).unwrap_or(0);
    if heads == 0 || head_dim == 0 || budget == 0 {
        return Err(format!(
            "{what}: {heads} index heads of {head_dim} floats keep {} keys in pools of {pool}",
            values.index_topk
        ));
    }
    Ok(Some(sparkflash_ops::roles::MeanPoolGeometry {
        heads,
        head_dim,
        pool,
        budget,
        rotary: geometry.rotary.min(head_dim),
        theta: geometry.theta.max(1.0) as f32,
    }))
}

impl GroupedRows {
    /// Grouped-query block `layer`'s shape on this rank: the sliding layers' for a sliding block,
    /// else the full layers'.
    ///
    /// # Errors
    /// A layer of a kind the rows state did not open.
    pub(super) fn layer_shape(
        &self,
        layer: usize,
    ) -> Result<sparkflash_ops::roles::GqaShape, String> {
        let windowed = crate::plan::description()
            .values()
            .gqa_windowed_layers
            .contains(&layer);
        let kind = if windowed { self.kinds.1 } else { self.kinds.0 };
        kind.ok_or_else(|| {
            format!(
                "rows layer {layer}: the rows state opened no {} grouped-query shape",
                if windowed { "sliding" } else { "full" }
            )
        })
    }

    /// Loads the shared grouped-query kernels from the images this build embeds and carves `rows`
    /// rows of `shape` (the widest layer's) with `alloc`. `kinds` are the full and the sliding
    /// layers' shapes with each one's YaRN scaling and rotary base: a scaled rotary's
    /// frequencies are computed as the host does and uploaded as its table, and a kind with a
    /// window or an own gate opens the tensor-core attention.
    /// A stack with a sparse block also opens the mean-pooled indexer, its scratch covering
    /// `positions` positions.
    #[allow(clippy::type_complexity)]
    fn open(
        cuda: &Cuda,
        (shape, kinds): (
            sparkflash_ops::roles::GqaShape,
            [Option<(
                sparkflash_ops::roles::GqaShape,
                Option<sparkflash_weights::gqa::Yarn>,
                f64,
            )>; 2],
        ),
        (rows, positions): (usize, usize),
        alloc: &mut impl FnMut(usize) -> Result<u64, String>,
    ) -> Result<Self, String> {
        use sparkflash_ops::images::{Image, token_attention_cubin, token_cubin};
        use sparkflash_ops::plan::Precision;
        use sparkflash_ops::roles::{
            Bound, GqaAttention, GqaRows, MeanPoolIndexer, MeanPoolRows, Norm,
        };
        let token = |symbol: &'static str| {
            Bound::new(cuda, Image::Token, token_cubin(), symbol, Precision::Bf16)
        };
        let attention = |symbol: &'static str| {
            Bound::new(
                cuda,
                Image::TokenAttention,
                token_attention_cubin(),
                symbol,
                Precision::Bf16,
            )
        };
        let what = |error: String| format!("rows grouped-query attention: {error}");
        // A stated BF16 stream (Qwen's N3) holds the producer's types in the heads, the rotaries,
        // the pool and the selected attention.
        let wiring = crate::plan::description().values().stated();
        let typed = wiring.bf16_stream;
        let body = GqaAttention::new(
            [
                token("token_deinterleave").map_err(what)?,
                token("token_rope").map_err(what)?,
                attention("token_cache_bf16").map_err(what)?,
                attention("token_attn_full").map_err(what)?,
                attention("token_attn_full_combine").map_err(what)?,
            ],
            Some(R_MAX),
        )
        .map_err(what)?
        .typed(typed)
        // A norm whose gain multiplies the input-typed row (no `rms_norm.weight_multiply = f32`)
        // rounds the normalised row first on a BF16 stream.
        .norm_typed_input(typed && !wiring.wide_norm_product);
        // A typed stack's causal layers attend in the producer's types (the indexed ones through
        // the mean-pooled indexer).
        let body = if typed {
            let [stats, values, combine] = GqaAttention::TYPED_FULL_SYMBOLS.map(attention);
            body.with_typed_full([
                stats.map_err(what)?,
                values.map_err(what)?,
                combine.map_err(what)?,
            ])
            .map_err(what)?
        } else {
            body
        };
        // A stack whose rotary interleaves image positions over its frequencies (Qwen's mRoPE)
        // turns a sequence whose prompt holds images through the multimodal kernels; every other
        // sequence turns through token_rope as before.
        let sections = crate::plan::description()
            .values()
            .gqa
            .filter(|geometry| geometry.mrope_interleaved)
            .and_then(|geometry| geometry.mrope_section)
            .map(|[_, h_pairs, w_pairs]| sparkflash_ops::calls::MropeSections { h_pairs, w_pairs });
        let body = match sections {
            Some(sections) => body
                .with_mrope(token(GqaAttention::MROPE_SYMBOL).map_err(what)?, sections)
                .map_err(what)?,
            None => body,
        };
        // A YaRN-scaled kind turns at its uploaded frequencies (doc 12 G4), with the cosine and
        // sine times its attention factor, as the host's rotate_half_at does.
        let mut tabled = [None, None];
        for (slot, kind) in tabled.iter_mut().zip(&kinds) {
            let Some((kind, yarn, theta)) = kind else {
                continue;
            };
            let table = match yarn {
                None => None,
                Some(yarn) => {
                    let frequencies =
                        sparkflash_weights::gqa::yarn_frequencies(*theta, kind.rotary, yarn);
                    let bytes: Vec<u8> = frequencies.iter().flat_map(|f| f.to_le_bytes()).collect();
                    let at = Deviceptr(alloc(bytes.len().max(4))?);
                    cuda.copy_htod(&at, &bytes).map_err(what)?;
                    Some(sparkflash_ops::calls::RopeTable {
                        frequencies: at.0,
                        factor: yarn.attention_factor as f32,
                    })
                }
            };
            *slot = Some(sparkflash_ops::roles::GqaShape { table, ..*kind });
        }
        let body = if tabled.iter().flatten().any(|kind| kind.table.is_some()) {
            body.with_rope_table(token(GqaAttention::ROPE_TABLE_SYMBOL).map_err(what)?)
                .map_err(what)?
        } else {
            body
        };
        // A kind with a window or an own gate attends on the tensor cores (D242: Laguna's attention held to its FlashAttention arithmetic), its shared
        // memory the widest group's.
        let body = if tabled
            .iter()
            .flatten()
            .any(|kind| kind.needs_tensor_cores())
        {
            let symbol = sparkflash_ops::calls::grouped_mma_symbol(shape.head_dim).ok_or_else(|| {
                format!(
                    "rows grouped-query attention: the tensor-core attention is built for heads of \
                     16, 64, 128 and 256, and these are {}",
                    shape.head_dim
                )
            })?;
            let group = shape.heads.div_ceil(shape.kv_heads.max(1));
            let bound = Bound::shared(
                cuda,
                Image::TokenAttention,
                token_attention_cubin(),
                symbol,
                Precision::Bf16,
                sparkflash_ops::calls::grouped_mma_shared_bytes(group, shape.head_dim),
            )
            .map_err(what)?;
            let combine = sparkflash_ops::calls::grouped_mma_combine_symbol(shape.head_dim)
                .ok_or_else(|| format!("rows grouped-query attention: no combine for {symbol}"))?;
            let combine = Bound::new(
                cuda,
                Image::TokenAttention,
                token_attention_cubin(),
                combine,
                Precision::Bf16,
            )
            .map_err(what)?;
            body.with_tensor_cores(bound, combine).map_err(what)?
        } else {
            body
        };
        let index_geometry = mean_pool_geometry()?;
        // The index queries' norm reads them out of the wider projection row: the strided body.
        let strided = match index_geometry {
            Some(_) => Some(token("token_rmsnorm_rows").map_err(what)?),
            None => None,
        };
        let norm = Norm::new(token("token_rmsnorm").map_err(what)?, strided).map_err(what)?;
        let (query, kv) = (shape.query_width(), shape.kv_width());
        // The split partials, and a decode or verify block's key chunks at the longest context
        // (doc 12 L5).
        let partials = sparkflash_ops::calls::FullAttention::partial_floats(
            R_MAX,
            shape.heads,
            shape.head_dim,
        )
        .max(sparkflash_ops::calls::GroupedMma::partial_floats(
            sparkflash_ops::calls::GROUPED_MMA_Q,
            shape.heads,
            shape.head_dim,
            sparkflash_ops::calls::GroupedMma::chunks(positions.saturating_sub(1), 1, 0),
        ));
        let mut carve = |floats: usize| alloc(floats * 4).map(Deviceptr);
        let index = match index_geometry {
            None => None,
            Some(geometry) => {
                let [cache, pool, scores, pick, per_head] =
                    MeanPoolIndexer::SYMBOLS.map(|symbol| attention(symbol).map_err(what));
                // A grouped body the device refuses its shared memory leaves token_attn, as the
                // crate's boot does.
                let groups = sparkflash_ops::attention::GQA_GROUP_KERNELS.map(|(heads, symbol)| {
                    let bytes = sparkflash_ops::attention::gqa_group_shared_bytes(heads);
                    Bound::shared(
                        cuda,
                        Image::TokenAttention,
                        token_attention_cubin(),
                        symbol,
                        Precision::Bf16,
                        bytes,
                    )
                    .map_err(|error| {
                        eprintln!(
                            "{symbol}: {bytes} bytes of shared memory refused ({error}); token_attn"
                        );
                    })
                    .ok()
                    .map(|bound| (heads, bound))
                });
                let indexer = MeanPoolIndexer::new(
                    geometry,
                    [cache?, pool?, scores?, pick?, per_head?],
                    groups,
                )
                .map_err(what)?
                .typed(typed)
                .tensor_cores(typed_tensor_cores(cuda, typed)?)
                .score_cores(typed_score_cores(cuda, typed)?);
                let indexer = match sections {
                    Some(_) => indexer
                        .with_mrope(attention(MeanPoolIndexer::MROPE_POOL_SYMBOL).map_err(what)?)
                        .map_err(what)?,
                    None => indexer,
                };
                let chunk = rows.clamp(1, MEAN_POOL_CHUNK);
                let selected = sparkflash_ops::indexer::MAX_SELECTED_TOKENS;
                Some((
                    indexer,
                    MeanPoolRows {
                        row: carve(rows * geometry.row_width())?,
                        query: carve(rows * geometry.query_width())?,
                        pooled: carve(positions.div_ceil(geometry.pool) * geometry.head_dim)?,
                        scores: carve(chunk * geometry.score_stride(positions))?,
                        selected: carve(chunk * selected)?,
                        count: carve(chunk)?,
                        chunk,
                        positions,
                    },
                ))
            }
        };
        Ok(Self {
            index,
            attention: body,
            norm,
            shape,
            kinds: (tabled[0], tabled[1]),
            rows: GqaRows {
                // A gated layer projects each query head with its gate head, which the heads'
                // deinterleave splits into the queries and the gates.
                interleaved: if shape.gated {
                    carve(rows * 2 * query)?
                } else {
                    Deviceptr(0)
                },
                query: carve(rows * query)?,
                // A query-carried gate is a channel's, an own gate's a head's or a channel's.
                gate: if shape.gated {
                    carve(rows * query)?
                } else if shape.own_gate.is_some() {
                    carve(rows * shape.gate_width())?
                } else {
                    Deviceptr(0)
                },
                key: carve(rows * kv)?,
                value: carve(rows * kv)?,
                partials: carve(partials)?,
                partial_floats: partials,
                attended: carve(rows * query)?,
            },
        })
    }
}

/// The typed grouped attention on tensor cores (sparkflash_ops::attention::GQA_MMA_KERNEL) a typed
/// stack's indexed layers attend through: on by default; `SPARKFLASH_TYPED_ATTENTION=scalar` keeps
/// the scalar bodies (their bits). A device that refuses the body's shared memory is refused, not
/// quietly sent to the scalar bodies.
fn typed_tensor_cores(
    cuda: &Cuda,
    typed: bool,
) -> Result<Option<sparkflash_ops::roles::Bound>, String> {
    use sparkflash_ops::images::{Image, token_attention_cubin};
    let symbol = match std::env::var("SPARKFLASH_TYPED_ATTENTION").as_deref() {
        Err(_) | Ok("mma") => sparkflash_ops::attention::GQA_MMA_KERNEL,
        Ok("scalar") => return Ok(None),
        Ok(other) => {
            return Err(format!(
                "SPARKFLASH_TYPED_ATTENTION={other}: takes mma (the default) or scalar"
            ));
        }
    };
    if !typed {
        return Ok(None);
    }
    sparkflash_ops::roles::Bound::shared(
        cuda,
        Image::TokenAttention,
        token_attention_cubin(),
        symbol,
        sparkflash_ops::plan::Precision::Bf16,
        sparkflash_ops::attention::gqa_mma_shared_bytes(),
    )
    .map(Some)
    .map_err(|error| format!("{symbol}: {error} (SPARKFLASH_TYPED_ATTENTION=scalar opts out)"))
}

/// The typed indexer's scores on tensor cores (`token_qsa_scores_mma`) unless
/// `SPARKFLASH_TYPED_INDEX_SCORES=scalar` keeps the scalar body (its bits); `None` on an untyped
/// stack, whose queries and pooled keys are not BF16 values. Another value is refused.
fn typed_score_cores(
    cuda: &Cuda,
    typed: bool,
) -> Result<Option<sparkflash_ops::roles::Bound>, String> {
    use sparkflash_ops::images::{Image, token_attention_cubin};
    let symbol = match std::env::var("SPARKFLASH_TYPED_INDEX_SCORES").as_deref() {
        Err(_) | Ok("mma") => sparkflash_ops::indexer::QSA_MMA_KERNEL,
        Ok("scalar") => return Ok(None),
        Ok(other) => {
            return Err(format!(
                "SPARKFLASH_TYPED_INDEX_SCORES={other}: takes mma (the default) or scalar"
            ));
        }
    };
    if !typed {
        return Ok(None);
    }
    sparkflash_ops::roles::Bound::new(
        cuda,
        Image::TokenAttention,
        token_attention_cubin(),
        symbol,
        sparkflash_ops::plan::Precision::Bf16,
    )
    .map(Some)
    .map_err(|error| format!("{symbol}: {error} (SPARKFLASH_TYPED_INDEX_SCORES=scalar opts out)"))
}

/// A recurrent scan's launch: its grid and its block.
pub(super) type ScanDims = ((u32, u32, u32), (u32, u32, u32));

/// A Gated DeltaNet block's body on the rows path ([sparkflash_ops::roles::GdnLayer]): the scan
/// image's chunk kernels and the scan the rank's plan resolves; the block's geometry, whole (its
/// projections are whole on every rank, so every rank runs every head and no sum follows); the f32
/// rows the body works in, as many as the state's rows; and, on the exact rows state (the one
/// verify passes run on), the slab a verify pass leaves each recurrent region's state after each of
/// its rows in, one region pair per recurrent block in block order.
#[derive(Debug, Clone)]
pub(super) struct RecurrentRows {
    pub(super) body: RecurrentBody,
    pub(super) scan: (sparkflash_ops::roles::Bound, ScanDims),
    pub(super) geometry: sparkflash_ops::gdn::GdnGeometry,
    pub(super) snapshots: Option<sparkflash_kernels::checkpoint::VerifySnapshots>,
}

/// A recurrent stack's chunk kernels and f32 rows: a Gated DeltaNet's, or Kimi Delta
/// Attention's with the scratch its three convs join in (`[3 width][taps]` BF16, the order the
/// conv reads them).
#[derive(Debug, Clone)]
// The two variants are a block's whole chunk state and their sizes are the point: a Gated
// DeltaNet block's rows outweigh Kimi Delta Attention's scratch. Boxing the larger one would put
// an indirection on every decode row's read of it, and one enum is built per stack, not per step.
#[allow(clippy::large_enum_variant)]
pub(super) enum RecurrentBody {
    Gdn {
        chunk: sparkflash_ops::gdn::GdnChunk,
        rows: sparkflash_ops::roles::GdnRows,
    },
    Kda {
        chunk: sparkflash_ops::gdn::KdaChunk,
        rows: sparkflash_ops::roles::KdaRows,
        conv: Deviceptr,
        lower_bound: f32,
    },
}

/// The stack's recurrent blocks in block order: its Gated DeltaNet blocks, or its Kimi Delta
/// Attention blocks. A stack holds one kind (the open refuses both).
pub(super) fn recurrent_layers() -> &'static [usize] {
    let values = crate::plan::description().values();
    if values.gdn_layers.is_empty() {
        &values.kda_layers
    } else {
        &values.gdn_layers
    }
}

/// The name of the stack's recurrent mixer, as [recurrent_layers] reads it: "Gated DeltaNet" or
/// "Kimi Delta Attention". A boot line that names a block names its kind, not one of the two.
pub(super) fn recurrent_kind() -> &'static str {
    if crate::plan::description().values().gdn_layers.is_empty() {
        "Kimi Delta Attention"
    } else {
        "Gated DeltaNet"
    }
}

/// Whether the plan splits the stack's Gated DeltaNet blocks by heads: its layout states the fused
/// q/k/v projection `rows` with its three runs, a rank taking its share of each (doc 09 G2), and
/// its other tensors split with it. `false` for a stack that states them whole (every rank runs
/// every head) or holds no Gated DeltaNet block.
///
/// # Errors
/// A fused projection split as one run (a rank's rows would cut across q, k and v) or by any rule
/// other than whole or sectioned rows.
pub(super) fn gdn_split() -> Result<bool, String> {
    let description = crate::plan::description();
    let Some(&layer) = description.values().gdn_layers.first() else {
        return Ok(false);
    };
    let name = crate::plan::layer_claim(layer, sparkflash_engine::tensor::GDN_TENSORS.qkv);
    let tensor = description
        .plan()
        .tensors()
        .iter()
        .find(|tensor| tensor.base_name() == name)
        .ok_or_else(|| format!("rows Gated DeltaNet: the plan holds no {name}"))?;
    match (tensor.split.as_str(), tensor.sections.len()) {
        ("whole", _) => Ok(false),
        ("rows", 3) => Ok(true),
        (split, sections) => Err(format!(
            "rows Gated DeltaNet: {name} is split {split:?} in {sections} runs; the base runs the fused q/k/v whole or as its three runs split by heads"
        )),
    }
}

/// The stack's recurrent geometry as the chunk kernels take it, or `None` for a stack with no
/// recurrent block: a Gated DeltaNet's at this rank's heads where the plan splits it ([gdn_split]),
/// else whole (every rank runs every head); Kimi Delta Attention's at this rank's heads (its
/// layout splits it by heads).
///
/// # Errors
/// Recurrent blocks and no geometry, both kinds in one stack, or heads that do not divide by the
/// world.
pub(super) fn recurrent_geometry() -> Result<Option<sparkflash_ops::gdn::GdnGeometry>, String> {
    let values = crate::plan::description().values();
    if !values.kda_layers.is_empty() {
        if !values.gdn_layers.is_empty() {
            return Err(format!(
                "rows recurrent blocks: the stack holds Gated DeltaNet blocks {:?} and Kimi Delta Attention blocks {:?}; the rows path runs one kind",
                values.gdn_layers, values.kda_layers
            ));
        }
        let kda = values
            .kda
            .ok_or("rows Kimi Delta Attention: the stack has KDA blocks and no geometry")?;
        let world = crate::plan::description().plan().tp().world();
        if world == 0 || !kda.heads.is_multiple_of(world) {
            return Err(format!(
                "rows Kimi Delta Attention: {} heads do not split over {world} ranks",
                kda.heads
            ));
        }
        return off_walk_heads(sparkflash_ops::gdn::GdnGeometry::kda(
            kda.heads / world,
            kda.head_dim,
            kda.conv,
        ))
        .map(Some);
    }
    if values.gdn_layers.is_empty() {
        return Ok(None);
    }
    let gdn = values
        .gdn
        .ok_or("rows Gated DeltaNet: the stack has recurrent blocks and no geometry")?;
    let world = if gdn_split()? {
        crate::plan::description().plan().tp().world()
    } else {
        1
    };
    if world == 0 || !gdn.key_heads.is_multiple_of(world) || !gdn.value_heads.is_multiple_of(world)
    {
        return Err(format!(
            "rows Gated DeltaNet: {} key heads and {} value heads do not split over {world} ranks",
            gdn.key_heads, gdn.value_heads
        ));
    }
    off_walk_heads(sparkflash_ops::gdn::GdnGeometry {
        key_heads: gdn.key_heads / world,
        heads: gdn.value_heads / world,
        key_dim: gdn.key_dim,
        value_dim: gdn.value_dim,
        taps: gdn.conv,
    })
    .map(Some)
}

/// A rank's recurrent geometry, refused at the open when its per-head projections cannot run.
///
/// Off the stated walk a recurrent block's projections run on the dense format route, and the
/// beta (and Gated DeltaNet's decay) projection has one output row a head. The route's tile steps
/// [sparkflash_kernels::dense_format::STEP] rows, so a rank's heads must be a whole number of
/// steps; otherwise the first step failed at that projection (window m5qs11's kda-dense: 16 heads
/// left 8 a rank at world 2, 4 at world 4). The stated walk's tiled projections take any width.
fn off_walk_heads(
    geometry: sparkflash_ops::gdn::GdnGeometry,
) -> Result<sparkflash_ops::gdn::GdnGeometry, String> {
    let step = sparkflash_kernels::dense_format::STEP;
    if !crate::plan::stated_stack() && !geometry.heads.is_multiple_of(step) {
        return Err(format!(
            "rows {}: {} heads a rank, and off the stated walk the per-head projections run on the dense format tile, which steps {step} output rows; the block needs a multiple of {step} heads on each rank",
            recurrent_kind(),
            geometry.heads
        ));
    }
    Ok(geometry)
}

/// Each recurrent block's two regions' bytes in block order, its conv history and then its
/// delta-rule state, then each PLE layer's convolution history in layer order: the order a lane
/// lays them out, its checkpoint copies them and a verify pass snapshots them.
///
/// # Errors
/// As [ple_geometry].
pub(super) fn recurrent_sizes(
    geometry: &sparkflash_ops::gdn::GdnGeometry,
) -> Result<Vec<usize>, String> {
    let blocks = recurrent_layers().len();
    let ple = ple_geometry()?.map_or(0, |ple| ple.history_bytes());
    Ok((0..blocks)
        .flat_map(|_| [geometry.conv_bytes(), geometry.state_bytes()])
        .chain(ple_layers().iter().map(|_| ple))
        .collect())
}

/// The stack's PLE layers (doc 09 P), ascending; empty for a stack with none.
pub(super) fn ple_layers() -> &'static [usize] {
    crate::plan::description()
        .values()
        .ple
        .as_ref()
        .map_or(&[], |ple| ple.layers.as_slice())
}

/// The PLE branch's geometry over this stack's widened residual, or `None` for a stack with no
/// PLE layer. Its convolution history rides the recurrent regions (a lane's checkpoint, a verify's
/// snapshots), so a PLE stack must hold a recurrent block.
///
/// # Errors
/// A PLE stack with no recurrent block: its history would have no checkpoint to rewind with.
pub(super) fn ple_geometry() -> Result<Option<sparkflash_ops::roles::PleGeometry>, String> {
    let values = crate::plan::description().values();
    let Some(ple) = values.ple.as_ref() else {
        return Ok(None);
    };
    if recurrent_layers().is_empty() {
        return Err(format!(
            "rows PLE: layers {:?} carry a PLE and the stack holds no recurrent block; the branch's convolution history rides the recurrent regions (checkpoint, verify snapshots), and a stack without them is refused rather than run without a rewind",
            ple.layers
        ));
    }
    Ok(Some(sparkflash_ops::roles::PleGeometry {
        streams: values.hc_mult,
        dim: values.dim,
        embed: ple.embed_dim,
        taps: ple.conv_kernel,
        dilation: ple.ngram_size,
    }))
}

/// Layer `layer`'s place among the stack's PLE layers: its history's region after the recurrent
/// blocks' pairs in [recurrent_sizes].
///
/// # Errors
/// A layer that carries no PLE.
pub(super) fn ple_place(layer: usize) -> Result<usize, String> {
    ple_layers()
        .iter()
        .position(|&candidate| candidate == layer)
        .ok_or_else(|| format!("rows layer {layer}: the layer carries no PLE"))
}

/// Block `layer`'s place among the stack's recurrent blocks: its regions' pair in
/// [recurrent_sizes].
///
/// # Errors
/// A block that is not recurrent.
pub(super) fn recurrent_block(layer: usize) -> Result<usize, String> {
    recurrent_layers()
        .iter()
        .position(|&block| block == layer)
        .ok_or_else(|| format!("rows layer {layer}: the block is not recurrent"))
}

impl RecurrentRows {
    /// Loads the scan image's chunk kernels and the scan the installed plan resolves, and carves
    /// `rows` rows of `geometry` with `alloc`; `verify` also carves the snapshot slab of
    /// [R_MAX] pass rows.
    fn open(
        cuda: &Cuda,
        geometry: sparkflash_ops::gdn::GdnGeometry,
        rows: usize,
        verify: bool,
        alloc: &mut impl FnMut(usize) -> Result<u64, String>,
    ) -> Result<Self, String> {
        use sparkflash_model::Target;
        use sparkflash_ops::OpPlan;
        use sparkflash_ops::gdn::{ChunkConv, GatedNorm, GdnChunk, KdaChunk};
        use sparkflash_ops::images::{Image, bulk_scan_cubin, token_cubin};
        use sparkflash_ops::plan::Precision;
        use sparkflash_ops::resolver::{Availability, PlanContext};
        use sparkflash_ops::roles::{Bound, GdnRows, KdaRows};
        use sparkflash_ops::scan::{ScanKind, ScanPlan};
        let values = crate::plan::description().values();
        let kda = values.kda.filter(|_| !values.kda_layers.is_empty());
        let (kind, name) = match kda {
            Some(_) => (ScanKind::Kda, "Kimi Delta Attention"),
            None => (ScanKind::Gdn, "Gated DeltaNet"),
        };
        let what = |error: String| format!("rows {name}: {error}");
        let plan = ScanPlan::for_rank(
            PlanContext::new(Target::Sm121, Availability::Embedded),
            crate::plan::description().plan(),
            kind,
            R_MAX,
        )
        .map_err(|error| what(error.to_string()))?
        .ok_or_else(|| what(format!("the plan resolves no {name} scan")))?;
        let launch = plan.launch();
        let scan = |symbol: &'static str| {
            Bound::new(
                cuda,
                Image::BulkScan,
                bulk_scan_cubin(),
                symbol,
                Precision::Bf16,
            )
            .map_err(what)
        };
        let conv_kernels =
            || ChunkConv::new(scan("bulk_gdn_conv")?, scan("bulk_gdn_conv_state")?).map_err(what);
        let gate = || GatedNorm::new(scan("bulk_gdn_gate")?).map_err(what);
        let (conv, value, heads) = (
            geometry.conv_width(),
            geometry.value_width(),
            geometry.heads,
        );
        let mut carve = |floats: usize| alloc(floats * 4).map(Deviceptr);
        let body = match kda {
            None => RecurrentBody::Gdn {
                // A stated BF16 stream (doc 09 N3) runs the producer's types; any other stack the
                // f32 chunk.
                chunk: if values.stated().bf16_stream {
                    GdnChunk::typed(
                        ChunkConv::typed(scan(ChunkConv::TYPED)?, scan("bulk_gdn_conv_state")?)
                            .map_err(what)?,
                        scan(GdnChunk::PREP_HELD)?,
                        GatedNorm::typed(scan(GatedNorm::TYPED)?).map_err(what)?,
                    )
                } else {
                    GdnChunk::new(conv_kernels()?, scan("bulk_gdn_prep")?, gate()?)
                }
                .map_err(what)?,
                rows: GdnRows {
                    raw: carve(rows * conv)?,
                    z: carve(rows * value)?,
                    b: carve(rows * heads)?,
                    a: carve(rows * heads)?,
                    mixed: carve(rows * conv)?,
                    qk: carve(geometry.qk_floats(rows))?,
                    decay: carve(rows * 2 * heads)?,
                    attended: carve(rows * value)?,
                },
            },
            Some(kda) => {
                let decay = Bound::new(
                    cuda,
                    Image::Token,
                    token_cubin(),
                    KdaChunk::DECAY,
                    Precision::Bf16,
                )
                .map_err(what)?;
                // Beside each step its held form, which a layer whose producer holds its values
                // in BF16 runs (GLM's stated walk).
                let held_conv =
                    ChunkConv::held(scan(ChunkConv::HELD)?, scan("bulk_gdn_conv_state")?)
                        .map_err(what)?;
                let held_gate = GatedNorm::held(scan(GatedNorm::HELD)?).map_err(what)?;
                let chunk = KdaChunk::new(conv_kernels()?, decay, scan(KdaChunk::PREP)?, gate()?)
                    .and_then(|chunk| {
                        chunk.with_held(held_conv, scan(KdaChunk::PREP_HELD)?, held_gate)
                    })
                    .map_err(what)?;
                // f_a and g_a are whole: one head's width a row.
                let low = kda.head_dim;
                let rows = KdaRows {
                    raw: carve(rows * conv)?,
                    f_a: carve(rows * low)?,
                    g_a: carve(rows * low)?,
                    b: carve(rows * heads)?,
                    mixed: carve(rows * conv)?,
                    forget: carve(rows * value)?,
                    gate: carve(rows * value)?,
                    decay: carve(rows * value)?,
                    qk: carve(geometry.qk_floats(rows))?,
                    decay_beta: carve(rows * 2 * heads)?,
                    attended: carve(rows * value)?,
                };
                // The joined convs, BF16: half a float a weight, rounded up.
                let joined = carve((conv * geometry.taps).div_ceil(2))?;
                RecurrentBody::Kda {
                    chunk,
                    rows,
                    conv: joined,
                    lower_bound: kda.lower_bound as f32,
                }
            }
        };
        let snapshots = if verify {
            let sizes = recurrent_sizes(&geometry).map_err(what)?;
            let bytes = sparkflash_kernels::checkpoint::VerifySnapshots::slab_bytes(&sizes, R_MAX);
            let slab = Deviceptr(alloc(bytes)?);
            Some(sparkflash_kernels::checkpoint::VerifySnapshots::new(
                slab, sizes, R_MAX,
            ))
        } else {
            None
        };
        Ok(Self {
            body,
            scan: (scan(launch.kernel.symbol)?, (launch.grid, launch.block)),
            geometry,
            snapshots,
        })
    }
}

impl RowsState {
    /// opt_rows_hc_pre_collapse of `groups` x `k` rows: output row g k + r from row g stride + r of
    /// pre_mix and stream, into `out` (bf16), zeroing *certified_count.
    pub(super) fn hc_collapse(
        &self,
        cuda: &Cuda,
        pre_mix: u64,
        stream: u64,
        out: u64,
        certified_count: u64,
        (groups, k, stride): (usize, usize, usize),
    ) -> Result<(), String> {
        cuda.launch(
            self.kernels.hc_collapse,
            (
                (crate::plan::hidden() / 256) as u32,
                k as u32,
                groups as u32,
            ),
            (256, 1, 1),
            &[pre_mix, stream, out, certified_count, stride as u64],
        )
    }

    /// Loads opt_rows_sm121.cubin and carves the row buffers for `device`'s geometry.
    ///
    /// # Errors
    /// Refuses a layer whose fast path is not the opt one, or a geometry the row kernels do not
    /// hold, and returns any load or allocation error.
    pub(super) fn open(device: &DeviceLayer<'_>, kernel_dir: &Path) -> Result<Self, String> {
        Self::open_with(device, kernel_dir, R_MAX)
    }

    /// [Self::open] with the row buffers carved for `cap` rows; above R_MAX the state is a bulk
    /// prefill state (super::bulk), whose head buffers stay R_MAX rows (the head reads one row).
    pub(super) fn open_with(
        device: &DeviceLayer<'_>,
        kernel_dir: &Path,
        cap: usize,
    ) -> Result<Self, String> {
        Self::open_shared(device, kernel_dir, cap, None)
    }

    /// [Self::open_with] for a bulk state that is way `way` of `share`: its routed-expert rows and
    /// scratch are the share's.
    pub(super) fn open_shared(
        device: &DeviceLayer<'_>,
        kernel_dir: &Path,
        cap: usize,
        share: Option<(&super::bulk::MoeShare, usize)>,
    ) -> Result<Self, String> {
        let refuse = |what: &str| Err(format!("rows: {what}"));
        if device.dim != crate::plan::hidden() || device.hc_mult != crate::plan::hc_mult() {
            return refuse("the row kernels hold the plan dim and hc only");
        }
        // A stated stack walks its own bodies (super::stated): the release's routed router, opt
        // seams and rank-split shared expert are never opened for it.
        let stated = crate::plan::stated_stack();
        if row_invariant_chunks() && !stated {
            return Err(
                "rows: prefill.row_invariant keeps a chunk's rows at an exact step's bits on a \
                 stated stack's walk, and the release walk's bulk chunk has no form of that; \
                 unset it for this stack"
                    .to_owned(),
            );
        }
        if !device.dim.is_multiple_of(128)
            || (!stated
                && !device.routed_geometry.experts.is_multiple_of(
                    sparkflash_kernels::moe_routed_device::OPT_ROUTER_EXPERTS_PER_BLOCK,
                ))
        {
            return Err(format!(
                "rows: hidden {} is not whole 128-column blocks or {} experts are not whole \
                 router blocks",
                device.dim, device.routed_geometry.experts
            ));
        }
        if !stated && !device.opt_seams_active()
            || !stated && device.opt_rope.is_none()
            || !stated && device.opt_router.is_none()
            || !stated && device.opt_attn.is_none()
            || !stated && !device.shared_tp_active()
            || !stated && !sparkflash_kernels::mxfp8_gemv_launch::opt_installed()
        {
            return refuse(
                "the multi-row step needs the opt seams, rope, router, attention, GEMV and the \
                 rank-split shared expert",
            );
        }
        let cuda = device.cuda;
        let rows_cubin_path = crate::rows_family::path(kernel_dir, crate::rows_family::ROWS);
        if sparkflash_model::active_profile()
            .diagnostics
            .setup_trace
            .unwrap_or(false)
        {
            eprintln!("rows: loading {}", rows_cubin_path.display());
        }
        let (cubin, _sha) =
            cached_cubin(&rows_cubin_path).map_err(|error| format!("rows: {error}"))?;
        let mut modules = Vec::new();
        let mut load = |name: &'static str| -> Result<Kernel, String> {
            let (module, kernel) = cuda.load_named(&cubin, name)?;
            modules.push(module);
            Ok(kernel)
        };
        let seam = load("opt_rows_mhc_seam")?;
        let (seam_split, post_seam_split) = if !sparkflash_model::active_profile()
            .diagnostics
            .seam_split
            .unwrap_or(true)
        {
            (None, None)
        } else {
            (
                Some((
                    [
                        load("opt_rows_mhc_partials_rb1")?,
                        load("opt_rows_mhc_partials_rb2")?,
                        load("opt_rows_mhc_partials_rb4")?,
                    ],
                    load("opt_rows_mhc_tail")?,
                )),
                Some([
                    load("opt_rows_mhc_post_partials_rb1")?,
                    load("opt_rows_mhc_post_partials_rb2")?,
                    load("opt_rows_mhc_post_partials_rb4")?,
                ]),
            )
        };
        let post = load("opt_rows_mhc_post")?;
        let post_ranks = load("opt_rows_mhc_post_ranks").ok();
        let post_partials_ranks = load("opt_rows_mhc_post_partials_ranks_rb1")
            .and_then(|rb1| Ok([rb1, load("opt_rows_mhc_post_partials_ranks_rb2")?]))
            .ok();
        let seam_row_split = if sparkflash_model::active_profile()
            .diagnostics
            .seam_row_split
            .unwrap_or(false)
        {
            if seam_split.is_none() || post_ranks.is_none() || post_partials_ranks.is_none() {
                return Err(
                    "rows: diagnostics.seam_row_split needs the split seam and the rank-sum posts \
                     (diagnostics.seam_split on and an image that carries them)"
                        .to_owned(),
                );
            }
            if crate::plan::world() != 4 {
                return Err(format!(
                    "rows: diagnostics.seam_row_split splits the 24 mix rows over four ranks; this \
                     run has {}",
                    crate::plan::world()
                ));
            }
            let mut split = |name: &'static str| {
                load(name).map_err(|error| format!("rows: diagnostics.seam_row_split: {error}"))
            };
            Some(SeamRowSplit {
                partials: [
                    split("opt_rows_mhc_partials_split_rb1")?,
                    split("opt_rows_mhc_partials_split_rb2")?,
                    split("opt_rows_mhc_partials_split_rb4")?,
                ],
                tail: split("opt_rows_mhc_tail_split")?,
                post_split: [
                    split("opt_rows_mhc_post_partials_ranks_split_rb1")?,
                    split("opt_rows_mhc_post_partials_ranks_split_rb2")?,
                ],
                post_whole: [
                    split("opt_rows_mhc_post_partials_ranks_splitin_rb1")?,
                    split("opt_rows_mhc_post_partials_ranks_splitin_rb2")?,
                ],
            })
        } else {
            None
        };
        let kv = load("opt_rows_kv")?;
        let kv_rope = load("opt_rows_kv_rope").ok();
        let attn = load("opt_rows_attn")?;
        let (attn_split, attn_values_rope) = if !sparkflash_model::active_profile()
            .diagnostics
            .attn_split
            .unwrap_or(true)
        {
            (None, None)
        } else {
            (
                Some([
                    load("opt_rows_attn_scores")?,
                    load("opt_rows_attn_softmax")?,
                    load("opt_rows_attn_values")?,
                ]),
                load("opt_rows_attn_values_rope").ok(),
            )
        };
        let inv_rope = load("opt_rows_inv_rope")?;
        let lm_head = load("opt_rows_lm_head")?;
        let fold = load("opt_rows_argmax_fold")?;
        let pick = load("opt_rows_argmax_pick")?;
        let store = load("opt_rows_store_u32")?;
        let topc = load("opt_rows_topc")?;
        let embed_own = load("opt_rows_embed_own")?;
        let embed_stream = load("opt_rows_embed_stream")?;
        let embed_table = load("opt_rows_embed_table")?;
        let engram_wkv = load("opt_rows_engram_wkv")?;
        let engram_wkv_staged = if sparkflash_model::active_profile()
            .diagnostics
            .engram_staged
            .unwrap_or(true)
        {
            load("opt_rows_engram_wkv_s").ok()
        } else {
            None
        };
        let rank_permute = load("opt_rows_rank_permute")?;
        let hostw = [
            load("opt_rows_hostw_bf16w")?,
            load("opt_rows_hostw_bf16w_f32o")?,
            load("opt_rows_hostw_f32w_f32o")?,
        ];
        let hostw_ring = if sparkflash_model::active_profile()
            .diagnostics
            .rows_ring
            .unwrap_or(true)
        {
            load("opt_rows_hostw_bf16w_f32o_ring")
                .and_then(|bf16| Ok([bf16, load("opt_rows_hostw_f32w_f32o_ring")?]))
                .ok()
        } else {
            None
        };
        let hostw_mr = load("opt_rows_hostw_bf16w_f32o_mr").ok();
        let hostw_weights_f32 = load("opt_rows_hostw_weights_f32").ok();
        let prefetch_l2 = load("opt_rows_prefetch_l2")?;
        let prologue = load("opt_rows_prologue_bf16")?;
        let swiglu = load("opt_rows_shared_swiglu")?;
        let swiglu_fp8 = load("opt_rows_shared_swiglu_fp8").ok();
        let hc_collapse = load("opt_rows_hc_pre_collapse")?;
        let tree = (|| {
            Ok::<_, String>(TreeKernels {
                kv: load("opt_rows_tree_kv")?,
                kv_rope: load("opt_rows_tree_kv_rope")?,
                attn_scores: load("opt_rows_tree_attn_scores")?,
                attn_values: load("opt_rows_tree_attn_values")?,
                attn_values_rope: load("opt_rows_tree_attn_values_rope")?,
                commit_kv: load("opt_rows_tree_commit_kv")?,
                commit_rows: load("opt_rows_tree_commit_rows")?,
                idx_extra: load("opt_rows_tree_idx_extra")?,
                remap_selected: load("opt_rows_tree_remap_selected")?,
            })
        })()
        .ok();
        let funnel = (|| {
            Ok::<_, String>(FunnelKernels {
                scores: load("opt_rows_funnel_scores")?,
                compact: load("opt_rows_funnel_compact")?,
            })
        })()
        .ok();
        let (misc, _sha) = cached_cubin(&crate::rows_family::path(
            kernel_dir,
            crate::rows_family::MISC,
        ))
        .map_err(|error| format!("rows: {error}"))?;
        let mut load_misc = |name: &'static str| -> Result<Kernel, String> {
            let (module, kernel) = cuda.load_named(&misc, name)?;
            modules.push(module);
            Ok(kernel)
        };
        let rmsnorm_quant = load_misc("opt_rmsnorm_quant_bf16").ok();
        let engram_embed = load_misc("opt_bulk_engram_embed")?;
        let engram_post = load_misc("opt_rows_engram_post")?;
        let groups = if sparkflash_model::active_profile()
            .diagnostics
            .rows_groups
            .unwrap_or(true)
        {
            (|| {
                Ok::<_, String>(GroupKernels {
                    pool: load_misc("opt_rows_group_pool")?,
                    k_norm: load_misc("opt_k_norm_rows")?,
                    keys: load_misc("opt_rows_group_keys")?,
                    append: load_misc("opt_rows_group_append")?,
                    fused: load_misc("opt_rows_group_fused").ok(),
                })
            })()
            .ok()
        } else {
            None
        };
        let kernels = RowsKernels {
            _modules: modules,
            seam,
            seam_split,
            post_seam_split,
            post_ranks,
            post_partials_ranks,
            seam_row_split,
            post,
            kv,
            kv_rope,
            attn,
            attn_split,
            attn_values_rope,
            inv_rope,
            lm_head,
            fold,
            pick,
            store,
            topc,
            embed_own,
            embed_stream,
            embed_table,
            engram_wkv,
            engram_wkv_staged,
            engram_embed,
            engram_post,
            rank_permute,
            hostw,
            hostw_ring,
            hostw_mr,
            hostw_weights_f32,
            groups,
            prefetch_l2,
            prologue,
            swiglu,
            swiglu_fp8,
            rmsnorm_quant,
            hc_collapse,
            tree,
            funnel,
        };

        let dim = device.dim;
        let hc_width = device.hc_mult * dim;
        let lora_cols = device.projections[0].cols as usize;
        let kv_cols = device.projections[1].cols as usize;
        let q_cols = device.projections[2].cols as usize;
        let lo_cols = device.out_geometry.groups * device.out_geometry.o_lora_rank;
        let shared_local = match device.shared.as_ref() {
            Some(shared) => shared.inter / device.routed_geometry.world,
            None if stated => 0,
            None => return refuse("no shared expert operands"),
        };
        // The MLP scratch holds the widest gated MLP's slice: the shared experts', or a dense-FFN
        // block's when it is wider.
        let mlp_local =
            (crate::plan::widest_mlp() / device.routed_geometry.world).max(shared_local);
        let top_k = device.routed_geometry.top_k;
        let experts = device.routed_geometry.experts;
        let mask_bytes = candidate_mask_words(device.max_positions) * 4;
        let (engram_inner, engram_out) = device
            .engram
            .as_ref()
            .map_or((32, 8), |engram| (engram.inner, engram.out_width));
        let chunks = crate::tp4_tail::chunks_per_rank();
        let index_heads = device.index_n_heads;
        let index_cols = index_heads * device.index_head_dim;
        let head_width = device.head_width as usize;
        let selected_stride = crate::plan::selected_stride();
        let attn_heads = crate::plan::heads_per_rank();
        let attn_max_attended = crate::plan::max_attended();
        let r = cap.max(R_MAX);
        // The drafter runs several sequences' blocks through the row buffers at once: they hold
        // that many rows even where a step holds R_MAX.
        let d = r.max(super::draft::draft_rows());
        let moe_way = match share {
            Some((share, _)) if share.stride != d || r <= R_MAX => {
                return refuse("a bulk share's ways hold the rows of a bulk state");
            }
            Some((share, way)) => Some(share.way(way)?),
            None => None,
        };
        let shared = moe_way.map(|way| way.rows(dim, top_k));
        let mut allocations = Vec::new();
        let mut total = 0usize;
        // SPARKFLASH_ROWS_LEDGER=1: every allocation's bytes, in carve order, printed once the
        // state is carved (a diagnostic for what a prompt row costs).
        let mut sizes = Vec::new();
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            let ptr = cuda.alloc(bytes.max(4), &mut total)?;
            cuda.copy_htod(&ptr, &vec![0u8; bytes.max(4)])?;
            allocations.push(ptr);
            sizes.push(bytes);
            Ok(ptr.0)
        };
        // A block-residual stack's bulk chunk (Inkling's) runs the stated walk alone: the release
        // walk's mHC rows, seam rows and routed-combine rows (read only by `run_block_parts`,
        // `run_layer_*`, `rows_seam`, `rows_moe_routed` and the release drafter's stages, which a
        // stated stack never reaches; its paired prefill refuses a state with no `bulk`) would be
        // ~100 KB a prompt row carved unread. They stay null, so a stray use faults rather than
        // writes over another buffer.
        let lean =
            r > R_MAX && stated && crate::plan::description().values().block_residual.is_some();
        let stair_room = if r > R_MAX && !stated {
            super::batch::stair_room().min(r)
        } else {
            0
        };
        // ffn_x, attn_out and delta_bf16 begin `stair_room` rows into their carve.
        let room = |row_bytes: usize| (stair_room * row_bytes) as u64;
        let b = RowsBuffers {
            stream: alloc(d * hc_width * 4)?,
            hc_rows: if lean { 0 } else { alloc(d * hc_width * 4)? },
            normed: alloc(d * dim * 4)?,
            pre_mix: alloc(d * device.hc_mult * 4)?,
            attn_mix: alloc(d * MIX_ROWS * 4)?,
            ffn_mix: alloc(d * MIX_ROWS * 4)?,
            act_codes: alloc(d * dim)?,
            act_scales: alloc(d * dim / 32)?,
            q_lora: alloc(d * lora_cols * 2)?,
            q_normed: alloc(d * lora_cols * 2)?,
            q_codes: alloc(d * lora_cols)?,
            q_scales: alloc(d * lora_cols / 32)?,
            q: alloc(d * q_cols * 2)?,
            kv_latent: alloc(d * kv_cols * 2)?,
            kv_rotated: alloc(d * kv_cols * 2)?,
            attn_body: alloc(d * q_cols * 2)?,
            attn_lo: alloc(d * lo_cols * 2)?,
            o_codes: alloc(d * lo_cols)?,
            o_scales: alloc(d * lo_cols / 32)?,
            attn_out: alloc((stair_room + d) * dim * 2)? + room(dim * 2),
            reduced: alloc(d * dim * 2)?,
            seam_row: if lean { 0 } else { alloc(d * dim * 4)? },
            ffn_codes: match shared {
                Some(rows) => rows.act_codes,
                None => alloc(d * dim)?,
            },
            ffn_scales: match shared {
                Some(rows) => rows.act_scales,
                None => alloc(d * dim / 32)?,
            },
            ffn_x: alloc((stair_room + d) * dim * 2)? + room(dim * 2),
            moe_ids: match shared {
                Some(rows) => rows.ids,
                None => alloc(d * top_k * 4)?,
            },
            moe_weights: match shared {
                Some(rows) => rows.weights,
                None => alloc(d * top_k * 4)?,
            },
            scores: alloc(d * experts * 4)?,
            delta_f32: if lean { 0 } else { alloc(d * dim * 4)? },
            delta_bf16: alloc((stair_room + d) * dim * 2)? + room(dim * 2),
            moe_reduced: alloc(d * dim * 2)?,
            shared_gate: alloc(2 * d * mlp_local * 4)?,
            shared_swiglu: alloc(d * mlp_local * 4)?,
            shared_out: if lean { 0 } else { alloc(d * dim * 4)? },
            selected: alloc(r * selected_stride * 4)?,
            attn_scores: alloc(R_MAX * attn_heads * attn_max_attended * 4)?,
            attn_probs: alloc(R_MAX * attn_max_attended * attn_heads * 4)?,
            attn_ssum: alloc(R_MAX * attn_heads * 4)?,
            // The release attention's candidate masks (`rows_seam_select`, `bulk_index`), a row's
            // bit per position: ~128 KiB a row at 1M positions, which a stated stack's mixers
            // never read.
            masks: alloc(if crate::plan::stated_stack() {
                4
            } else {
                r * mask_bytes
            })?,
            seam_partials: if lean {
                0
            } else {
                alloc(d * SEAM_PARTIAL_FLOATS * 4)?
            },
            seam_row_buf: if lean { 0 } else { alloc(d * dim * 4)? },
            seam_tickets: alloc(d * 4)?,
            engram_codes: alloc(r * engram_inner)?,
            engram_scales: alloc(r * engram_inner / 32)?,
            engram_kv: alloc(r * engram_out * 2)?,
            engram_slices: alloc(r * engram_out * 2)?,
            idx_weights_bf16: alloc(r * index_heads * 2)?,
            idx_weights_f32: alloc(r * index_heads * 4)?,
            idx_query: alloc(r * index_cols * 2)?,
            idx_q_f32: alloc(r * index_cols * 4)?,
            lm_hidden: alloc(d * dim * 2)?,
            lm_normed: alloc(d * dim * 2)?,
            lm_block_max: alloc(R_MAX * chunks * 4)?,
            lm_block_arg: alloc(R_MAX * chunks * 4)?,
            lm_value: alloc(R_MAX * 4)?,
            lm_index: alloc(R_MAX * 4)?,
            argmax_gather: alloc((GATHER_WORLD * R_MAX * 8).max(GATHER_WORLD * 72 * 4))?,
            lm_picks: alloc(R_MAX * 8)?,
            row_ids: alloc(r * 4)?,
            row_tab: alloc(GROUP_TAB_AT + GROUP_SLOTS * R_MAX * 16)?,
            group_f32: alloc(R_MAX * head_width * 4)?,
            group_bf16: alloc(R_MAX * head_width * 2)?,
            group_normed: alloc(R_MAX * head_width * 2)?,
            group_key_f32: alloc(R_MAX * device.index_head_dim * 4)?,
            group_key_bf16: alloc(R_MAX * device.index_head_dim * 2)?,
            logits: alloc(R_MAX * crate::plan::vocab_per_rank() * 4)?,
            topc_gather: alloc(GATHER_WORLD * R_MAX * super::sample::TOPC_WORDS * 4)?,
            embed_gather: alloc(GATHER_WORLD * r * dim * 2)?,
        };
        let grouped = match device.grouped_shape()? {
            Some(shape) => Some(GroupedRows::open(
                cuda,
                (shape, device.grouped_kinds()?),
                (d, device.max_positions),
                &mut alloc,
            )?),
            None => None,
        };
        // A stack with no recurrent block carves nothing here.
        let recurrent = match recurrent_geometry()? {
            Some(geometry) => Some(RecurrentRows::open(
                cuda,
                geometry,
                d,
                r == R_MAX,
                &mut alloc,
            )?),
            None => None,
        };
        let stated_stack = stated;
        let stated = if stated_stack {
            Some(super::stated::StatedRows::open(
                device,
                (d, r > R_MAX, r == R_MAX),
                &mut alloc,
            )?)
        } else {
            None
        };
        let tree = if r == R_MAX
            && !stated_stack
            && let Some(tk) = kernels.tree
        {
            let layers = device.kv_cache.n_layers.max(1);
            let hw = device.head_width as usize;
            let kv_src = device.kv_source_layers.len().max(1);
            Some(TreeScratch {
                k: tk,
                kv_codes: alloc(layers * 16 * hw)?,
                kv_scales: alloc(layers * 16 * (hw / 32).max(1))?,
                seam_wkv: alloc(kv_src * 18 * hw * 4)?,
                seam_wgate: alloc(kv_src * 18 * hw * 4)?,
                anc: cuda.alloc_host_mapped(16 * 16 * 4, &mut 0)?,
                row_tab: cuda.alloc_host_mapped(16 * 16, &mut 0)?,
                win_nodes: cuda.alloc_host_mapped(32 * 4, &mut 0)?,
                remap_buf: cuda.alloc_host_mapped(64 * 1024, &mut 0)?,
                remap_cursor: Cell::new(0),
                meta: std::cell::RefCell::new(TreeMeta::default()),
            })
        } else {
            None
        };
        let funnel = if r == R_MAX
            && !stated_stack
            && let Some(fk) = kernels.funnel
        {
            Some(FunnelScratch {
                k: fk,
                edges: cuda.alloc_host_mapped(32 * 8, &mut 0)?,
                kept_map: cuda.alloc_host_mapped(R_MAX * 4, &mut 0)?,
            })
        } else {
            None
        };
        if std::env::var_os("SPARKFLASH_ROWS_LEDGER").is_some() {
            let all: usize = sizes.iter().sum();
            let listed: Vec<String> = sizes
                .iter()
                .enumerate()
                .filter(|&(_, &bytes)| bytes >= d * 64)
                .map(|(index, &bytes)| format!("#{index}:{}", bytes / d))
                .collect();
            eprintln!(
                "rows ledger: {d} rows, {} MiB, {} B a row; allocations of 64 B a row or more \
                 (index:bytes a row) {}",
                all >> 20,
                all / d,
                listed.join(" ")
            );
        }
        let head_params = cuda.alloc_host_mapped(R_MAX * 8 * 4, &mut 0)?;
        Ok(Self {
            kernels,
            b,
            allocations,
            head_params,
            grouped,
            recurrent,
            stated,
            tree,
            active_tree: Cell::new(None),
            funnel,
            funnel_flush_layer: Cell::new(None),
            q_cols,
            lora_cols,
            kv_cols,
            lo_cols,
            shared_local,
            mask_bytes,
            engram_inner,
            engram_out,
            gathers: Cell::new(0),
            post_pending: Cell::new(None),
            pending_sum: Cell::new(None),
            split_behind: Cell::new(None),
            mixes_behind: Cell::new(None),
            row_tab_for: std::cell::RefCell::new(Vec::new()),
            group_ratios: Cell::new([0; GROUP_SLOTS]),
            taps: None,
            dfly2_sel: None,
            dflash_tap: None,
            dflare_tap: None,
            // A bulk chunk's stages read far more than the L2 holds, so it prefetches nothing.
            side: if sparkflash_model::active_profile()
                .diagnostics
                .l2_prefetch
                .unwrap_or(true)
                && r <= R_MAX
            {
                Some(cuda.side_stream()?)
            } else {
                None
            },
            cap: r,
            // A stated stack's chunk runs its own bodies over the stated rows: DeepSeek's chunk
            // state (its routed rows, compressor and Engram staging) would be carved unread.
            bulk: if r > R_MAX && !stated_stack {
                Some(super::bulk::BulkState::open(
                    device,
                    kernel_dir,
                    r,
                    share.map(|(share, _)| share),
                )?)
            } else {
                None
            },
            overlap: Cell::new(false),
            ar_done: if r > R_MAX {
                Some(cuda.stream_event()?)
            } else {
                None
            },
            ar_pending: Cell::new(false),
            post_after_ar: Cell::new(false),
            moe_way,
            stair_from: Cell::new(None),
            stair_room,
        })
    }

    /// Ends a paired chunk's overlap; after a failure also drops the wait and the post its last
    /// collective left behind (the next chunk begins from fresh rows).
    pub(super) fn end_overlap(&self, failed: bool) {
        self.overlap.set(false);
        if failed {
            self.ar_pending.set(false);
            self.post_after_ar.set(false);
        }
    }

    /// The MX quantiser of `n` rows of `cols` bf16 values into E4M3 codes and ue8m0 scales
    /// (w8a8_prologue_bf16_e4m3's arithmetic, a warp per 32-value block).
    pub(super) fn quantise_bf16(
        &self,
        cuda: &Cuda,
        normed: u64,
        codes: u64,
        scales: u64,
        cols: usize,
        n: usize,
    ) -> Result<(), String> {
        let blocks = (n * cols / 32).div_ceil(8);
        cuda.launch(
            self.kernels.prologue,
            (blocks as u32, 1, 1),
            (256, 1, 1),
            &[normed, codes, scales, cols as u64, n as u64],
        )
    }

    /// The shared expert's SwiGLU over `inter` f32 elements (shared_swiglu_f32's arithmetic), a
    /// `limit` of 0 unclamped ([RowsSwiGlu]).
    pub(super) fn swiglu(
        &self,
        cuda: &Cuda,
        gate: u64,
        up: u64,
        out: u64,
        limit: f32,
        inter: usize,
    ) -> Result<(), String> {
        use sparkflash_ops::roles::SwiGluBody;
        RowsSwiGlu(self.kernels.swiglu)
            .swiglu(
                &RowsCx::<RouteLinear>::new(cuda, inter, None),
                (Deviceptr(gate), Deviceptr(up), Deviceptr(out)),
                inter,
                (limit > 0.0).then_some(limit),
            )
            .map_err(|error| error.to_string())
    }

    /// The released shared expert's SwiGLU (model.py:843-853, D254: DeepSeek's five released BF16/fp8 boundaries): BF16 gate and up rows in
    /// (w1's and w3's outputs), and w2's quantised activation out as f32 values, each an E4M3
    /// code times its block's ue8m0 scale, so w2's f32-activation GEMV reads exactly the codes.
    /// `count` is rows times the rank's columns, both whole 32-value blocks.
    pub(super) fn swiglu_released(
        &self,
        cuda: &Cuda,
        (gate, up, out): (u64, u64, u64),
        limit: f32,
        count: usize,
    ) -> Result<(), String> {
        if !count.is_multiple_of(32) {
            return Err(format!(
                "rows released swiglu: {count} values are not whole 32-value blocks"
            ));
        }
        cuda.launch(
            self.kernels.swiglu,
            ((count as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[gate, up, out, u64::from(limit.to_bits()), count as u64, 1],
        )
    }

    /// Frees the row buffers (the modules drop with the state).
    pub(super) fn release(self, cuda: &Cuda) {
        let borrowed: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&borrowed);
        cuda.free_host_mapped(&self.head_params);
        if let Some(tree) = self.tree {
            cuda.free_host_mapped(&tree.anc);
            cuda.free_host_mapped(&tree.row_tab);
            cuda.free_host_mapped(&tree.win_nodes);
        }
        if let Some(funnel) = self.funnel {
            cuda.free_host_mapped(&funnel.edges);
            cuda.free_host_mapped(&funnel.kept_map);
        }
        if let Some(bulk) = self.bulk {
            bulk.release(cuda);
        }
    }
}

const ROWS_CX: &str = "deepseek rows";

/// DeepSeek's SwiGLU, `opt_rows_shared_swiglu`, as a role body's [sparkflash_ops::roles::SwiGluBody]:
/// a limit of 0 is its unclamped form.
#[derive(Debug, Clone, Copy)]
pub(super) struct RowsSwiGlu(pub(super) Kernel);

impl sparkflash_ops::roles::SwiGluBody for RowsSwiGlu {
    fn swiglu<L: sparkflash_ops::roles::Launcher + ?Sized>(
        &self,
        cx: &L,
        (gate, up, out): (Deviceptr, Deviceptr, Deviceptr),
        count: usize,
        limit: Option<f32>,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        cx.launch(
            self.0,
            (((count as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            &[
                gate.0,
                up.0,
                out.0,
                u64::from(limit.unwrap_or(0.0).to_bits()),
                count as u64,
                0,
            ],
        )
    }
}

/// One of this rank's projections on the dense format route, as a role body's
/// [sparkflash_ops::roles::DeviceCx::Linear]: the class's entries, the rank's matrix and the row
/// forms it reads and writes. Its input rows are `inner` apart and its output rows `cols`.
#[derive(Debug, Clone, Copy)]
pub(super) struct RouteLinear {
    pub(super) route: sparkflash_kernels::dense_format::DenseFormat,
    pub(super) matrix: sparkflash_kernels::dense_format::DenseMatrix,
    pub(super) io: sparkflash_kernels::dense_format::DenseIo,
}

/// A projection the rows path runs ([sparkflash_ops::roles::DeviceCx::Linear]): the dense
/// format route ([RouteLinear]) or the tiled projection ([TiledLinear]).
pub(super) trait RowsLinear {
    /// `output` rows `stride` floats apart from `rows` input rows, on `cx`'s stream.
    ///
    /// # Errors
    /// A stride the projection does not write, or the driver's refusal.
    fn project_rows(
        &self,
        cx: &RowsCx<'_, Self>,
        input: Deviceptr,
        output: (Deviceptr, usize),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError>
    where
        Self: Sized;

    /// The output row's floats, the stride [sparkflash_ops::roles::DeviceCx::project] writes.
    fn outputs(&self) -> usize;

    /// [sparkflash_ops::roles::DeviceCx::project_mix] on this projection: false, launching
    /// nothing, where it does not fuse the mix.
    ///
    /// # Errors
    /// The driver's refusal.
    fn project_mix_rows(
        &self,
        cx: &RowsCx<'_, Self>,
        mix: (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<bool, sparkflash_model::backend::BackendError>
    where
        Self: Sized,
    {
        let _ = (cx, mix, rows);
        Ok(false)
    }

    /// Whether [Self::project_bf16_rows_on] takes this projection over `rows` rows.
    fn takes_bf16_rows(&self, rows: usize) -> bool {
        let _ = rows;
        false
    }

    /// Whether [Self::project_mix16_rows] takes this projection over `rows` rows.
    fn takes_mix16(&self, rows: usize) -> bool {
        let _ = rows;
        false
    }

    /// [sparkflash_ops::roles::DeviceCx::project_bf16_rows] on this projection.
    ///
    /// # Errors
    /// A projection that does not read BF16 rows, or the driver's refusal.
    fn project_bf16_rows_on(
        &self,
        cx: &RowsCx<'_, Self>,
        (input, output): (Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError>
    where
        Self: Sized,
    {
        let _ = (cx, input, output);
        Err(sparkflash_model::backend::BackendError::new(
            ROWS_CX,
            format!("this projection does not read {rows} rows of BF16 words"),
        ))
    }

    /// [sparkflash_ops::roles::DeviceCx::project_mix16] on this projection.
    ///
    /// # Errors
    /// A projection that does not fuse the mix over BF16 normed rows, or the driver's refusal.
    fn project_mix16_rows(
        &self,
        cx: &RowsCx<'_, Self>,
        mix: (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError>
    where
        Self: Sized,
    {
        let _ = (cx, mix);
        Err(sparkflash_model::backend::BackendError::new(
            ROWS_CX,
            format!("this projection does not fuse the mix over {rows} BF16 normed rows"),
        ))
    }
}

impl RowsLinear for RouteLinear {
    fn project_rows(
        &self,
        cx: &RowsCx<'_, Self>,
        input: Deviceptr,
        (output, stride): (Deviceptr, usize),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        use sparkflash_kernels::dense_format::{DenseGroups, DenseRows};
        self.route
            .project(
                cx.cuda,
                self.io,
                &self.matrix,
                &DenseRows {
                    a: input.0,
                    a_stride: self.matrix.inner,
                    out: output.0,
                    out_stride: stride,
                    tokens: rows,
                },
                DenseGroups::ONE,
            )
            .map_err(|error| {
                sparkflash_model::backend::BackendError::new(ROWS_CX, error.to_string())
            })
    }

    fn outputs(&self) -> usize {
        self.matrix.cols
    }
}

/// One of this rank's projections on the tiled projection ([sparkflash_ops::tiled]): the body
/// a release with dynamic FP8 activations runs, the rank's matrix, and whether the outputs are
/// rounded to BF16 (`held`) and keep the row GEMV's bits past its batch (`exact`). f32 rows in
/// and out, packed; a body that lays it beside others in a wider row (KDA's q, k and v) has it
/// written packed into `stage` and placed by its row copy (`token_copy_rows`).
#[derive(Debug, Clone, Copy)]
pub(super) struct TiledLinear<'a> {
    pub(super) body: &'a sparkflash_ops::tiled::TiledProjection,
    pub(super) scratch: &'a sparkflash_ops::tiled::TiledScratch,
    pub(super) matrix: sparkflash_ops::tiled::TiledMatrix,
    pub(super) exact: bool,
    pub(super) held: bool,
    pub(super) stage: Option<(sparkflash_ops::roles::Bound, Deviceptr)>,
}

impl RowsLinear for TiledLinear<'_> {
    fn project_rows(
        &self,
        cx: &RowsCx<'_, Self>,
        input: Deviceptr,
        (output, stride): (Deviceptr, usize),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        let width = self.matrix.rows;
        let packed = match (stride == width, self.stage) {
            (true, _) => output,
            (false, Some((_, stage))) => stage,
            (false, None) => {
                return Err(sparkflash_model::backend::BackendError::new(
                    ROWS_CX,
                    format!(
                        "a body asked for {width} tiled outputs {stride} floats apart and the projection has no stage to place them from"
                    ),
                ));
            }
        };
        self.body.project(
            cx,
            self.scratch,
            &self.matrix,
            (input, packed),
            rows,
            (self.exact, self.held),
        )?;
        match self.stage {
            Some((copy, stage)) if stride != width => {
                let call = sparkflash_ops::calls::copy_rows(
                    (output.0, stride),
                    (stage.0, width),
                    width,
                    rows,
                );
                sparkflash_ops::roles::Launcher::launch(
                    cx,
                    copy,
                    (call.grid, call.block),
                    &call.args,
                )
            }
            _ => Ok(()),
        }
    }

    fn outputs(&self) -> usize {
        self.matrix.rows
    }

    fn project_mix_rows(
        &self,
        cx: &RowsCx<'_, Self>,
        mix: (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<bool, sparkflash_model::backend::BackendError> {
        self.body
            .project_mix(cx, &self.matrix, mix, rows, (self.exact, self.held))
    }

    fn takes_bf16_rows(&self, rows: usize) -> bool {
        self.body
            .takes_bf16_rows(&self.matrix, rows, (self.exact, self.held))
    }

    fn takes_mix16(&self, rows: usize) -> bool {
        self.body
            .takes_mix16(&self.matrix, rows, (self.exact, self.held))
    }

    fn project_bf16_rows_on(
        &self,
        cx: &RowsCx<'_, Self>,
        io: (Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        self.body
            .project_bf16_rows(cx, &self.matrix, io, rows, (self.exact, self.held))
    }

    fn project_mix16_rows(
        &self,
        cx: &RowsCx<'_, Self>,
        mix: (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        self.body
            .project_mix16(cx, &self.matrix, mix, rows, (self.exact, self.held))
    }
}

/// The rows path as a role body's device ([sparkflash_ops::roles::DeviceCx]): the run's stream,
/// the pass's rows, this rank's share, and its projection (`L`, a [RowsLinear]: the dense
/// format route for the release).
///
/// The base sums a part's partials itself, through its own reduce on the BF16 wire, so
/// [sparkflash_ops::roles::DeviceCx::sum] refuses by name. A pass's segments are the step's
/// sequences with the part's regions in each one's lane ([LaneSegment]); a stateless body's pass
/// has none.
pub(super) struct RowsCx<'c, L = RouteLinear> {
    cuda: &'c Cuda,
    rows: usize,
    share: Option<sparkflash_model::TpPlan>,
    segments: &'c [LaneSegment],
    linear: std::marker::PhantomData<fn(&L)>,
}

impl<'c, L> RowsCx<'c, L> {
    pub(super) fn new(
        cuda: &'c Cuda,
        rows: usize,
        share: Option<sparkflash_model::TpPlan>,
    ) -> Self {
        Self {
            cuda,
            rows,
            share,
            segments: &[],
            linear: std::marker::PhantomData,
        }
    }

    /// The pass with `segments`: a stateful body's sequences and their regions.
    pub(super) fn with_segments(self, segments: &'c [LaneSegment]) -> Self {
        Self { segments, ..self }
    }
}

/// One sequence of a rows pass for a body with state in the lanes: its rows (from `first`), its
/// position before the pass, and the part's regions in its lane, in the part's order.
pub(super) struct LaneSegment {
    pub(super) first: usize,
    pub(super) rows: usize,
    pub(super) position: usize,
    pub(super) regions: Vec<Deviceptr>,
    /// Where a verify pass leaves each region's state after each of the segment's rows: none, or
    /// one slab a region ([sparkflash_ops::roles::SegmentRows::snapshots]).
    pub(super) snapshots: Vec<Deviceptr>,
    /// The sequence's multimodal rotary table when its prompt holds images
    /// ([sparkflash_ops::roles::SegmentRows::rotary]); grouped-query segments only.
    pub(super) rotary: Option<sparkflash_ops::calls::MropeTable>,
}

impl<L> sparkflash_ops::roles::Launcher for RowsCx<'_, L> {
    fn launch(
        &self,
        kernel: impl Into<Kernel>,
        (grid, block): ((u32, u32, u32), (u32, u32, u32)),
        args: &[u64],
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        let kernel = kernel.into();
        self.cuda
            .launch(kernel, grid, block, args)
            .map_err(|error| sparkflash_model::backend::BackendError::new(ROWS_CX, error))
    }
}

impl<L: RowsLinear> sparkflash_ops::roles::DeviceCx for RowsCx<'_, L> {
    type Linear = L;

    fn rows(&self) -> usize {
        self.rows
    }

    fn segments(&self) -> impl Iterator<Item = sparkflash_ops::roles::SegmentRows<'_>> + '_ {
        self.segments
            .iter()
            .map(|segment| sparkflash_ops::roles::SegmentRows {
                first: segment.first,
                rows: segment.rows,
                position: segment.position,
                regions: &segment.regions,
                snapshots: &segment.snapshots,
                rotary: segment.rotary,
            })
    }

    fn share(&self) -> Option<sparkflash_model::TpPlan> {
        self.share
    }

    fn project(
        &self,
        linear: &L,
        input: Deviceptr,
        output: Deviceptr,
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        linear.project_rows(self, input, (output, linear.outputs()), rows)
    }

    fn project_mix(
        &self,
        linear: &L,
        mix: (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<bool, sparkflash_model::backend::BackendError> {
        linear.project_mix_rows(self, mix, rows)
    }

    fn takes_bf16_rows(&self, linear: &L, rows: usize) -> bool {
        linear.takes_bf16_rows(rows)
    }

    fn takes_mix16(&self, linear: &L, rows: usize) -> bool {
        linear.takes_mix16(rows)
    }

    fn project_bf16_rows(
        &self,
        linear: &L,
        input: Deviceptr,
        output: Deviceptr,
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        linear.project_bf16_rows_on(self, (input, output), rows)
    }

    fn project_mix16(
        &self,
        linear: &L,
        mix: (Deviceptr, Deviceptr, Deviceptr),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        linear.project_mix16_rows(self, mix, rows)
    }

    fn project_strided(
        &self,
        linear: &L,
        input: Deviceptr,
        (output, stride): (Deviceptr, usize),
        rows: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        linear.project_rows(self, input, (output, stride), rows)
    }

    fn sum(
        &self,
        _partial: Deviceptr,
        rows: usize,
        width: usize,
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        Err(sparkflash_model::backend::BackendError::new(
            ROWS_CX,
            format!(
                "a body asked to sum {rows} rows of {width} floats; the base sums a part's partials on its own reduce, after the body"
            ),
        ))
    }

    fn upload(
        &self,
        to: Deviceptr,
        bytes: &[u8],
    ) -> Result<(), sparkflash_model::backend::BackendError> {
        self.cuda.copy_htod(&to, bytes).map_err(|error| {
            sparkflash_model::backend::BackendError::new(ROWS_CX, error.to_string())
        })
    }
}

/// The decode rows' tensor-core index scorer (kernels/opt_mma_sm121.cu): opt_bulk_fp4_pack in
/// its verifying form packs the lanes' f32 index keys (once each, up to the lane's
/// [super::lanes::LaneHost::index_packed]) and a step's queries, and opt_mma_index_scores_cert
/// scores them, the scalar scorers' scores bit for bit (its exact-sum certificate, and the scalar
/// chain for a key past it).
pub(super) struct IndexMma {
    _modules: [Module; 2],
    pack: Kernel,
    score: Kernel,
    /// [R_MAX] rows of 32 heads' packed queries: 64 code bytes a head, then 4 ue8m0 a head.
    q_codes: Deviceptr,
    q_scales: Deviceptr,
    /// The keys the certificate sent to the scalar chain, counted with diagnostics.index_mma_check.
    fallbacks: Deviceptr,
    /// diagnostics.index_mma_check: the scalar scorer's scores beside the tensor cores', and the
    /// running (scores compared, scores that differ, fallback keys, selects).
    check: Option<Deviceptr>,
    tally: std::cell::Cell<(u64, u64, u64, u64)>,
}

/// opt_mma_index_scores_cert's heads and head width.
const INDEX_MMA_HEADS: usize = 32;
const INDEX_MMA_DIM: usize = 128;
/// opt_mma_index_scores_cert's rows a block (a warp each) and the blocks a launch aims for.
const INDEX_MMA_ROWS: usize = 8;
const INDEX_MMA_BLOCKS: usize = 96;

impl IndexMma {
    /// Loads the scorer unless diagnostics.index_mma turns it off (on by default). A run it cannot
    /// serve (another indexer shape, no rows select) scores with the scalar kernels, unless the
    /// switch asked for it: then it is refused. A cubin without it is refused either way.
    pub(super) fn open(
        cuda: &Cuda,
        dir: &Path,
        heads: usize,
        head_dim: usize,
        rows_select: bool,
        scores_floats: usize,
    ) -> Result<Option<Self>, String> {
        let diagnostics = &sparkflash_model::active_profile().diagnostics;
        let servable = heads == INDEX_MMA_HEADS && head_dim == INDEX_MMA_DIM && rows_select;
        if diagnostics.index_mma == Some(false) || (diagnostics.index_mma.is_none() && !servable) {
            if diagnostics.index_mma_check == Some(true) {
                return Err(
                    "diagnostics.index_mma_check checks the tensor-core index scorer, which \
                     this run does not load"
                        .to_owned(),
                );
            }
            return Ok(None);
        }
        if !servable {
            return Err(format!(
                "diagnostics.index_mma: the tensor-core index scorer serves {INDEX_MMA_HEADS} heads \
                 of {INDEX_MMA_DIM} with the rows select; this run has {heads} of {head_dim}{}",
                if rows_select {
                    ""
                } else {
                    " without the rows select"
                }
            ));
        }
        let (cubin, _sha) = cached_cubin(&crate::rows_family::path(dir, crate::rows_family::MMA))
            .map_err(|error| format!("diagnostics.index_mma: {error}"))?;
        let (pack_module, pack) = cuda.load_named(&cubin, "opt_bulk_fp4_pack")?;
        let (score_module, score) = cuda
            .load_named(&cubin, "opt_mma_index_scores_cert")
            .map_err(|error| format!("diagnostics.index_mma: {error}"))?;
        let mut total = 0usize;
        let q_codes = cuda.alloc(R_MAX * heads * head_dim / 2, &mut total)?;
        let q_scales = cuda.alloc(R_MAX * heads * head_dim / 32, &mut total)?;
        let fallbacks = cuda.alloc(4, &mut total)?;
        cuda.memset_d8_async(fallbacks, 0, 4)?;
        let check = if diagnostics.index_mma_check == Some(true) {
            Some(cuda.alloc(scores_floats * 4, &mut total)?)
        } else {
            None
        };
        eprintln!(
            "rows select: index keys scored on the tensor cores from packed copies{}",
            if check.is_some() {
                ", each select checked against the scalar scorer"
            } else {
                ""
            }
        );
        Ok(Some(Self {
            _modules: [pack_module, score_module],
            pack,
            score,
            q_codes,
            q_scales,
            fallbacks,
            check,
            tally: std::cell::Cell::new((0, 0, 0, 0)),
        }))
    }
}

/// The pieces opt_select_scores_segs scores a step's segments in: each segment's rows in runs of
/// at most SELECT_SEG_ROWS, as (first step row, rows). At most R_MAX of them.
fn select_pieces(segs: &[super::lanes::Seg]) -> impl Iterator<Item = (usize, usize)> + '_ {
    segs.iter().flat_map(|seg| {
        (0..seg.n)
            .step_by(SELECT_SEG_ROWS)
            .map(move |at| (seg.row0 + at, SELECT_SEG_ROWS.min(seg.n - at)))
    })
}

/// The split attention's slots a scores block takes (OR_A3_CHUNK, a kernel tile, not model
/// geometry). The heads a rank and the slots a row are the plan's geometry
/// (`heads_per_rank`, `max_attended`).
const ATTN_SCORE_CHUNK: usize = 32;

/// opt_select_scores_rows' positions a tile (SR_TILE), and the blocks a batched select's scores
/// spread over (each strides over its row's tiles).
const SELECT_SCORE_TILE: usize = 16;

/// opt_rows_mhc_seam's and its partials' column block (OR_S_COLS): one block a 64-column slice
/// of the hidden size, so the grid is hidden / 64 wide (80 at the released 5120, 64 at 4096). A
/// wider grid has the blocks past the hidden size write their partials into the next row's.
const SEAM_COLS: usize = 64;

/// The heads a rank the split attention (opt_rows_attn_scores, _softmax and _values, whose
/// OR_A3_HEADS it is) and the bulk tensor-core attention (opt_bulk_attn's OBA_HEADS) are compiled
/// for: the released 64 heads over four ranks. At any other width (the second shape's 32 at one
/// rank, 8 at four) the rows take opt_rows_attn, whose head count is its grid and whose bits the
/// split kernels reproduce; a 16-head kernel there would read and write every row at the wrong
/// stride.
const FIXED_ATTN_HEADS: usize = 16;

/// The batched score launch's block cap, read from the select instance entry that built the body.
fn select_score_blocks() -> usize {
    sparkflash_kernels::instances::capacities::OPT_SELECT_SM121_SCORE_BLOCKS
}

/// opt_select_scores_seg's heads, positions a tile and rows (SG_HEADS, SG_TILE, SG_ROWS), and the
/// blocks its tiles spread over (SPARKFLASH_SEG_BLOCKS overrides).
const SELECT_SEG_HEADS: usize = 32;
const SELECT_SEG_TILE: usize = 32;
const SELECT_SEG_ROWS: usize = 8;
const SELECT_SEG_BLOCKS: usize = 96;

/// The segment-select tile cap the active profile asks for.
fn seg_blocks() -> usize {
    sparkflash_model::active_profile()
        .diagnostics
        .seg_blocks
        .unwrap_or(SELECT_SEG_BLOCKS)
        .max(1)
}

pub(super) fn span(device: u64, len: usize) -> DeviceSpan {
    DeviceSpan::new(device, len)
}

impl DeviceLayer<'_> {
    /// Open this step's numerics coverage recorder, when a switch names a path.
    ///
    /// `tokens` are the step's token ids — the format is content-addressed, so the dump's input is
    /// named by them and a repeated input adds no second entry — `position` is the step's first row
    /// and `n` its row count. The monitor recorder is deliberately not opened here: this path's
    /// routed body fuses a layer's experts into one pass, so there is no per-slot row for the
    /// monitor format to compare, and opening one would write a document with no layers in it.
    /// With both switches unset this is one `Option` check a step.
    pub(super) fn begin_numerics(&self, tokens: &[u32], position: usize, n: usize) {
        let model = crate::plan::description().identity();
        let experts = &self.numerics_experts;
        let width = self.dim;
        // A stated stack materialises each routed slot's row before its combine (`state.expert_out`),
        // so it can open the monitor recorder too; the part walk's fused body cannot, and opening one
        // there would write a document with no layers in it. `begin` also applies the one-probe rule
        // (rank 0, a few-row band), so a prefill still opens coverage alone.
        if crate::plan::stated_stack() {
            self.numerics.begin(
                model,
                experts,
                width,
                tokens,
                position,
                n,
                self.tp_rank == 0,
            );
        } else {
            self.numerics
                .begin_coverage(model, experts, width, tokens, position, n);
        }
    }

    /// Write this step's dump, if it had one. A write that fails is logged once and serving goes
    /// on: the dumps are diagnostics, not part of the answer.
    pub(super) fn finish_numerics(&self) {
        self.numerics.end();
    }

    /// Say once that a stage this build does not record is running, when a switch named a path.
    pub(super) fn note_unrecorded(&self, what: &str) {
        let model = crate::plan::description().identity();
        let experts = &self.numerics_experts;
        let width = self.dim;
        if self.numerics.is_armed(model, experts, width) {
            self.numerics.note_unrecorded(what);
        }
    }

    /// Loads `n` rows' embeddings (`hidden` is `[n][dim]` f32) as rows p0..p0+n: each row's stream
    /// is the hc copies of its embedding and its pre mix the identity seed, as `begin_position`.
    ///
    /// # Errors
    /// Refuses a row count outside 1..=R_MAX or a first row other than the next position.
    pub(super) fn begin_rows(
        &mut self,
        rows: &RowsState,
        p0: usize,
        hidden: &[f32],
    ) -> Result<usize, String> {
        let dim = self.dim;
        let n = hidden.len() / dim;
        if hidden.len() != n * dim {
            return Err(format!(
                "rows: {} values are not 1..={R_MAX} rows of {dim}",
                hidden.len()
            ));
        }
        self.check_begin(p0, n, rows.cap)?;
        let mut stream = Vec::with_capacity(n * self.hc_mult * dim * 4);
        let mut seed = Vec::with_capacity(n * self.hc_mult * 4);
        for row in hidden.chunks_exact(dim) {
            for _ in 0..self.hc_mult {
                for value in row {
                    stream.extend_from_slice(&value.to_le_bytes());
                }
            }
            for copy in 0..self.hc_mult {
                seed.extend_from_slice(&(if copy == 0 { 1.0f32 } else { 0.0 }).to_le_bytes());
            }
        }
        self.cuda.copy_htod(&Deviceptr(rows.b.stream), &stream)?;
        self.cuda.copy_htod(&Deviceptr(rows.b.pre_mix), &seed)?;
        rows.stair_from.set(None);
        self.positions_begun = p0 + n;
        self.attn_window = AttentionWindow::default();
        Ok(n)
    }

    /// [Self::begin_rows] for the `n` token ids at `ids` (device u32): the rows are gathered from
    /// the owners' shards of `embed` over the exchange, with no host copy.
    pub(super) fn begin_rows_device(
        &mut self,
        rows: &RowsState,
        p0: usize,
        embed: u64,
        ids: u64,
        n: usize,
        exchange: (usize, usize),
    ) -> Result<usize, String> {
        self.check_begin(p0, n, rows.cap)?;
        self.embed_rows_on_device(rows, embed, ids, n, n, 0, exchange, true)?;
        rows.stair_from.set(None);
        self.positions_begun = p0 + n;
        self.attn_window = AttentionWindow::default();
        Ok(n)
    }

    /// [Self::begin_rows_device] for rows whose embeddings are already queued (the draft's
    /// `verify` rows, checked with [Self::check_begin] before they were): the bookkeeping.
    pub(super) fn begin_rows_queued(
        &mut self,
        rows: &RowsState,
        p0: usize,
        n: usize,
    ) -> Result<usize, String> {
        self.check_begin(p0, n, rows.cap)?;
        rows.stair_from.set(None);
        self.positions_begun = p0 + n;
        self.attn_window = AttentionWindow::default();
        Ok(n)
    }

    /// Returns `true` when D1 tree verification is supported and safe for `(pos, depth, n_nodes)`.
    pub(super) fn tree_eligible(
        &self,
        rows: &RowsState,
        pos: usize,
        depth: usize,
        n_nodes: usize,
    ) -> bool {
        if rows.tree.is_none()
            || !self.kv_cache_off
            || self.has_recurrent()
            || n_nodes == 0
            || n_nodes > TREE_NODES
            || self.tree_scratch_fits(pos).is_err()
        {
            return false;
        }
        let ratio_max = self.compress_ratio.iter().copied().max().unwrap_or(0);
        ratio_max <= 2 || (pos % ratio_max) + depth + 1 < ratio_max
    }

    /// Refuses a compressed-group slot outside this run's spans: an owner's index keys hold
    /// `max_positions` groups and its store `seam_store_owner_bytes(max_positions)` rows.
    fn check_group_slot(&self, slot: usize, ratio: usize) -> Result<(), String> {
        let (code_bytes, _) = super::seam_store_owner_bytes(self.max_positions)?;
        let store_rows = code_bytes / sparkflash_kernels::compressed_cache_ref::CODE_BYTES;
        if slot >= self.max_positions || (slot + 1) * ratio > store_rows {
            return Err(format!(
                "rows tree: compressed group slot {slot} at ratio {ratio} passes the run's spans \
                 ({} index keys, {store_rows} store rows)",
                self.max_positions
            ));
        }
        Ok(())
    }

    /// Whether a D1 tree step at `p0` fits the run: its rows' positions `p0..p0 + TREE_NODES`,
    /// and every compressed-group scratch slot (`TREE_GROUP_SLOTS` past the step's first group)
    /// at each compressed layer's ratio.
    fn tree_scratch_fits(&self, p0: usize) -> Result<(), String> {
        if p0 + TREE_NODES > self.max_positions {
            return Err(format!(
                "rows tree: positions {p0}..{} pass the {}-position run",
                p0 + TREE_NODES,
                self.max_positions
            ));
        }
        for &ratio in &self.compress_ratio {
            if let Some(group) = (p0 + 1).checked_div(ratio) {
                self.check_group_slot(group + TREE_GROUP_SLOTS - 1, ratio)?;
            }
        }
        Ok(())
    }

    /// Arms D1 tree verification on `rows`, writing causal ancestor map and per-node position
    /// `{0, p0 + depth[y]}` entries into the host-mapped tree descriptor.
    pub(super) fn arm_rows_tree(
        &self,
        rows: &RowsState,
        p0: usize,
        nodes: &[super::draft::TreeNode],
        anc: &[u32; 256],
    ) -> Result<bool, String> {
        let Some(scratch) = rows.tree.as_ref() else {
            return Ok(false);
        };
        if !self.kv_cache_off || nodes.is_empty() || nodes.len() > TREE_NODES {
            return Ok(false);
        }
        self.tree_scratch_fits(p0)?;
        let anc_bytes: Vec<u8> = anc.iter().flat_map(|v| v.to_le_bytes()).collect();
        scratch.anc.write_at(0, &anc_bytes)?;
        let mut tab_words = Vec::with_capacity(nodes.len() * 2);
        let mut meta = scratch.meta.borrow_mut();
        for (i, node) in nodes.iter().enumerate() {
            tab_words.push(0u64);
            tab_words.push((p0 + node.depth) as u64);
            meta.orig_node[i] = i;
            meta.depths[i] = node.depth;
            meta.parents[i] = node.parent.unwrap_or(0);
        }
        meta.anc_orig = *anc;
        drop(meta);
        let tab_bytes: Vec<u8> = tab_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        scratch.row_tab.write_at(0, &tab_bytes)?;
        scratch.remap_cursor.set(0);
        rows.active_tree.set(Some(ActiveTree {
            k: scratch.k,
            p0,
            n_nodes: nodes.len(),
            kv_codes: scratch.kv_codes,
            kv_scales: scratch.kv_scales,
            seam_wkv: scratch.seam_wkv,
            seam_wgate: scratch.seam_wgate,
            anc_ptr: scratch.anc.device().0,
            row_tab_ptr: scratch.row_tab.device().0,
            remap_ptr: scratch.remap_buf.device().0,
        }));
        Ok(true)
    }

    /// Disarms tree mode and commits accepted `win_orig` / `win_compact` rows across `kv_ring`,
    /// `seam_ring`, and optional `draft.taps`, then rewinds counters to `pos + win_orig.len()`.
    pub(super) fn commit_tree(
        &mut self,
        rows: &RowsState,
        draft: Option<&super::draft::DSparkState>,
        pos: usize,
        win_orig: &[usize],
        win_compact: &[usize],
        split_layer: Option<usize>,
    ) -> Result<(), String> {
        let active = rows.active_tree.take();
        if let (Some(tree), Some(scratch)) = (active, rows.tree.as_ref()) {
            let win_len = win_orig.len();
            if win_len > 0 && win_len <= 16 && win_compact.len() == win_len {
                let win_bytes: Vec<u8> = win_orig
                    .iter()
                    .flat_map(|&n| (n as u32).to_le_bytes())
                    .collect();
                scratch.win_nodes.write_at(0, &win_bytes)?;
                let compact_bytes: Vec<u8> = win_compact
                    .iter()
                    .flat_map(|&n| (n as u32).to_le_bytes())
                    .collect();
                scratch.win_nodes.write_at(64, &compact_bytes)?;
                let win_orig_ptr = scratch.win_nodes.device().0;
                let win_compact_ptr = win_orig_ptr + 64;
                let split_arg = split_layer.map_or(u64::from(u32::MAX), |l| l as u64);
                let ring_codes0 = self.kv_ring_base + self.kv_ring.codes_offset(0)? as u64;
                let ring_scales0 = self.kv_ring_base + self.kv_ring.scales_offset(0)? as u64;
                let layer_stride = if self.kv_cache.n_layers > 1 {
                    self.kv_ring.layer_offset(1) as u64
                } else {
                    0
                };
                self.cuda.launch(
                    tree.k.commit_kv,
                    (win_len as u32, self.kv_cache.n_layers as u32, 1),
                    (256, 1, 1),
                    &[
                        tree.kv_codes,
                        tree.kv_scales,
                        ring_codes0,
                        ring_scales0,
                        win_orig_ptr,
                        win_compact_ptr,
                        split_arg,
                        pos as u64,
                        self.kv_ring.rows() as u64,
                        u64::from(self.head_width),
                        layer_stride,
                    ],
                )?;
                if let Some(seam_ring) = self.seam_ring
                    && !self.kv_source_layers.is_empty()
                {
                    let kv_src = self.kv_source_layers.len();
                    let hd = seam_ring.head_dim;
                    let src_stride = (18 * hd) as u64;
                    let dst_stride = (seam_ring.rows * hd) as u64;
                    let split_owner = split_layer.map_or(kv_src, |s| {
                        self.kv_source_layers.partition_point(|&l| l <= s)
                    });
                    for (start, end, nodes_ptr) in [
                        (0usize, split_owner, win_orig_ptr),
                        (split_owner, kv_src, win_compact_ptr),
                    ] {
                        let count = end.saturating_sub(start);
                        if count == 0 {
                            continue;
                        }
                        let src_off = (start as u64) * src_stride * 4;
                        let dst_off = (start as u64) * dst_stride * 4;
                        self.cuda.launch(
                            tree.k.commit_rows,
                            (count as u32, 1, 1),
                            (256, 1, 1),
                            &[
                                tree.seam_wkv + src_off,
                                seam_ring.wkv.0 + dst_off,
                                nodes_ptr,
                                win_len as u64,
                                hd as u64,
                                src_stride,
                                dst_stride,
                                pos as u64,
                                seam_ring.rows as u64,
                                1,
                            ],
                        )?;
                        if seam_ring.wgate.0 != 0 {
                            self.cuda.launch(
                                tree.k.commit_rows,
                                (count as u32, 1, 1),
                                (256, 1, 1),
                                &[
                                    tree.seam_wgate + src_off,
                                    seam_ring.wgate.0 + dst_off,
                                    nodes_ptr,
                                    win_len as u64,
                                    hd as u64,
                                    src_stride,
                                    dst_stride,
                                    pos as u64,
                                    seam_ring.rows as u64,
                                    1,
                                ],
                            )?;
                        }
                    }
                    let (store_code_bytes, store_scale_bytes) =
                        super::seam_store_owner_bytes(self.max_positions)?;
                    for (owner, &src_layer) in self.kv_source_layers.iter().enumerate() {
                        let ratio = self.compress_ratio.get(src_layer).copied().unwrap_or(0);
                        if ratio == 0 {
                            continue;
                        }
                        let base_comp = (pos + 1) / ratio;
                        for (i, &orig) in win_orig.iter().enumerate().skip(1) {
                            let p = pos + i;
                            if !(p + 1).is_multiple_of(ratio) {
                                continue;
                            }
                            let src_g = base_comp + 16 + orig;
                            let dst_g = p / ratio;
                            let key_bytes = self.index_head_dim * 4;
                            let key_base = seam_ring.index_keys.0
                                + (owner * self.max_positions * key_bytes) as u64;
                            self.cuda.copy_dtod(
                                &Deviceptr(key_base + (dst_g * key_bytes) as u64),
                                &Deviceptr(key_base + (src_g * key_bytes) as u64),
                                key_bytes,
                            )?;
                            let code_base =
                                seam_ring.store_codes.0 + (owner * store_code_bytes) as u64;
                            let code_bytes = ratio * 256;
                            self.cuda.copy_dtod(
                                &Deviceptr(code_base + (dst_g * code_bytes) as u64),
                                &Deviceptr(code_base + (src_g * code_bytes) as u64),
                                code_bytes,
                            )?;
                            let scale_base =
                                seam_ring.store_scales.0 + (owner * store_scale_bytes) as u64;
                            let scale_bytes = ratio * 32;
                            self.cuda.copy_dtod(
                                &Deviceptr(scale_base + (dst_g * scale_bytes) as u64),
                                &Deviceptr(scale_base + (src_g * scale_bytes) as u64),
                                scale_bytes,
                            )?;
                        }
                    }
                }
                if let Some(d) = draft {
                    let row_floats = crate::plan::tap_layers().len() * self.dim;
                    if row_floats > 0 {
                        self.cuda.launch(
                            tree.k.commit_rows,
                            (1, 1, 1),
                            (256, 1, 1),
                            &[
                                d.taps,
                                d.taps,
                                win_compact_ptr,
                                win_len as u64,
                                row_floats as u64,
                                0,
                                0,
                                0,
                                1,
                                0,
                            ],
                        )?;
                    }
                }
            }
        }
        self.rewind_rows(pos + win_orig.len());
        Ok(())
    }

    /// Cached D3 Mid-Network Funnel configuration (`min_rows`, `branch_margin`, `trunk_cos`).
    fn funnel_config() -> (usize, f32, f32) {
        static CFG: std::sync::OnceLock<(usize, f32, f32)> = std::sync::OnceLock::new();
        *CFG.get_or_init(|| {
            let min_rows = std::env::var("SPARKFLASH_FUNNEL_MIN_ROWS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6usize)
                .max(3);
            let branch_margin = std::env::var("SPARKFLASH_FUNNEL_BRANCH_MARGIN")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(6.0f32);
            let trunk_cos = std::env::var("SPARKFLASH_FUNNEL_TRUNK_COS")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(-1.0f32);
            (min_rows, branch_margin, trunk_cos)
        })
    }

    /// Whether `funnel_step_at` will actually inspect `nodes` (so the caller should flush the
    /// split layer's FFN post synchronously before calling `funnel_step_at`).
    pub(super) fn funnel_wants_flush(nodes: &[super::draft::TreeNode]) -> bool {
        let (min_rows, _branch_margin, trunk_cos) = Self::funnel_config();
        if nodes.len() < min_rows || nodes.len() > 16 {
            return false;
        }
        if trunk_cos > -1.0 {
            return true;
        }
        let mut seen_parents = 0u32;
        for node in nodes.iter().skip(1) {
            let bit = 1u32 << (node.parent.unwrap_or(0) & 31);
            if (seen_parents & bit) != 0 {
                return true;
            }
            seen_parents |= bit;
        }
        false
    }

    /// D3 Mid-Network Funnel Verification: scores speculative edges at `funnel_layer`, prunes
    /// dominated tree branches (or weak non-anchor suffixes if configured), compacts active row
    /// state across all TP ranks identically, and returns updated `kept_map` when compacted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn funnel_step_at(
        &mut self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        layer: usize,
        p0: usize,
        n: usize,
        nodes: &[super::draft::TreeNode],
        orig_indices: &[usize],
    ) -> Result<Option<Vec<usize>>, String> {
        let (min_rows, branch_margin, trunk_cos) = Self::funnel_config();
        let (Some(funnel), Some((world, rank))) = (rows.funnel.as_ref(), self.device_exchange())
        else {
            return Ok(None);
        };
        if n < min_rows
            || nodes.len() != n
            || n > 16
            || self.sp_rows(rows, n).is_some()
            || !Self::funnel_wants_flush(nodes)
        {
            return Ok(None);
        }
        // Build edge list (parent_row, child_token) for rows 1..n (row 0 = anchor is always kept).
        let n_edges = n - 1;
        let mut edge_words = Vec::with_capacity(n_edges * 2);
        let mut inv_orig = vec![0usize; orig_indices.iter().copied().max().unwrap_or(0) + 1];
        for (compact, &orig) in orig_indices.iter().enumerate() {
            inv_orig[orig] = compact;
        }
        for node in nodes.iter().take(n).skip(1) {
            let parent_orig = node.parent.unwrap_or(0);
            let parent_row = *inv_orig.get(parent_orig).unwrap_or(&0);
            edge_words.push(parent_row as u32);
            edge_words.push(node.token);
        }
        let edge_bytes: Vec<u8> = edge_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        funnel.edges.write_at(0, &edge_bytes)?;
        let Some(norm_w) = tail.norm_weight else {
            return Ok(None);
        };
        let count_bf16 = n_edges * 4;
        let gather = rows.b.argmax_gather;
        let slot_bytes = n_edges * 8;
        self.cuda.launch(
            funnel.k.scores,
            (n_edges as u32, 1, 1),
            (256, 1, 1),
            &[
                rows.b.stream,
                norm_w.0,
                tail.head_weight.0,
                funnel.edges.device().0,
                crate::plan::vocab_per_rank() as u64,
                rank as u64,
                self.hc_mult as u64,
                u64::from(self.eps.to_bits()),
                gather + (rank * slot_bytes) as u64,
            ],
        )?;
        self.exchange_slots(gather, count_bf16, rank, "funnel edge scores")?;
        let mut all_bytes = vec![0u8; world * slot_bytes];
        self.cuda.copy_dtoh(&mut all_bytes, &Deviceptr(gather))?;
        let mut edge_logits = vec![0.0f32; n_edges];
        let mut edge_cos = vec![0.0f32; n_edges];
        for r in 0..world {
            for e in 0..n_edges {
                let off = r * slot_bytes + e * 8;
                edge_logits[e] += f32::from_le_bytes(all_bytes[off..off + 4].try_into().unwrap());
                edge_cos[e] += f32::from_le_bytes(all_bytes[off + 4..off + 8].try_into().unwrap());
            }
        }
        // Compute deterministic keep flags across all TP ranks identically.
        let mut keep = vec![true; n];
        let mut by_parent: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
            std::collections::BTreeMap::new();
        for row in 1..n {
            let parent_row = edge_words[2 * (row - 1)] as usize;
            by_parent
                .entry(parent_row)
                .or_default()
                .push((row, edge_logits[row - 1]));
        }
        for children in by_parent.values() {
            if children.len() > 1 {
                let best_l = children
                    .iter()
                    .map(|c| c.1)
                    .fold(f32::NEG_INFINITY, f32::max);
                for &(child, logit) in children {
                    if logit < best_l - branch_margin {
                        keep[child] = false;
                    }
                }
            }
        }
        for row in 1..n {
            if edge_cos[row - 1] < trunk_cos {
                keep[row] = false;
            }
            let parent_row = edge_words[2 * (row - 1)] as usize;
            if !keep[parent_row] {
                keep[row] = false;
            }
        }
        let kept_rows: Vec<usize> = (0..n).filter(|&r| keep[r]).collect();
        if kept_rows.len() >= n || kept_rows.is_empty() {
            return Ok(None);
        }
        self.wait_collectives()?;
        self.rows_ar_wait(rows, n)?;
        if rows.post_pending.get().is_some()
            || rows.pending_sum.get().is_some()
            || rows.mixes_behind.get().is_some()
        {
            return Err(
                "funnel_step_at: deferred FFN post must be flushed before compaction".into(),
            );
        }
        let map_bytes: Vec<u8> = kept_rows
            .iter()
            .flat_map(|&r| (r as u32).to_le_bytes())
            .collect();
        funnel.kept_map.write_at(0, &map_bytes)?;
        let b = rows.b;
        self.cuda.launch(
            funnel.k.compact,
            (48, 1, 1),
            (256, 1, 1),
            &[
                b.stream,
                b.ffn_mix,
                b.moe_reduced,
                0,
                b.selected,
                b.masks,
                funnel.kept_map.device().0,
                kept_rows.len() as u64,
                n as u64,
                self.hc_mult as u64,
                self.dim as u64,
                MIX_ROWS as u64,
                0,
                crate::plan::selected_stride() as u64,
                (rows.mask_bytes / 4) as u64,
            ],
        )?;
        // Remap active_tree descriptors (row_tab & anc), TreeMeta, and any pre-split DSpark taps
        // to compacted indices 0..keep_n.
        if let (Some(mut tree), Some(scratch)) = (rows.active_tree.get(), rows.tree.as_ref()) {
            let keep_n = kept_rows.len();
            if let Some((_, taps_ptr, tap_layers)) = rows.taps.as_ref()
                && !tap_layers.is_empty()
                && tap_layers.iter().any(|&l| l <= layer)
            {
                let row_floats = tap_layers.len() * self.dim;
                self.cuda.launch(
                    tree.k.commit_rows,
                    (1, 1, 1),
                    (256, 1, 1),
                    &[
                        *taps_ptr,
                        *taps_ptr,
                        funnel.kept_map.device().0,
                        keep_n as u64,
                        row_floats as u64,
                        0,
                        0,
                        0,
                        1,
                        0,
                    ],
                )?;
            }
            let mut old_to_new = vec![0usize; n];
            for (new_i, &old_r) in kept_rows.iter().enumerate() {
                old_to_new[old_r] = new_i;
            }
            let mut new_tab = Vec::with_capacity(keep_n * 2);
            let mut new_anc = [0u32; 256];
            let mut old_anc_bytes = vec![0u8; 1024];
            scratch.anc.read_at(0, &mut old_anc_bytes)?;
            let mut meta = scratch.meta.borrow_mut();
            let prev_orig = meta.orig_node;
            let prev_depths = meta.depths;
            let prev_parents = meta.parents;
            for (new_y, &old_y) in kept_rows.iter().enumerate() {
                let d = nodes[old_y].depth;
                new_tab.push(0u64);
                new_tab.push((tree.p0 + d) as u64);
                meta.orig_node[new_y] = prev_orig[old_y];
                meta.depths[new_y] = prev_depths[old_y];
                meta.parents[new_y] = old_to_new[prev_parents[old_y]];
                for off in 0..=d.min(15) {
                    let b_idx = (old_y * 16 + off) * 4;
                    let old_anc =
                        u32::from_le_bytes(old_anc_bytes[b_idx..b_idx + 4].try_into().unwrap())
                            as usize;
                    new_anc[new_y * 16 + off] = old_to_new[old_anc] as u32;
                }
            }
            drop(meta);
            let anc_bytes: Vec<u8> = new_anc.iter().flat_map(|v| v.to_le_bytes()).collect();
            scratch.anc.write_at(0, &anc_bytes)?;
            let tab_bytes: Vec<u8> = new_tab.iter().flat_map(|w| w.to_le_bytes()).collect();
            scratch.row_tab.write_at(0, &tab_bytes)?;
            tree.n_nodes = keep_n;
            rows.active_tree.set(Some(tree));
        }
        let _ = p0;
        Ok(Some(kept_rows))
    }

    pub(super) fn check_begin(&self, p0: usize, n: usize, cap: usize) -> Result<(), String> {
        self.check_state()?;
        if n == 0 || n > cap {
            return Err(format!("rows: {n} rows are not 1..={cap}"));
        }
        if p0 != self.positions_begun {
            return Err(format!(
                "rows: first row at position {p0} but {} positions have begun",
                self.positions_begun
            ));
        }
        if p0 + n > self.max_positions {
            return Err(format!(
                "rows: positions {p0}..{} pass the {}-position run",
                p0 + n,
                self.max_positions
            ));
        }
        // Outside the rows its lane backs, a step would write (or its window read) unmapped
        // memory: a device fault on every rank that names no cause.
        if let Some(lanes) = self.lanes.as_ref() {
            let lane = lanes.selected;
            let (backed, floor) = (lanes.backed(lane), lanes.floor(lane));
            if p0 + n > backed {
                return Err(format!(
                    "rows: positions {p0}..{} pass the {backed} rows lane {lane} backs",
                    p0 + n
                ));
            }
            if floor > 0 && p0 < floor + sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW {
                return Err(format!(
                    "rows: position {p0}'s window reads below lane {lane}'s floor {floor}"
                ));
            }
        }
        Ok(())
    }

    /// Writes `total` rows' streams and identity pre mixes: rows below `n` are the embeddings of
    /// the token ids at `ids` (device u32), rows from `n` on are `noise` (device f32 `[dim]`). Each
    /// owner copies its rows into its slot of the embedding gather and the exchange fills the
    /// peers' slots, so the rows never pass through the host. With `spans` the rows are a prefill
    /// chunk's: the tower rank overwrites its image span rows in its slot before the exchange
    /// (super::vision).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn embed_rows_on_device(
        &self,
        rows: &RowsState,
        embed: u64,
        ids: u64,
        n: usize,
        total: usize,
        noise: u64,
        (_world, rank): (usize, usize),
        spans: bool,
    ) -> Result<(), String> {
        if self
            .stated
            .as_ref()
            .is_some_and(|stated| stated.width_free.is_some())
        {
            return self.width_free_embed(rows, embed, ids, (n, total), noise, spans);
        }
        if self.dim != crate::plan::hidden()
            || self.hc_mult != ROWS_STREAMS
            || n == 0
            || n > total
            || total > rows.cap
        {
            return Err(format!(
                "rows: the device embedding gather takes 1..={} rows of {} x {ROWS_STREAMS}, not {n} of {total} rows of {} x {}",
                rows.cap,
                crate::plan::hidden(),
                self.dim,
                self.hc_mult
            ));
        }
        if let Some(table) = self.embed_table
            && !(spans && self.vision_rows())
        {
            return self.cuda.launch(
                rows.kernels.embed_table,
                (total as u32, 1, 1),
                (256, 1, 1),
                &[table, ids, n as u64, noise, rows.b.stream, rows.b.pre_mix],
            );
        }
        let gather = rows.b.embed_gather;
        let count = n * self.dim;
        self.cuda.launch(
            rows.kernels.embed_own,
            (n as u32, 1, 1),
            (256, 1, 1),
            &[
                embed,
                ids,
                rank as u64,
                crate::plan::vocab_per_rank() as u64,
                gather + (rank * count * 2) as u64,
            ],
        )?;
        if spans {
            self.vision_inject(gather + (rank * count * 2) as u64)?;
        }
        if n > R_MAX {
            self.gather_slots(gather, count, rank, "embedding gather")?;
        } else {
            self.exchange_slots(gather, count, rank, "embedding gather")?;
        }
        self.cuda.launch(
            rows.kernels.embed_stream,
            (total as u32, 1, 1),
            (256, 1, 1),
            &[
                gather,
                ids,
                n as u64,
                crate::plan::vocab_per_rank() as u64,
                noise,
                rows.b.stream,
                rows.b.pre_mix,
            ],
        )
    }

    /// Gathers every rank's embedding shard into a whole table on this rank (one AllGather at boot,
    /// vocab x hidden bf16, 1.3 GB): a step's embedding rows are then read here instead of
    /// exchanged with their owners, so the steps' first collectives after a host wait go.
    /// SPARKFLASH_EMBED_REPLICA=0 keeps the shard alone.
    ///
    /// # Errors
    /// The allocation, the copy or the gather failed.
    pub(super) fn replicate_embedding(&mut self, shard: u64) -> Result<(), String> {
        if !sparkflash_model::active_profile()
            .diagnostics
            .embed_replica
            .unwrap_or(true)
        {
            return Ok(());
        }
        let Some((world, rank)) = self.device_exchange() else {
            return Ok(());
        };
        let count = crate::plan::vocab_per_rank() * self.dim;
        let table = self.cuda.alloc(world * count * 2, &mut 0)?;
        self.cuda.copy_dtod(
            &Deviceptr(table.0 + (rank * count * 2) as u64),
            &Deviceptr(shard),
            count * 2,
        )?;
        self.gather_slots(table.0, count, rank, "embedding replica")?;
        self.wait_collectives()?;
        self.embed_table = Some(table.0);
        Ok(())
    }

    /// Moves the position counters back to `next` after a verify step accepted rows below it: every
    /// state a later row wrote is addressed by position and is rewritten before it is read.
    pub(super) fn rewind_rows(&mut self, next: usize) {
        self.positions_begun = next;
        for count in &mut self.appended_rows {
            *count = (*count).min(next);
        }
        for packed in &mut self.index_packed {
            *packed = (*packed).min(next);
        }
    }

    /// Counts positions ..`end` as appended to the caches of layers `from..` without running those
    /// layers on them: a prefill's rows that stop after the encoder. Those layers' windows over them
    /// hold stale rows, which only the decoder's warm-up rows read ([super::batch::decoder_warm]).
    pub(super) fn skip_rows(&mut self, from: usize, end: usize) {
        for count in self.appended_rows.iter_mut().skip(from) {
            *count = end;
        }
        // The skipped layers' keys are written later (or never): pack every owner's again.
        self.index_packed.iter_mut().for_each(|packed| *packed = 0);
    }

    /// The latest position at or before `next` the rows can resume from over the state a longer
    /// sequence left: the compressor ring holds only the last SEAM_RING_ROWS positions' rows, so a
    /// later position may have overwritten a row of the group still open at `next`. A multiple of
    /// every compress ratio leaves no group open.
    pub(super) fn resume_boundary(&self, next: usize) -> usize {
        let step = self.resume_step();
        next - next % step
    }

    /// The resume boundaries' step: the least multiple of every compress ratio. A recurrent
    /// stack's prefill saves its state at the last multiple before the prompt's end
    /// ([sparkflash_runtime::tick::save_point]), so the save sits on a point the rows can resume
    /// from.
    pub(super) fn resume_step(&self) -> usize {
        fn gcd(a: usize, b: usize) -> usize {
            if b == 0 { a } else { gcd(b, a % b) }
        }
        let pool = crate::plan::description().values().stated().index_pool;
        self.compress_ratio
            .iter()
            .copied()
            .chain(std::iter::once(pool))
            .filter(|&ratio| ratio > 0)
            .fold(1, |step, ratio| step / gcd(step, ratio) * ratio)
    }

    /// One layer over rows p0..p0+n.
    pub(super) fn run_layer_rows(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        match crate::plan::description().block_steps(layer)? {
            crate::plan::BlockSteps::Fused => {
                self.run_layer_attn(rows, layer, p0, n)?;
                self.run_layer_ffn(rows, layer, p0, n)
            }
            crate::plan::BlockSteps::Parts(parts) => {
                self.run_block_parts(rows, layer, parts, p0, n)
            }
            crate::plan::BlockSteps::Stated(block) => self.run_block_stated(
                rows,
                (layer, *block),
                &self.step_segs(p0, n),
                (rows.b.stream, false),
                (p0, n),
            ),
        }
    }

    /// Whether the rows path runs `layer` on the fused halves ([crate::plan::BlockSteps::Fused]).
    /// A layer past the stack is the head's, which reads the landed stream like a fused block.
    pub(super) fn block_fused(layer: usize) -> bool {
        crate::plan::description()
            .block_steps(layer)
            .map_or(true, |steps| {
                matches!(steps, crate::plan::BlockSteps::Fused)
            })
    }

    /// A block the fused halves do not cover: the residual is landed (the queued reduce and the
    /// post behind it; the previous block never defers its post into a block like this), then
    /// each part runs on its own in plan order, its delta folded back before the next reads the
    /// stream.
    ///
    /// The attention's delta is folded by the seam of the FFN part behind it, as in a fused
    /// block (the mHC post and the next seam are one pass over the stream); an attention with no
    /// FFN part behind it is posted on its own.
    fn run_block_parts(
        &mut self,
        rows: &RowsState,
        layer: usize,
        parts: &[sparkflash_model::Part],
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        use sparkflash_model::Part;
        self.rows_ar_wait(rows, n)?;
        if let Some(previous) = rows.post_pending.take() {
            return Err(format!(
                "rows layer {layer}: layer {previous} deferred its post into a block that runs its parts one at a time"
            ));
        }
        let mut attention_pending = false;
        for &part in parts {
            if !crate::plan::runs_alone(part) {
                return Err(format!(
                    "rows layer {layer}: the {part:?} part has no body of its own on the rows path"
                ));
            }
            match part {
                Part::MlaAttention if !attention_pending => {
                    self.run_layer_attn(rows, layer, p0, n)?;
                    attention_pending = true;
                }
                Part::GqaAttention if !attention_pending => {
                    self.run_layer_grouped(rows, layer, p0, n)?;
                    attention_pending = true;
                }
                Part::GdnScan if !attention_pending => {
                    self.run_layer_gdn(rows, layer, p0, n)?;
                    attention_pending = true;
                }
                Part::KdaScan if !attention_pending => {
                    self.run_layer_kda(rows, layer, p0, n)?;
                    attention_pending = true;
                }
                Part::DenseMlp if attention_pending => {
                    self.run_dense_mlp(rows, layer, n)?;
                    attention_pending = false;
                }
                Part::DenseMlp => {
                    return Err(format!(
                        "rows layer {layer}: the dense MLP's seam folds the attention's delta, and no attention part runs before it"
                    ));
                }
                // The fused block's FFN half: its seam folds the attention's post, and its own
                // post is deferred into the next block's seam when that block is fused.
                Part::Moe if attention_pending => {
                    self.run_layer_ffn(rows, layer, p0, n)?;
                    attention_pending = false;
                }
                Part::Moe => {
                    return Err(format!(
                        "rows layer {layer}: the MoE half's seam folds the attention's delta, and no attention part runs before it"
                    ));
                }
                _ => {
                    return Err(format!(
                        "rows layer {layer}: the {part:?} part runs alone, and the rows path has no body for it in this order"
                    ));
                }
            }
        }
        if attention_pending {
            let b = rows.b;
            self.rows_ar_wait(rows, n)?;
            let residual = if rows.bulk.is_some() && n > R_MAX {
                b.stream
            } else {
                b.hc_rows
            };
            self.rows_post(rows, n, residual, b.attn_mix, b.reduced, b.stream)?;
        }
        Ok(())
    }

    /// This rank's widest grouped-query shape, which the rows and caches are carved for: the
    /// geometry with the most query heads (a sliding layer's own or the stack's, which share
    /// their key/value heads and head width), or `None` for a stack with no grouped-query block.
    ///
    /// # Errors
    /// A head count the group does not split.
    pub(super) fn grouped_shape(&self) -> Result<Option<sparkflash_ops::roles::GqaShape>, String> {
        let values = crate::plan::description().values();
        if values.grouped_layers().is_empty() {
            return Ok(None);
        }
        let geometry = values.gqa.ok_or(
            "rows grouped-query attention: the stack has grouped-query blocks and no geometry",
        )?;
        let full = self.grouped_rank_shape(&geometry)?;
        let Some(windowed) = values.gqa_windowed else {
            return Ok(Some(full));
        };
        let windowed = self.grouped_rank_shape(&windowed)?;
        if (windowed.kv_heads, windowed.head_dim) != (full.kv_heads, full.head_dim) {
            return Err(format!(
                "rows grouped-query attention: the sliding layers' {} key/value heads of {} and \
                 the full layers' {} of {} share one cache row",
                windowed.kv_heads, windowed.head_dim, full.kv_heads, full.head_dim
            ));
        }
        Ok(Some(if windowed.heads > full.heads {
            windowed
        } else {
            full
        }))
    }

    /// This rank's shape of grouped-query block `layer`: its own geometry
    /// ([sparkflash_engine::config::ModelConfig::grouped_geometry]) at this rank's heads, without
    /// its rotary's frequency table, which the rows state uploads ([GroupedRows::layer_shape]).
    ///
    /// # Errors
    /// A layer that is no grouped-query block, or a head count the group does not split.
    pub(super) fn grouped_shape_at(
        &self,
        layer: usize,
    ) -> Result<sparkflash_ops::roles::GqaShape, String> {
        let geometry = crate::plan::description()
            .values()
            .grouped_geometry(layer)
            .ok_or_else(|| format!("rows layer {layer}: no grouped-query geometry"))?;
        self.grouped_rank_shape(&geometry)
    }

    /// The full and the sliding layers' shapes on this rank, each with its YaRN scaling and
    /// rotary base ([GroupedRows::open]'s kinds).
    ///
    /// # Errors
    /// A head count the group does not split.
    #[allow(clippy::type_complexity)]
    fn grouped_kinds(
        &self,
    ) -> Result<
        [Option<(
            sparkflash_ops::roles::GqaShape,
            Option<sparkflash_weights::gqa::Yarn>,
            f64,
        )>; 2],
        String,
    > {
        let values = crate::plan::description().values();
        let kind = |geometry: Option<sparkflash_engine::config::GqaGeometry>| {
            geometry
                .map(|geometry| {
                    self.grouped_rank_shape(&geometry)
                        .map(|shape| (shape, geometry.yarn.map(|yarn| yarn.rule()), geometry.theta))
                })
                .transpose()
        };
        Ok([kind(values.gqa)?, kind(values.gqa_windowed)?])
    }

    /// `geometry` at this rank's query heads and key/value heads (a count under the world is
    /// shared).
    fn grouped_rank_shape(
        &self,
        geometry: &sparkflash_engine::config::GqaGeometry,
    ) -> Result<sparkflash_ops::roles::GqaShape, String> {
        // An epoch that serves images refuses the multimodal rotary at its vision open; one that
        // does not feeds text positions alone.
        geometry.refuse_unbuilt("rows grouped-query attention", !self.has_vision())?;
        let world = self.routed_geometry.world;
        // The shard plan reads the key and value projections' rows as whole heads (the layout's
        // `kv_rows`, sparkflash_device::resident::ShareKind::Heads): the even share where the
        // world divides them, else the one head this rank's query heads read. The split below
        // takes the same rule and refuses a count that neither divides nor is divided by the
        // world; the bind refuses a rank file whose slices hold another share.
        let plan = sparkflash_model::TpPlan::new(world, self.tp_rank)
            .map_err(|error| error.to_string())?;
        let split = |total: usize, axis: sparkflash_model::TpAxis| {
            plan.split(total, axis, 1)
                .map(|split| split.per_rank)
                .map_err(|error| format!("rows grouped-query attention: {error}"))
        };
        Ok(sparkflash_ops::roles::GqaShape {
            heads: split(geometry.heads, sparkflash_model::TpAxis::Heads)?,
            kv_heads: split(geometry.kv_heads, sparkflash_model::TpAxis::KvHeads)?,
            head_dim: geometry.head_dim,
            gated: geometry.gated,
            rotary: geometry.rotary,
            theta: geometry.theta as f32,
            window: geometry.window.unwrap_or(0),
            table: None,
            own_gate: geometry.own_gate.map(|form| match form {
                sparkflash_engine::config::OwnGate::Heads => sparkflash_ops::roles::OwnGate::Heads,
                sparkflash_engine::config::OwnGate::Channels => {
                    sparkflash_ops::roles::OwnGate::Channels
                }
            }),
        })
    }

    /// The pass's segments `segs`, each with its sequence's grouped-query key/value cache for
    /// `layer` in its lane.
    ///
    /// # Errors
    /// No lanes are attached, or a lane holds no grouped-query cache for the layer.
    pub(super) fn grouped_segments(
        &self,
        layer: usize,
        segs: &[super::lanes::Seg],
    ) -> Result<Vec<LaneSegment>, String> {
        let lanes = self.lanes.as_ref().ok_or_else(|| {
            format!(
                "rows layer {layer}: a grouped-query block keeps its key/value cache in the lanes, and none are attached"
            )
        })?;
        segs.iter()
            .map(|seg| {
                let lane = if seg.lane == super::lanes::NO_LANE {
                    lanes.selected
                } else {
                    seg.lane
                };
                let pointers = lanes.pointers(lane);
                let (keys, values) =
                    pointers
                        .grouped
                        .get(layer)
                        .copied()
                        .flatten()
                        .ok_or_else(|| {
                            format!("rows layer {layer}: lane {lane} holds no grouped-query cache")
                        })?;
                let mut regions = vec![Deviceptr(keys), Deviceptr(values)];
                // A sparse block's index keys follow (doc 09 Q3).
                if let Some(index_keys) = pointers.grouped_index.get(layer).copied().flatten() {
                    regions.push(Deviceptr(index_keys));
                }
                Ok(LaneSegment {
                    first: seg.row0,
                    rows: seg.n,
                    position: seg.p0,
                    regions,
                    snapshots: Vec::new(),
                    rotary: lanes.rotary(lane),
                })
            })
            .collect()
    }

    /// A grouped-query block's attention: the previous layer's post and the entry seam
    /// ([Self::run_layer_attn_seam]), the shared grouped-query body
    /// ([sparkflash_ops::roles::GqaLayer]) over the seam's f32 rows with its four projections on
    /// the dense format route and each sequence's key/value cache in its lane, the output's BF16
    /// rank partials, then the base's attention all-reduce. A split chunk is refused: the body
    /// projects whole rows.
    fn run_layer_grouped(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        use sparkflash_kernels::dense_format::{DenseIo, DenseMatrix, RowForm};
        if self.sp_rows(rows, n).is_some() {
            return Err(format!(
                "rows layer {layer}: a split chunk reached a grouped-query block; the body projects whole rows (enable_prefill_sp)"
            ));
        }
        if sparse_grouped_layers().contains(&layer) {
            return Err(format!(
                "rows layer {layer}: the grouped-query block carries a sparse indexer, which the \
                 stated walk runs (doc 09 Q3); the dense format route attends every position"
            ));
        }
        let grouped = rows.grouped.ok_or_else(|| {
            format!("rows layer {layer}: the rows state carved no grouped-query rows")
        })?;
        let route = self.layer_dense(layer).grouped.ok_or_else(|| {
            format!(
                "rows layer {layer}: the grouped-query block has no dense format route (attach_dense_format)"
            )
        })?;
        let segments = self.grouped_segments(layer, &self.step_segs(p0, n))?;
        let bind = self
            .attention
            .ok_or_else(|| format!("rows layer {layer}: no attention bind"))?;
        let lookup = |tail: &str| -> Result<(Deviceptr, Deviceptr), String> {
            let name = crate::plan::layer_claim(layer, tail);
            bind.pointers
                .get(name)
                .copied()
                .ok_or_else(|| format!("rows layer {layer}: the bind has no {name}"))
        };
        let dim = self.dim;
        let shape = grouped.layer_shape(layer)?;
        let (query, kv) = (shape.query_width(), shape.kv_width());
        let linear = |tail: &str, (cols, inner): (usize, usize), output: RowForm| {
            lookup(tail).map(|(weight, scales)| RouteLinear {
                route,
                matrix: DenseMatrix {
                    weight: weight.0,
                    scales: scales.0,
                    cols,
                    inner,
                },
                io: DenseIo::new(RowForm::F32, output),
            })
        };
        let names = sparkflash_engine::tensor::GQA_TENSORS;
        let geometry = crate::plan::description()
            .values()
            .grouped_geometry(layer)
            .ok_or_else(|| format!("rows layer {layer}: a grouped-query block and no geometry"))?;
        let q = linear(
            names.q,
            (if shape.gated { 2 * query } else { query }, dim),
            RowForm::F32,
        )?;
        let k = linear(names.k, (kv, dim), RowForm::F32)?;
        let v = linear(names.v, (kv, dim), RowForm::F32)?;
        let o = linear(names.o, (dim, query), RowForm::Bf16)?;
        self.run_layer_attn_seam(rows, layer, p0, n)?;
        let b = rows.b;
        let world = self.routed_geometry.world;
        let share = (world > 1)
            .then(|| sparkflash_model::TpPlan::new(world, self.tp_rank))
            .transpose()
            .map_err(|error| error.to_string())?;
        let norms = if geometry.qk_norm == Some(true) {
            let vector = |tail: &str| lookup(tail).map(|(weight, _)| weight);
            (Some(vector(names.q_norm)?), Some(vector(names.k_norm)?))
        } else {
            (None, None)
        };
        sparkflash_ops::roles::GqaLayer {
            q: &q,
            k: &k,
            v: &v,
            o: &o,
            // The dense format route has no own gate's projection; GqaLayer refuses a layer
            // that has one by name.
            g: None,
            norms,
            index: None,
        }
        .run(
            &RowsCx::new(self.cuda, n, share).with_segments(&segments),
            (&grouped.attention, &grouped.norm),
            shape,
            &grouped.rows,
            (Deviceptr(b.normed), Deviceptr(b.attn_out)),
            (
                crate::plan::description().values().norm_eps as f32,
                geometry.zero_centred,
            ),
        )
        .map_err(|error| format!("rows layer {layer}: {error}"))?;
        self.reduce_layer_rows(
            rows,
            "all_reduce",
            span(b.attn_out, n * dim * 2),
            span(b.reduced, n * dim * 2),
            n,
        )
    }

    /// A recurrent block's pass setup, shared by both kinds: the refusal of a split chunk (the
    /// body projects whole rows), the rows state's recurrent rows, the block's dense format route,
    /// and each segment's conv history and state in its lane, with the verify slab's slots on a
    /// verify pass (`keep_recurrent`).
    fn recurrent_pass<'r>(
        &self,
        rows: &'r RowsState,
        layer: usize,
        (p0, n): (usize, usize),
        name: &str,
    ) -> Result<
        (
            &'r RecurrentRows,
            sparkflash_kernels::dense_format::DenseFormat,
            Vec<LaneSegment>,
        ),
        String,
    > {
        if self.sp_rows(rows, n).is_some() {
            return Err(format!(
                "rows layer {layer}: a split chunk reached a {name} block; the body projects whole rows (enable_prefill_sp)"
            ));
        }
        let route = self.layer_dense(layer).recurrent.ok_or_else(|| {
            format!(
                "rows layer {layer}: the {name} block has no dense format route (attach_dense_format)"
            )
        })?;
        let (recurrent, segments) =
            self.recurrent_segments(rows, layer, &self.step_segs(p0, n), name)?;
        Ok((recurrent, route, segments))
    }

    /// The recurrent rows of `rows` and the pass's segments `segs` for layer `layer`'s recurrent
    /// block: each sequence's conv history and state in its lane, and its snapshot slots on a
    /// verify pass.
    pub(super) fn recurrent_segments<'r>(
        &self,
        rows: &'r RowsState,
        layer: usize,
        segs: &[super::lanes::Seg],
        name: &str,
    ) -> Result<(&'r RecurrentRows, Vec<LaneSegment>), String> {
        let recurrent = rows
            .recurrent
            .as_ref()
            .ok_or_else(|| format!("rows layer {layer}: the rows state carved no {name} rows"))?;
        let block = recurrent_block(layer)?;
        let snapshots = match (self.keep_recurrent, recurrent.snapshots.as_ref()) {
            (false, _) => None,
            (true, Some(snapshots)) => Some(snapshots),
            (true, None) => {
                return Err(format!(
                    "rows layer {layer}: a verify pass ran on a rows state with no snapshot slab"
                ));
            }
        };
        let lanes = self.lanes.as_ref().ok_or_else(|| {
            format!(
                "rows layer {layer}: a {name} block keeps its state in the lanes, and none are attached"
            )
        })?;
        let segments = segs
            .iter()
            .map(|seg| {
                let lane = if seg.lane == super::lanes::NO_LANE {
                    lanes.selected
                } else {
                    seg.lane
                };
                let (history, state) = lanes
                    .pointers(lane)
                    .recurrent
                    .get(layer)
                    .copied()
                    .flatten()
                    .ok_or_else(|| {
                        format!("rows layer {layer}: lane {lane} holds no {name} state")
                    })?;
                let snapshots = match snapshots {
                    Some(slab) => vec![
                        slab.slot(2 * block, seg.row0)
                            .map_err(|error| format!("rows layer {layer}: {error}"))?,
                        slab.slot(2 * block + 1, seg.row0)
                            .map_err(|error| format!("rows layer {layer}: {error}"))?,
                    ],
                    None => Vec::new(),
                };
                Ok(LaneSegment {
                    first: seg.row0,
                    rows: seg.n,
                    position: seg.p0,
                    regions: vec![Deviceptr(history), Deviceptr(state)],
                    snapshots,
                    rotary: None,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok((recurrent, segments))
    }

    /// The pass's segments for PLE layer `layer` over rows p0..p0+n: each sequence's convolution
    /// history in its lane, and on a verify pass its snapshot slot (the history's region after the
    /// recurrent blocks' pairs, [recurrent_sizes]).
    pub(super) fn ple_segments(
        &self,
        rows: &RowsState,
        layer: usize,
        (p0, n): (usize, usize),
    ) -> Result<Vec<LaneSegment>, String> {
        let place = ple_place(layer)?;
        let region = 2 * recurrent_layers().len() + place;
        let snapshots = match (
            self.keep_recurrent,
            rows.recurrent
                .as_ref()
                .and_then(|recurrent| recurrent.snapshots.as_ref()),
        ) {
            (false, _) => None,
            (true, Some(snapshots)) => Some(snapshots),
            (true, None) => {
                return Err(format!(
                    "rows layer {layer}: a verify pass ran on a rows state with no snapshot slab"
                ));
            }
        };
        let lanes = self.lanes.as_ref().ok_or_else(|| {
            format!(
                "rows layer {layer}: a PLE layer keeps its convolution history in the lanes, and none are attached"
            )
        })?;
        self.step_segs(p0, n)
            .iter()
            .map(|seg| {
                let lane = if seg.lane == super::lanes::NO_LANE {
                    lanes.selected
                } else {
                    seg.lane
                };
                let history = lanes
                    .pointers(lane)
                    .ple
                    .get(layer)
                    .copied()
                    .flatten()
                    .ok_or_else(|| {
                        format!("rows layer {layer}: lane {lane} holds no PLE history")
                    })?;
                let snapshots = match snapshots {
                    Some(slab) => vec![
                        slab.slot(region, seg.row0)
                            .map_err(|error| format!("rows layer {layer}: {error}"))?,
                    ],
                    None => Vec::new(),
                };
                Ok(LaneSegment {
                    first: seg.row0,
                    rows: seg.n,
                    position: seg.p0,
                    regions: vec![Deviceptr(history)],
                    snapshots,
                    rotary: None,
                })
            })
            .collect()
    }

    /// A Gated DeltaNet block: the previous layer's post and the entry seam
    /// ([Self::run_layer_attn_seam]), the shared recurrent body ([sparkflash_ops::roles::GdnLayer])
    /// over the seam's f32 rows with its five projections on the dense format route and each
    /// sequence's conv history and state in its lane, then the block's BF16 rows as the attention's
    /// sum: stated whole, every rank runs every head and one rank's rows are the sum, copied into
    /// the reduced rows at every world; split by heads ([gdn_split]), the base's reduce sums the
    /// ranks' partials. A verify pass (`keep_recurrent`) leaves each region's state after
    /// each row in the snapshot slab, for the kept row's commit ([Self::commit_recurrent]). A
    /// split chunk is refused: the body projects whole rows.
    fn run_layer_gdn(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        use sparkflash_kernels::dense_format::{DenseIo, DenseMatrix, RowForm};
        let (recurrent, route, segments) =
            self.recurrent_pass(rows, layer, (p0, n), "Gated DeltaNet")?;
        let RecurrentBody::Gdn {
            chunk,
            rows: scratch,
        } = &recurrent.body
        else {
            return Err(format!(
                "rows layer {layer}: a Gated DeltaNet block in a stack whose recurrent rows are Kimi Delta Attention's"
            ));
        };
        let bind = self
            .attention
            .ok_or_else(|| format!("rows layer {layer}: no attention bind"))?;
        let lookup = |tail: &str| -> Result<(Deviceptr, Deviceptr), String> {
            let name = crate::plan::layer_claim(layer, tail);
            bind.pointers
                .get(name)
                .copied()
                .ok_or_else(|| format!("rows layer {layer}: the bind has no {name}"))
        };
        let dim = self.dim;
        let geometry = recurrent.geometry;
        let (conv, value, heads) = (
            geometry.conv_width(),
            geometry.value_width(),
            geometry.heads,
        );
        let linear = |tail: &str, (cols, inner): (usize, usize), output: RowForm| {
            lookup(tail).map(|(weight, scales)| RouteLinear {
                route,
                matrix: DenseMatrix {
                    weight: weight.0,
                    scales: scales.0,
                    cols,
                    inner,
                },
                io: DenseIo::new(RowForm::F32, output),
            })
        };
        let names = sparkflash_engine::tensor::GDN_TENSORS;
        let qkv = linear(names.qkv, (conv, dim), RowForm::F32)?;
        let z = linear(names.z, (value, dim), RowForm::F32)?;
        let beta = linear(names.b, (heads, dim), RowForm::F32)?;
        let decay = linear(names.a, (heads, dim), RowForm::F32)?;
        let out = linear(names.out, (dim, value), RowForm::Bf16)?;
        let vector = |tail: &str| lookup(tail).map(|(weight, _)| weight);
        let body = sparkflash_ops::roles::GdnLayer {
            qkv: &qkv,
            z: &z,
            b: &beta,
            a: &decay,
            out: &out,
            conv: vector(names.conv)?,
            decay: (vector(names.a_log)?, vector(names.dt_bias)?),
            norm: vector(names.norm)?,
        };
        self.run_layer_attn_seam(rows, layer, p0, n)?;
        let b = rows.b;
        body.run(
            &RowsCx::new(self.cuda, n, None).with_segments(&segments),
            (chunk, recurrent.scan),
            &geometry,
            scratch,
            (Deviceptr(b.normed), Deviceptr(b.attn_out)),
            (crate::plan::description().values().norm_eps as f32, false),
        )
        .map_err(|error| format!("rows layer {layer}: {error}"))?;
        // Split by heads, each rank's rows are a partial and the base's reduce sums them; whole,
        // one rank's rows are the sum.
        if gdn_split()? {
            return self.reduce_layer_rows(
                rows,
                "all_reduce",
                span(b.attn_out, n * dim * 2),
                span(b.reduced, n * dim * 2),
                n,
            );
        }
        self.cuda
            .copy_dtod_async(&Deviceptr(b.reduced), &Deviceptr(b.attn_out), n * dim * 2)
    }

    /// A Kimi Delta Attention block (GLM-5.3-Flash's linear attention), split by heads as its
    /// layout states: the previous layer's post and the entry seam ([Self::run_layer_attn_seam]),
    /// the shared body ([sparkflash_ops::roles::KdaLayer]) over the seam's f32 rows with this
    /// rank's heads, its projections on the dense format route and each sequence's conv history
    /// and state in its lane, then `o_proj`'s BF16 partial through the base's reduce. The three
    /// convs are joined into one `[3 width][taps]` buffer for the conv each pass. A verify pass
    /// (`keep_recurrent`) leaves each region's state after each row in the snapshot slab, as a
    /// Gated DeltaNet's does.
    fn run_layer_kda(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        use sparkflash_kernels::dense_format::{DenseIo, DenseMatrix, RowForm};
        let (recurrent, route, segments) =
            self.recurrent_pass(rows, layer, (p0, n), "Kimi Delta Attention")?;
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
        let bind = self
            .attention
            .ok_or_else(|| format!("rows layer {layer}: no attention bind"))?;
        let lookup = |tail: &str| -> Result<(Deviceptr, Deviceptr), String> {
            let name = crate::plan::layer_claim(layer, tail);
            bind.pointers
                .get(name)
                .copied()
                .ok_or_else(|| format!("rows layer {layer}: the bind has no {name}"))
        };
        let dim = self.dim;
        let geometry = recurrent.geometry;
        let (width, heads, low, taps) = (
            geometry.value_width(),
            geometry.heads,
            geometry.key_dim,
            geometry.taps,
        );
        let linear = |tail: &str, (cols, inner): (usize, usize), output: RowForm| {
            lookup(tail).map(|(weight, scales)| RouteLinear {
                route,
                matrix: DenseMatrix {
                    weight: weight.0,
                    scales: scales.0,
                    cols,
                    inner,
                },
                io: DenseIo::new(RowForm::F32, output),
            })
        };
        let names = sparkflash_engine::tensor::KDA_TENSORS;
        let qkv = [
            linear(names.qkv[0], (width, dim), RowForm::F32)?,
            linear(names.qkv[1], (width, dim), RowForm::F32)?,
            linear(names.qkv[2], (width, dim), RowForm::F32)?,
        ];
        let forget = (
            linear(names.forget[0], (low, dim), RowForm::F32)?,
            linear(names.forget[1], (width, low), RowForm::F32)?,
        );
        let gate = (
            linear(names.gate[0], (low, dim), RowForm::F32)?,
            linear(names.gate[1], (width, low), RowForm::F32)?,
        );
        let write = linear(names.b, (heads, dim), RowForm::F32)?;
        let out = linear(names.out, (dim, width), RowForm::Bf16)?;
        let vector = |tail: &str| lookup(tail).map(|(weight, _)| weight);
        let conv_bytes = width * taps * 2;
        for (index, tail) in names.conv.iter().enumerate() {
            self.cuda.copy_dtod_async(
                &joined.offset(index * conv_bytes),
                &vector(tail)?,
                conv_bytes,
            )?;
        }
        let body = sparkflash_ops::roles::KdaLayer {
            qkv: [&qkv[0], &qkv[1], &qkv[2]],
            forget: (&forget.0, &forget.1),
            gate: (&gate.0, &gate.1),
            b: &write,
            out: &out,
            conv: *joined,
            decay: (vector(names.a_log)?, vector(names.dt_bias)?),
            norm: vector(names.norm)?,
            held: false,
        };
        self.run_layer_attn_seam(rows, layer, p0, n)?;
        let b = rows.b;
        let world = self.routed_geometry.world;
        let share = (world > 1)
            .then(|| sparkflash_model::TpPlan::new(world, self.tp_rank))
            .transpose()
            .map_err(|error| error.to_string())?;
        body.run(
            &RowsCx::new(self.cuda, n, share).with_segments(&segments),
            (chunk, recurrent.scan),
            &geometry,
            scratch,
            (Deviceptr(b.normed), Deviceptr(b.attn_out)),
            (
                crate::plan::description().values().norm_eps as f32,
                *lower_bound,
            ),
        )
        .map_err(|error| format!("rows layer {layer}: {error}"))?;
        self.reduce_layer_rows(
            rows,
            "all_reduce",
            span(b.attn_out, n * dim * 2),
            span(b.reduced, n * dim * 2),
            n,
        )
    }

    /// A dense-FFN block's MLP: the attention's post and the FFN seam (the fused block's
    /// [Self::run_layer_ffn_seam]), the MLP's rank slice on the dense format route from the
    /// seam's f32 rows into the bf16 sums, then the fused block's reduce and post
    /// ([Self::ffn_rest_tail]).
    fn run_dense_mlp(&mut self, rows: &RowsState, layer: usize, n: usize) -> Result<(), String> {
        if self.sp_rows(rows, n).is_some() {
            return Err(format!(
                "rows layer {layer}: a split chunk reached a dense-FFN block; the device keeps a stack with one whole (enable_prefill_sp)"
            ));
        }
        self.run_layer_ffn_seam(rows, layer, n)?;
        let route = self.layer_dense(layer).shared.ok_or_else(|| {
            format!(
                "rows layer {layer}: the dense MLP has no dense format route (attach_dense_format)"
            )
        })?;
        let ops = self
            .shared
            .as_ref()
            .and_then(|shared| shared.layers.get(layer).copied())
            .ok_or_else(|| format!("rows layer {layer}: the dense MLP was not gathered"))?;
        let b = rows.b;
        self.shared_dense(
            rows,
            None,
            route,
            ops,
            layer,
            n,
            (
                b.delta_bf16,
                sparkflash_kernels::dense_format::RowForm::Bf16,
            ),
        )?;
        self.ffn_rest_tail(rows, layer, n)
    }

    /// The layer's attention half: the previous layer's post (fused into the entry seam when it
    /// was deferred), the taps and Engram, the entry seam, q/kv, the select, the attention, the
    /// output projection, through the queued attention all-reduce.
    pub(super) fn run_layer_attn(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        self.run_layer_attn_seam(rows, layer, p0, n)?;
        self.run_layer_attn_rest(rows, layer, p0, n)
    }

    /// The attention half up to its seam: the previous layer's post, the taps and Engram and the
    /// entry seam (of the rank's own rows of a split chunk, then their AllGather).
    pub(super) fn run_layer_attn_seam(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        self.rows_ar_wait(rows, n)?;
        let b = rows.b;
        let dim = self.dim;
        let bulk = rows.bulk.is_some() && n > R_MAX;
        let sp = self.sp_rows(rows, n);
        let (first, count) = sp.map_or((0, n), |sp| (sp.first, sp.count));
        let own = |base: u64, row_bytes: usize| base + (first * row_bytes) as u64;
        // A staircase layer's projections read the gathered rows from the chunk's row `skip` at
        // row 0 of ffn_x ([Self::stair_rows]): the gather places them there.
        let gathered = b.ffn_x - (self.stair_rows(rows, layer, n) * dim * 2) as u64;
        let (stream_bytes, pre_bytes, mix_bytes) =
            (self.hc_mult * dim * 4, self.hc_mult * 4, MIX_ROWS * 4);
        // The previous layer's FFN post, when it was left to this seam (a step that failed midway
        // can leave one behind; the next step's layer 0 begins from fresh rows and drops it).
        let pending = match rows.post_pending.take() {
            Some(previous) if layer > 0 && previous + 1 != layer => {
                return Err(format!(
                    "rows layer {layer}: layer {previous}'s deferred post was never run"
                ));
            }
            Some(_) => layer > 0,
            None => false,
        };
        if !pending {
            rows.pending_sum.set(None);
            if rows.mixes_behind.take().is_some() && layer > 0 {
                return Err(format!(
                    "rows layer {layer}: layer {}'s split FFN seam left its mixes for a post that \
                     never ran",
                    layer - 1
                ));
            }
        }
        rows.split_behind.set(
            (Self::block_fused(layer) && self.seam_row_split_rows(rows, n))
                .then(|| b.attn_out + (n * dim * 2) as u64),
        );
        if let Some((kernel, taps, layers)) = rows.taps.as_ref()
            && let Some(tap) = layers.iter().position(|&target| target == layer)
        {
            self.cuda.launch(
                *kernel,
                (self.dim.div_ceil(256) as u32, count as u32, 1),
                (256, 1, 1),
                &[
                    own(b.stream, stream_bytes),
                    own(*taps, SP_TAPS * dim * 4),
                    tap as u64,
                ],
            )?;
        }
        if let Some((copy, tap, layers)) = rows.dfly2_sel.as_ref()
            && sp.is_none()
            && n <= R_MAX
            && let Some(slot) = layers.iter().position(|&target| target == layer)
        {
            let words = n * crate::plan::selected_stride();
            self.cuda.launch(
                *copy,
                (words.div_ceil(256).min(1024) as u32, 1, 1),
                (256, 1, 1),
                &[
                    b.selected,
                    tap + (slot * R_MAX * crate::plan::selected_stride() * 4) as u64,
                    words as u64,
                ],
            )?;
        }
        self.rows_engram(rows, layer, p0, n, (first, count))?;
        let weights = self.seam_layer(layer, "rows entry")?;
        let attn_w = [
            weights.attn_fn.0,
            weights.attn_base.0,
            weights.attn_scale.0,
            weights.attn_norm.0,
        ];
        // A split chunk's seam writes its rows' bf16 normed rows (into ffn_x, free until the FFN
        // seam) for the AllGather, and the derive the codes of every row after it; the f32 rows'
        // readers take the gathered bf16 rows instead.
        let attn_out = match sp {
            Some(_) => [
                own(b.attn_mix, mix_bytes),
                0,
                0,
                0,
                0,
                own(gathered, dim * 2),
            ],
            None => [b.attn_mix, 0, b.normed, b.act_codes, b.act_scales, 0],
        };
        if pending {
            self.rows_post_seam(
                rows,
                count,
                [
                    own(b.stream, stream_bytes),
                    own(b.ffn_mix, mix_bytes),
                    own(b.moe_reduced, dim * 2),
                ],
                own(b.stream, stream_bytes),
                own(b.pre_mix, pre_bytes),
                self.hc_mult as u32,
                attn_w,
                attn_out[0],
                attn_out[1],
                attn_out[2],
                attn_out[3],
                attn_out[4],
                attn_out[5],
                1,
            )?;
        } else {
            // A bulk chunk's attention post reads the stream in place (nothing writes it before
            // the post), so its seam keeps no copy of it.
            self.rows_seam(
                rows,
                count,
                own(b.stream, stream_bytes),
                own(b.pre_mix, pre_bytes),
                self.hc_mult as u32,
                attn_w,
                attn_out[0],
                attn_out[1],
                if bulk { 0 } else { b.hc_rows },
                attn_out[2],
                attn_out[3],
                attn_out[4],
                attn_out[5],
                1,
            )?;
        }
        if let Some(sp) = sp {
            self.sp_collective(
                rows,
                "all_gather",
                true,
                own(gathered, dim * 2),
                gathered,
                sp.part * dim,
            )?;
        }
        Ok(())
    }

    /// The attention half past its seam: (a split chunk's codes of every row from the gathered
    /// rows,) q/kv, the select, the attention and the output projection, through the queued
    /// attention all-reduce (a split chunk's ReduceScatter into its own rows).
    pub(super) fn run_layer_attn_rest(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        let sp = self.sp_rows(rows, n);
        if sp.is_some() {
            self.rows_ar_wait(rows, n)?;
        }
        // A staircase layer runs the rows from the chunk's row `skip` on, at row 0 of its buffers.
        let skip = self.stair_rows(rows, layer, n);
        if skip > 0 {
            // The skipped rows count as appended without running, as a decoder-skipped chunk's
            // do ([Self::skip_rows]): their window rows stay stale, and only rows this layer
            // leaves wrong read them. A count off the chunk's start still refuses in rows_query_kv.
            if let Some(count) = self.appended_rows.get_mut(layer)
                && *count == p0
            {
                *count = p0 + skip;
            }
        }
        let (p0, rows_n) = (p0 + skip, n - skip);
        if sp.is_some() {
            self.sp_derive(rows, b.ffn_x, 0, b.act_codes, b.act_scales, rows_n)?;
        }
        let weights = self.seam_layer(layer, "rows entry")?;
        let idx_query_ready = self.rows_query_kv(rows, layer, p0, rows_n)?;
        match rows.bulk.as_ref().filter(|_| rows_n > R_MAX) {
            Some(bulk) => self.bulk_seam_select(rows, bulk, layer, p0, rows_n)?,
            None => self.rows_seam_select(rows, layer, p0, rows_n, idx_query_ready)?,
        }
        self.rows_attention(rows, layer, (p0, rows_n), skip)?;
        self.rows_output(rows, layer, rows_n)?;
        if let Some(side) = rows.side.as_ref() {
            self.cuda.side_record(side)?;
        }
        match sp {
            Some(sp) => {
                self.last_fence.set(None);
                // The skipped rows sum the carve's zero rows ahead of attn_out.
                self.sp_collective(
                    rows,
                    "reduce_scatter",
                    false,
                    b.attn_out - (skip * dim * 2) as u64,
                    b.reduced + (sp.first * dim * 2) as u64,
                    sp.part * dim,
                )?;
            }
            None => self.reduce_layer_rows_for_post(
                rows,
                "all_reduce",
                span(b.attn_out, n * dim * 2),
                span(b.reduced, n * dim * 2),
                n,
                rows.kernels.post_ranks.is_some(),
            )?,
        }
        self.prefetch_ffn(rows, layer, &weights)
    }

    /// The layer's FFN half: the post of the attention and the FFN seam, the MoE, through the
    /// queued MoE all-reduce (its post deferred to the next layer's seam where that can fuse it).
    pub(super) fn run_layer_ffn(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        self.run_layer_ffn_seam(rows, layer, n)?;
        self.run_layer_ffn_rest(rows, layer, p0, n)
    }

    /// The FFN half up to its seam: the attention's post and the FFN seam (of the rank's own rows
    /// of a split chunk, then their AllGather).
    pub(super) fn run_layer_ffn_seam(
        &mut self,
        rows: &RowsState,
        layer: usize,
        n: usize,
    ) -> Result<(), String> {
        self.rows_ar_wait(rows, n)?;
        let b = rows.b;
        let dim = self.dim;
        let bulk = rows.bulk.is_some() && n > R_MAX;
        let sp = self.sp_rows(rows, n);
        let (first, count) = sp.map_or((0, n), |sp| (sp.first, sp.count));
        let own = |base: u64, row_bytes: usize| base + (first * row_bytes) as u64;
        // A staircase layer's projections read the gathered rows from the chunk's row `skip` at
        // row 0 of ffn_x ([Self::stair_rows]): the gather places them there.
        let gathered = b.ffn_x - (self.stair_rows(rows, layer, n) * dim * 2) as u64;
        let (stream_bytes, pre_bytes, mix_bytes) =
            (self.hc_mult * dim * 4, self.hc_mult * 4, MIX_ROWS * 4);
        let weights = self.seam_layer(layer, "rows ffn")?;
        rows.split_behind.set(
            (self.seam_row_split_rows(rows, n) && self.ffn_post_defers(rows, layer, n))
                .then(|| b.delta_bf16 + (n * dim * 2) as u64),
        );
        let (seam_row, codes, scales) = match sp {
            Some(_) => (0, 0, 0),
            None => (b.seam_row, b.ffn_codes, b.ffn_scales),
        };
        self.rows_post_seam(
            rows,
            count,
            [
                if bulk || (count < 16 && sp.is_none() && rows.kernels.post_seam_split.is_some()) {
                    own(b.stream, stream_bytes)
                } else {
                    b.hc_rows
                },
                own(b.attn_mix, mix_bytes),
                own(b.reduced, dim * 2),
            ],
            own(b.stream, stream_bytes),
            own(b.attn_mix, mix_bytes),
            MIX_ROWS as u32,
            [
                weights.ffn_fn.0,
                weights.ffn_base.0,
                weights.ffn_scale.0,
                weights.ffn_norm.0,
            ],
            own(b.ffn_mix, mix_bytes),
            own(b.pre_mix, pre_bytes),
            if seam_row == 0 {
                0
            } else {
                own(seam_row, dim * 4)
            },
            codes,
            scales,
            own(gathered, dim * 2),
            0,
        )?;
        if let Some(sp) = sp {
            self.sp_collective(
                rows,
                "all_gather",
                true,
                own(gathered, dim * 2),
                gathered,
                sp.part * dim,
            )?;
        }
        Ok(())
    }

    /// The FFN half past its seam: (a split chunk's codes of every row from the gathered rows,) the MoE, through the queued MoE all-reduce (its post deferred to the next
    /// layer's seam where that can fuse it). A split chunk's last layer posts its own rows and
    /// gathers what the head and the drafter read ([Self::sp_finish]).
    fn ffn_graph_seam(layer: usize) -> &'static str {
        const SEAMS: [&str; 64] = [
            "ffn-L00", "ffn-L01", "ffn-L02", "ffn-L03", "ffn-L04", "ffn-L05", "ffn-L06", "ffn-L07",
            "ffn-L08", "ffn-L09", "ffn-L10", "ffn-L11", "ffn-L12", "ffn-L13", "ffn-L14", "ffn-L15",
            "ffn-L16", "ffn-L17", "ffn-L18", "ffn-L19", "ffn-L20", "ffn-L21", "ffn-L22", "ffn-L23",
            "ffn-L24", "ffn-L25", "ffn-L26", "ffn-L27", "ffn-L28", "ffn-L29", "ffn-L30", "ffn-L31",
            "ffn-L32", "ffn-L33", "ffn-L34", "ffn-L35", "ffn-L36", "ffn-L37", "ffn-L38", "ffn-L39",
            "ffn-L40", "ffn-L41", "ffn-L42", "ffn-L43", "ffn-L44", "ffn-L45", "ffn-L46", "ffn-L47",
            "ffn-L48", "ffn-L49", "ffn-L50", "ffn-L51", "ffn-L52", "ffn-L53", "ffn-L54", "ffn-L55",
            "ffn-L56", "ffn-L57", "ffn-L58", "ffn-L59", "ffn-L60", "ffn-L61", "ffn-L62", "ffn-L63",
        ];
        SEAMS.get(layer).copied().unwrap_or("ffn-Lother")
    }

    pub(super) fn run_layer_ffn_rest(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        let can_graph = n <= R_MAX
            && self.sp_rows(rows, n).is_none()
            && !self.routed_format_serves(layer)
            && !self.numerics.is_recording()
            && moe_ids_dump_layer() != Some(layer)
            && !self.engram_rows.contains(&layer);
        if can_graph {
            crate::tp4_graph::segment(
                self.cuda,
                Self::ffn_graph_seam(layer),
                &mut |_cuda: &sparkflash_kernels::cuda_driver::Cuda| {
                    self.ffn_rest_inputs(rows, layer, n)?;
                    self.rows_moe_routed(rows, layer, p0, n)
                },
            )?;
        } else {
            self.ffn_rest_inputs(rows, layer, n)?;
            let skip = self.stair_rows(rows, layer, n);
            self.rows_moe_routed(rows, layer, p0 + skip, n - skip)?;
        }
        self.ffn_rest_tail(rows, layer, n)
    }

    /// [Self::run_layer_ffn_rest] up to the routed experts: (a split chunk's codes of every row,)
    /// the router and the shared expert.
    pub(super) fn ffn_rest_inputs(
        &mut self,
        rows: &RowsState,
        layer: usize,
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let rows_n = n - self.stair_rows(rows, layer, n);
        if self.sp_rows(rows, n).is_some() {
            self.rows_ar_wait(rows, n)?;
            self.sp_derive(rows, b.ffn_x, 0, b.ffn_codes, b.ffn_scales, rows_n)?;
        }
        self.rows_moe_inputs(rows, layer, rows_n)
    }

    /// The routed experts of several bulk chunks' rows (`(state, rows)` of ways of one
    /// [super::bulk::MoeShare]) as one pass over the expert weights. Each chunk's combine over its
    /// shared expert follows ([Self::rows_moe_merged_combine]), and every row's values are the
    /// ones its chunk's own pass gives.
    pub(super) fn rows_moe_merged(
        &mut self,
        chunks: &[(&RowsState, usize)],
        layer: usize,
    ) -> Result<(), String> {
        use sparkflash_kernels::moe_routed_device::MAX_BULK_SEGMENTS;
        let device = self
            .moe_routed_device
            .as_ref()
            .ok_or("rows: no routed device")?;
        let (first, _) = chunks.first().ok_or("rows merged moe: no chunks")?;
        let share = first
            .moe_way
            .ok_or("rows merged moe: not a shared bulk state")?;
        let bulk = first
            .bulk
            .as_ref()
            .ok_or("rows merged moe: not a bulk state")?;
        let mut counts = [0usize; MAX_BULK_SEGMENTS];
        let mut used = 0;
        for &(state, n) in chunks {
            let way = state
                .moe_way
                .filter(|way| way.base.ids == share.base.ids && way.way < MAX_BULK_SEGMENTS)
                .ok_or("rows merged moe: a chunk outside the share")?;
            if n <= R_MAX || counts[way.way] != 0 {
                return Err(format!(
                    "rows merged moe: way {} twice or {n} rows",
                    way.way
                ));
            }
            counts[way.way] = n - self.stair_rows(state, layer, n);
            used = used.max(way.way + 1);
        }
        device.run_bulk_rows(
            self.cuda,
            &bulk.moe,
            layer,
            share.stride,
            &counts[..used],
            &share.base,
        )
    }

    /// One chunk's combine after [Self::rows_moe_merged]: its `n` rows' routed partials and its
    /// shared expert into its bf16 sums. A combine a chunk, so that the caller can queue the
    /// chunk's reduce right behind it: the collective stream starts a collective once everything
    /// queued on the run's stream so far is done, and a reduce queued after the last chunk's
    /// combine left the wire idle under the other chunks' combines and the run's stream idle
    /// behind the collectives afterwards.
    pub(super) fn rows_moe_merged_combine(
        &mut self,
        rows: &RowsState,
        layer: usize,
        n: usize,
    ) -> Result<(), String> {
        let device = self
            .moe_routed_device
            .as_ref()
            .ok_or("rows: no routed device")?;
        let way = rows
            .moe_way
            .ok_or("rows merged moe: not a shared bulk state")?;
        let bulk = rows
            .bulk
            .as_ref()
            .ok_or("rows merged moe: not a bulk state")?;
        let b = rows.b;
        device.set_addend(b.shared_out);
        // Only the bf16 sums go on (to the reduce): no f32 copy.
        device.combine_bulk(
            self.cuda,
            &bulk.moe,
            way.way * way.stride,
            n - self.stair_rows(rows, layer, n),
            b.moe_ids,
            0,
            b.delta_bf16,
        )
    }

    /// Whether layer `layer`'s FFN post is left to the next layer's attention seam, which fuses it
    /// ([Self::ffn_rest_tail]).
    fn ffn_post_defers(&self, rows: &RowsState, layer: usize, n: usize) -> bool {
        let bulk = rows.bulk.is_some() && n > R_MAX;
        let next = layer + 1;
        (bulk
            || (n < 16
                && self.sp_rows(rows, n).is_none()
                && rows.kernels.post_seam_split.is_some()))
            && self.seam_layer(next, "rows post").is_ok()
            && Self::block_fused(next)
            && !self.engram_rows.contains(&next)
            && rows.dflash_tap.is_none()
            && rows.dflare_tap.is_none()
            && !rows
                .taps
                .as_ref()
                .is_some_and(|(_, _, layers)| layers.contains(&next))
            && rows.funnel_flush_layer.get() != Some(layer)
    }

    /// Whether a seam of `n` rows may split its predictor by rows (decode-math Proposal 2,
    /// diagnostics.seam_row_split): a step's rows, not a split or bulk chunk, on the one-shot
    /// exchange whose sum the next post folds. The caller adds that its sublayer's post is that
    /// post; [Self::reduce_rows_for_post] refuses an exchange that would sum the mixes.
    fn seam_row_split_rows(&self, rows: &RowsState, n: usize) -> bool {
        rows.kernels.seam_row_split.is_some()
            && n < 16
            && self.sp_rows(rows, n).is_none()
            && self.opt_oneshot.is_some()
    }

    /// [Self::run_layer_ffn_rest] past the routed experts: the queued MoE reduce and the post.
    pub(super) fn ffn_rest_tail(
        &mut self,
        rows: &RowsState,
        layer: usize,
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        let sp = self.sp_rows(rows, n);
        let last = self.seam_layer(layer + 1, "rows post").is_err();
        let defer = self.ffn_post_defers(rows, layer, n);
        let fuse_rank_sum = rows.kernels.post_ranks.is_some()
            && (!defer || rows.kernels.post_partials_ranks.is_some());
        if let Some(side) = rows.side.as_ref() {
            self.cuda.side_record(side)?;
        }
        match sp {
            Some(sp) => {
                self.last_fence.set(None);
                self.sp_collective(
                    rows,
                    "reduce_scatter_moe",
                    false,
                    b.delta_bf16 - (self.stair_rows(rows, layer, n) * dim * 2) as u64,
                    b.moe_reduced + (sp.first * dim * 2) as u64,
                    sp.part * dim,
                )?;
            }
            None => self.reduce_layer_rows_for_post(
                rows,
                "all_reduce_moe",
                span(b.delta_bf16, n * dim * 2),
                span(b.moe_reduced, n * dim * 2),
                n,
                fuse_rank_sum,
            )?,
        }
        self.prefetch_attention(rows, layer + 1)?;
        if defer {
            rows.post_pending.set(Some(layer));
            return Ok(());
        }
        if let Some(sp) = sp.filter(|_| last) {
            self.rows_ar_wait(rows, n)?;
            self.sp_post(rows, sp)?;
            return self.sp_finish(rows, sp, n);
        }
        if rows.ar_pending.get() {
            rows.post_after_ar.set(true);
            return Ok(());
        }
        match sp {
            Some(sp) => self.sp_post(rows, sp),
            None => self.rows_post(rows, n, b.stream, b.ffn_mix, b.moe_reduced, b.stream),
        }
    }

    /// The rows from the front of bulk chunk `rows` (of `n`) that decoder layer `layer`'s
    /// projections, attention and experts skip (prefill.decoder_stair). Decoder layer k's rows
    /// below the decoder extent's row k(W - 1) feed nothing the prompt keeps: every row at or past
    /// it reads its window only from rows at or past it, and the next layer starts W - 1 rows
    /// later ([super::batch::decoder_warm]). Every row a layer runs keeps its values: it is the
    /// same row arithmetic over the same rows, a step of [STAIR_ALIGN] rows coarser.
    ///
    /// Only a split chunk ([Self::sp_rows]) skips rows: its seams and collectives keep every row
    /// (each rank's rows stay its own), and only the parts between them narrow, reading the
    /// gathered rows at row 0 of ffn_x and writing their sums at row 0 of attn_out and delta_bf16
    /// (the gathers and reduces offset by the skip, into the state's `stair_room`). A layer that
    /// owns compressed keys or an index, an Engram layer and a block run by parts keep every row,
    /// as does a skip that would leave the narrowed rows unsplit.
    pub(super) fn stair_rows(&self, rows: &RowsState, layer: usize, n: usize) -> usize {
        let Some((p0, needed)) = rows.stair_from.get() else {
            return 0;
        };
        let encoder = super::batch::encoder_layers();
        let owns_keys = self.compress_ratio.get(layer).copied().unwrap_or(0) != 0
            && (self.is_kv_source(layer) || self.is_index_source(layer));
        if layer < encoder
            || rows.stair_room == 0
            || owns_keys
            || self.engram_rows.contains(&layer)
            || !Self::block_fused(layer)
            || self.sp_rows(rows, n).is_none()
        {
            return 0;
        }
        let mut skip = super::batch::stair_skip(p0, needed, layer - encoder, rows.stair_room, n);
        while skip > 0 && self.sp_rows(rows, n - skip).is_none() {
            skip -= STAIR_ALIGN;
        }
        skip
    }

    /// The rows of a bulk chunk of `n` rows this rank posts and seams when the device splits them
    /// ([DeviceLayer::enable_prefill_sp]); None when it does not, or when a rank's share would
    /// be a rows step's (the same answer on every rank: it depends on `n` alone).
    pub(super) fn sp_rows(&self, rows: &RowsState, n: usize) -> Option<SpRows> {
        let world = self.prefill_sp?;
        // A bulk chunk is one past R_MAX rows, which is when its state carries a collective
        // event; a stated stack's chunk carves no DeepSeek bulk state, so `bulk` is not the test.
        if rows.ar_done.is_none() || n <= R_MAX {
            return None;
        }
        let part = n.div_ceil(world);
        if part * world > rows.cap || n <= (world - 1) * part + R_MAX {
            return None;
        }
        let first = self.tp_rank * part;
        Some(SpRows {
            first,
            count: part.min(n - first),
            part,
        })
    }

    /// A split chunk's collective on the collective stream ([DeviceLayer::bulk_collective]):
    /// paired, the chunk's next reader waits for it (`ar_pending`); alone, the run's stream at once.
    pub(super) fn sp_collective(
        &self,
        rows: &RowsState,
        stage: &'static str,
        gather: bool,
        input: u64,
        output: u64,
        count: usize,
    ) -> Result<(), String> {
        let done = rows
            .ar_done
            .as_ref()
            .ok_or_else(|| format!("rows {stage}: the chunk has no collective event"))?;
        self.bulk_collective(stage, gather, input, output, count, done)?;
        if rows.overlap.get() {
            rows.ar_pending.set(true);
            Ok(())
        } else {
            self.cuda.run_wait(done)
        }
    }

    /// opt_bulk_seam_derive over the chunk's `n` gathered bf16 rows `x`: their FP8 codes and
    /// scales into `codes` and `scales` (and their f32 rows into a non-null `normed`).
    fn sp_derive(
        &self,
        rows: &RowsState,
        x: u64,
        normed: u64,
        codes: u64,
        scales: u64,
        n: usize,
    ) -> Result<(), String> {
        let bulk = rows.bulk.as_ref().ok_or("rows derive: not a bulk chunk")?;
        self.cuda.launch(
            bulk.k.seam_derive,
            ((self.dim / 1024) as u32, n as u32, 1),
            (128, 1, 1),
            &[x, normed, codes, scales],
        )
    }

    /// A split chunk's FFN post of its own rows.
    fn sp_post(&self, rows: &RowsState, sp: SpRows) -> Result<(), String> {
        let b = rows.b;
        let own = |base: u64, row_bytes: usize| base + (sp.first * row_bytes) as u64;
        let stream = own(b.stream, self.hc_mult * self.dim * 4);
        self.rows_post(
            rows,
            sp.count,
            stream,
            own(b.ffn_mix, MIX_ROWS * 4),
            own(b.moe_reduced, self.dim * 2),
            stream,
        )
    }

    /// A split chunk's drafter seed ([DeviceLayer::draft_seed]): the in-place AllGather of
    /// `count` bf16 words a rank from `mine` into `chunk`, which the run's stream waits for.
    pub(super) fn sp_seed_gather(
        &self,
        rows: &RowsState,
        mine: u64,
        chunk: u64,
        count: usize,
    ) -> Result<(), String> {
        let overlap = rows.overlap.replace(false);
        let result = self.sp_collective(rows, "all_gather_seed", true, mine, chunk, count);
        rows.overlap.set(overlap);
        result
    }

    /// After a split chunk's last post: the last row's stream and pre mix (the head's, which rank
    /// `(n - 1) / part` posted) into that row on every rank, through each rank's slot of
    /// `sp_last`; the run's stream waits for it. (The drafter seeds each rank's own rows from
    /// their taps and gathers the seeded ring entries.)
    fn sp_finish(&self, rows: &RowsState, sp: SpRows, n: usize) -> Result<(), String> {
        let b = rows.b;
        let bulk = rows.bulk.as_ref().ok_or("rows finish: not a bulk chunk")?;
        let overlap = rows.overlap.replace(false);
        let result = (|| {
            let (stream_bytes, pre_bytes) = (self.hc_mult * self.dim * 4, self.hc_mult * 4);
            let slot_bytes = stream_bytes + pre_bytes;
            let mine = bulk.sp_last + (self.tp_rank * slot_bytes) as u64;
            let row = (sp.first + sp.count - 1) as u64;
            let cuda = self.cuda;
            cuda.copy_dtod_async(
                &Deviceptr(mine),
                &Deviceptr(b.stream + row * stream_bytes as u64),
                stream_bytes,
            )?;
            cuda.copy_dtod_async(
                &Deviceptr(mine + stream_bytes as u64),
                &Deviceptr(b.pre_mix + row * pre_bytes as u64),
                pre_bytes,
            )?;
            self.sp_collective(
                rows,
                "all_gather_last",
                true,
                mine,
                bulk.sp_last,
                slot_bytes / 2,
            )?;
            let owner = bulk.sp_last + ((n - 1) / sp.part * slot_bytes) as u64;
            let last = (n - 1) as u64;
            cuda.copy_dtod_async(
                &Deviceptr(b.stream + last * stream_bytes as u64),
                &Deviceptr(owner),
                stream_bytes,
            )?;
            cuda.copy_dtod_async(
                &Deviceptr(b.pre_mix + last * pre_bytes as u64),
                &Deviceptr(owner + stream_bytes as u64),
                pre_bytes,
            )
        })();
        rows.overlap.set(overlap);
        result
    }

    /// A layer's all-reduce of `n` rows: on the collective stream when `rows` is a paired bulk
    /// chunk ([RowsState::overlap]), else on the run's stream.
    pub(super) fn reduce_layer_rows(
        &self,
        rows: &RowsState,
        stage: &'static str,
        input: crate::layer_device::DeviceSpan,
        output: crate::layer_device::DeviceSpan,
        n: usize,
    ) -> Result<(), String> {
        self.reduce_layer_rows_for_post(rows, stage, input, output, n, false)
    }

    pub(super) fn reduce_layer_rows_for_post(
        &self,
        rows: &RowsState,
        stage: &'static str,
        input: crate::layer_device::DeviceSpan,
        output: crate::layer_device::DeviceSpan,
        n: usize,
        defer_sum: bool,
    ) -> Result<(), String> {
        rows.pending_sum.set(None);
        // A split seam's mixes ride behind the rows, to the post that maps them.
        let tail = rows
            .mixes_behind
            .get()
            .map_or(0, |_| n * 2 * SEAM_SPLIT_FLOATS);
        let input = crate::layer_device::DeviceSpan {
            device: input.device,
            len: input.len + tail * 2,
        };
        if tail > 0 && (!defer_sum || n > R_MAX) {
            return Err(format!(
                "rows {stage}: a split seam's mixes ride this exchange, but its post does not \
                 fold the ranks (diagnostics.seam_row_split)"
            ));
        }
        match rows
            .ar_done
            .as_ref()
            .filter(|_| rows.overlap.get() && n > R_MAX && !row_invariant_chunks())
        {
            Some(done) => {
                self.last_fence.set(None);
                self.reduce_rows_overlapped(stage, input, output, n, done)?;
                rows.ar_pending.set(true);
                Ok(())
            }
            None => {
                let pending =
                    self.reduce_rows_for_post(stage, input, output, n, defer_sum, tail)?;
                if tail > 0 && pending.is_none() {
                    return Err(format!(
                        "rows {stage}: a split seam's mixes went out on an exchange that left no \
                         ranks for the post (diagnostics.seam_row_split)"
                    ));
                }
                rows.pending_sum.set(pending);
                Ok(())
            }
        }
    }

    /// A paired chunk's next reader of its last all-reduce: the run's stream waits for the
    /// collective, then the FFN post it fed runs when no seam fuses it. Nothing without overlap.
    pub(super) fn rows_ar_wait(&self, rows: &RowsState, n: usize) -> Result<(), String> {
        if rows.ar_pending.replace(false)
            && let Some(done) = rows.ar_done.as_ref()
        {
            self.cuda.run_wait(done)?;
        }
        if rows.post_after_ar.replace(false) {
            let b = rows.b;
            match self.sp_rows(rows, n) {
                Some(sp) => self.sp_post(rows, sp)?,
                None => self.rows_post(rows, n, b.stream, b.ffn_mix, b.moe_reduced, b.stream)?,
            }
        }
        Ok(())
    }

    /// Queues opt_rows_prefetch_l2 over `spans` on the side stream (none without one): it starts
    /// once everything queued so far is done, i.e. as the run's stream enters the all-reduce.
    fn prefetch_l2(&self, rows: &RowsState, spans: [(u64, usize); 4]) -> Result<(), String> {
        let Some(side) = rows.side.as_ref() else {
            return Ok(());
        };
        let fence = self.last_fence.get();
        let (ctrl, seq, poll_mask, abort_idx) = fence.map_or((0, 0, 0, 0), |f| {
            (
                f.control,
                f.seq,
                u64::from(f.poll_mask),
                u64::from(f.abort_idx),
            )
        });
        let blocks = {
            static BLOCKS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *BLOCKS.get_or_init(|| {
                std::env::var("SPARKFLASH_PREFETCH_BLOCKS")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .map_or(1, |v| v.clamp(1, 16))
            })
        };
        let mut args = Vec::with_capacity(12);
        for &(address, bytes) in &spans {
            args.push(address);
            args.push(bytes as u64);
        }
        args.extend([ctrl, seq, poll_mask, abort_idx]);
        self.cuda.side_launch_recorded(
            side,
            rows.kernels.prefetch_l2,
            (blocks, 1, 1),
            (32, 1, 1),
            &args,
        )
    }

    /// Byte span of `fn_w` this rank actually reads: all 24 rows when unsplit, or only this rank's
    /// 6 contiguous rows (`492 KB` instead of `1.97 MB`) when `P2` seam row split is active.
    fn prefetch_fn_span(&self, rows: &RowsState, fn_base: u64, hc_width: usize) -> (u64, usize) {
        let row_bytes = hc_width * 4;
        if rows.kernels.seam_row_split.is_some()
            && self.routed_geometry.world == 4
            && MIX_ROWS.is_multiple_of(4)
        {
            let split_rows = MIX_ROWS / 4;
            let off = (self.tp_rank * split_rows * row_bytes) as u64;
            (fn_base + off, split_rows * row_bytes)
        } else {
            (fn_base, MIX_ROWS * row_bytes)
        }
    }

    /// During the attention all-reduce: what the FFN half reads first, the FFN seam's mix weights,
    /// the router's gate and the rank's shared gate/up slices.
    fn prefetch_ffn(
        &self,
        rows: &RowsState,
        layer: usize,
        weights: &SeamLayerWeights,
    ) -> Result<(), String> {
        let hc_width = self.hc_mult * self.dim;
        let gate = self
            .router
            .as_ref()
            .and_then(|router| router.get(layer).copied())
            .map_or((0, 0), |(gate, _)| {
                (gate.0, self.routed_geometry.experts * self.dim * 2)
            });
        let local = rows.shared_local;
        let (w1, w3) = self
            .shared
            .as_ref()
            .and_then(|shared| shared.layers.get(layer).copied())
            .map_or(((0, 0), (0, 0)), |ops| {
                let offset =
                    self.tp_rank as u64 * (local / 32) as u64 * (self.dim / 32) as u64 * 1024;
                (
                    (ops.w1.0 + offset, local * self.dim),
                    (ops.w3.0 + offset, local * self.dim),
                )
            });
        self.prefetch_l2(
            rows,
            [
                self.prefetch_fn_span(rows, weights.ffn_fn.0, hc_width),
                gate,
                w1,
                w3,
            ],
        )
    }

    /// During the MoE all-reduce: what layer `layer` (the next one) reads first, its entry seam's
    /// mix weights, wq_a and wkv (and optionally wq_b under SPARKFLASH_PREFETCH_WQB=1; off by
    /// default so the prefetch span stays <= 9.7 MB and does not evict fn_w + wq_a + wkv from L2).
    fn prefetch_attention(&self, rows: &RowsState, layer: usize) -> Result<(), String> {
        static WQB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wqb = *WQB.get_or_init(|| {
            sparkflash_model::active_profile()
                .diagnostics
                .prefetch_wqb
                .unwrap_or(true)
        });
        let Ok(weights) = self.seam_layer(layer, "prefetch") else {
            return Ok(());
        };
        let hc_width = self.hc_mult * self.dim;
        let matrix = |name: &str, cols: usize| {
            self.weights
                .pair(layer, name)
                .map_or((0, 0), |(w, _)| (w.0, cols * self.dim))
        };
        self.prefetch_l2(
            rows,
            [
                self.prefetch_fn_span(rows, weights.attn_fn.0, hc_width),
                matrix("wq_a", rows.lora_cols),
                matrix("wkv", rows.kv_cols),
                self.weights
                    .pair(layer, "wq_b")
                    .ok()
                    .filter(|_| wqb)
                    .map_or((0, 0), |(w, _)| (w.0, rows.q_cols * rows.lora_cols)),
            ],
        )
    }

    /// opt_rows_mhc_seam: the entry (hc_rows set, narrowed codes) or the FFN seam (pre_mix_out,
    /// codes and x_bf16 set). `in_pre_stride` is 4 for the pre mix rows, 24 for the attention mix.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rows_seam(
        &self,
        rows: &RowsState,
        n: usize,
        stream: u64,
        in_pre: u64,
        in_pre_stride: u32,
        w: [u64; 4],
        mix: u64,
        pre_mix_out: u64,
        hc_rows: u64,
        normed: u64,
        codes: u64,
        scales: u64,
        x_bf16: u64,
        quant_narrow: u32,
    ) -> Result<(), String> {
        let b = rows.b;
        let behind = rows.split_behind.take();
        if let (Some(at), Some(split)) = (behind, rows.kernels.seam_row_split.as_ref()) {
            let (kernel, per) = match n {
                0..=1 => (split.partials[0], 1),
                2..=7 => (split.partials[1], 2),
                _ => (split.partials[2], 4),
            };
            self.cuda.launch(
                kernel,
                ((self.dim / SEAM_COLS) as u32, n.div_ceil(per) as u32, 1),
                (256, 1, 1),
                &[
                    stream,
                    in_pre,
                    w[0],
                    hc_rows,
                    b.seam_partials,
                    b.seam_row_buf,
                    u64::from(self.native_bf16),
                    u64::from(in_pre_stride),
                    n as u64,
                    self.tp_rank as u64,
                ],
            )?;
            return self.seam_split_tail(
                rows,
                n,
                w,
                at,
                [normed, codes, scales, x_bf16],
                quant_narrow,
            );
        }
        if behind.is_some() {
            return Err("rows seam: a split seam was asked for without its kernels".to_owned());
        }
        if let Some(bulk) = rows.bulk.as_ref().filter(|_| n > R_MAX) {
            // A bulk chunk: the partials with each fn_w column held across 32 rows, then the
            // tails one block a row (no tickets).
            self.cuda.launch(
                bulk.k.seam_partials,
                ((self.dim / 128) as u32, n.div_ceil(32) as u32, 1),
                (128, 1, 1),
                &[
                    stream,
                    in_pre,
                    w[0],
                    hc_rows,
                    b.seam_partials,
                    b.seam_row_buf,
                    n as u64,
                    u64::from(self.native_bf16),
                    u64::from(in_pre_stride),
                ],
            )?;
            return self.bulk_seam_tail(
                rows,
                bulk,
                n,
                w,
                [mix, pre_mix_out, normed, codes, scales, x_bf16],
                quant_narrow,
            );
        }
        if let Some((partials, tail)) = rows.kernels.seam_split.as_ref() {
            // Rows a block in the partials: 4 from 8 rows, 2 from 2 (the bench's fastest).
            let (kernel, per) = match n {
                0..=1 => (partials[0], 1),
                2..=7 => (partials[1], 2),
                _ => (partials[2], 4),
            };
            self.cuda.launch(
                kernel,
                ((self.dim / SEAM_COLS) as u32, n.div_ceil(per) as u32, 1),
                (256, 1, 1),
                &[
                    stream,
                    in_pre,
                    w[0],
                    hc_rows,
                    b.seam_partials,
                    b.seam_row_buf,
                    u64::from(self.native_bf16),
                    u64::from(in_pre_stride),
                    n as u64,
                ],
            )?;
            return self.cuda.launch(
                *tail,
                (n as u32, 1, 1),
                (1024, 1, 1),
                &[
                    w[1],
                    w[2],
                    w[3],
                    mix,
                    pre_mix_out,
                    normed,
                    codes,
                    scales,
                    x_bf16,
                    b.seam_partials,
                    b.seam_row_buf,
                    u64::from(SEAM_NORM_BF16),
                    u64::from(self.native_bf16),
                    u64::from(quant_narrow),
                    u64::from(self.sinkhorn_iters),
                    u64::from(self.eps.to_bits()),
                    u64::from(self.hc_eps.to_bits()),
                    MIX_ROWS as u64,
                ],
            );
        }
        self.cuda.launch(
            rows.kernels.seam,
            ((self.dim / SEAM_COLS) as u32, n as u32, 1),
            (256, 1, 1),
            &[
                stream,
                in_pre,
                w[0],
                w[1],
                w[2],
                w[3],
                mix,
                pre_mix_out,
                hc_rows,
                normed,
                codes,
                scales,
                x_bf16,
                b.seam_partials,
                b.seam_row_buf,
                b.seam_tickets,
                u64::from(SEAM_NORM_BF16),
                u64::from(self.native_bf16),
                u64::from(quant_narrow),
                u64::from(self.sinkhorn_iters),
                u64::from(self.eps.to_bits()),
                u64::from(self.hc_eps.to_bits()),
                u64::from(in_pre_stride),
                MIX_ROWS as u64,
            ],
        )
    }

    /// rows_post of `post` (residual, mix, delta) into `stream`, then the seam that reads it
    /// ([`Self::rows_seam`]'s arguments, no hc_rows copy). A bulk chunk computes the post's rows and
    /// the seam's partials in one pass over the stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rows_post_seam(
        &self,
        rows: &RowsState,
        n: usize,
        post: [u64; 3],
        stream: u64,
        in_pre: u64,
        in_pre_stride: u32,
        w: [u64; 4],
        mix: u64,
        pre_mix_out: u64,
        normed: u64,
        codes: u64,
        scales: u64,
        x_bf16: u64,
        quant_narrow: u32,
    ) -> Result<(), String> {
        let pending_sum = rows.pending_sum.take();
        // A split seam's post maps its mixes here; the seam it then runs splits when asked to and
        // that post has a split form (otherwise it is whole).
        let behind = rows.split_behind.take();
        let mixes = rows.mixes_behind.take();
        let Some(bulk) = rows.bulk.as_ref().filter(|_| n > R_MAX) else {
            if let Some(sum) = pending_sum {
                if let (Some((_, tail)), Some(post_partials_ranks)) = (
                    rows.kernels.seam_split.as_ref(),
                    rows.kernels.post_partials_ranks.as_ref().filter(|_| n < 16),
                ) {
                    let b = rows.b;
                    if let (Some([base, scale]), Some(split)) =
                        (mixes, rows.kernels.seam_row_split.as_ref())
                    {
                        let kernels = if behind.is_some() {
                            &split.post_split
                        } else {
                            &split.post_whole
                        };
                        let (kernel, per) = match n {
                            0..=1 => (kernels[0], 1),
                            _ => (kernels[1], 2),
                        };
                        self.cuda.launch(
                            kernel,
                            ((self.dim / SEAM_COLS) as u32, n.div_ceil(per) as u32, 1),
                            (256, 1, 1),
                            &[
                                post[0],
                                post[1],
                                sum.gather,
                                sum.own,
                                stream,
                                in_pre,
                                w[0],
                                b.seam_partials,
                                b.seam_row_buf,
                                u64::from(self.native_bf16),
                                u64::from(in_pre_stride),
                                MIX_ROWS as u64,
                                n as u64,
                                u64::from(sum.rank),
                                u64::from(sum.world),
                                base,
                                scale,
                                (n * (self.dim + 2 * SEAM_SPLIT_FLOATS)) as u64,
                                u64::from(self.sinkhorn_iters),
                                u64::from(self.eps.to_bits()),
                                u64::from(self.hc_eps.to_bits()),
                            ],
                        )?;
                        if let Some(at) = behind {
                            return self.seam_split_tail(
                                rows,
                                n,
                                w,
                                at,
                                [normed, codes, scales, x_bf16],
                                quant_narrow,
                            );
                        }
                        return self.cuda.launch(
                            *tail,
                            (n as u32, 1, 1),
                            (1024, 1, 1),
                            &[
                                w[1],
                                w[2],
                                w[3],
                                mix,
                                pre_mix_out,
                                normed,
                                codes,
                                scales,
                                x_bf16,
                                b.seam_partials,
                                b.seam_row_buf,
                                u64::from(SEAM_NORM_BF16),
                                u64::from(self.native_bf16),
                                u64::from(quant_narrow),
                                u64::from(self.sinkhorn_iters),
                                u64::from(self.eps.to_bits()),
                                u64::from(self.hc_eps.to_bits()),
                                MIX_ROWS as u64,
                            ],
                        );
                    }
                    let (kernel, per) = match n {
                        0..=1 => (post_partials_ranks[0], 1),
                        _ => (post_partials_ranks[1], 2),
                    };
                    self.cuda.launch(
                        kernel,
                        ((self.dim / SEAM_COLS) as u32, n.div_ceil(per) as u32, 1),
                        (256, 1, 1),
                        &[
                            post[0],
                            post[1],
                            sum.gather,
                            sum.own,
                            stream,
                            in_pre,
                            w[0],
                            b.seam_partials,
                            b.seam_row_buf,
                            u64::from(self.native_bf16),
                            u64::from(in_pre_stride),
                            MIX_ROWS as u64,
                            n as u64,
                            u64::from(sum.rank),
                            u64::from(sum.world),
                        ],
                    )?;
                    return self.cuda.launch(
                        *tail,
                        (n as u32, 1, 1),
                        (1024, 1, 1),
                        &[
                            w[1],
                            w[2],
                            w[3],
                            mix,
                            pre_mix_out,
                            normed,
                            codes,
                            scales,
                            x_bf16,
                            b.seam_partials,
                            b.seam_row_buf,
                            u64::from(SEAM_NORM_BF16),
                            u64::from(self.native_bf16),
                            u64::from(quant_narrow),
                            u64::from(self.sinkhorn_iters),
                            u64::from(self.eps.to_bits()),
                            u64::from(self.hc_eps.to_bits()),
                            MIX_ROWS as u64,
                        ],
                    );
                }
                rows.pending_sum.set(Some(sum));
            }
            if mixes.is_some() {
                return Err(format!(
                    "rows post: a split seam's mixes reached a post of {n} rows that does not map \
                     them (diagnostics.seam_row_split)"
                ));
            }
            if let (Some((_, tail)), Some(post_partials)) = (
                rows.kernels.seam_split.as_ref(),
                rows.kernels
                    .post_seam_split
                    .as_ref()
                    .filter(|_| n < 16 && pending_sum.is_none()),
            ) {
                let b = rows.b;
                let (kernel, per) = match n {
                    0..=1 => (post_partials[0], 1),
                    2..=15 => (post_partials[1], 2),
                    _ => (post_partials[2], 4),
                };
                self.cuda.launch(
                    kernel,
                    ((self.dim / SEAM_COLS) as u32, n.div_ceil(per) as u32, 1),
                    (256, 1, 1),
                    &[
                        post[0],
                        post[1],
                        post[2],
                        stream,
                        in_pre,
                        w[0],
                        b.seam_partials,
                        b.seam_row_buf,
                        u64::from(self.native_bf16),
                        u64::from(in_pre_stride),
                        MIX_ROWS as u64,
                        n as u64,
                    ],
                )?;
                return self.cuda.launch(
                    *tail,
                    (n as u32, 1, 1),
                    (1024, 1, 1),
                    &[
                        w[1],
                        w[2],
                        w[3],
                        mix,
                        pre_mix_out,
                        normed,
                        codes,
                        scales,
                        x_bf16,
                        b.seam_partials,
                        b.seam_row_buf,
                        u64::from(SEAM_NORM_BF16),
                        u64::from(self.native_bf16),
                        u64::from(quant_narrow),
                        u64::from(self.sinkhorn_iters),
                        u64::from(self.eps.to_bits()),
                        u64::from(self.hc_eps.to_bits()),
                        MIX_ROWS as u64,
                    ],
                );
            }
            self.rows_post(rows, n, post[0], post[1], post[2], stream)?;
            return self.rows_seam(
                rows,
                n,
                stream,
                in_pre,
                in_pre_stride,
                w,
                mix,
                pre_mix_out,
                0,
                normed,
                codes,
                scales,
                x_bf16,
                quant_narrow,
            );
        };
        if mixes.is_some() {
            return Err("rows post: a split seam's mixes reached a bulk post".to_owned());
        }
        let b = rows.b;
        self.cuda.launch(
            bulk.k.post_partials,
            ((self.dim / 128) as u32, n.div_ceil(32) as u32, 1),
            (128, 1, 1),
            &[
                post[0],
                post[1],
                post[2],
                stream,
                MIX_ROWS as u64,
                in_pre,
                w[0],
                b.seam_partials,
                b.seam_row_buf,
                n as u64,
                u64::from(self.native_bf16),
                u64::from(in_pre_stride),
            ],
        )?;
        self.bulk_seam_tail(
            rows,
            bulk,
            n,
            w,
            [mix, pre_mix_out, normed, codes, scales, x_bf16],
            quant_narrow,
        )
    }

    /// opt_rows_mhc_tail_split over a split seam's rows once its partials are in: the norm into
    /// `out` (normed, codes, scales, x_bf16) and the rank's six mixes at `at` (the slot behind the
    /// rows its sublayer exchanges), whose map the post after the exchange runs with this seam's
    /// hc_base and hc_scale.
    fn seam_split_tail(
        &self,
        rows: &RowsState,
        n: usize,
        w: [u64; 4],
        at: u64,
        out: [u64; 4],
        quant_narrow: u32,
    ) -> Result<(), String> {
        let split = rows
            .kernels
            .seam_row_split
            .as_ref()
            .ok_or("rows seam: a split tail without the split kernels")?;
        let b = rows.b;
        self.cuda.launch(
            split.tail,
            (n as u32, 1, 1),
            (1024, 1, 1),
            &[
                w[1],
                w[2],
                w[3],
                at,
                0,
                out[0],
                out[1],
                out[2],
                out[3],
                b.seam_partials,
                b.seam_row_buf,
                u64::from(SEAM_NORM_BF16),
                u64::from(self.native_bf16),
                u64::from(quant_narrow),
                u64::from(self.sinkhorn_iters),
                u64::from(self.eps.to_bits()),
                u64::from(self.hc_eps.to_bits()),
                SEAM_SPLIT_FLOATS as u64,
            ],
        )?;
        rows.mixes_behind.set(Some([w[1], w[2]]));
        Ok(())
    }

    /// opt_bulk_mhc_tail over the chunk's rows once the partials are in: `out` is (mix,
    /// pre_mix_out, normed, codes, scales, x_bf16).
    fn bulk_seam_tail(
        &self,
        rows: &RowsState,
        bulk: &super::bulk::BulkState,
        n: usize,
        w: [u64; 4],
        out: [u64; 6],
        quant_narrow: u32,
    ) -> Result<(), String> {
        let b = rows.b;
        let [mix, pre_mix_out, normed, codes, scales, x_bf16] = out;
        self.cuda.launch(
            bulk.k.seam_tail,
            (n as u32, 1, 1),
            (256, 1, 1),
            &[
                w[1],
                w[2],
                w[3],
                mix,
                pre_mix_out,
                normed,
                codes,
                scales,
                x_bf16,
                b.seam_partials,
                b.seam_row_buf,
                u64::from(SEAM_NORM_BF16),
                u64::from(self.native_bf16),
                u64::from(quant_narrow),
                u64::from(self.sinkhorn_iters),
                u64::from(self.eps.to_bits()),
                u64::from(self.hc_eps.to_bits()),
                MIX_ROWS as u64,
            ],
        )
    }

    pub(super) fn rows_post(
        &self,
        rows: &RowsState,
        n: usize,
        residual: u64,
        mix: u64,
        delta: u64,
        out: u64,
    ) -> Result<(), String> {
        if rows.mixes_behind.get().is_some() {
            return Err(format!(
                "rows post: a split seam's mixes reached a post of {n} rows that does not map them \
                 (diagnostics.seam_row_split)"
            ));
        }
        if let Some(sum) = rows.pending_sum.take()
            && let Some(post_ranks) = rows.kernels.post_ranks
        {
            return self.cuda.launch(
                post_ranks,
                ((self.dim / 128) as u32, n as u32, 1),
                (128, 1, 1),
                &[
                    residual,
                    mix,
                    sum.gather,
                    sum.own,
                    0,
                    out,
                    u64::from(self.native_bf16),
                    MIX_ROWS as u64,
                    u64::from(sum.rank),
                    u64::from(sum.world),
                ],
            );
        }
        self.cuda.launch(
            rows.kernels.post,
            ((self.dim / 128) as u32, n as u32, 1),
            (128, 1, 1),
            &[
                residual,
                mix,
                delta,
                0,
                out,
                u64::from(self.native_bf16),
                MIX_ROWS as u64,
            ],
        )
    }

    /// The Engram write of the rows: their entries re-quantised, one batched wkv, then the gate
    /// and the stream write of every live row, each a launch over all the rows whose rows are
    /// bit-identical to the M = 1 launches.
    fn rows_engram(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
        (first, count): (usize, usize),
    ) -> Result<(), String> {
        if !self.engram_rows.contains(&layer) {
            return Ok(());
        }
        let engram = self
            .engram
            .as_ref()
            .ok_or("rows engram: the arena was not attached")?;
        if engram.inner != rows.engram_inner || engram.out_width != rows.engram_out {
            return Err("rows engram: the row buffers were carved for another geometry".to_owned());
        }
        let slot = engram.layer_slot(layer)?;
        let mut live = Vec::with_capacity(n);
        let base = engram.base(p0);
        for row in 0..n {
            live.push(!engram.is_skipped(slot, base + row)?);
        }
        if !live.iter().any(|&on| on) {
            return Ok(());
        }
        if engram.hc_mult > 4 || !engram.dim.is_multiple_of(2) {
            return Err("rows engram: the post takes hc <= 4 copies of an even width".into());
        }
        if let Some(bulk) = rows.bulk.as_ref().filter(|_| n > R_MAX) {
            return self.bulk_engram(rows, bulk, slot, &live[first..first + count], p0, first);
        }
        let b = rows.b;
        let layout = engram.layout;
        let align = crate::engram_device_state::ARENA_ALIGN;
        let stride = layout.stride();
        // The rows' entries are consecutive in the arena.
        self.cuda.launch(
            rows.kernels.engram_embed,
            (n as u32, 1, 1),
            (256, 1, 1),
            &[
                engram.arena.0 + ((slot * engram.positions + base) * stride) as u64,
                stride as u64,
                (layout.codes_len().div_ceil(align) * align) as u64,
                b.engram_codes,
                b.engram_scales,
                engram.inner as u64,
            ],
        )?;
        self.rows_engram_wkv(
            rows,
            engram.wkv_weight[slot].0,
            engram.wkv_scales[slot].0,
            engram.out_width,
            engram.inner,
            n,
        )?;
        // The live flags go as launch words (R_MAX <= 64), so the next step's cannot overwrite
        // them while this launch is queued.
        let live_bits = live
            .iter()
            .enumerate()
            .fold(0u64, |bits, (row, &on)| bits | (u64::from(on) << row));
        self.cuda.launch(
            rows.kernels.engram_post,
            (n as u32, 1, 1),
            (256, 1, 1),
            &[
                b.stream,
                b.engram_kv,
                engram.product[slot].0,
                live_bits,
                engram.dim as u64,
                engram.hc_mult as u64,
                u64::from(engram.eps.to_bits()),
                engram.out_width as u64,
            ],
        )
    }

    /// The Engram wkv of the rows into `engram_kv` (`[rows][out_width]` bf16). With the one-shot
    /// exchange, each rank computes its quarter of the outputs and the slices are gathered and
    /// put back in row order (SPARKFLASH_ENGRAM_SPLIT=0 computes every output on every rank).
    fn rows_engram_wkv(
        &self,
        rows: &RowsState,
        weight: u64,
        scales: u64,
        out_width: usize,
        inner: usize,
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let wkv = |row_base: usize, row_end: usize, out: u64, stride: usize| {
            let (kernel, per_block) = match rows.kernels.engram_wkv_staged {
                Some(staged) if n > ENGRAM_STAGED_FROM => (staged, 16),
                _ => (rows.kernels.engram_wkv, 8),
            };
            self.cuda.launch(
                kernel,
                (((row_end - row_base) as u32).div_ceil(per_block), 1, 1),
                (256, 1, 1),
                &[
                    b.engram_codes,
                    b.engram_scales,
                    weight,
                    scales,
                    out,
                    out_width as u64,
                    inner as u64,
                    n as u64,
                    row_base as u64,
                    row_end as u64,
                    stride as u64,
                ],
            )
        };
        if let Some(bulk) = rows.bulk.as_ref().filter(|_| n > R_MAX) {
            return self.bulk_engram_wkv(rows, bulk, weight, scales, out_width, inner, n);
        }
        let split = self.reduce.and_then(|reduce| {
            let handle = reduce.0.try_borrow().ok()?;
            let (world, rank) = handle.world_rank();
            (handle.has_exchange()
                && world > 1
                && out_width.is_multiple_of(world * 8)
                && sparkflash_model::active_profile()
                    .diagnostics
                    .engram_split
                    .unwrap_or(true))
            .then_some((world, rank))
        });
        let Some((world, rank)) = split else {
            return wkv(0, out_width, b.engram_kv, out_width);
        };
        let chunk = out_width / world;
        let mine = b.engram_slices + (rank * n * chunk * 2) as u64;
        wkv(rank * chunk, (rank + 1) * chunk, mine, chunk)?;
        // The slices buffer holds world * n * chunk bf16 values (R_MAX rows carved); this rank's
        // slice is the send slot and every peer's lands in its own.
        self.exchange_slots(b.engram_slices, n * chunk, rank, "rows engram: slice")?;
        let vecs = (chunk * 2 / 16) as u32;
        self.cuda.launch(
            rows.kernels.rank_permute,
            ((world as u32 * n as u32 * vecs).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[
                b.engram_slices,
                b.engram_kv,
                n as u64,
                u64::from(vecs),
                world as u64,
                u64::from(vecs),
                world as u64 * u64::from(vecs),
            ],
        )
    }

    /// Writes the row table of a step over several lanes' rows: row r's lane offset from the
    /// first segment's lane (the same for its window ring and its compressed store) and its
    /// position. The q rope, the kv tail and the split attention then run once over all the rows
    /// instead of once per lane. Without lanes, or with the bf16 cache (one per run, not per lane),
    /// or with SPARKFLASH_ROW_TABLE=0, they stay per segment.
    pub(super) fn upload_row_table(
        &self,
        rows: &RowsState,
        segs: &[super::lanes::Seg],
    ) -> Result<(), String> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Issue #20 WS4: the step's row layout, printed before any of the early returns below,
        // because the row table itself is only uploaded with the KV cache off. Rows are emitted
        // segment by segment, so this plus the id dump is the row-to-(lane, depth) mapping.
        if moe_ids_dump_layer().is_some()
            && !MOE_SEGS_DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            for (index, seg) in segs.iter().enumerate() {
                println!(
                    "sparkflash serve: moe_segs seg={index} lane={} p0={} n={} row0={}",
                    seg.lane, seg.p0, seg.n, seg.row0
                );
            }
        }
        rows.row_tab_for.borrow_mut().clear();
        rows.group_ratios.set([0; GROUP_SLOTS]);
        let off = *OFF.get_or_init(|| {
            !sparkflash_model::active_profile()
                .diagnostics
                .row_table
                .unwrap_or(true)
        });
        let Some(lanes) = self.lanes.as_ref() else {
            return Ok(());
        };
        if off || segs.len() < 2 || !self.kv_cache_off || rows.cap > R_MAX {
            return Ok(());
        }
        let first = lanes.pointers(segs[0].lane);
        let mut words = Vec::with_capacity(2 * R_MAX);
        let mut offsets = Vec::with_capacity(segs.len());
        for seg in segs {
            let lane = lanes.pointers(seg.lane);
            let offset = lane.kv_ring.wrapping_sub(first.kv_ring);
            if [
                (lane.wkv, first.wkv),
                (lane.wgate, first.wgate),
                (lane.store_codes, first.store_codes),
                (lane.store_scales, first.store_scales),
                (lane.index_keys, first.index_keys),
            ]
            .iter()
            .any(|&(at, base)| at.wrapping_sub(base) != offset)
            {
                return Ok(());
            }
            offsets.push(offset);
            for row in 0..seg.n {
                words.push(offset);
                words.push((seg.p0 + row) as u64);
            }
        }
        if words.len() > 2 * R_MAX {
            return Ok(());
        }
        words.resize(2 * R_MAX, 0);
        let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        // The select's pieces after the rows (one copy for all).
        for (row0, count) in select_pieces(segs) {
            bytes.extend_from_slice(&(row0 as u32).to_le_bytes());
            bytes.extend_from_slice(&(count as u32).to_le_bytes());
        }
        // Then each compressor ratio's completed groups, segment by segment.
        bytes.resize(GROUP_TAB_AT, 0);
        let mut ratios = [0; GROUP_SLOTS];
        for (slot, ratio) in self.group_ratios().into_iter().enumerate() {
            ratios[slot] = ratio;
            let mut groups = 0;
            for (seg, &offset) in segs.iter().zip(&offsets) {
                for group in seg.p0 / ratio..(seg.p0 + seg.n) / ratio {
                    bytes.extend_from_slice(&offset.to_le_bytes());
                    bytes.extend_from_slice(&((group * ratio) as u64).to_le_bytes());
                    groups += 1;
                }
            }
            bytes.resize(bytes.len() + (R_MAX - groups) * 16, 0);
        }
        self.cuda.copy_htod(&Deviceptr(rows.b.row_tab), &bytes)?;
        rows.row_tab_for.borrow_mut().extend_from_slice(segs);
        rows.group_ratios.set(ratios);
        Ok(())
    }

    /// The model's distinct compressor ratios above one, the first GROUP_SLOTS ascending.
    fn group_ratios(&self) -> Vec<usize> {
        let mut ratios: Vec<usize> = self
            .compress_ratio
            .iter()
            .copied()
            .filter(|&ratio| ratio > 1)
            .collect();
        ratios.sort_unstable();
        ratios.dedup();
        ratios.truncate(GROUP_SLOTS);
        ratios
    }

    /// The group table of `ratio` when the row table is the step's ([Self::upload_row_table]).
    fn group_table(
        &self,
        rows: &RowsState,
        segs: &[super::lanes::Seg],
        ratio: usize,
    ) -> Option<u64> {
        let table = self.row_table(rows, segs)?;
        let slot = rows.group_ratios.get().iter().position(|&at| at == ratio)?;
        Some(table + (GROUP_TAB_AT + slot * R_MAX * 16) as u64)
    }

    /// The row table when the step's rows are several lanes' and [Self::upload_row_table] wrote
    /// it for them.
    pub(super) fn row_table(&self, rows: &RowsState, segs: &[super::lanes::Seg]) -> Option<u64> {
        if let Some(tree) = rows.active_tree.get()
            && segs.len() == 1
        {
            return Some(tree.row_tab_ptr);
        }
        (segs.len() > 1 && rows.row_tab_for.borrow().as_slice() == segs).then_some(rows.b.row_tab)
    }

    /// The launches of the step's segments: one over all the rows with the row table, else one
    /// per segment.
    fn row_units(segs: &[super::lanes::Seg], table: Option<u64>) -> Vec<super::lanes::Seg> {
        match (table, segs.first()) {
            (Some(_), Some(&first)) => vec![super::lanes::Seg {
                n: segs.iter().map(|seg| seg.n).sum(),
                row0: 0,
                ..first
            }],
            _ => segs.to_vec(),
        }
    }

    /// The rope table pair (cos base, sin base) of `layer`'s class.
    pub(super) fn rows_rope_tables(&self, layer: usize) -> Result<(u64, u64), String> {
        let ratio = self
            .compress_ratio
            .get(layer)
            .copied()
            .ok_or("rows: no rope class")?;
        let span = if ratio > 0 {
            self.buffers.workspace.rope_tables_compressed
        } else {
            self.buffers.workspace.rope_tables_plain
        };
        let table_bytes = self.max_positions * self.rope_pairs as usize * 4;
        Ok((span.device, span.device + table_bytes as u64))
    }

    /// wq_a, wkv, q_norm, the latent quantiser, wq_b and the q rope; then the kv norm, rope, window
    /// row and cache append. Returns `true` when `indexer_wq_b` was already fused with `wq_b`
    /// into `b.idx_query`.
    fn rows_query_kv(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<bool, String> {
        let b = rows.b;
        let dim = self.dim;
        let tokens = n as u32;
        // An attention projection stored in a class the released MXFP8 bodies do not read runs on
        // the dense format route: the unquantised rows in (the f32 normed row, the BF16 q row),
        // BF16 rows out, the reference's arithmetic.
        let dense = self.layer_dense(layer).attention;
        let dense_io = |input| {
            sparkflash_kernels::dense_format::DenseIo::new(
                input,
                sparkflash_kernels::dense_format::RowForm::Bf16,
            )
        };
        use sparkflash_kernels::dense_format::{DenseGroups, DenseMatrix, DenseRows, RowForm};
        let gemv = |name: &str,
                    a: u64,
                    a_scales: u64,
                    out: u64,
                    cols: usize,
                    inner: usize|
         -> Result<(), String> {
            let (w, ws) = self
                .weights
                .pair(layer, name)
                .map_err(|error| format!("rows {name}: {error}"))?;
            if let Some(route) = dense {
                return route
                    .project(
                        self.cuda,
                        dense_io(RowForm::F32),
                        &DenseMatrix {
                            weight: w.0,
                            scales: ws.0,
                            cols,
                            inner,
                        },
                        &DenseRows {
                            a,
                            a_stride: inner,
                            out,
                            out_stride: cols,
                            tokens: n,
                        },
                        DenseGroups::ONE,
                    )
                    .map_err(|error| format!("rows {name}: {error}"));
            }
            let args = OptArgs {
                a,
                a_scales,
                w: w.0,
                ws: ws.0,
                out,
                cols: cols as u32,
                inner: inner as u32,
                tokens,
                a_tok_stride: inner as u64,
                out_tok_stride: cols as u64,
                groups: 1,
                a_grp_stride: 0,
                w_grp_stride: 0,
                s_grp_stride: 0,
                out_grp_stride: 0,
                k_stride_blocks: 0,
            };
            if name == "wq_b"
                && n <= 16
                && let col_step @ (8 | 16) = decode_wqb_n()
                && let Some(res) = sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_wave(
                    self.cuda, col_step, &args,
                )
            {
                return res.map_err(|error| format!("rows {name}: {error}"));
            }
            launch_opt_rows(self.cuda, OptKind::Fp8aBf16o, &args, R_MAX)
                .map_err(|error| format!("rows {name}: {error}"))
        };
        let lora = rows.lora_cols;
        let (act, act_scales) = if dense.is_some() {
            (b.normed, 0)
        } else {
            (b.act_codes, b.act_scales)
        };
        let dual_qkv_ran = if dense.is_none()
            && n <= R_MAX
            && decode_concat_enabled()
            && lora.is_multiple_of(32)
            && rows.kv_cols.is_multiple_of(32)
        {
            let (wq_w, wq_ws) = self
                .weights
                .pair(layer, "wq_a")
                .map_err(|error| format!("rows wq_a: {error}"))?;
            let (wkv_w, wkv_ws) = self
                .weights
                .pair(layer, "wkv")
                .map_err(|error| format!("rows wkv: {error}"))?;
            match sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_dual(
                self.cuda,
                decode_concat_n16_enabled(),
                &sparkflash_kernels::mxfp8_gemv_launch::OptDualArgs {
                    a: act,
                    a_scales: act_scales,
                    w0: wq_w.0,
                    ws0: wq_ws.0,
                    out0: b.q_lora,
                    w1: wkv_w.0,
                    ws1: wkv_ws.0,
                    out1: b.kv_latent,
                    cols0: lora as u32,
                    cols1: rows.kv_cols as u32,
                    inner: dim as u32,
                    tokens,
                    a_tok_stride: dim as u64,
                },
            ) {
                Some(res) => {
                    res.map_err(|error| format!("rows [wq_a; wkv]: {error}"))?;
                    true
                }
                None => false,
            }
        } else {
            false
        };
        if !dual_qkv_ran {
            gemv("wq_a", act, act_scales, b.q_lora, lora, dim)?;
            gemv("wkv", act, act_scales, b.kv_latent, rows.kv_cols, dim)?;
        }
        let q_norm = self
            .weights
            .get(layer, "q_norm")
            .map_err(|error| format!("rows q_norm: {error}"))?;
        let mut idx_query_ready = false;
        if dense.is_none()
            && lora.is_multiple_of(32)
            && let Some(rmsnorm_quant) = rows.kernels.rmsnorm_quant
        {
            self.cuda.launch(
                rmsnorm_quant,
                (n as u32, 1, 1),
                (256, 1, 1),
                &[
                    b.q_lora,
                    q_norm.0,
                    b.q_normed,
                    b.q_codes,
                    b.q_scales,
                    u64::from(tokens),
                    lora as u64,
                    u64::from(self.eps.to_bits()),
                ],
            )?;
            let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
            let segs_probe = self.step_segs(p0, n);
            let index_cols = self.index_n_heads * self.index_head_dim;
            let dual_idx_eligible = n <= R_MAX
                && decode_concat_enabled()
                && self.layer_dense(layer).indexer.is_none()
                && sparkflash_model::active_profile()
                    .diagnostics
                    .rows_indexer
                    .unwrap_or(true)
                && ratio > 0
                && self.is_index_source(layer)
                && self.seam_ring.is_some_and(|ring| {
                    !segs_probe.iter().any(|seg| seg.n + ratio > ring.rows + 1)
                })
                && segs_probe
                    .iter()
                    .any(|seg| (seg.p0 + seg.n) / ratio.max(1) > 0)
                && rows.q_cols.is_multiple_of(32)
                && index_cols.is_multiple_of(32);
            if dual_idx_eligible
                && let Some((idx_w, idx_ws)) =
                    self.seam_staged.and_then(|staged| staged.indexer_wq_b)
            {
                let (qb_w, qb_ws) = self
                    .weights
                    .pair(layer, "wq_b")
                    .map_err(|error| format!("rows wq_b: {error}"))?;
                if let Some(res) = sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_dual(
                    self.cuda,
                    n <= 16 && decode_wqb_n() <= 16,
                    &sparkflash_kernels::mxfp8_gemv_launch::OptDualArgs {
                        a: b.q_codes,
                        a_scales: b.q_scales,
                        w0: qb_w.0,
                        ws0: qb_ws.0,
                        out0: b.q,
                        w1: idx_w.0,
                        ws1: idx_ws.0,
                        out1: b.idx_query,
                        cols0: rows.q_cols as u32,
                        cols1: index_cols as u32,
                        inner: lora as u32,
                        tokens,
                        a_tok_stride: lora as u64,
                    },
                ) {
                    res.map_err(|error| format!("rows [wq_b; indexer_wq_b]: {error}"))?;
                    idx_query_ready = true;
                }
            }
            if !idx_query_ready {
                gemv("wq_b", b.q_codes, b.q_scales, b.q, rows.q_cols, lora)?;
            }
        } else {
            self.row_norm(
                span(b.q_lora, n * lora * 2),
                span(q_norm.0, lora * 2),
                span(b.q_normed, n * lora * 2),
                tokens,
                lora as u32,
                layer as u32,
                p0 as u64,
            )?;
            if let Some(route) = dense {
                let (w, ws) = self
                    .weights
                    .pair(layer, "wq_b")
                    .map_err(|error| format!("rows wq_b: {error}"))?;
                route
                    .project(
                        self.cuda,
                        dense_io(RowForm::Bf16),
                        &DenseMatrix {
                            weight: w.0,
                            scales: ws.0,
                            cols: rows.q_cols,
                            inner: lora,
                        },
                        &DenseRows {
                            a: b.q_normed,
                            a_stride: lora,
                            out: b.q,
                            out_stride: rows.q_cols,
                            tokens: n,
                        },
                        DenseGroups::ONE,
                    )
                    .map_err(|error| format!("rows wq_b: {error}"))?;
                // A released-class indexer beside a routed attention still reads the quantised q row
                // rows_query_kv leaves in q_codes.
                if self.layer_dense(layer).indexer.is_none() {
                    rows.quantise_bf16(self.cuda, b.q_normed, b.q_codes, b.q_scales, lora, n)?;
                }
            } else {
                rows.quantise_bf16(self.cuda, b.q_normed, b.q_codes, b.q_scales, lora, n)?;
                gemv("wq_b", b.q_codes, b.q_scales, b.q, rows.q_cols, lora)?;
            }
        }
        let (cos, sin) = self.rows_rope_tables(layer)?;
        let (_, rope) = self.opt_rope.ok_or("rows: the opt rope is not loaded")?;
        let kv_norm = self
            .weights
            .get(layer, "kv_norm")
            .map_err(|error| format!("rows kv_norm: {error}"))?;
        // The q rope and the kv tail (kv_norm, rope, the window row's round trip, the cache append)
        // run per sequence: each reads its rows' positions and writes its own lane's ring. With
        // the row table one launch serves every lane's rows.
        let segs = self.step_segs(p0, n);
        let table = self.row_table(rows, &segs);
        for seg in &segs {
            self.enter_seg(seg)?;
            let appended = self
                .appended_rows
                .get(layer)
                .copied()
                .ok_or("rows: no cache count")?;
            if appended != seg.p0 {
                return Err(format!(
                    "rows kv: layer {layer}'s cache holds {appended} rows, the step starts at {}",
                    seg.p0
                ));
            }
        }
        for seg in Self::row_units(&segs, table) {
            self.enter_seg(&seg)?;
            let (row0, count) = (seg.row0 as u64, seg.n as u32);
            let ring_layer = self.kv_ring_base + self.kv_ring.layer_offset(layer) as u64;
            let ring_codes = ring_layer + self.kv_ring.codes_offset(0)? as u64;
            let ring_scales = ring_layer + self.kv_ring.scales_offset(0)? as u64;
            let cache = self.kv_cache.layer_span(layer)?;
            let kv_row = row0 * (rows.kv_cols * 2) as u64;
            let q_row = b.q + row0 * (rows.q_cols * 2) as u64;
            if let Some(tree) = rows.active_tree.get()
                && self.kv_cache_off
                && segs.len() == 1
            {
                let hw = self.head_width as usize;
                let tree_c = tree.kv_codes + (layer * 16 * hw) as u64;
                let tree_s = tree.kv_scales + (layer * 16 * (hw / 32)) as u64;
                self.cuda.launch(
                    tree.k.kv_rope,
                    (count, 1, 1),
                    (256, 1, 1),
                    &[
                        b.kv_latent + kv_row,
                        kv_norm.0,
                        u64::from(self.eps.to_bits()),
                        cos,
                        sin,
                        b.kv_rotated + kv_row,
                        tree_c,
                        tree_s,
                        u64::from(self.head_width),
                        u64::from(self.rope_head_dim),
                        seg.p0 as u64,
                        table.unwrap_or(0),
                        u64::from(crate::plan::release_arithmetic()),
                        q_row,
                        u64::from(self.heads_per_rank),
                    ],
                )?;
            } else if let Some(kv_rope) = rows.kernels.kv_rope {
                self.cuda.launch(
                    kv_rope,
                    (count, 1, 1),
                    (256, 1, 1),
                    &[
                        b.kv_latent + kv_row,
                        kv_norm.0,
                        u64::from(self.eps.to_bits()),
                        cos,
                        sin,
                        b.kv_rotated + kv_row,
                        ring_codes,
                        ring_scales,
                        if self.kv_cache_off { 0 } else { cache.device },
                        self.capacity_rows as u64,
                        self.kv_ring.rows() as u64,
                        u64::from(self.head_width),
                        u64::from(self.rope_head_dim),
                        seg.p0 as u64,
                        table.unwrap_or(0),
                        u64::from(crate::plan::release_arithmetic()),
                        q_row,
                        u64::from(self.heads_per_rank),
                    ],
                )?;
            } else {
                let pair_bytes = match table {
                    Some(_) => 0,
                    None => (self.rope_pairs as usize * 4 * seg.p0) as u64,
                };
                self.cuda.launch(
                    rope,
                    (self.heads_per_rank, count, 1),
                    (32, 1, 1),
                    &[
                        q_row,
                        cos + pair_bytes,
                        sin + pair_bytes,
                        u64::from(self.head_width),
                        u64::from(self.rope_head_dim),
                        u64::from(self.heads_per_rank),
                        u64::from(self.rope_pairs),
                        table.unwrap_or(0),
                    ],
                )?;
                self.cuda.launch(
                    rows.kernels.kv,
                    (count, 1, 1),
                    (256, 1, 1),
                    &[
                        b.kv_latent + kv_row,
                        kv_norm.0,
                        u64::from(self.eps.to_bits()),
                        cos,
                        sin,
                        b.kv_rotated + kv_row,
                        ring_codes,
                        ring_scales,
                        if self.kv_cache_off { 0 } else { cache.device },
                        self.capacity_rows as u64,
                        self.kv_ring.rows() as u64,
                        u64::from(self.head_width),
                        u64::from(self.rope_head_dim),
                        seg.p0 as u64,
                        table.unwrap_or(0),
                        u64::from(crate::plan::release_arithmetic()),
                    ],
                )?;
            }
        }
        for seg in &segs {
            self.enter_seg(seg)?;
            if let Some(count) = self.appended_rows.get_mut(layer) {
                *count = seg.p0 + seg.n;
            }
        }
        Ok(idx_query_ready)
    }

    /// The compressor seam and the indexer select, per row through the M = 1 stages with the
    /// layer's views on the row: normed (the compressor input), q_normed (the index query input),
    /// selected (the row's list, kept across layers) and the candidate mask. When the rows'
    /// indexer GEMVs ran together (rows_seam_prepare), an index-source layer's select runs once
    /// per segment after its rows' seams instead ([Self::rows_index_select]).
    fn rows_seam_select(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
        idx_query_ready: bool,
    ) -> Result<(), String> {
        let b = rows.b;
        let selected_stride = crate::plan::selected_stride();
        let saved = self.buffers;
        // The row views replace the ring's three scratch pointers only: its other pointers are the
        // selected lane's, which the rows below may change.
        let saved_scratch = self
            .seam_ring
            .map(|ring| (ring.candidate_mask, ring.weights_f32, ring.q_index_f32));
        let dim = self.dim;
        let lora = rows.lora_cols;
        let prepared = self.rows_seam_prepare(rows, layer, p0, n, idx_query_ready)?;
        let heads = self.index_n_heads;
        let index_cols = heads * self.index_head_dim;
        let segs = self.step_segs(p0, n);
        let active_tree = rows.active_tree.get();
        let tree_meta =
            active_tree.and_then(|_| rows.tree.as_ref().map(|t| t.meta.borrow().clone()));
        // Every lane's completed compressor groups at once; reference_seam then skips its chain.
        self.seam_groups_done =
            prepared && active_tree.is_none() && self.rows_groups(rows, layer, &segs)?;
        let batched = prepared && active_tree.is_none() && self.rows_select_batched(layer, &segs);
        // With the row table the segments' selects run together after every row's seam.
        let together = batched && self.rows_select_together(rows, layer, &segs);
        let mut outcome = Ok(());
        'segs: for seg in &segs {
            if let Err(error) = self.enter_seg(seg) {
                outcome = Err(error);
                break;
            }
            if let (Some(tree), Some(meta), Some(scratch)) =
                (active_tree, tree_meta.as_ref(), rows.tree.as_ref())
            {
                let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
                let kv_source = self.is_kv_source(layer);
                let idx_source = self.is_index_source(layer);
                let batch_idx = prepared
                    && ratio > 0
                    && idx_source
                    && heads == SELECT_SEG_HEADS
                    && self
                        .opt_select
                        .as_ref()
                        .is_some_and(|s| s.rows.is_some() && s.rows_tab.is_some());
                let tree_groups_done = if prepared && ratio > 0 && kv_source {
                    match self.rows_tree_groups_fused(rows, layer, seg, tree, meta, scratch, ratio)
                    {
                        Ok(done) => done,
                        Err(e) => {
                            outcome = Err(e);
                            break 'segs;
                        }
                    }
                } else {
                    false
                };
                if !(prepared && batch_idx && (ratio == 0 || !kv_source || tree_groups_done)) {
                    for row in seg.row0..seg.row0 + seg.n {
                        let orig = meta.orig_node[row];
                        let depth = meta.depths[row];
                        let position = tree.p0 + depth;
                        self.buffers.residual.normed =
                            span(b.normed + (row * dim * 4) as u64, dim * 4);
                        self.buffers.workspace.q_normed =
                            span(b.q_normed + (row * lora * 2) as u64, lora * 2);
                        self.buffers.workspace.selected = span(
                            b.selected + (row * selected_stride * 4) as u64,
                            selected_stride * 4,
                        );
                        if let Some(ring) = self.seam_ring.as_mut() {
                            ring.candidate_mask =
                                Deviceptr(b.masks + (row * rows.mask_bytes) as u64);
                            if prepared {
                                ring.weights_f32 =
                                    Deviceptr(b.idx_weights_f32 + (row * heads * 4) as u64);
                                ring.q_index_f32 =
                                    Deviceptr(b.idx_q_f32 + (row * index_cols * 4) as u64);
                            }
                        }
                        self.seam_rows_prepared = prepared;
                        if !tree_groups_done
                            && ratio > 0
                            && kv_source
                            && (position + 1).is_multiple_of(ratio)
                        {
                            let res = (|| -> Result<(), String> {
                                let owner = self.owner_index_for(layer).ok_or_else(|| {
                                    format!("rows seam: layer {layer} has no kv-source owner")
                                })?;
                                let seam_ring =
                                    self.seam_ring.ok_or("rows seam: no compressor ring")?;
                                let hw = seam_ring.head_dim;
                                let row_bytes = hw * 4;
                                let tree_off = (owner * 18 * row_bytes) as u64;
                                if orig == 0 {
                                    let ring_slot = position % seam_ring.rows;
                                    let dst_off =
                                        ((owner * seam_ring.rows + ring_slot) * row_bytes) as u64;
                                    self.cuda.copy_dtod(
                                        &Deviceptr(seam_ring.wkv.0 + dst_off),
                                        &Deviceptr(tree.seam_wkv + tree_off),
                                        row_bytes,
                                    )?;
                                    if seam_ring.wgate.0 != 0 {
                                        self.cuda.copy_dtod(
                                            &Deviceptr(seam_ring.wgate.0 + dst_off),
                                            &Deviceptr(tree.seam_wgate + tree_off),
                                            row_bytes,
                                        )?;
                                    }
                                    self.reference_seam(layer, position)?;
                                } else {
                                    let unnormed = if ratio == 1 {
                                        Deviceptr(
                                            tree.seam_wkv + tree_off + (row * row_bytes) as u64,
                                        )
                                    } else {
                                        let p_row = meta.parents[row];
                                        let wkv_ptr = tree.seam_wkv + tree_off;
                                        let wgate_ptr = tree.seam_wgate + tree_off;
                                        let (kv_in, score_in) = if p_row + 1 == row {
                                            (
                                                Deviceptr(wkv_ptr + (p_row * row_bytes) as u64),
                                                Deviceptr(wgate_ptr + (p_row * row_bytes) as u64),
                                            )
                                        } else {
                                            self.cuda.copy_dtod(
                                                &Deviceptr(wkv_ptr + (16 * row_bytes) as u64),
                                                &Deviceptr(wkv_ptr + (p_row * row_bytes) as u64),
                                                row_bytes,
                                            )?;
                                            self.cuda.copy_dtod(
                                                &Deviceptr(wkv_ptr + (17 * row_bytes) as u64),
                                                &Deviceptr(wkv_ptr + (row * row_bytes) as u64),
                                                row_bytes,
                                            )?;
                                            if seam_ring.wgate.0 != 0 {
                                                self.cuda.copy_dtod(
                                                    &Deviceptr(wgate_ptr + (16 * row_bytes) as u64),
                                                    &Deviceptr(
                                                        wgate_ptr + (p_row * row_bytes) as u64,
                                                    ),
                                                    row_bytes,
                                                )?;
                                                self.cuda.copy_dtod(
                                                    &Deviceptr(wgate_ptr + (17 * row_bytes) as u64),
                                                    &Deviceptr(
                                                        wgate_ptr + (row * row_bytes) as u64,
                                                    ),
                                                    row_bytes,
                                                )?;
                                            }
                                            (
                                                Deviceptr(wkv_ptr + (16 * row_bytes) as u64),
                                                Deviceptr(wgate_ptr + (16 * row_bytes) as u64),
                                            )
                                        };
                                        let kernel = self
                                            .seam_pool
                                            .ok_or_else(|| Self::refusal("reference_seam"))?;
                                        let pooled =
                                            Deviceptr(self.buffers.workspace.seam_row.device);
                                        let pool =
                                        sparkflash_kernels::pool_group_launch::PoolGroupParams {
                                            kv: kv_in,
                                            score: score_in,
                                            dest: pooled,
                                            ratio: u32::try_from(ratio).unwrap_or(u32::MAX),
                                            head_dim: u32::try_from(hw).unwrap_or(u32::MAX),
                                        };
                                        let spans =
                                            sparkflash_kernels::pool_group_launch::PoolGroupSpans {
                                                kv_bytes: ratio * row_bytes,
                                                score_bytes: ratio * row_bytes,
                                                dest_bytes: row_bytes,
                                            };
                                        sparkflash_kernels::pool_group_launch::launch(
                                            self.cuda, kernel, &pool, &spans,
                                        )?;
                                        pooled
                                    };
                                    let base_comp = (tree.p0 + 1) / ratio;
                                    let tmp_slot = base_comp + 16 + orig;
                                    let rope_pos = (position / ratio) * ratio;
                                    self.seam_write_group_at(
                                        layer, position, unnormed, ratio, owner, tmp_slot, rope_pos,
                                    )?;
                                }
                                Ok(())
                            })();
                            if let Err(e) = res {
                                outcome = Err(e);
                                break 'segs;
                            }
                        } else if !prepared {
                            outcome = self.reference_seam(layer, position);
                            if outcome.is_err() {
                                break 'segs;
                            }
                        }
                        if !batch_idx && prepared {
                            let window = sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW;
                            let window_rows = (position + 1).min(window);
                            // A ratio of zero names the layers that select nothing, which is the
                            // same answer `checked_div` gives: no selected rows.
                            let selected_count = (position + 1)
                                .checked_div(ratio)
                                .map_or(0, |rows| self.index_topk.min(rows));
                            self.attn_window = super::AttentionWindow {
                                window_rows,
                                window_start: position + 1 - window_rows,
                                selected_count,
                            };
                        }
                        if !batch_idx && idx_source && ratio > 0 && (position + 1) / ratio > 0 {
                            let base_comp = (tree.p0 + 1) / ratio;
                            let mut extra_slots: Vec<u32> = Vec::new();
                            for d in 0..=depth.min(15) {
                                if (tree.p0 + d + 1).is_multiple_of(ratio) {
                                    let anc_orig = meta.anc_orig[orig * 16 + d] as usize;
                                    if anc_orig != 0 {
                                        extra_slots.push((base_comp + 16 + anc_orig) as u32);
                                    }
                                }
                            }
                            if !extra_slots.is_empty()
                                && let (Some(owner), Some(seam_ring)) =
                                    (self.owner_index_for(layer), self.seam_ring)
                            {
                                let key_bytes = self.index_head_dim * 4;
                                let key_base = seam_ring.index_keys.0
                                    + (owner * self.max_positions * key_bytes) as u64;
                                for (k, &slot) in extra_slots.iter().enumerate() {
                                    if let Err(e) = self.cuda.copy_dtod(
                                        &Deviceptr(key_base + ((base_comp + k) * key_bytes) as u64),
                                        &Deviceptr(key_base + (slot as usize * key_bytes) as u64),
                                        key_bytes,
                                    ) {
                                        outcome = Err(e);
                                        break 'segs;
                                    }
                                }
                            }
                            outcome = self.ref_select(layer, position);
                            if outcome.is_err() {
                                break 'segs;
                            }
                            if !extra_slots.is_empty() {
                                let mut remap_table = vec![0u32; seg.n * 16];
                                for (k, &slot) in extra_slots.iter().enumerate() {
                                    remap_table[row * 16 + k] = slot;
                                }
                                let remap_bytes: Vec<u8> =
                                    remap_table.iter().flat_map(|s| s.to_le_bytes()).collect();
                                let slot_idx = scratch.remap_cursor.get() % 64;
                                scratch.remap_cursor.set(slot_idx + 1);
                                let off = slot_idx * 1024;
                                if let Err(e) = scratch.remap_buf.write_at(off, &remap_bytes) {
                                    outcome = Err(e);
                                    break 'segs;
                                }
                                if let Err(e) = self.cuda.launch(
                                    tree.k.remap_selected,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    &[
                                        b.selected + (row * selected_stride * 4) as u64,
                                        selected_stride as u64,
                                        tree.row_tab_ptr + (row * 16) as u64,
                                        ratio as u64,
                                        base_comp as u64,
                                        tree.remap_ptr + (off + row * 64) as u64,
                                        self.attn_window.selected_count as u64,
                                    ],
                                ) {
                                    outcome = Err(e);
                                    break 'segs;
                                }
                            }
                        } else if !prepared && !idx_source {
                            outcome = self.ref_select(layer, position);
                            if outcome.is_err() {
                                break 'segs;
                            }
                        }
                    }
                }
                if batch_idx {
                    outcome = self.rows_tree_select_batched(
                        rows, layer, &tree, meta, scratch, seg.row0, seg.n, ratio,
                    );
                    if outcome.is_err() {
                        break 'segs;
                    }
                }
                continue 'segs;
            }
            for row in seg.row0..seg.row0 + seg.n {
                let position = seg.p0 + row - seg.row0;
                self.buffers.residual.normed = span(b.normed + (row * dim * 4) as u64, dim * 4);
                self.buffers.workspace.q_normed =
                    span(b.q_normed + (row * lora * 2) as u64, lora * 2);
                self.buffers.workspace.selected = span(
                    b.selected + (row * selected_stride * 4) as u64,
                    selected_stride * 4,
                );
                if let Some(ring) = self.seam_ring.as_mut() {
                    ring.candidate_mask = Deviceptr(b.masks + (row * rows.mask_bytes) as u64);
                    if prepared {
                        ring.weights_f32 = Deviceptr(b.idx_weights_f32 + (row * heads * 4) as u64);
                        ring.q_index_f32 = Deviceptr(b.idx_q_f32 + (row * index_cols * 4) as u64);
                    }
                }
                self.seam_rows_prepared = prepared;
                outcome = self.reference_seam(layer, position);
                if outcome.is_ok() && !batched {
                    outcome = self.ref_select(layer, position);
                }
                if outcome.is_err() {
                    break 'segs;
                }
            }
            if batched && !together {
                outcome = self.rows_index_select(rows, layer, seg);
                if outcome.is_err() {
                    break;
                }
            }
        }
        if together && outcome.is_ok() {
            outcome = self.rows_index_select_together(rows, layer, &segs);
        }
        self.seam_rows_prepared = false;
        self.seam_groups_done = false;
        self.buffers = saved;
        if let (Some(ring), Some((mask, weights, query))) = (self.seam_ring.as_mut(), saved_scratch)
        {
            ring.candidate_mask = mask;
            ring.weights_f32 = weights;
            ring.q_index_f32 = query;
        }
        outcome
    }

    /// Whether an index-source layer's select runs batched over each segment's rows: the opt
    /// select's row kernels are loaded (not the rank form, not SPARKFLASH_ROWS_SELECT=0), the
    /// indexer geometry is theirs, and every segment's scores and scratch fit.
    fn rows_select_batched(&self, layer: usize, segs: &[super::lanes::Seg]) -> bool {
        let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
        let Some(select) = self.opt_select.as_ref() else {
            return false;
        };
        if ratio == 0
            || select.rows.is_none()
            || !self.is_index_source(layer)
            || self.index_n_heads > 64
            || self.index_head_dim != 128
            || !sparkflash_model::active_profile()
                .diagnostics
                .rows_select
                .unwrap_or(true)
        {
            return false;
        }
        segs.iter().all(|seg| {
            let reach = (seg.p0 + seg.n) / ratio;
            let stride = reach.next_multiple_of(4);
            reach <= select.capacity
                && seg.n * stride <= select.scores_floats
                && seg.n * (reach + reach.div_ceil(4)) <= select.scratch_words
        })
    }

    /// Whether a batched select over several lanes' rows runs as one launch pair through the row
    /// table ([Self::rows_index_select_together]): the table holds the step's rows, the cubin has
    /// the table kernels, the indexer is the 32-head one and every row's scores and scratch fit at
    /// the step's widest stride.
    fn rows_select_together(
        &self,
        rows: &RowsState,
        layer: usize,
        segs: &[super::lanes::Seg],
    ) -> bool {
        let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
        let Some(select) = self.opt_select.as_ref() else {
            return false;
        };
        if ratio == 0
            || select.rows_tab.is_none()
            || self.row_table(rows, segs).is_none()
            || self.index_n_heads != SELECT_SEG_HEADS
            || !sparkflash_model::active_profile()
                .diagnostics
                .select_together
                .unwrap_or(true)
        {
            return false;
        }
        let n: usize = segs.iter().map(|seg| seg.n).sum();
        let reach = segs
            .iter()
            .map(|seg| (seg.p0 + seg.n) / ratio)
            .max()
            .unwrap_or(0);
        n * reach.next_multiple_of(4) <= select.scores_floats
            && n * (reach + reach.div_ceil(4)) <= select.scratch_words
    }

    /// Every segment's index-source select in two launches: opt_select_scores_segs scores the
    /// segments' rows in [select_pieces] (each piece opt_select_scores_seg's launch over its rows,
    /// its keys its own lane's through the row table), then opt_select_rows_tab takes every row's
    /// top-k at its position. The scores rows sit at the step's widest stride; each row's chain
    /// is [Self::rows_index_select]'s.
    fn rows_index_select_together(
        &mut self,
        rows: &RowsState,
        layer: usize,
        segs: &[super::lanes::Seg],
    ) -> Result<(), String> {
        let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
        let reach = segs
            .iter()
            .map(|seg| (seg.p0 + seg.n) / ratio.max(1))
            .max()
            .unwrap_or(0);
        if reach == 0 {
            return Ok(());
        }
        let first = segs.first().ok_or("rows select: no segments")?;
        // The table's lane offsets are from the first segment's lane.
        self.enter_seg(first)?;
        let owner = self
            .owner_index_for(layer)
            .ok_or_else(|| format!("rows select: layer {layer} has no kv-source owner"))?;
        let (Some(ring), Some(select)) = (self.seam_ring, self.opt_select.as_ref()) else {
            return Err(Self::refusal("rows select"));
        };
        let (Some((scores_segs, select_rows)), Some(table)) =
            (select.rows_tab, self.row_table(rows, segs))
        else {
            return Err(Self::refusal("rows select"));
        };
        let (scores_out, select_scratch) = (select.scores_out.0, select.scratch.0);
        let rows_seg = select.rows_seg;
        let b = rows.b;
        let selected_stride = crate::plan::selected_stride();
        let n: usize = segs.iter().map(|seg| seg.n).sum();
        let keys =
            ring.index_keys.0 + (owner * self.max_positions * self.index_head_dim * 4) as u64;
        let stride = reach.next_multiple_of(4);
        let mask_mode = match layer.cmp(&self.candidate_source_layer) {
            std::cmp::Ordering::Less => 0u64,
            std::cmp::Ordering::Equal => 2,
            std::cmp::Ordering::Greater => 1,
        };
        // On the tensor cores each segment scores in its own lane, the first entered again after.
        let mut on_tensor_cores = self.index_mma_served();
        if on_tensor_cores {
            for seg in segs {
                self.enter_seg(seg)?;
                let masks = if mask_mode == 1 {
                    b.masks + (seg.row0 * rows.mask_bytes) as u64
                } else {
                    0
                };
                let scored = self.rows_index_mma(
                    rows,
                    owner,
                    ratio,
                    seg.p0,
                    seg.row0,
                    seg.n,
                    0,
                    scores_out + (seg.row0 * stride * 4) as u64,
                    stride,
                    masks,
                )?;
                if !scored {
                    on_tensor_cores = false;
                    if seg.row0 != first.row0 {
                        return Err(format!(
                            "rows select: lane {} has no packed index keys beside lanes that do",
                            seg.lane
                        ));
                    }
                    break;
                }
            }
            self.enter_seg(first)?;
        }
        let cap = seg_blocks();
        let pieces = select_pieces(segs).count();
        if !on_tensor_cores {
            self.cuda.launch(
                scores_segs,
                (
                    reach.div_ceil(SELECT_SEG_TILE).min(cap) as u32,
                    pieces as u32,
                    1,
                ),
                ((64 * SELECT_SEG_ROWS) as u32, 1, 1),
                &[
                    b.idx_q_f32,
                    keys,
                    b.idx_weights_f32,
                    scores_out,
                    if mask_mode == 1 { b.masks } else { 0 },
                    table,
                    table + (R_MAX * 16) as u64,
                    ratio as u64,
                    stride as u64,
                    (rows.mask_bytes / 4) as u64,
                ],
            )?;
        }
        let segmented = self.select_segments(
            rows_seg,
            n,
            reach,
            mask_mode,
            [
                scores_out,
                table,
                b.selected,
                if mask_mode == 1 { b.masks } else { 0 },
                select_scratch,
                0,
                ratio as u64,
                self.index_topk as u64,
                mask_mode,
                stride as u64,
                selected_stride as u64,
                (rows.mask_bytes / 4) as u64,
                (reach + reach.div_ceil(4)) as u64,
            ],
        )?;
        if !segmented {
            self.cuda.launch(
                select_rows,
                (n as u32, 1, 1),
                (1024, 1, 1),
                &[
                    scores_out,
                    table,
                    b.selected,
                    if mask_mode == 1 { b.masks } else { 0 },
                    if mask_mode == 2 { b.masks } else { 0 },
                    select_scratch,
                    n as u64,
                    0,
                    ratio as u64,
                    self.index_topk as u64,
                    mask_mode,
                    self.candidate_topk_blocks as u64,
                    self.candidate_block_size as u64,
                    stride as u64,
                    selected_stride as u64,
                    (rows.mask_bytes / 4) as u64,
                    (reach + reach.div_ceil(4)) as u64,
                ],
            )?;
        }
        if let Some(last) = segs.last() {
            self.attn_window.selected_count = self.index_topk.min((last.p0 + last.n) / ratio);
        }
        Ok(())
    }

    /// Whether the lanes lay out packed index keys: the tensor-core index scorer is loaded.
    pub(super) fn index_mma_served(&self) -> bool {
        self.opt_select
            .as_ref()
            .is_some_and(|select| select.index_mma.is_some())
    }

    /// Scores step rows `row0..row0 + n` (positions `p0..`, row y reaching `(p0 + y + 1) / ratio`
    /// keys, or `cap` when it is nonzero) against owner `owner`'s index keys in the selected lane on
    /// the tensor cores ([IndexMma]), into `scores` (`stride` f32 a row; `masks` the rows'
    /// consumed candidate masks, or 0): opt_select_scores_seg's scores for every key it would
    /// score. First packs the keys below the rows' reach the lane's copy lacks, then the rows'
    /// queries. `false`, with nothing launched, when the run has no scorer or the selected state
    /// no packed keys: the caller scores with the scalar kernels.
    #[allow(clippy::too_many_arguments)]
    fn rows_index_mma(
        &mut self,
        rows: &RowsState,
        owner: usize,
        ratio: usize,
        p0: usize,
        row0: usize,
        n: usize,
        cap: usize,
        scores: u64,
        stride: usize,
        masks: u64,
    ) -> Result<bool, String> {
        let Some(ring) = self.seam_ring else {
            return Ok(false);
        };
        let packed_bytes = self
            .lanes
            .as_ref()
            .map_or(0, |lanes| lanes.index_packed_bytes());
        let Some(mma) = self
            .opt_select
            .as_ref()
            .and_then(|select| select.index_mma.as_ref())
        else {
            return Ok(false);
        };
        if packed_bytes == 0 || ring.index_codes.0 == 0 || ratio == 0 || n == 0 {
            return Ok(false);
        }
        let reach = if cap > 0 { cap } else { (p0 + n) / ratio };
        if reach == 0 {
            return Ok(true);
        }
        let b = rows.b;
        let (heads, dim) = (INDEX_MMA_HEADS, INDEX_MMA_DIM);
        let keys = ring.index_keys.0 + (owner * self.max_positions * dim * 4) as u64;
        let codes = ring.index_codes.0 + (owner * packed_bytes) as u64;
        let key_scales = ring.index_scales.0 + (owner * packed_bytes / 16) as u64;
        let packed =
            self.index_packed.get(owner).copied().ok_or_else(|| {
                format!("rows select: owner {owner} has no packed index keys' count")
            })?;
        // The keys the copy lacks: every forward starts at or above `packed`, so the keys below
        // it are the f32 keys as they stand.
        let have = packed / ratio;
        if have < reach {
            let blocks = (reach - have) * dim / 32;
            self.cuda.launch(
                mma.pack,
                (blocks.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                &[
                    keys + (have * dim * 4) as u64,
                    codes + (have * dim / 2) as u64,
                    key_scales + (have * dim / 32) as u64,
                    blocks as u64,
                    3,
                ],
            )?;
        }
        let q_blocks = n * heads * dim / 32;
        let q_codes = mma.q_codes.0 + (row0 * heads * dim / 2) as u64;
        let q_scales = mma.q_scales.0 + (row0 * heads * dim / 32) as u64;
        self.cuda.launch(
            mma.pack,
            (q_blocks.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            &[
                b.idx_q_f32 + (row0 * heads * dim * 4) as u64,
                q_codes,
                q_scales,
                q_blocks as u64,
                2,
            ],
        )?;
        let tiles = reach.div_ceil(128);
        let row_blocks = n.div_ceil(INDEX_MMA_ROWS);
        let per_block = tiles
            .div_ceil((INDEX_MMA_BLOCKS / row_blocks).max(1))
            .max(1);
        self.cuda.launch(
            mma.score,
            (row_blocks as u32, tiles.div_ceil(per_block) as u32, 1),
            (256, 1, 1),
            &[
                q_codes,
                q_scales,
                codes,
                key_scales,
                b.idx_weights_f32 + (row0 * heads * 4) as u64,
                scores,
                n as u64,
                p0 as u64,
                ratio as u64,
                stride as u64,
                per_block as u64,
                masks,
                (rows.mask_bytes / 4) as u64,
                b.idx_q_f32 + (row0 * heads * dim * 4) as u64,
                keys,
                cap as u64,
                if mma.check.is_some() {
                    mma.fallbacks.0
                } else {
                    0
                },
            ],
        )?;
        if let Some(check) = mma.check {
            let scores_seg = self
                .opt_select
                .as_ref()
                .and_then(|select| select.rows)
                .map(|(_, _, scores_seg)| scores_seg)
                .ok_or("diagnostics.index_mma_check: no scalar scorer to check against")?;
            let mut off = 0;
            while off < n {
                let chunk = (n - off).min(SELECT_SEG_ROWS);
                let (chunk_p0, chunk_ratio) = if cap > 0 {
                    (cap * 16, 16)
                } else {
                    (p0 + off, ratio)
                };
                self.cuda.launch(
                    scores_seg,
                    (
                        reach.div_ceil(SELECT_SEG_TILE).min(seg_blocks()) as u32,
                        1,
                        1,
                    ),
                    ((64 * chunk * (4 / chunk).max(1)) as u32, 1, 1),
                    &[
                        b.idx_q_f32 + ((row0 + off) * heads * dim * 4) as u64,
                        keys,
                        b.idx_weights_f32 + ((row0 + off) * heads * 4) as u64,
                        check.0 + (off * stride * 4) as u64,
                        if masks != 0 {
                            masks + (off * rows.mask_bytes) as u64
                        } else {
                            0
                        },
                        chunk_p0 as u64,
                        chunk_ratio as u64,
                        stride as u64,
                        (rows.mask_bytes / 4) as u64,
                        chunk as u64,
                    ],
                )?;
                off += chunk;
            }
            self.cuda.synchronize()?;
            let read = |at: u64, bytes: usize| -> Result<Vec<u8>, String> {
                let mut host = vec![0u8; bytes];
                self.cuda.copy_dtoh(&mut host, &Deviceptr(at))?;
                Ok(host)
            };
            let got = read(scores, n * stride * 4)?;
            let want = read(check.0, n * stride * 4)?;
            let mask_words = if masks != 0 {
                read(masks, n * rows.mask_bytes)?
            } else {
                Vec::new()
            };
            let fallbacks =
                u32::from_le_bytes(read(mma.fallbacks.0, 4)?[..4].try_into().unwrap_or([0; 4]));
            self.cuda.memset_d8_async(mma.fallbacks, 0, 4)?;
            let word = |bytes: &[u8], at: usize| {
                u32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap_or([0; 4]))
            };
            let (mut compared, mut differ) = (0u64, 0u64);
            for y in 0..n {
                let reach_y = if cap > 0 { cap } else { (p0 + y + 1) / ratio };
                for key in 0..reach_y {
                    if masks != 0 {
                        let at = y * rows.mask_bytes / 4 + key / 32;
                        if (word(&mask_words, at) >> (key % 32)) & 1 == 0 {
                            continue;
                        }
                    }
                    compared += 1;
                    let (g, w) = (word(&got, y * stride + key), word(&want, y * stride + key));
                    if g != w {
                        differ += 1;
                        if differ <= 4 {
                            eprintln!(
                                "index_mma_check: owner {owner} row {} key {key} of {reach_y}: \
                                 tensor cores {} scalar {}",
                                row0 + y,
                                f32::from_bits(g),
                                f32::from_bits(w)
                            );
                        }
                    }
                }
            }
            let (c, d, f, selects) = mma.tally.get();
            let tally = (
                c + compared,
                d + differ,
                f + u64::from(fallbacks),
                selects + 1,
            );
            mma.tally.set(tally);
            if differ > 0 || tally.3.is_multiple_of(2000) {
                eprintln!(
                    "index_mma_check: {} selects, {} scores compared, {} differ, {} keys past the \
                     certificate",
                    tally.3, tally.0, tally.1, tally.2
                );
            }
        }
        if have < reach {
            self.index_packed[owner] = reach * ratio;
        }
        Ok(true)
    }

    /// One segment's index-source select, batched: opt_select_scores_rows scores every row's
    /// reachable compressed positions, then opt_select_rows takes each row's top-k into its
    /// selected list as expanded store rows (what ref_select's select and fill write) and writes
    /// or reads its candidate mask. Every row's chain is the M = 1 select's.
    fn rows_index_select(
        &mut self,
        rows: &RowsState,
        layer: usize,
        seg: &super::lanes::Seg,
    ) -> Result<(), String> {
        let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
        let reach = (seg.p0 + seg.n) / ratio.max(1);
        if reach == 0 {
            return Ok(());
        }
        let owner = self
            .owner_index_for(layer)
            .ok_or_else(|| format!("rows select: layer {layer} has no kv-source owner"))?;
        let (Some(ring), Some(select)) = (self.seam_ring, self.opt_select.as_ref()) else {
            return Err(Self::refusal("rows select"));
        };
        let Some((scores_rows, select_rows, scores_seg)) = select.rows else {
            return Err(Self::refusal("rows select"));
        };
        let (scores_out, select_scratch) = (select.scores_out.0, select.scratch.0);
        let rows_seg = select.rows_seg;
        let b = rows.b;
        let selected_stride = crate::plan::selected_stride();
        let heads = self.index_n_heads;
        let index_cols = heads * self.index_head_dim;
        let row0 = seg.row0;
        let keys =
            ring.index_keys.0 + (owner * self.max_positions * self.index_head_dim * 4) as u64;
        let stride = reach.next_multiple_of(4);
        let mask_mode = match layer.cmp(&self.candidate_source_layer) {
            std::cmp::Ordering::Less => 0u64,
            std::cmp::Ordering::Equal => 2,
            std::cmp::Ordering::Greater => 1,
        };
        let masks = b.masks + (row0 * rows.mask_bytes) as u64;
        let on_tensor_cores = self.rows_index_mma(
            rows,
            owner,
            ratio,
            seg.p0,
            row0,
            seg.n,
            0,
            scores_out,
            stride,
            if mask_mode == 1 { masks } else { 0 },
        )?;
        if on_tensor_cores {
            // Scored on the tensor cores.
        } else if heads == SELECT_SEG_HEADS && seg.n <= SELECT_SEG_ROWS {
            // The segment's rows share each key tile; a consumed mask skips what no row needs.
            let tiles = reach.div_ceil(SELECT_SEG_TILE);
            let cap = seg_blocks();
            let slices = (4 / seg.n).max(1);
            self.cuda.launch(
                scores_seg,
                (tiles.min(cap) as u32, 1, 1),
                ((64 * seg.n * slices) as u32, 1, 1),
                &[
                    b.idx_q_f32 + (row0 * index_cols * 4) as u64,
                    keys,
                    b.idx_weights_f32 + (row0 * heads * 4) as u64,
                    scores_out,
                    if mask_mode == 1 { masks } else { 0 },
                    seg.p0 as u64,
                    ratio as u64,
                    stride as u64,
                    (rows.mask_bytes / 4) as u64,
                    seg.n as u64,
                ],
            )?;
        } else {
            let tiles = reach.div_ceil(SELECT_SCORE_TILE);
            let blocks = tiles.min((select_score_blocks() / seg.n).max(1));
            self.cuda.launch(
                scores_rows,
                (blocks as u32, seg.n as u32, 1),
                (256, 1, 1),
                &[
                    b.idx_q_f32 + (row0 * index_cols * 4) as u64,
                    keys,
                    b.idx_weights_f32 + (row0 * heads * 4) as u64,
                    scores_out,
                    seg.p0 as u64,
                    ratio as u64,
                    stride as u64,
                    heads as u64,
                ],
            )?;
        }
        let segmented = self.select_segments(
            rows_seg,
            seg.n,
            reach,
            mask_mode,
            [
                scores_out,
                0,
                b.selected + (row0 * selected_stride * 4) as u64,
                if mask_mode == 1 { masks } else { 0 },
                select_scratch,
                seg.p0 as u64,
                ratio as u64,
                self.index_topk as u64,
                mask_mode,
                stride as u64,
                selected_stride as u64,
                (rows.mask_bytes / 4) as u64,
                (reach + reach.div_ceil(4)) as u64,
            ],
        )?;
        if !segmented {
            self.cuda.launch(
                select_rows,
                (seg.n as u32, 1, 1),
                (1024, 1, 1),
                &[
                    scores_out,
                    b.selected + (row0 * selected_stride * 4) as u64,
                    if mask_mode == 1 { masks } else { 0 },
                    if mask_mode == 2 { masks } else { 0 },
                    select_scratch,
                    seg.n as u64,
                    seg.p0 as u64,
                    ratio as u64,
                    self.index_topk as u64,
                    mask_mode,
                    self.candidate_topk_blocks as u64,
                    self.candidate_block_size as u64,
                    stride as u64,
                    selected_stride as u64,
                    (rows.mask_bytes / 4) as u64,
                    (reach + reach.div_ceil(4)) as u64,
                ],
            )?;
        }
        self.attn_window.selected_count = self.index_topk.min((seg.p0 + seg.n) / ratio);
        Ok(())
    }

    /// The rows select through opt_select_rows_seg and opt_select_rows_merge (decode-math
    /// Proposal 5, diagnostics.select_segments): `rows` rows reaching at most `reach` compressed
    /// positions, `words` the two kernels' arguments. False, launching nothing, when the switch is
    /// off, no row reaches past three segments (below that the whole-row select is as fast:
    /// scripts/probes/gb10-select-segments.cu), or this is the candidate-source layer (mask_mode 2,
    /// whose candidate mask the whole-row select builds).
    ///
    /// # Errors
    /// Refuses a top-k wider than a segment or a scratch row too small for the candidates.
    fn select_segments(
        &self,
        kernels: Option<(Kernel, Kernel)>,
        rows: usize,
        reach: usize,
        mask_mode: u64,
        words: [u64; 13],
    ) -> Result<bool, String> {
        // kernels/opt_select_sm121.cu's SEL_SEG: one CTA's score table, the select window.
        const SEGMENT: usize = sparkflash_kernels::ref_select_launch::MAX_POSITIONS;
        let Some((seg, merge)) = kernels else {
            return Ok(false);
        };
        if mask_mode == 2 || reach <= 3 * SEGMENT || rows == 0 {
            return Ok(false);
        }
        let segments = reach.div_ceil(SEGMENT);
        let scratch_words = words[12] as usize;
        if self.index_topk > SEGMENT || 2 * segments * self.index_topk > scratch_words {
            return Err(format!(
                "diagnostics.select_segments: top-k {} over {segments} segments needs {} scratch \
                 words a row, {scratch_words} there",
                self.index_topk,
                2 * segments * self.index_topk
            ));
        }
        self.cuda
            .launch(seg, (segments as u32, rows as u32, 1), (1024, 1, 1), &words)?;
        self.cuda
            .launch(merge, (rows as u32, 1, 1), (1024, 1, 1), &words)?;
        Ok(true)
    }

    /// Batched index-source select across all active D1 tree rows in `seg.row0..seg.row0+n`:
    /// scores `[0..base_comp)` via `opt_select_scores_seg`, scores `[base_comp..reach(r))` via
    /// `opt_rows_tree_idx_extra`, selects top-k via `opt_select_rows_tab`, and remaps extra
    /// compressed slots via `opt_rows_tree_remap_selected`.
    #[allow(clippy::too_many_arguments)]
    fn rows_tree_select_batched(
        &mut self,
        rows: &RowsState,
        layer: usize,
        tree: &ActiveTree,
        meta: &TreeMeta,
        scratch: &TreeScratch,
        row0: usize,
        n: usize,
        ratio: usize,
    ) -> Result<(), String> {
        let max_depth = meta.depths[row0..row0 + n]
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let max_pos = tree.p0 + max_depth;
        let max_reach = (max_pos + 1) / ratio;
        let window = sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW;
        let window_rows = (max_pos + 1).min(window);
        if max_reach == 0 {
            self.attn_window = super::AttentionWindow {
                window_rows,
                window_start: max_pos + 1 - window_rows,
                selected_count: 0,
            };
            return Ok(());
        }
        let owner = self
            .owner_index_for(layer)
            .ok_or_else(|| format!("rows tree select: layer {layer} has no kv-source owner"))?;
        let (Some(ring), Some(select)) = (self.seam_ring, self.opt_select.as_ref()) else {
            return Err(Self::refusal("rows select"));
        };
        let (Some((_, _, scores_seg)), Some((_, select_rows))) = (select.rows, select.rows_tab)
        else {
            return Err(Self::refusal("rows select"));
        };
        let (scores_out, select_scratch) = (select.scores_out.0, select.scratch.0);
        let b = rows.b;
        let selected_stride = crate::plan::selected_stride();
        let heads = self.index_n_heads;
        let head_dim = self.index_head_dim;
        let index_cols = heads * head_dim;
        let keys = ring.index_keys.0 + (owner * self.max_positions * head_dim * 4) as u64;
        let stride = max_reach.next_multiple_of(4);
        let mask_mode = match layer.cmp(&self.candidate_source_layer) {
            std::cmp::Ordering::Less => 0u64,
            std::cmp::Ordering::Equal => 2,
            std::cmp::Ordering::Greater => 1,
        };
        let base_comp = (tree.p0 + 1) / ratio;
        let on_tensor_cores = base_comp > 0
            && self.rows_index_mma(
                rows,
                owner,
                ratio,
                tree.p0,
                row0,
                n,
                base_comp,
                scores_out,
                stride,
                if mask_mode == 1 {
                    b.masks + (row0 * rows.mask_bytes) as u64
                } else {
                    0
                },
            )?;
        if base_comp > 0 && !on_tensor_cores {
            let tiles = base_comp.div_ceil(SELECT_SEG_TILE);
            let cap = seg_blocks();
            let fake_p0 = (base_comp * 16) as u64;
            let mut chunk_start = row0;
            while chunk_start < row0 + n {
                let chunk_n = (row0 + n - chunk_start).min(SELECT_SEG_ROWS);
                let slices = (4 / chunk_n).max(1);
                let masks = b.masks + (chunk_start * rows.mask_bytes) as u64;
                self.cuda.launch(
                    scores_seg,
                    (tiles.min(cap) as u32, 1, 1),
                    ((64 * chunk_n * slices) as u32, 1, 1),
                    &[
                        b.idx_q_f32 + (chunk_start * index_cols * 4) as u64,
                        keys,
                        b.idx_weights_f32 + (chunk_start * heads * 4) as u64,
                        scores_out + ((chunk_start - row0) * stride * 4) as u64,
                        if mask_mode == 1 { masks } else { 0 },
                        fake_p0,
                        16,
                        stride as u64,
                        (rows.mask_bytes / 4) as u64,
                        chunk_n as u64,
                    ],
                )?;
                chunk_start += chunk_n;
            }
        }
        let mut has_extra = false;
        let mut extra_table = vec![0u32; n * 16];
        for r in 0..n {
            let abs_r = row0 + r;
            let orig = meta.orig_node[abs_r];
            let depth = meta.depths[abs_r];
            let mut k = 0usize;
            for d in 0..=depth.min(15) {
                if (tree.p0 + d + 1).is_multiple_of(ratio) {
                    let anc_orig = meta.anc_orig[orig * 16 + d] as usize;
                    if anc_orig != 0 {
                        extra_table[r * 16 + k] = (base_comp + 16 + anc_orig) as u32;
                        k += 1;
                        has_extra = true;
                    }
                }
            }
        }
        let mut extra_dev = 0u64;
        if has_extra {
            let table_bytes: Vec<u8> = extra_table.iter().flat_map(|s| s.to_le_bytes()).collect();
            let slot_idx = scratch.remap_cursor.get() % 64;
            scratch.remap_cursor.set(slot_idx + 1);
            let off = slot_idx * 1024;
            scratch.remap_buf.write_at(off, &table_bytes)?;
            extra_dev = tree.remap_ptr + off as u64;
            self.cuda.launch(
                tree.k.idx_extra,
                (n as u32, 1, 1),
                (256, 1, 1),
                &[
                    b.idx_q_f32 + (row0 * index_cols * 4) as u64,
                    keys,
                    b.idx_weights_f32 + (row0 * heads * 4) as u64,
                    scores_out,
                    tree.row_tab_ptr + (row0 * 16) as u64,
                    extra_dev,
                    ratio as u64,
                    base_comp as u64,
                    stride as u64,
                    heads as u64,
                    head_dim as u64,
                ],
            )?;
        }
        let masks = b.masks + (row0 * rows.mask_bytes) as u64;
        self.cuda.launch(
            select_rows,
            (n as u32, 1, 1),
            (1024, 1, 1),
            &[
                scores_out,
                tree.row_tab_ptr + (row0 * 16) as u64,
                b.selected + (row0 * selected_stride * 4) as u64,
                if mask_mode == 1 { masks } else { 0 },
                if mask_mode == 2 { masks } else { 0 },
                select_scratch,
                n as u64,
                0,
                ratio as u64,
                self.index_topk as u64,
                mask_mode,
                self.candidate_topk_blocks as u64,
                self.candidate_block_size as u64,
                stride as u64,
                selected_stride as u64,
                (rows.mask_bytes / 4) as u64,
                (max_reach + max_reach.div_ceil(4)) as u64,
            ],
        )?;
        let keep_max = self.index_topk.min(max_reach);
        if has_extra {
            self.cuda.launch(
                tree.k.remap_selected,
                (n as u32, 1, 1),
                (256, 1, 1),
                &[
                    b.selected + (row0 * selected_stride * 4) as u64,
                    selected_stride as u64,
                    tree.row_tab_ptr + (row0 * 16) as u64,
                    ratio as u64,
                    base_comp as u64,
                    extra_dev,
                    keep_max as u64,
                ],
            )?;
        }
        self.attn_window = super::AttentionWindow {
            window_rows,
            window_start: max_pos + 1 - window_rows,
            selected_count: keep_max,
        };
        Ok(())
    }

    /// The row-local GEMVs of the compressor seam (wkv, wgate into the rows' ring slots) and of the
    /// indexer select (weights_proj and its scale; wq_b on the rows' q codes, rope, the FP4 round
    /// trip), each over all `n` rows at once with every row's chain the M = 1 kernel's. The pool,
    /// key and selection stages stay per row in reference_seam / ref_select, which skip these while
    /// [DeviceLayer::seam_rows_prepared] is set. False when the layer has none, or when a later
    /// row's ring slot would overwrite a group an earlier row still pools.
    fn rows_seam_prepare(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
        idx_query_ready: bool,
    ) -> Result<bool, String> {
        use sparkflash_kernels::hostw_gemv_launch::Mode;
        let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
        let (Some(staged), Some(ring)) = (self.seam_staged, self.seam_ring) else {
            return Ok(false);
        };
        let segs = self.step_segs(p0, n);
        let kv_source = self.is_kv_source(layer);
        let index = self.is_index_source(layer)
            && segs.iter().any(|seg| (seg.p0 + seg.n) / ratio.max(1) > 0);
        if ratio == 0
            || (!kv_source && !index)
            || segs.iter().any(|seg| seg.n + ratio > ring.rows + 1)
            || !sparkflash_model::active_profile()
                .diagnostics
                .rows_indexer
                .unwrap_or(true)
        {
            return Ok(false);
        }
        let b = rows.b;
        let dim = self.dim;
        let cuda = self.cuda;
        let hostw = |mode: Mode, a: u64, w: Deviceptr, out: u64, cols: usize, count: usize| {
            let kernel = match mode {
                Mode::Bf16Weight => rows.kernels.hostw[0],
                Mode::Bf16WeightF32Stores => rows.kernels.hostw[1],
                Mode::F32WeightF32Stores => rows.kernels.hostw[2],
            };
            cuda.launch(
                kernel,
                ((cols / 32) as u32, count as u32, 1),
                (32, 1, 1),
                &[
                    a,
                    w.0,
                    out,
                    cols as u64,
                    dim as u64,
                    dim as u64,
                    cols as u64,
                ],
            )
        };
        if kv_source {
            let owner = self
                .owner_index_for(layer)
                .ok_or("rows seam: the layer has no kv-source owner")?;
            let (wkv, wkv_mode) = staged.wkv.ok_or("rows seam: no staged compressor wkv")?;
            let row_bytes = ring.head_dim * 4;
            let owner_base = owner * ring.rows * row_bytes;
            let mut projections = vec![(wkv, wkv_mode)];
            projections.extend(staged.wgate);
            let ring_kernel = |mode: Mode| match (rows.kernels.hostw_ring, mode) {
                (Some(kernels), Mode::Bf16WeightF32Stores) => Some(kernels[0]),
                (Some(kernels), Mode::F32WeightF32Stores) => Some(kernels[1]),
                _ => None,
            };
            let table = self.row_table(rows, &segs);
            let use_mr = rows_hostw_mr_enabled()
                && projections
                    .iter()
                    .all(|&(_, mode)| matches!(mode, Mode::Bf16WeightF32Stores));
            if let Some(tree) = rows.active_tree.get()
                && segs.len() == 1
            {
                let hw = ring.head_dim;
                let tree_off = owner * 18 * hw * 4;
                let tree_wkv = tree.seam_wkv + tree_off as u64;
                let tree_wgate = tree.seam_wgate + tree_off as u64;
                if let (true, Some(mr)) = (use_mr && hw.is_multiple_of(32), rows.kernels.hostw_mr) {
                    let (w1, out1, projs) = match staged.wgate {
                        Some((wg, _)) => (wg.0, tree_wgate, 2u32),
                        None => (0u64, 0u64, 1u32),
                    };
                    cuda.launch(
                        mr,
                        (((hw / 32) as u32) * projs, 1, 1),
                        (32, 1, 1),
                        &[
                            b.normed, wkv.0, w1, tree_wkv, out1, hw as u64, dim as u64, dim as u64,
                            n as u64, 0, 0, 0,
                        ],
                    )?;
                } else {
                    for (&(weight, mode), out) in projections.iter().zip([tree_wkv, tree_wgate]) {
                        hostw(mode, b.normed, weight, out, hw, n)?;
                    }
                }
            } else {
                let together = (table.is_some() || segs.len() == 1)
                    && projections
                        .iter()
                        .all(|&(_, mode)| ring_kernel(mode).is_some());
                if let (Some(first), true) = (segs.first(), together) {
                    // Every lane's rows in one launch a projection: row y writes the ring row of its
                    // position in its own lane's ring (the row table's offset from the first lane's).
                    self.enter_seg(first)?;
                    let ring = self.seam_ring.ok_or("rows seam: no compressor ring")?;
                    if let (true, Some(mr)) = (
                        use_mr && ring.head_dim.is_multiple_of(32),
                        rows.kernels.hostw_mr,
                    ) {
                        let (w1, out1, projs) = match staged.wgate {
                            Some((wg, _)) => (wg.0, ring.wgate.0 + owner_base as u64, 2u32),
                            None => (0u64, 0u64, 1u32),
                        };
                        cuda.launch(
                            mr,
                            (((ring.head_dim / 32) as u32) * projs, 1, 1),
                            (32, 1, 1),
                            &[
                                b.normed,
                                wkv.0,
                                w1,
                                ring.wkv.0 + owner_base as u64,
                                out1,
                                ring.head_dim as u64,
                                dim as u64,
                                dim as u64,
                                n as u64,
                                table.unwrap_or(0),
                                first.p0 as u64,
                                ring.rows as u64,
                            ],
                        )?;
                    } else {
                        for (&(weight, mode), base) in
                            projections.iter().zip([ring.wkv.0, ring.wgate.0])
                        {
                            let kernel =
                                ring_kernel(mode).ok_or("rows seam: no ring projection")?;
                            cuda.launch(
                                kernel,
                                ((ring.head_dim / 32) as u32, n as u32, 1),
                                (32, 1, 1),
                                &[
                                    b.normed,
                                    weight.0,
                                    base + owner_base as u64,
                                    ring.head_dim as u64,
                                    dim as u64,
                                    dim as u64,
                                    table.unwrap_or(0),
                                    first.p0 as u64,
                                    ring.rows as u64,
                                ],
                            )?;
                        }
                    }
                } else {
                    // Otherwise each sequence's rows land in its own lane's compressor ring.
                    for seg in &segs {
                        self.enter_seg(seg)?;
                        let ring = self.seam_ring.ok_or("rows seam: no compressor ring")?;
                        let mut row = 0;
                        while row < seg.n {
                            let slot = (seg.p0 + row) % ring.rows;
                            let run = (ring.rows - slot).min(seg.n - row);
                            let a = b.normed + ((seg.row0 + row) * dim * 4) as u64;
                            let at = (owner_base + slot * row_bytes) as u64;
                            hostw(wkv_mode, a, wkv, ring.wkv.0 + at, ring.head_dim, run)?;
                            if let Some((wgate, wgate_mode)) = staged.wgate {
                                hostw(wgate_mode, a, wgate, ring.wgate.0 + at, ring.head_dim, run)?;
                            }
                            row += run;
                        }
                    }
                }
            }
        }
        if index {
            let refusal = || format!("rows seam: layer {layer} has no staged indexer");
            let weights_proj = staged.weights_proj.ok_or_else(refusal)?;
            let (wq_b, wq_b_scales) = staged.indexer_wq_b.ok_or_else(refusal)?;
            let scale_weights = self.seam_scale_weights.ok_or_else(refusal)?;
            let fp4_round_trip = self.seam_fp4_round_trip.ok_or_else(refusal)?;
            let (heads, head_dim) = (self.index_n_heads, self.index_head_dim);
            let index_cols = heads * head_dim;
            let factor = ((head_dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32;
            if let (true, Some(wk)) = (
                rows_hostw_weights_mr_enabled() && heads == 32 && n <= 64,
                rows.kernels.hostw_weights_f32,
            ) {
                cuda.launch(
                    wk,
                    (n as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        b.normed,
                        weights_proj.0,
                        b.idx_weights_f32,
                        dim as u64,
                        dim as u64,
                        n as u64,
                        u64::from(factor.to_bits()),
                    ],
                )?;
            } else {
                hostw(
                    Mode::Bf16Weight,
                    b.normed,
                    weights_proj,
                    b.idx_weights_bf16,
                    heads,
                    n,
                )?;
                sparkflash_kernels::pool_group_launch::launch_scale_index_weights(
                    cuda,
                    scale_weights,
                    Deviceptr(b.idx_weights_bf16),
                    Deviceptr(b.idx_weights_f32),
                    factor,
                    (n * heads) as u32,
                )?;
            }
            // ref_select quantises q_normed exactly as rows_query_kv already did into q_codes.
            let lora = rows.lora_cols;
            if let Some(route) = self.layer_dense(layer).indexer {
                self.index_query_dense(
                    route,
                    wq_b,
                    wq_b_scales,
                    b.q_normed,
                    b.idx_query,
                    index_cols,
                    lora,
                    n,
                )?;
            } else if !idx_query_ready {
                launch_opt_rows(
                    cuda,
                    OptKind::Fp8aBf16o,
                    &OptArgs {
                        a: b.q_codes,
                        a_scales: b.q_scales,
                        w: wq_b.0,
                        ws: wq_b_scales.0,
                        out: b.idx_query,
                        cols: index_cols as u32,
                        inner: lora as u32,
                        tokens: n as u32,
                        a_tok_stride: lora as u64,
                        out_tok_stride: index_cols as u64,
                        groups: 1,
                        a_grp_stride: 0,
                        w_grp_stride: 0,
                        s_grp_stride: 0,
                        out_grp_stride: 0,
                        k_stride_blocks: 0,
                    },
                    R_MAX,
                )
                .map_err(|error| format!("rows indexer wq_b: {error}"))?;
            }
            // The query rope of every row at once (per segment without the row table): the opt
            // rope's arithmetic is rope_rotate_rows_bf16's forward rotation.
            let pairs = self.rope_pairs as usize;
            let table_bytes = self.max_positions * pairs * 4;
            let tables = self.buffers.workspace.rope_tables_compressed.device;
            let (_, rope) = self
                .opt_rope
                .ok_or("rows seam: the opt rope is not loaded")?;
            let table = self.row_table(rows, &segs);
            for seg in Self::row_units(&segs, table) {
                let pair_bytes = match table {
                    Some(_) => 0,
                    None => (pairs * 4 * seg.p0) as u64,
                };
                cuda.launch(
                    rope,
                    (heads as u32, seg.n as u32, 1),
                    (32, 1, 1),
                    &[
                        b.idx_query + (seg.row0 * index_cols * 2) as u64,
                        tables + pair_bytes,
                        tables + table_bytes as u64 + pair_bytes,
                        head_dim as u64,
                        u64::from(self.rope_head_dim),
                        heads as u64,
                        pairs as u64,
                        table.unwrap_or(0),
                    ],
                )?;
            }
            sparkflash_kernels::pool_group_launch::launch_fp4_round_trip(
                cuda,
                fp4_round_trip,
                Deviceptr(b.idx_query),
                Deviceptr(b.idx_q_f32),
                (n * index_cols / 32) as u32,
            )?;
        }
        Ok(true)
    }

    /// The compressor groups the step's rows complete, every lane's at once: reference_seam's
    /// per-group chain (the pool of the group's ring rows, the latent's narrow and norm, the index
    /// key's projection, norm, rope and FP4 round trip into the lane's keys, then the latent's rope,
    /// widen and append to the lane's compressed store) with each stage in one launch over the
    /// groups, each group's arithmetic the single-group launch's. Runs after rows_seam_prepare wrote
    /// every row's wkv / wgate; false when it cannot (the rows then take the per-row chain).
    fn rows_groups(
        &mut self,
        rows: &RowsState,
        layer: usize,
        segs: &[super::lanes::Seg],
    ) -> Result<bool, String> {
        use sparkflash_kernels::engram_convert_launch::{
            self as convert, EngramConvertParams, EngramConvertSpans,
        };
        let ratio = self.compress_ratio.get(layer).copied().unwrap_or(0);
        let (Some(k), Some(first)) = (rows.kernels.groups, segs.first()) else {
            return Ok(false);
        };
        let use_fused = k.fused.is_some() && rows_group_fused_enabled();
        if ratio == 0 || (ratio < 2 && !use_fused) || !self.is_kv_source(layer) {
            return Ok(false);
        }
        let (tab, g0) = match segs {
            [seg] => (0, seg.p0 / ratio),
            _ if ratio == 1 => match self.row_table(rows, segs) {
                Some(tab) => (tab, 0),
                None => return Ok(false),
            },
            _ => match self.group_table(rows, segs, ratio) {
                Some(tab) => (tab, 0),
                None => return Ok(false),
            },
        };
        let (Some(staged), Some(narrow), Some(norm), Some(widen), Some((_, rope))) = (
            self.seam_staged,
            self.seam_narrow,
            self.seam_norm,
            self.seam_widen,
            self.opt_rope,
        ) else {
            return Ok(false);
        };
        let (Some((norm_weight, norm_bytes)), Some(wk), Some((k_norm, _))) =
            (staged.compressor_norm, staged.index_wk, staged.index_k_norm)
        else {
            return Ok(false);
        };
        let groups: usize = segs
            .iter()
            .map(|seg| (seg.p0 + seg.n) / ratio - seg.p0 / ratio)
            .sum();
        if groups == 0 {
            return Ok(true);
        }
        let owner = self
            .owner_index_for(layer)
            .ok_or("rows groups: the layer has no kv-source owner")?;
        self.enter_seg(first)?;
        let ring = self.seam_ring.ok_or("rows groups: no compressor ring")?;
        let hd = ring.head_dim;
        let index_dim = self.index_head_dim;
        // The append's row is 512 wide, and a group never wraps the ring.
        if hd != self.head_width as usize
            || hd != 512
            || norm_bytes != hd * 2
            || !ring.rows.is_multiple_of(ratio)
            || groups > R_MAX
        {
            return Ok(false);
        }
        let cuda = self.cuda;
        let b = rows.b;
        let owner_ring = (owner * ring.rows * hd * 4) as u64;
        if let (true, Some(fused)) = (use_fused && index_dim == 128, k.fused) {
            let pairs = self.rope_pairs as usize;
            let table_bytes = (self.max_positions * pairs * 4) as u64;
            let cos_base = self.buffers.workspace.rope_tables_compressed.device;
            let sin_base = cos_base + table_bytes;
            let keys = ring.index_keys.0 + (owner * self.max_positions * index_dim * 4) as u64;
            let (code_bytes, scale_bytes) = super::seam_store_owner_bytes(self.max_positions)?;
            let ring_wgate = if ring.wgate.0 != 0 {
                ring.wgate.0 + owner_ring
            } else {
                0
            };
            cuda.launch(
                fused,
                (groups as u32, 1, 1),
                (256, 1, 1),
                &[
                    ring.wkv.0 + owner_ring,
                    ring_wgate,
                    0,
                    0,
                    0,
                    tab,
                    g0 as u64,
                    ratio as u64,
                    ring.rows as u64,
                    norm_weight.0,
                    wk.0,
                    k_norm.0,
                    cos_base,
                    sin_base,
                    u64::from(self.rope_head_dim),
                    pairs as u64,
                    u64::from(self.eps.to_bits()),
                    keys,
                    ring.store_codes.0 + (owner * code_bytes) as u64,
                    ring.store_scales.0 + (owner * scale_bytes) as u64,
                ],
            )?;
            return Ok(true);
        }
        if ratio < 2 {
            return Ok(false);
        }
        cuda.launch(
            k.pool,
            (hd.div_ceil(128) as u32, groups as u32, 1),
            (128, 1, 1),
            &[
                ring.wkv.0 + owner_ring,
                ring.wgate.0 + owner_ring,
                b.group_f32,
                tab,
                g0 as u64,
                ratio as u64,
                hd as u64,
                ring.rows as u64,
            ],
        )?;
        let count = groups * hd;
        convert::launch_narrow(
            cuda,
            narrow,
            &EngramConvertParams {
                src: Deviceptr(b.group_f32),
                dst: Deviceptr(b.group_bf16),
                count: count as u32,
            },
            &EngramConvertSpans {
                src_bytes: count * 4,
                dst_bytes: count * 2,
            },
        )?;
        sparkflash_kernels::rmsnorm_launch::launch(
            cuda,
            norm,
            &sparkflash_kernels::rmsnorm_launch::RmsNormLaunchParams {
                x: Deviceptr(b.group_bf16),
                weight: norm_weight,
                out: Deviceptr(b.group_normed),
                rows: groups as u32,
                cols: hd as u32,
                eps: self.eps,
                trace_ring: 0,
                layer_id: layer as u32,
                step_seq: 0,
            },
        )?;
        // The index keys, from the pre-rope normed latent.
        let widen_latent = || {
            convert::launch_widen(
                cuda,
                widen,
                &EngramConvertParams {
                    src: Deviceptr(b.group_normed),
                    dst: Deviceptr(b.group_f32),
                    count: count as u32,
                },
                &EngramConvertSpans {
                    src_bytes: count * 2,
                    dst_bytes: count * 4,
                },
            )
        };
        widen_latent()?;
        cuda.launch(
            rows.kernels.hostw[1],
            ((index_dim / 32) as u32, groups as u32, 1),
            (32, 1, 1),
            &[
                b.group_f32,
                wk.0,
                b.group_key_f32,
                index_dim as u64,
                hd as u64,
                hd as u64,
                index_dim as u64,
            ],
        )?;
        cuda.launch(
            k.k_norm,
            ((groups as u32).div_ceil(128), 1, 1),
            (128, 1, 1),
            &[
                b.group_key_f32,
                k_norm.0,
                b.group_key_bf16,
                index_dim as u64,
                u64::from(self.eps.to_bits()),
                groups as u64,
            ],
        )?;
        // The rope of a group at its first position: the group table's position, or (g0 + g)
        // ratio through a stride of `ratio` table rows.
        let pairs = self.rope_pairs as usize;
        let table_bytes = (self.max_positions * pairs * 4) as u64;
        let (at, stride) = match tab {
            0 => ((g0 * ratio * pairs * 4) as u64, pairs * ratio),
            _ => (0, pairs),
        };
        let tables = self.buffers.workspace.rope_tables_compressed.device + at;
        let rope_rows = |rows_at: u64, width: usize| {
            cuda.launch(
                rope,
                (1, groups as u32, 1),
                (32, 1, 1),
                &[
                    rows_at,
                    tables,
                    tables + table_bytes,
                    width as u64,
                    u64::from(self.rope_head_dim),
                    1,
                    stride as u64,
                    tab,
                ],
            )
        };
        rope_rows(b.group_key_bf16, index_dim)?;
        let keys = ring.index_keys.0 + (owner * self.max_positions * index_dim * 4) as u64;
        cuda.launch(
            k.keys,
            (groups as u32, 1, 1),
            (32, 1, 1),
            &[
                b.group_key_bf16,
                keys,
                tab,
                g0 as u64,
                ratio as u64,
                index_dim as u64,
            ],
        )?;
        // The compressed store rows, from the roped latent.
        rope_rows(b.group_normed, hd)?;
        widen_latent()?;
        let (code_bytes, scale_bytes) = super::seam_store_owner_bytes(self.max_positions)?;
        cuda.launch(
            k.append,
            (groups as u32, 1, 1),
            sparkflash_kernels::compressed_append_launch::BLOCK,
            &[
                b.group_f32,
                ring.store_codes.0 + (owner * code_bytes) as u64,
                ring.store_scales.0 + (owner * scale_bytes) as u64,
                tab,
                g0 as u64,
                ratio as u64,
            ],
        )?;
        Ok(true)
    }

    /// Fused completed-group write for a D1 tree step's `kv_source` layer: replaces per-node
    /// `cuMemcpyDtoD` + `pool_group` + 10-kernel `seam_write_group_at` with one `opt_rows_group_fused`
    /// launch (`grid = (groups, 1, 1)`, `block = 256`).
    #[allow(clippy::too_many_arguments)]
    fn rows_tree_groups_fused(
        &mut self,
        rows: &RowsState,
        layer: usize,
        seg: &super::lanes::Seg,
        tree: ActiveTree,
        meta: &TreeMeta,
        scratch: &TreeScratch,
        ratio: usize,
    ) -> Result<bool, String> {
        if !rows_group_fused_enabled() || ratio == 0 || ratio > 2 {
            return Ok(false);
        }
        let Some(fused) = rows.kernels.groups.and_then(|g| g.fused) else {
            return Ok(false);
        };
        let (Some(staged), Some(ring)) = (self.seam_staged, self.seam_ring) else {
            return Ok(false);
        };
        let (Some((norm_weight, norm_bytes)), Some(wk), Some((k_norm, _))) =
            (staged.compressor_norm, staged.index_wk, staged.index_k_norm)
        else {
            return Ok(false);
        };
        let hd = ring.head_dim;
        let index_dim = self.index_head_dim;
        if hd != self.head_width as usize
            || hd != 512
            || index_dim != 128
            || norm_bytes != hd * 2
            || !ring.rows.is_multiple_of(ratio)
        {
            return Ok(false);
        }
        let base_comp = (tree.p0 + 1) / ratio;
        let mut desc_bytes = [0u8; R_MAX * 16];
        let mut groups = 0usize;
        for row in seg.row0..seg.row0 + seg.n {
            let orig = meta.orig_node[row];
            let position = tree.p0 + meta.depths[row];
            if !(position + 1).is_multiple_of(ratio) {
                continue;
            }
            if groups >= R_MAX {
                return Ok(false);
            }
            let rope_pos = (position / ratio) * ratio;
            let words: [u32; 4] = if orig == 0 {
                [
                    1,
                    rope_pos as u32,
                    (position % ring.rows) as u32,
                    (position / ratio) as u32,
                ]
            } else {
                let p_row = meta.parents[row];
                self.check_group_slot(base_comp + 16 + orig, ratio)?;
                [
                    2,
                    rope_pos as u32,
                    ((p_row as u32) << 16) | (row as u32),
                    (base_comp + 16 + orig) as u32,
                ]
            };
            let base = groups * 16;
            for (i, w) in words.iter().enumerate() {
                desc_bytes[base + i * 4..base + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            groups += 1;
        }
        if groups == 0 {
            return Ok(true);
        }
        let owner = self
            .owner_index_for(layer)
            .ok_or("rows tree groups: layer has no kv-source owner")?;
        let slot_idx = scratch.remap_cursor.get() % 64;
        scratch.remap_cursor.set(slot_idx + 1);
        let off = slot_idx * 1024;
        scratch
            .remap_buf
            .write_at(off, &desc_bytes[..groups * 16])?;
        let row_bytes = hd * 4;
        let owner_ring = (owner * ring.rows * row_bytes) as u64;
        let tree_off = (owner * 18 * row_bytes) as u64;
        let ring_wgate = if ring.wgate.0 != 0 {
            ring.wgate.0 + owner_ring
        } else {
            0
        };
        let tree_wgate = if ring.wgate.0 != 0 {
            tree.seam_wgate + tree_off
        } else {
            0
        };
        let pairs = self.rope_pairs as usize;
        let table_bytes = (self.max_positions * pairs * 4) as u64;
        let cos_base = self.buffers.workspace.rope_tables_compressed.device;
        let sin_base = cos_base + table_bytes;
        let keys = ring.index_keys.0 + (owner * self.max_positions * index_dim * 4) as u64;
        let (code_bytes, scale_bytes) = super::seam_store_owner_bytes(self.max_positions)?;
        self.cuda.launch(
            fused,
            (groups as u32, 1, 1),
            (256, 1, 1),
            &[
                ring.wkv.0 + owner_ring,
                ring_wgate,
                tree.seam_wkv + tree_off,
                tree_wgate,
                tree.remap_ptr + off as u64,
                0,
                0,
                ratio as u64,
                ring.rows as u64,
                norm_weight.0,
                wk.0,
                k_norm.0,
                cos_base,
                sin_base,
                u64::from(self.rope_head_dim),
                pairs as u64,
                u64::from(self.eps.to_bits()),
                keys,
                ring.store_codes.0 + (owner * code_bytes) as u64,
                ring.store_scales.0 + (owner * scale_bytes) as u64,
            ],
        )?;
        self.seam_window_only = false;
        Ok(true)
    }

    /// The attention body over the rows (window and selected count from each row's position),
    /// then the inverse rope.
    ///
    /// `skip`: the rows a staircase layer skips ([Self::stair_rows]). The selections stay at
    /// their chunk rows (an index layer wrote them for the whole chunk), so its rows read theirs
    /// from row `skip` on.
    fn rows_attention(
        &mut self,
        rows: &RowsState,
        layer: usize,
        (p0, n): (usize, usize),
        skip: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let selected_stride = crate::plan::selected_stride();
        let attn_heads = crate::plan::heads_per_rank();
        let attn_max_attended = crate::plan::max_attended();
        let ratio = self
            .compress_ratio
            .get(layer)
            .copied()
            .ok_or("rows: no compress ratio")?;
        let sink_stride = self.out_geometry.heads_per_rank * 4;
        if (layer + 1) * sink_stride > self.sink_pool_bytes {
            return Err(format!(
                "rows attention: layer {layer}'s sink row is outside the pool"
            ));
        }
        let sink = self.sink_pool.0 + (layer * sink_stride) as u64;
        let fixed_heads = usize::try_from(self.heads_per_rank).ok() == Some(FIXED_ATTN_HEADS)
            && attn_heads == FIXED_ATTN_HEADS;
        // A bulk chunk runs the tensor-core attention (16 heads as the MMA's M), one block a row.
        let bulk_attn = rows
            .bulk
            .as_ref()
            .filter(|_| n > R_MAX && fixed_heads)
            .map(|bulk| bulk.k.attn);
        let (cos, sin) = self.rows_rope_tables(layer)?;
        let q_row = (rows.q_cols * 2) as u64;
        // Each sequence attends its own lane's window ring and compressed store: the split
        // attention runs every lane's rows in one launch with the row table.
        let segs = self.step_segs(p0, n);
        let table = self
            .row_table(rows, &segs)
            .filter(|_| bulk_attn.is_none() && rows.kernels.attn_split.is_some() && fixed_heads);
        let last = segs.last().copied();
        for seg in Self::row_units(&segs, table) {
            self.enter_seg(&seg)?;
            let ring_layer = self.kv_ring_base + self.kv_ring.layer_offset(layer) as u64;
            let ring_codes = ring_layer + self.kv_ring.codes_offset(0)? as u64;
            let ring_scales = ring_layer + self.kv_ring.scales_offset(0)? as u64;
            let (kv_fp4, kv_scales) = if ratio > 0 {
                let owner = self.owner_index_for(layer).ok_or_else(|| {
                    format!("rows attention: layer {layer} has no kv-source owner")
                })?;
                let ring = self.seam_ring.ok_or("rows attention: no seam ring")?;
                let (code_bytes, scale_bytes) = super::seam_store_owner_bytes(self.max_positions)?;
                (
                    ring.store_codes.0 + (owner * code_bytes) as u64,
                    ring.store_scales.0 + (owner * scale_bytes) as u64,
                )
            } else {
                (
                    self.buffers.workspace.store_codes.device,
                    self.buffers.workspace.store_scales.device,
                )
            };
            let (row0, count) = (seg.row0 as u64, seg.n as u32);
            let selected = b.selected + (skip as u64 + row0) * (selected_stride * 4) as u64;
            let attn_body = b.attn_body + row0 * q_row;
            let geometry = [seg.p0 as u64, ratio as u64, self.index_topk as u64];
            let ring = [selected_stride as u64, self.kv_ring.rows() as u64];
            let mut inv_rope_fused = false;
            match (bulk_attn, rows.kernels.attn_split) {
                (None, Some([scores, softmax, values])) if fixed_heads => {
                    let attn_scores =
                        b.attn_scores + row0 * (attn_heads * attn_max_attended * 4) as u64;
                    let attn_probs =
                        b.attn_probs + row0 * (attn_max_attended * attn_heads * 4) as u64;
                    let attn_ssum = b.attn_ssum + row0 * (attn_heads * 4) as u64;
                    let chunks = attn_max_attended.div_ceil(ATTN_SCORE_CHUNK) as u32;
                    if let Some(tree) = rows.active_tree.get()
                        && segs.len() == 1
                    {
                        let hw = self.head_width as usize;
                        let tree_c = tree.kv_codes + (layer * 16 * hw) as u64;
                        let tree_s = tree.kv_scales + (layer * 16 * (hw / 32)) as u64;
                        let mut args = vec![
                            b.q + row0 * q_row,
                            kv_fp4,
                            kv_scales,
                            ring_codes,
                            ring_scales,
                            selected,
                            attn_scores,
                        ];
                        args.extend(geometry);
                        args.extend(ring);
                        args.push(table.unwrap_or(0));
                        args.extend([tree_c, tree_s, tree.anc_ptr, tree.p0 as u64]);
                        self.cuda.launch(
                            tree.k.attn_scores,
                            (chunks, count, 1),
                            (256, 1, 1),
                            &args,
                        )?;
                        let mut args = vec![attn_scores, sink, attn_probs, attn_ssum];
                        args.extend(geometry);
                        args.push(table.unwrap_or(0));
                        self.cuda.launch(
                            softmax,
                            (attn_heads as u32, count, 1),
                            (256, 1, 1),
                            &args,
                        )?;
                        let mut args = vec![
                            kv_fp4,
                            kv_scales,
                            ring_codes,
                            ring_scales,
                            selected,
                            attn_probs,
                            attn_ssum,
                            attn_body,
                        ];
                        args.extend(geometry);
                        args.extend(ring);
                        args.push(table.unwrap_or(0));
                        if self.rope_head_dim.is_multiple_of(2)
                            && (self.head_width - self.rope_head_dim).is_multiple_of(2)
                        {
                            args.extend([
                                cos,
                                sin,
                                u64::from(self.rope_head_dim),
                                u64::from(crate::plan::release_arithmetic()),
                                tree_c,
                                tree_s,
                                tree.anc_ptr,
                                tree.p0 as u64,
                            ]);
                            self.cuda.launch(
                                tree.k.attn_values_rope,
                                (8, count, 1),
                                (256, 1, 1),
                                &args,
                            )?;
                            inv_rope_fused = true;
                        } else {
                            args.extend([tree_c, tree_s, tree.anc_ptr, tree.p0 as u64]);
                            self.cuda.launch(
                                tree.k.attn_values,
                                (8, count, 1),
                                (256, 1, 1),
                                &args,
                            )?;
                        }
                    } else {
                        let mut args = vec![
                            b.q + row0 * q_row,
                            kv_fp4,
                            kv_scales,
                            ring_codes,
                            ring_scales,
                            selected,
                            attn_scores,
                        ];
                        args.extend(geometry);
                        args.extend(ring);
                        args.push(table.unwrap_or(0));
                        self.cuda
                            .launch(scores, (chunks, count, 1), (256, 1, 1), &args)?;
                        let mut args = vec![attn_scores, sink, attn_probs, attn_ssum];
                        args.extend(geometry);
                        args.push(table.unwrap_or(0));
                        self.cuda.launch(
                            softmax,
                            (attn_heads as u32, count, 1),
                            (256, 1, 1),
                            &args,
                        )?;
                        let mut args = vec![
                            kv_fp4,
                            kv_scales,
                            ring_codes,
                            ring_scales,
                            selected,
                            attn_probs,
                            attn_ssum,
                            attn_body,
                        ];
                        args.extend(geometry);
                        args.extend(ring);
                        args.push(table.unwrap_or(0));
                        if let Some(values_rope) = rows.kernels.attn_values_rope.filter(|_| {
                            self.rope_head_dim.is_multiple_of(2)
                                && (self.head_width - self.rope_head_dim).is_multiple_of(2)
                        }) {
                            args.extend([
                                cos,
                                sin,
                                u64::from(self.rope_head_dim),
                                u64::from(crate::plan::release_arithmetic()),
                            ]);
                            self.cuda
                                .launch(values_rope, (8, count, 1), (256, 1, 1), &args)?;
                            inv_rope_fused = true;
                        } else {
                            self.cuda
                                .launch(values, (8, count, 1), (256, 1, 1), &args)?;
                        }
                    }
                }
                _ => {
                    let (attn, grid) = match bulk_attn {
                        Some(kernel) => (kernel, (count, 1, 1)),
                        None => (rows.kernels.attn, (self.heads_per_rank, count, 1)),
                    };
                    let mut args = vec![
                        b.q + row0 * q_row,
                        kv_fp4,
                        kv_scales,
                        ring_codes,
                        ring_scales,
                        selected,
                        sink,
                        attn_body,
                    ];
                    args.extend(geometry);
                    args.extend(ring);
                    self.cuda.launch(attn, grid, (256, 1, 1), &args)?;
                }
            }
            if !inv_rope_fused {
                self.cuda.launch(
                    rows.kernels.inv_rope,
                    (self.heads_per_rank, count, 1),
                    (32, 1, 1),
                    &[
                        b.attn_body + row0 * q_row,
                        cos,
                        sin,
                        u64::from(self.head_width),
                        u64::from(self.rope_head_dim),
                        seg.p0 as u64,
                        table.unwrap_or(0),
                        // the released o quantiser before wo_a (model.py:786-787, D254: DeepSeek's five released BF16/fp8 boundaries)
                        u64::from(crate::plan::release_arithmetic()),
                    ],
                )?;
            }
        }
        // The last segment's lane stays selected, as after a per-segment loop.
        if let Some(seg) = last {
            self.enter_seg(&seg)?;
        }
        Ok(())
    }

    /// The indexer's query projection on the dense format route: the BF16 q rows (before the
    /// quantiser the released body reads) against a wq_b staged as stored, BF16 rows out.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_query_dense(
        &self,
        route: sparkflash_kernels::dense_format::DenseFormat,
        wq_b: Deviceptr,
        wq_b_scales: Deviceptr,
        q_normed: u64,
        out: u64,
        index_cols: usize,
        lora: usize,
        n: usize,
    ) -> Result<(), String> {
        use sparkflash_kernels::dense_format::{
            DenseGroups, DenseIo, DenseMatrix, DenseRows, RowForm,
        };
        route
            .project(
                self.cuda,
                DenseIo::new(RowForm::Bf16, RowForm::Bf16),
                &DenseMatrix {
                    weight: wq_b.0,
                    scales: wq_b_scales.0,
                    cols: index_cols,
                    inner: lora,
                },
                &DenseRows {
                    a: q_normed,
                    a_stride: lora,
                    out,
                    out_stride: index_cols,
                    tokens: n,
                },
                DenseGroups::ONE,
            )
            .map_err(|error| format!("indexer wq_b: {error}"))
    }

    /// The shared expert on the dense format route: gate and up from the rows the FFN seam left
    /// (a split chunk's gathered BF16 rows, or the f32 seam row), SwiGLU, then down, every
    /// product the reference's unquantised one.
    ///
    /// The down projection reads whole weight rows, so a rank's slice of the reduction (TP > 1)
    /// is refused by name rather than read with the wrong row stride.
    #[allow(clippy::too_many_arguments)]
    fn shared_dense(
        &self,
        rows: &RowsState,
        bulk: Option<&super::bulk::BulkState>,
        route: sparkflash_kernels::dense_format::DenseFormat,
        ops: SharedExpertDeviceLayer,
        layer: usize,
        n: usize,
        out: (u64, sparkflash_kernels::dense_format::RowForm),
    ) -> Result<(), String> {
        use sparkflash_kernels::dense_format::{DenseIo, DenseMatrix, RowForm};
        let b = rows.b;
        let dim = self.dim;
        // The layer's own MLP: a MoE block's shared experts, or a dense-FFN block's one MLP,
        // whose width may differ (the scratch is sized by the widest, `RowsState::open`).
        let inter = ops.inter;
        let local = inter / self.routed_geometry.world;
        let format = crate::plan::layer_mlp(layer)?.format;
        let value_bytes = format.values().bytes_per_value() as u64;
        let block = format.block().max(1);
        let scale_bytes = format.scale_values().bytes() as u64;
        let rank = self.tp_rank as u64;
        let scaled = |pointer: Deviceptr, offset: u64| {
            if pointer.0 == 0 {
                0
            } else {
                pointer.0 + offset
            }
        };
        // Gate/up rows `rank * local ..` of [inter][dim], and their scale rows.
        let weight_offset = rank * (local * dim) as u64 * value_bytes;
        let scale_offset = rank * ((local / block) * (dim / block)) as u64 * scale_bytes;
        if !local.is_multiple_of(block) {
            return Err(format!(
                "rows shared: layer {layer}'s {local}-of-{inter} rank slice is not on the {block}-wide scale grid of {}",
                format.describe()
            ));
        }
        // The down weight is rank-major (build_shared_expert_device): this rank's [dim][local].
        let down_offset = rank * (dim * local) as u64 * value_bytes;
        let down_scale_offset = rank * (dim.div_ceil(block) * (local / block)) as u64 * scale_bytes;
        let split = bulk.filter(|_| self.sp_rows(rows, n).is_some()).is_some();
        let (a, input) = if split {
            (b.ffn_x, RowForm::Bf16)
        } else {
            (b.seam_row, RowForm::F32)
        };
        let linear = |weight: u64, scales: u64, (cols, inner): (usize, usize), io| RouteLinear {
            route,
            matrix: DenseMatrix {
                weight,
                scales,
                cols,
                inner,
            },
            io,
        };
        let gate_up = DenseIo::new(input, RowForm::F32);
        let gate = linear(
            ops.w1.0 + weight_offset,
            scaled(ops.s1, scale_offset),
            (local, dim),
            gate_up,
        );
        let up = linear(
            ops.w3.0 + weight_offset,
            scaled(ops.s3, scale_offset),
            (local, dim),
            gate_up,
        );
        let (out, form) = out;
        let down = linear(
            ops.w2.0 + down_offset,
            scaled(ops.s2, down_scale_offset),
            (dim, local),
            DenseIo::new(RowForm::F32, form),
        );
        self.gated_mlp(rows, [&gate, &up, &down], local, (a, out), n)
            .map_err(|error| format!("rows layer {layer} MLP: {error}"))
    }

    /// The shared [sparkflash_ops::roles::GatedMlp] body over `n` rows on the dense format
    /// route: `[gate, up, down]` this rank's `local`-wide share, `(input, output)` its rows, the
    /// gate and up in the rows' MLP scratch (the up's half takes the SwiGLU's product).
    pub(super) fn gated_mlp(
        &self,
        rows: &RowsState,
        [gate, up, down]: [&RouteLinear; 3],
        local: usize,
        (input, output): (u64, u64),
        n: usize,
    ) -> Result<(), String> {
        let b = rows.b;
        let world = self.routed_geometry.world;
        let share = (world > 1)
            .then(|| sparkflash_model::TpPlan::new(world, self.tp_rank))
            .transpose()
            .map_err(|error| error.to_string())?;
        sparkflash_ops::roles::GatedMlp {
            gate,
            up,
            down,
            width: local,
        }
        .run(
            &RowsCx::new(self.cuda, n, share),
            &RowsSwiGlu(rows.kernels.swiglu),
            &sparkflash_ops::roles::MlpRows {
                input: Deviceptr(input),
                gate: Deviceptr(b.shared_gate),
                up: Deviceptr(b.shared_gate + (n * local * 4) as u64),
                output: Deviceptr(output),
            },
            n,
            (self.swiglu_limit > 0.0).then_some(self.swiglu_limit),
        )
        .map_err(|error| error.to_string())
    }

    /// wo_a over both groups, the bf16 quantiser, wo_b.
    fn rows_output(&mut self, rows: &RowsState, layer: usize, n: usize) -> Result<(), String> {
        let b = rows.b;
        let bind = self.attention.ok_or("rows output: no attention bind")?;
        let lookup = |name: &str| -> Result<(Deviceptr, Deviceptr), String> {
            bind.pointers
                .get(name)
                .copied()
                .ok_or_else(|| format!("rows output: the bind has no {name}"))
        };
        let wo_a = lookup(crate::plan::layer_claim(layer, "attn.wo_a.weight"))?;
        let wo_b = lookup(crate::plan::layer_claim(layer, "attn.wo_b.weight"))?;
        let geometry = self.out_geometry;
        let groups = geometry.groups as u64;
        let (cols, inner) = (geometry.o_lora_rank as u64, geometry.group_inner as u64);
        let tokens = n as u32;
        if let Some(route) = self.layer_dense(layer).attention {
            use sparkflash_kernels::dense_format::{
                DenseGroups, DenseIo, DenseMatrix, DenseRows, RowForm,
            };
            let io = DenseIo::new(RowForm::Bf16, RowForm::Bf16);
            // wo_a groups its reduction on the grid's z axis: group g reads its heads' slice of
            // the BF16 attention rows and its own [cols][inner] block of the weight.
            let scales_per_group = if wo_a.1.0 == 0 {
                0
            } else {
                let block = crate::plan::operand(Some(layer), sparkflash_model::Part::MlaAttention)
                    .stored
                    .block()
                    .max(1) as u64;
                (cols / block) * (inner / block)
            };
            let value_bytes =
                crate::plan::operand(Some(layer), sparkflash_model::Part::MlaAttention)
                    .stored
                    .values()
                    .bytes_per_value() as u64;
            route
                .project(
                    self.cuda,
                    io,
                    &DenseMatrix {
                        weight: wo_a.0.0,
                        scales: wo_a.1.0,
                        cols: cols as usize,
                        inner: inner as usize,
                    },
                    &DenseRows {
                        a: b.attn_body,
                        a_stride: (inner * groups) as usize,
                        out: b.attn_lo,
                        out_stride: (cols * groups) as usize,
                        tokens: n,
                    },
                    DenseGroups {
                        count: groups as usize,
                        a: inner,
                        out: cols,
                        weight: cols * inner * value_bytes,
                        scales: scales_per_group,
                    },
                )
                .map_err(|error| format!("rows wo_a: {error}"))?;
            return route
                .project(
                    self.cuda,
                    io,
                    &DenseMatrix {
                        weight: wo_b.0.0,
                        scales: wo_b.1.0,
                        cols: geometry.hidden,
                        inner: rows.lo_cols,
                    },
                    &DenseRows {
                        a: b.attn_lo,
                        a_stride: rows.lo_cols,
                        out: b.attn_out,
                        out_stride: geometry.hidden,
                        tokens: n,
                    },
                    DenseGroups::ONE,
                )
                .map_err(|error| format!("rows wo_b: {error}"));
        }
        let lo = rows.lo_cols;
        static WO_A_FP8Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wo_a_args = OptArgs {
            a: b.attn_body,
            a_scales: 0,
            w: wo_a.0.0,
            ws: wo_a.1.0,
            out: b.attn_lo,
            cols: cols as u32,
            inner: inner as u32,
            tokens,
            a_tok_stride: inner * groups,
            out_tok_stride: cols * groups,
            groups: groups as u32,
            a_grp_stride: inner,
            w_grp_stride: cols * inner,
            s_grp_stride: (cols / 32) * (inner / 32),
            out_grp_stride: cols,
            k_stride_blocks: 0,
        };
        let fp8q_done = if *WO_A_FP8Q.get_or_init(|| {
            !std::env::var_os("SPARKFLASH_WO_A_FP8Q").is_some_and(|v| v == "0" || v == "off")
        }) {
            match sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_fp8q(
                self.cuda, &wo_a_args, b.o_codes, b.o_scales,
            ) {
                Some(result) => {
                    result.map_err(|error| format!("rows wo_a: {error}"))?;
                    true
                }
                None => false,
            }
        } else {
            false
        };
        if !fp8q_done {
            launch_opt_rows(self.cuda, OptKind::Bf16aBf16o, &wo_a_args, R_MAX)
                .map_err(|error| format!("rows wo_a: {error}"))?;
            rows.quantise_bf16(self.cuda, b.attn_lo, b.o_codes, b.o_scales, lo, n)?;
        }
        let wo_b_args = OptArgs {
            a: b.o_codes,
            a_scales: b.o_scales,
            w: wo_b.0.0,
            ws: wo_b.1.0,
            out: b.attn_out,
            cols: geometry.hidden as u32,
            inner: lo as u32,
            tokens,
            a_tok_stride: lo as u64,
            out_tok_stride: geometry.hidden as u64,
            groups: 1,
            a_grp_stride: 0,
            w_grp_stride: 0,
            s_grp_stride: 0,
            out_grp_stride: 0,
            k_stride_blocks: 0,
        };
        if n <= 16
            && let col_step @ (8 | 16) = decode_wob_n()
            && let Some(res) = sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_wave(
                self.cuda, col_step, &wo_b_args,
            )
        {
            return res.map_err(|error| format!("rows wo_b: {error}"));
        }
        launch_opt_rows(self.cuda, OptKind::Fp8aBf16o, &wo_b_args, R_MAX)
            .map_err(|error| format!("rows wo_b: {error}"))
    }

    /// The router and the rank-split shared expert over the rows (the fused routed experts are
    /// [Self::rows_moe_routed]).
    fn rows_moe_inputs(&mut self, rows: &RowsState, layer: usize, n: usize) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        let tokens = n as u32;
        let (gate, bias) = self
            .router
            .as_ref()
            .and_then(|router| router.get(layer).copied())
            .ok_or_else(|| format!("rows router: layer {layer} has no router pointers"))?;
        let (_, router_kernel, ticket) = self.opt_router.ok_or("rows: no opt router")?;
        let bulk = rows.bulk.as_ref().filter(|_| n > R_MAX);
        if let Some(bulk) = bulk {
            self.bulk_router(rows, bulk, gate.0, bias.0, n)?;
            self.vision_route(layer, bulk.dots, true, b.moe_ids, b.moe_weights)?;
        } else if let Some([stage1, stage2, mma_stage1]) = self.opt_router_split {
            static ROUTER_MMA_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let mma_min = *ROUTER_MMA_MIN.get_or_init(|| {
                std::env::var("SPARKFLASH_ROUTER_MMA_MIN")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0)
            });
            if n >= mma_min && mma_min > 0 {
                let row_tile = if n <= 16 { 16 } else { 32 };
                self.cuda.launch(
                    mma_stage1,
                    (
                        (self.routed_geometry.experts / 8) as u32,
                        n.div_ceil(row_tile) as u32,
                        1,
                    ),
                    (256, 1, 1),
                    &[b.ffn_x, gate.0, b.scores, n as u64],
                )?;
            } else {
                self.cuda.launch(
                    stage1,
                    (
                        (self.routed_geometry.experts / 4) as u32,
                        n.div_ceil(8) as u32,
                        1,
                    ),
                    (128, 1, 1),
                    &[b.ffn_x, gate.0, b.scores, n as u64],
                )?;
            }
            static ROUTER_FUSE_PLAN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let fuse_plan_enabled = *ROUTER_FUSE_PLAN.get_or_init(|| {
                !std::env::var_os("SPARKFLASH_ROUTER_FUSE_PLAN")
                    .is_some_and(|v| v == "0" || v == "off")
            });
            let vision_active = self.vision.as_ref().is_some_and(|v| v.current.is_some());
            let plan_target = if fuse_plan_enabled
                && n > 1
                && n <= 8
                && !vision_active
                && self.routed_format.is_none()
            {
                self.moe_routed_device
                    .as_ref()
                    .and_then(|d| d.hoisted_plan_target())
            } else {
                None
            };
            let (plan_ptr, plan_max, plan_stats) = match plan_target {
                Some((p, m, s)) => {
                    if let Some(d) = self.moe_routed_device.as_ref() {
                        d.set_plan_ready(true);
                    }
                    (p, m as u64, s)
                }
                None => {
                    if let Some(d) = self.moe_routed_device.as_ref() {
                        d.set_plan_ready(false);
                    }
                    (0, 0, 0)
                }
            };
            self.cuda.launch(
                stage2,
                (n.div_ceil(8) as u32, 1, 1),
                (256, 1, 1),
                &[
                    b.scores,
                    bias.0,
                    b.moe_ids,
                    b.moe_weights,
                    n as u64,
                    plan_ptr,
                    plan_max,
                    plan_stats,
                ],
            )?;
            self.vision_route(layer, b.scores, false, b.moe_ids, b.moe_weights)?;
        } else {
            // Groups of eight rows (gridDim.y): each group's blocks re-read the gate from L2. One
            // block a group of OPT_ROUTER_EXPERTS_PER_BLOCK experts: a block past the expert count
            // would score a gate row outside the weight and write past its row's score columns.
            let blocks = self.routed_geometry.experts
                / sparkflash_kernels::moe_routed_device::OPT_ROUTER_EXPERTS_PER_BLOCK;
            self.cuda.launch(
                router_kernel,
                (blocks as u32, n.div_ceil(8) as u32, 1),
                (256, 1, 1),
                &[
                    b.ffn_x,
                    gate.0,
                    bias.0,
                    b.moe_ids,
                    b.moe_weights,
                    b.scores,
                    n as u64,
                    ticket.0,
                ],
            )?;
            self.vision_route(layer, b.scores, false, b.moe_ids, b.moe_weights)?;
        }
        // The shared expert's rank slice: gate/up as [group][row][local], SwiGLU, down.
        let shared = self
            .shared
            .as_ref()
            .ok_or("rows: no shared expert operands")?;
        let ops = shared
            .layers
            .get(layer)
            .copied()
            .ok_or_else(|| format!("rows shared: layer {layer} has no gathered operands"))?;
        let local = rows.shared_local;
        let inter = shared.inter;
        let rank = self.tp_rank as u64;
        let dim_blocks = (dim / 32) as u64;
        let local_tiles = (local / 32) as u64;
        if let Some(route) = self.layer_dense(layer).shared {
            return self.shared_dense(
                rows,
                bulk,
                route,
                ops,
                layer,
                n,
                (b.shared_out, sparkflash_kernels::dense_format::RowForm::F32),
            );
        }
        let gate_up = |a: u64, a_scales: u64| OptArgs {
            a,
            a_scales,
            w: ops.w1.0 + rank * local_tiles * dim_blocks * 1024,
            ws: ops.s1.0 + rank * local_tiles * dim_blocks,
            out: b.shared_gate,
            cols: local as u32,
            inner: dim as u32,
            tokens,
            a_tok_stride: dim as u64,
            out_tok_stride: local as u64,
            groups: 2,
            a_grp_stride: 0,
            w_grp_stride: ops.w3.0.wrapping_sub(ops.w1.0),
            s_grp_stride: ops.s3.0.wrapping_sub(ops.s1.0),
            out_grp_stride: (n * local) as u64,
            k_stride_blocks: 0,
        };
        let kb0 = rank * local_tiles;
        let down_base = OptArgs {
            a: b.shared_swiglu,
            a_scales: 0,
            w: ops.w2.0 + kb0 * 1024,
            ws: ops.s2.0 + kb0,
            out: b.shared_out,
            cols: dim as u32,
            inner: local as u32,
            tokens,
            a_tok_stride: local as u64,
            out_tok_stride: dim as u64,
            groups: 1,
            a_grp_stride: 0,
            w_grp_stride: 0,
            s_grp_stride: 0,
            out_grp_stride: 0,
            k_stride_blocks: (inter / 32) as u32,
        };
        static SHARED_FP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_shared_fp8 = n <= R_MAX
            && crate::plan::release_arithmetic()
            && local.is_multiple_of(32)
            && rows.kernels.swiglu_fp8.is_some()
            && sparkflash_kernels::mxfp8_gemv_launch::fp8a_f32o_installed()
            && *SHARED_FP8.get_or_init(|| {
                !std::env::var_os("SPARKFLASH_SHARED_FP8").is_some_and(|v| v == "0" || v == "off")
            });
        if !crate::plan::release_arithmetic() {
            // A split chunk's FFN rows are its gathered bf16 rows (no f32 seam rows).
            match bulk.filter(|_| self.sp_rows(rows, n).is_some()) {
                Some(bulk) => bulk.mma(self.cuda, bulk.k.bf16a_f32o, &gate_up(b.ffn_x, 0)),
                None => {
                    launch_opt_rows(self.cuda, OptKind::F32aF32o, &gate_up(b.seam_row, 0), R_MAX)
                }
            }
            .map_err(|error| format!("rows shared gate/up: {error}"))?;
            rows.swiglu(
                self.cuda,
                b.shared_gate,
                b.shared_gate + (n * local * 4) as u64,
                b.shared_swiglu,
                self.swiglu_limit,
                n * local,
            )
            .map_err(|error| format!("rows shared swiglu: {error}"))?;
            launch_opt_rows(self.cuda, OptKind::F32aF32o, &down_base, R_MAX)
                .map_err(|error| format!("rows shared down: {error}"))
        } else if use_shared_fp8 {
            let args = gate_up(b.ffn_codes, b.ffn_scales);
            let codes_ptr = b.shared_swiglu;
            let scales_ptr = b.shared_swiglu + (n * local).next_multiple_of(256) as u64;
            static SHARED_FUSED_SWIGLU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_fused_swiglu = n <= 8
                && local.is_multiple_of(32)
                && local / 32 <= R_MAX
                && *SHARED_FUSED_SWIGLU.get_or_init(|| {
                    !std::env::var_os("SPARKFLASH_SHARED_FUSED_SWIGLU")
                        .is_some_and(|v| v == "0" || v == "off")
                });
            let fused_res = use_fused_swiglu
                .then(|| {
                    sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_fp8a_swiglu_fp8o(
                        self.cuda,
                        args.a,
                        args.a_scales,
                        args.w,
                        args.ws,
                        args.w.wrapping_add(args.w_grp_stride),
                        args.ws.wrapping_add(args.s_grp_stride),
                        b.shared_gate,
                        b.seam_tickets,
                        codes_ptr,
                        scales_ptr,
                        args.cols,
                        args.inner,
                        args.tokens,
                        args.a_tok_stride,
                        args.k_stride_blocks,
                        self.swiglu_limit,
                    )
                })
                .flatten();
            if let Some(res) = fused_res {
                res.map_err(|error| format!("rows shared fused gate/up swiglu fp8: {error}"))?;
            } else {
                let n8_res = (n <= 16 && decode_n8_enabled() && local <= 576)
                    .then(|| {
                        sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_wave(
                            self.cuda, 8, &args,
                        )
                    })
                    .flatten();
                match n8_res {
                    Some(res) => res,
                    None => launch_opt_rows(self.cuda, OptKind::Fp8aBf16o, &args, R_MAX),
                }
                .map_err(|error| format!("rows shared gate/up: {error}"))?;
                let total = n * local;
                self.cuda
                    .launch(
                        rows.kernels.swiglu_fp8.unwrap(),
                        (total.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            b.shared_gate,
                            b.shared_gate + (total * 2) as u64,
                            codes_ptr,
                            scales_ptr,
                            u64::from(self.swiglu_limit.to_bits()),
                            total as u64,
                        ],
                    )
                    .map_err(|error| format!("rows shared swiglu fp8: {error}"))?;
            }
            let fp8_down = OptArgs {
                a: codes_ptr,
                a_scales: scales_ptr,
                ..down_base
            };
            if n <= 16
                && let col_step @ (8 | 16) = decode_shdn_n()
                && let Some(res) =
                    sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_fp8a_f32o_wave(
                        self.cuda, col_step, &fp8_down,
                    )
            {
                return res.map_err(|error| format!("rows shared down fp8: {error}"));
            }
            if n <= R_MAX
                && let Some(res) =
                    sparkflash_kernels::mxfp8_gemv_launch::launch_decode_mma_fp8a_f32o(
                        self.cuda, &fp8_down,
                    )
            {
                return res.map_err(|error| format!("rows shared down fp8: {error}"));
            }
            launch_opt_rows(self.cuda, OptKind::Fp8aBf16o, &fp8_down, R_MAX)
                .map_err(|error| format!("rows shared down: {error}"))
        } else {
            // The released shared expert (model.py:843-853, 903, D254: DeepSeek's five released BF16/fp8 boundaries): gate and up read the
            // FFN rows' own act_quant (the codes the routed experts read) and write BF16; the
            // SwiGLU rounds to BF16 and takes w2's quantiser.
            launch_opt_rows(
                self.cuda,
                OptKind::Fp8aBf16o,
                &gate_up(b.ffn_codes, b.ffn_scales),
                R_MAX,
            )
            .map_err(|error| format!("rows shared gate/up: {error}"))?;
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
            .map_err(|error| format!("rows shared swiglu: {error}"))?;
            launch_opt_rows(self.cuda, OptKind::F32aF32o, &down_base, R_MAX)
                .map_err(|error| format!("rows shared down: {error}"))
        }
    }

    /// The fused routed experts over the rows, adding the shared expert's rows.
    fn rows_moe_routed(
        &mut self,
        rows: &RowsState,
        layer: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        use sparkflash_kernels::moe_routed_device::{DeviceSpan as MoeSpan, MoeRoutedOperands};
        let b = rows.b;
        let dim = self.dim;
        let bulk = rows.bulk.as_ref().filter(|_| n > R_MAX);
        let device = self
            .moe_routed_device
            .as_ref()
            .ok_or("rows: no routed device")?;
        let top_k = self.routed_geometry.top_k;
        if let Some(route) = self
            .routed_format
            .as_ref()
            .filter(|route| route.serves(layer))
        {
            // The route reads f32 FFN rows: the seam's own, or a split chunk's gathered BF16 rows
            // widened into the seam rows (free under a split, whose seam writes none).
            if self.sp_rows(rows, n).is_some() {
                route.widen(self.cuda, b.ffn_x, b.seam_row, n * dim)?;
            }
            route.run(
                self.cuda,
                layer,
                n,
                &sparkflash_kernels::routed_format::RoutedFormatRows {
                    x: b.seam_row,
                    ids: b.moe_ids,
                    weights: b.moe_weights,
                    delta_f32: b.delta_f32,
                    delta_bf16: b.delta_bf16,
                    addend: b.shared_out,
                },
            )?;
            self.record_routing(b.moe_ids, layer, n, top_k);
            return Ok(());
        }
        let operand = |device: u64, len: usize| MoeSpan::new(Deviceptr(device), len);
        let operands = MoeRoutedOperands {
            act_codes: operand(b.ffn_codes, n * dim),
            act_scales: operand(b.ffn_scales, n * dim / 32),
            ids: operand(b.moe_ids, n * top_k * 4),
            weights: operand(b.moe_weights, n * top_k * 4),
            delta_f32: operand(b.delta_f32, n * dim * 4),
            delta_bf16: operand(b.delta_bf16, n * dim * 2),
        };
        device.set_addend(b.shared_out);
        let routed = match bulk {
            Some(bulk) => device.run_bulk(self.cuda, &bulk.moe, layer, n, &operands),
            None => device.run(self.cuda, layer, p0, n, &operands),
        };
        // Issue #20 WS4's datum: which expert each row routed to, so the union a step pays for and
        // each row's marginal experts can be counted instead of assumed (docs/performance.md).
        // This branch is off by default, and it runs once a routed layer: everything below the
        // layer check - the segment copy above all - is built only when the layer matches.
        if moe_ids_dump_layer() == Some(layer) {
            // Only a multi-lane step has drafts at depths: a prefill step's rows are one
            // sequence's consecutive positions, and a dump of those says nothing about what a
            // price charges. The step's segments are installed before its layers, so they are
            // the test.
            let segs: Vec<(usize, usize, usize)> = self
                .segments()
                .iter()
                .map(|seg| (seg.lane, seg.p0, seg.n))
                .collect();
            // A step is worth dumping whenever it is a speculative step: several lanes'
            // segments, so the rows carry draft depths. The old guard also demanded n >= 32 on
            // the theory that a short step pays six experts a row with nothing shared - but
            // whether consecutive rows of one sequence share experts is exactly what a
            // single-stream question turns on, and the guard made that shape the one shape the
            // dump refused. A step's rows are its own sequence's anchor and drafts, so the union
            // is the number to have.
            if moe_ids_dumpable(segs.len(), n)
                && MOE_IDS_DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < MOE_IDS_DUMPS
            {
                for (index, (lane, seg_p0, seg_n)) in segs.iter().enumerate() {
                    println!(
                        "sparkflash serve: moe_segs seg={index} lane={lane} p0={seg_p0} n={seg_n} row0=0"
                    );
                }
                let mut bytes = vec![0u8; n * top_k * 4];
                self.cuda
                    .copy_dtoh(&mut bytes, &Deviceptr(b.moe_ids))
                    .map_err(|error| format!("moe ids dump: {error}"))?;
                let ids: Vec<u32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect();
                // Which lane and position each row is, host-side: the step's own segment table,
                // installed before its layers and printed beside these lines as `moe_segs`. A
                // price needs the draft's *depth* (the position past the segment's first), not
                // the row index. `row_tab` would do when the KV cache is off, but serving keeps
                // it on and the table is never uploaded, so the segments are the source. A lone
                // sequence installs none: its lines print without lane or depth.
                let mut placed: Vec<Option<(usize, usize, usize)>> = vec![None; n];
                let mut at = 0usize;
                for (lane, seg_p0, seg_n) in &segs {
                    for row in 0..*seg_n {
                        if at < n {
                            placed[at] = Some((*lane, *seg_p0, seg_p0 + row));
                        }
                        at += 1;
                    }
                }
                for row in 0..n {
                    let got = &ids[row * top_k..(row + 1) * top_k];
                    match placed[row] {
                        Some((lane, seg_p0, pos)) => println!(
                            "sparkflash serve: moe_ids layer={layer} p0={p0} n={n} top_k={top_k} row={row} lane={lane} seg_p0={seg_p0} depth={} ids={got:?}",
                            pos - seg_p0
                        ),
                        None => println!(
                            "sparkflash serve: moe_ids layer={layer} p0={p0} n={n} top_k={top_k} row={row} lane=- seg_p0=- depth=- ids={got:?}"
                        ),
                    }
                }
            }
        }
        routed?;
        self.record_routing(b.moe_ids, layer, n, top_k);
        Ok(())
    }

    /// Count this layer's chosen experts in the numerics coverage dump.
    ///
    /// The ids are already on the device, where the router wrote them, so a recording build pays
    /// one read-back a layer and every other build pays one `Option` check. The slice is the same
    /// one the `moe_ids` performance dump copies below, but the two switches are independent: the
    /// recorder's own check is the gate, so coverage does not need the diagnostic dump on. A
    /// read-back that fails is logged once and the layer's arithmetic is untouched, because a
    /// diagnostic must never fail a request.
    pub(super) fn record_routing(&self, ids: u64, layer: usize, n: usize, top_k: usize) {
        if !self.numerics.is_recording() {
            return;
        }
        let mut bytes = vec![0u8; n * top_k * 4];
        if let Err(error) = self.cuda.copy_dtoh(&mut bytes, &Deviceptr(ids)) {
            sparkflash_model::numerics_recorder::warn_coverage_read_back(&format!(
                "moe ids, layer {layer}: {error}"
            ));
            return;
        }
        let selected: Vec<usize> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word) as usize)
            .collect();
        self.numerics.routing(Some(layer), &selected);
    }

    /// Record one layer's monitor probe: the router's routed ids and weights, the layer's combined
    /// row, and each routed slot's row as its down projection wrote it.
    ///
    /// The probe is the first eligible decode step of the run (the recorder enforces that), one row,
    /// on rank 0: four small read-backs a layer, and only when a monitor switch named a path. The
    /// rows are the ones the stated FFN has just written — `expert_out` per slot before the combine,
    /// and the combined row the combine left in the block's output — so nothing is recomputed. The
    /// monitor format compares an expert as its body, the row divided by its combine weight, so each
    /// slot's row is scaled here and the recorder divides it back out.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_probe_rows(
        &self,
        layer: usize,
        ids: u64,
        weights: u64,
        experts: u64,
        values: u64,
        top_k: usize,
        dim: usize,
    ) {
        use sparkflash_model::numerics_recorder as numerics;
        if !self.numerics.is_probing() {
            return;
        }
        let mut id_bytes = vec![0u8; top_k * 4];
        let mut weight_bytes = vec![0u8; top_k * 4];
        let mut expert_bytes = vec![0u8; top_k * dim * 4];
        let mut value_bytes = vec![0u8; dim * 2];
        for (bytes, at, what) in [
            (&mut id_bytes, ids, "router ids"),
            (&mut weight_bytes, weights, "router weights"),
            (&mut expert_bytes, experts, "expert rows"),
            (&mut value_bytes, values, "layer row"),
        ] {
            if let Err(error) = self.cuda.copy_dtoh(bytes, &Deviceptr(at)) {
                numerics::warn_monitor_read_back(&format!("{what}, layer {layer}: {error}"));
                return;
            }
        }
        let selected: Vec<usize> = id_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word) as usize)
            .collect();
        let routed_weights = numerics::floats(&weight_bytes);
        let bodies = numerics::floats(&expert_bytes);
        let row: Vec<f32> = value_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| {
                sparkflash_weights::quant::bf16_to_f32(u16::from_le_bytes([word[0], word[1]]))
            })
            .collect();
        let routed: Vec<(usize, f32)> = selected
            .iter()
            .copied()
            .zip(routed_weights.iter().copied())
            .collect();
        let experts: Vec<Vec<f32>> = (0..top_k)
            .map(|slot| {
                let weight = routed_weights.get(slot).copied().unwrap_or(0.0);
                bodies[slot * dim..(slot + 1) * dim]
                    .iter()
                    .map(|value| value * weight)
                    .collect()
            })
            .collect();
        self.numerics.probe(layer, &routed, &row, &experts);
    }

    /// (world, rank) when the run's reduce handle carries the one-shot exchange: the argmax and
    /// embedding gathers then stay on the device stream instead of a host round trip each.
    /// SPARKFLASH_DEVICE_GATHER=0 keeps them on the host transport.
    pub(super) fn device_exchange(&self) -> Option<(usize, usize)> {
        if !sparkflash_model::active_profile()
            .diagnostics
            .device_gather
            .unwrap_or(true)
        {
            return None;
        }
        let handle = self.reduce?.0.try_borrow().ok()?;
        let (world, rank) = handle.world_rank();
        (handle.has_exchange() && world <= GATHER_WORLD).then_some((world, rank))
    }

    /// Enqueues the one-shot exchange of this rank's `count` bf16 values at `gather + rank * count`
    /// into every peer's slot of `gather` (rank-major).
    pub(super) fn exchange_slots(
        &self,
        gather: u64,
        count: usize,
        rank: usize,
        what: &str,
    ) -> Result<(), String> {
        let reduce = self
            .reduce
            .ok_or_else(|| format!("{what}: no reduce handle"))?;
        let mut handle = reduce
            .0
            .try_borrow_mut()
            .map_err(|_| format!("{what}: the reduce handle is already borrowed"))?;
        // The direct-RDMA exchange when the run selected it: the same bits in the same slots.
        #[cfg(all(feature = "cuda", feature = "rdma"))]
        {
            let (world, _) = handle.world_rank();
            if self.slots_through_exchange(gather, count * 2, rank, world, what)? {
                return Ok(());
            }
            // The exchange declined this slot, and the group carries it below. A slot wider than a
            // round is the documented fall-through: the width comes from the step's shape, the same
            // on every rank, so every rank declines together and none is left waiting. Refusing
            // here made the first wide Engram slice - a prefill's rows times its share of the
            // projection - an error on a path the exchange never claimed, so it is reported once
            // instead, and the run still says which collective did not go through the exchange.
            // The one way a carryable slot reaches here. A zero-length slot is not one of them:
            // the group refuses a zero count outright, so there is nothing a zero-length slot could
            // quietly fall through to. Nor is an unopened exchange: under a switch that demands it,
            // `shared` returns the open's error rather than standing down, and that error was
            // propagated above - except on a single rank, which has nothing to exchange and so
            // never opens one. So the note speaks for a run that opened the exchange and asked it
            // to carry a slot wider than a round.
            let bytes = count * 2;
            if bytes > crate::rdma_exchange::row_cap() && crate::rdma_exchange::is_open() {
                crate::rdma_exchange::note_fall_through(
                    what,
                    "the slot is wider than a round carries",
                );
            }
        }
        let mine = gather + (rank * count * 2) as u64;
        // SAFETY: the caller's gather buffer holds world * count bf16 values; this rank's slot is the
        // send buffer and every peer's lands in its own slot; stream 0 is the stream every launch of
        // this run uses.
        unsafe { handle.exchange_bf16(mine, gather, count, 0) }
            .map_err(|error| format!("{what}: exchange: {error}"))?;
        drop(handle);
        self.collectives_in_flight
            .set(self.collectives_in_flight.get().saturating_add(1));
        Ok(())
    }

    /// [Self::exchange_slots] as one ring AllGather (the same bits in the same slots), for a bulk
    /// chunk's slots: the point-to-point sends of a 2K-row embedding slot take ~110 ms.
    pub(super) fn gather_slots(
        &self,
        gather: u64,
        count: usize,
        rank: usize,
        what: &str,
    ) -> Result<(), String> {
        let reduce = self
            .reduce
            .ok_or_else(|| format!("{what}: no reduce handle"))?;
        let mut handle = reduce
            .0
            .try_borrow_mut()
            .map_err(|_| format!("{what}: the reduce handle is already borrowed"))?;
        let mine = gather + (rank * count * 2) as u64;
        // SAFETY: as exchange_slots; this rank's slot is the in-place AllGather's send buffer.
        unsafe { handle.gather_bf16(mine, gather, count, 0) }
            .map_err(|error| format!("{what}: gather: {error}"))?;
        drop(handle);
        self.collectives_in_flight
            .set(self.collectives_in_flight.get().saturating_add(1));
        Ok(())
    }

    /// The cross-rank argmax of `n` rows' chunk maxima on the device: the per-row fold into this
    /// rank's slot of the argmax gather, the exchange, then the pick (the host gather's rule) into
    /// `ids_out` / `values_out` (0 for none). Returns `ids_out`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn argmax_on_device(
        &self,
        rows: &RowsState,
        block_max: u64,
        block_arg: u64,
        n: usize,
        (world, rank): (usize, usize),
        ids_out: u64,
        values_out: u64,
    ) -> Result<u64, String> {
        let gather = rows.b.argmax_gather;
        let slot = gather + (rank * n * 8) as u64;
        self.cuda.launch(
            rows.kernels.fold,
            (n as u32, 1, 1),
            (32, 1, 1),
            &[
                block_max,
                block_arg,
                crate::tp4_tail::chunks_per_rank() as u64,
                slot,
                slot + (n * 4) as u64,
            ],
        )?;
        self.exchange_slots(gather, n * 4, rank, "argmax gather")?;
        // A thread a row: a warp per 32 rows, so a 64-row step picks every row.
        self.cuda.launch(
            rows.kernels.pick,
            (1, 1, 1),
            ((32 * n.div_ceil(32)) as u32, 1, 1),
            &[
                gather,
                n as u64,
                world as u64,
                crate::plan::vocab_per_rank() as u64,
                ids_out,
                values_out,
            ],
        )?;
        Ok(ids_out)
    }

    /// The head over the rows: hc collapse per row, the final norm, the vocabulary shard against
    /// [HEAD_ROWS] rows a block, the per-row fold, then the cross-rank argmax. Returns
    /// (token, value) per row.
    pub(super) fn head_rows(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        n: usize,
    ) -> Result<Vec<(u32, f32)>, String> {
        self.head_rows_sampled(rows, tail, transport, n, &super::sample::Sampler::GREEDY, 0)
    }

    /// [`Self::head_rows`] under `sampler`: row y's token lands at sequence index `index0 + y`
    /// (the noise's position). Greedy is the argmax; temperature-only adds the noise in the head
    /// kernel; a truncated sampler cuts and samples on the host from the exchanged opt_rows_topc
    /// slots (the device exchange only). A sampled row's value is 0.
    pub(super) fn head_rows_sampled(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        n: usize,
        sampler: &super::sample::Sampler,
        index0: usize,
    ) -> Result<Vec<(u32, f32)>, String> {
        let samplers: Vec<_> = (0..n).map(|row| (*sampler, index0 + row)).collect();
        self.head_rows_multi(rows, tail, transport, &samplers)
    }

    /// [`Self::head_rows_sampled`] with a per-row structured-output constraint.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    pub(super) fn head_rows_sampled_c(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        n: usize,
        sampler: &super::sample::Sampler,
        index0: usize,
        constraints: &[Option<&sparkflash_api::constrained::TokenConstraint>],
    ) -> Result<Vec<(u32, f32)>, String> {
        let samplers: Vec<_> = (0..n).map(|row| (*sampler, index0 + row)).collect();
        self.head_rows_multi_c(rows, tail, transport, &samplers, constraints)
    }

    /// The head over rows of several requests: row y samples under `samplers[y].0` with its token
    /// at sequence index `samplers[y].1`. Rows that share one sampler at consecutive indices take
    /// the head kernel's scalar noise (the single request's path); otherwise each row's noise comes
    /// from the per-row parameters, and a truncated row is picked on the host while the others take
    /// the device argmax.
    pub(super) fn head_rows_multi(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        samplers: &[(super::sample::Sampler, usize)],
    ) -> Result<Vec<(u32, f32)>, String> {
        self.head_rows_multi_c(rows, tail, transport, samplers, &[])
    }

    /// The rows' chunk maxima folded on this rank and read back: (value bits, index) a row. The
    /// screen's check compares two of these; the step's own fold is not this one.
    fn head_fold(&self, rows: &RowsState, n: usize) -> Result<Vec<(u32, u32)>, String> {
        let b = rows.b;
        self.cuda.launch(
            rows.kernels.fold,
            (n as u32, 1, 1),
            (32, 1, 1),
            &[
                b.lm_block_max,
                b.lm_block_arg,
                crate::tp4_tail::chunks_per_rank() as u64,
                b.lm_value,
                b.lm_index,
            ],
        )?;
        let mut values = vec![0u8; n * 4];
        let mut indices = vec![0u8; n * 4];
        self.cuda.copy_dtoh(&mut values, &Deviceptr(b.lm_value))?;
        self.cuda.copy_dtoh(&mut indices, &Deviceptr(b.lm_index))?;
        Ok(values
            .as_chunks::<4>()
            .0
            .iter()
            .zip(indices.as_chunks::<4>().0)
            .map(|(value, index)| (u32::from_le_bytes(*value), u32::from_le_bytes(*index)))
            .collect())
    }

    /// [`Self::head_rows_multi`] with a structured-output constraint per row.
    ///
    /// A constrained row is sampled greedily over the ids its automaton admits: the rank reads its
    /// slice's raw logits, keeps the best admitted id, and writes that into the block maxima that
    /// the fold and the cross-rank pick already reduce. The global answer is therefore the masked
    /// argmax over the whole vocabulary, not over one rank's slice. A constrained row for which no
    /// rank admitted an id comes back with a -infinity value and an id the automaton never
    /// admitted; that is the caller's to end as its sequence's own error, which every rank reaches
    /// from the same picks.
    pub(super) fn head_rows_multi_c(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        samplers: &[(super::sample::Sampler, usize)],
        constraints: &[Option<&sparkflash_api::constrained::TokenConstraint>],
    ) -> Result<Vec<(u32, f32)>, String> {
        self.head_rows_scored(rows, tail, transport, samplers, constraints, &[])
            .map(|(picks, _)| picks)
    }

    /// [`Self::head_rows_multi_c`] that also answers, for every row `scored` marks, that row's
    /// whole vocabulary of raw logits in id order, in row order: what a logprob or a
    /// teacher-forced request is scored from.
    ///
    /// The head writes its raw logits whenever a row is scored (the screen, which computes only
    /// the entries a bound cannot rule out, is skipped for that step), each scored row's slice is
    /// read back, and the slices are all-gathered bit for bit (`tp4_tail::gather_logits`). Every
    /// rank must pass the same `scored`, which it does: the flag is the admitted request's. A step
    /// with no scored row runs exactly as before. The picks are the head's own; a scored row
    /// changes no pick.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn head_rows_scored(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        samplers: &[(super::sample::Sampler, usize)],
        constraints: &[Option<&sparkflash_api::constrained::TokenConstraint>],
        scored: &[bool],
    ) -> Result<HeadScored, String> {
        self.head_rows_from(rows, tail, transport, samplers, (constraints, scored), None)
    }

    /// The greedy head over rows a draft stage already folded into the BF16 rows the LM head
    /// reads (`lm_normed`, its exit mixer's: doc 09 D1): (token, value) per row. With `copy`, the
    /// stage's E4M3 copy of this rank's head weight, the rows are scored against the copy: a
    /// draft is verified before it is kept, so its head need not be the stack's.
    pub(super) fn head_rows_folded(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        n: usize,
        copy: Option<&sparkflash_ops::tiled::TiledMatrix>,
    ) -> Result<Vec<(u32, f32)>, String> {
        let samplers: Vec<_> = (0..n)
            .map(|row| (super::sample::Sampler::GREEDY, row))
            .collect();
        self.head_rows_from(rows, tail, transport, &samplers, (&[], &[]), Some(copy))
            .map(|(picks, _)| picks)
    }

    /// [`Self::head_rows_scored`] over rows whose fold into `lm_normed` is done when `folded`
    /// (a draft stage's, with the copy of the head it scores them against, if it holds one).
    fn head_rows_from(
        &self,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        samplers: &[(super::sample::Sampler, usize)],
        (constraints, scored): (
            &[Option<&sparkflash_api::constrained::TokenConstraint>],
            &[bool],
        ),
        folded: Option<Option<&sparkflash_ops::tiled::TiledMatrix>>,
    ) -> Result<HeadScored, String> {
        let n = samplers.len();
        let Some(&(sampler, index0)) = samplers.first() else {
            return Ok((Vec::new(), Vec::new()));
        };
        let scored_rows: Vec<usize> = (0..n)
            .filter(|&row| scored.get(row).copied().unwrap_or(false))
            .collect();
        let any_scored = !scored_rows.is_empty();
        if n > R_MAX {
            return Err(format!("rows head: {n} rows are more than {R_MAX}"));
        }
        // The state's buffers hold `cap` rows, which the draft's own row budget can raise above the
        // serve's. A step wider than that writes past every buffer the head reads and writes, so it
        // is refused here rather than left to fault on the device.
        if n > rows.cap {
            return Err(format!(
                "rows head: a step of {n} rows exceeds this state's {} rows; the batch must split \
                 the step",
                rows.cap
            ));
        }
        // Greedy rows draw no noise, so an all-greedy step is one sampler's too.
        let uniform = samplers
            .iter()
            .enumerate()
            .all(|(row, &(other, index))| other == sampler && index == index0 + row)
            || samplers.iter().all(|(other, _)| other.is_greedy());
        let b = rows.b;
        let dim = self.dim;
        if folded.is_some() {
            // The draft stage's exit folded the rows already.
        } else if rows.stated.is_some() {
            // A stated stack folds its streams and norms them in its producer's types.
            self.stated_head(rows, tail.norm_weight, tail.eps, n, None)?;
        } else {
            rows.hc_collapse(
                self.cuda,
                b.pre_mix,
                b.stream,
                b.lm_hidden,
                tail.buffers.certified_count.0,
                (1, n, 0),
            )?;
            let norm = sparkflash_kernels::rmsnorm_launch::RmsNormLaunchParams {
                x: Deviceptr(b.lm_hidden),
                weight: tail
                    .norm_weight
                    .ok_or("rows head: a stack with no final norm reached the manifold collapse")?,
                out: Deviceptr(b.lm_normed),
                rows: n as u32,
                cols: dim as u32,
                eps: tail.eps,
                trace_ring: 0,
                layer_id: 0,
                step_seq: 0,
            };
            sparkflash_kernels::rmsnorm_launch::launch(self.cuda, self.row_norm.1, &norm)?;
        }
        let chunks = crate::tp4_tail::chunks_per_rank();
        let vocab = crate::plan::vocab_per_rank();
        let truncated: Vec<bool> = samplers.iter().map(|(s, _)| s.truncated()).collect();
        let any_truncated = truncated.iter().any(|&cut| cut);
        // A constrained row needs raw logits on the host; every other row keeps its own path.
        let constrained: Vec<bool> = (0..n)
            .map(|row| constraints.get(row).is_some_and(|c| c.is_some()))
            .collect();
        let any_constrained = constrained.iter().any(|&masked| masked);
        let sampled = samplers.iter().any(|(s, _)| !s.is_greedy());
        let (inv_t, seed) = if uniform {
            sampler.head_noise()
        } else {
            (0, 0)
        };
        // The per-row noise ({inv_t bits, position, seed lo, seed hi}, then the topc temperatures
        // at R_MAX * 4 words), written before the launch reads them (the last step's head is done:
        // its picks were read back).
        let params = if uniform {
            0
        } else {
            let mut words = [0u32; R_MAX * 8];
            for (row, (sampler, index)) in samplers.iter().enumerate() {
                let (inv_t, seed) = sampler.head_noise();
                words[row * 4] = inv_t as u32;
                words[row * 4 + 1] = *index as u32;
                words[row * 4 + 2] = seed as u32;
                words[row * 4 + 3] = (seed >> 32) as u32;
                words[R_MAX * 4 + row * 4] = sampler.inv_t().to_bits();
            }
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            rows.head_params.write_at(0, &bytes)?;
            rows.head_params.device().0
        };
        let id_base = self.device_exchange().map_or(0, |(_, rank)| rank * vocab);
        // The head's noise arguments, the screen's too (tp4_tail.rs HeadNoise).
        let noise = [inv_t, seed, index0 as u64, id_base as u64, params];
        // A capped head (`logit_softcap`, Inkling's) scores every id: its logits are capped and
        // cut at the unpadded vocabulary in place, and the chunk maxima are the capped ones (the
        // screen's bound is the raw logits', so it never runs under a cap).
        let capped = self.stated.as_ref().and_then(|stated| stated.head_cap);
        let width_free = self
            .stated
            .as_ref()
            .is_some_and(|stated| stated.width_free.is_some());
        let head_noise = sparkflash_ops::calls::HeadNoise {
            inv_t: noise[0],
            seed: noise[1],
            position: noise[2],
            id_base: noise[3],
            row_params: noise[4],
        };
        // The ids a capped or width-free head scores: the unpadded vocabulary, else every id.
        let scored = if width_free || capped.is_some() {
            match crate::plan::description().values().unpadded_vocab {
                0 => vocab * self.device_exchange().map_or(1, |(world, _)| world),
                unpadded => unpadded,
            }
        } else {
            0
        };
        // One launch: HEAD_ROWS rows a block, the row groups' blocks of a chunk reading its weight
        // rows from L2 after the first.
        let copy = folded.flatten();
        if copy.is_some() && !width_free {
            return Err(format!(
                "rows head: a draft stage's copy of the head is scored by the width-free head, \
                 and this stack's head is the rows family's at {dim}"
            ));
        }
        let full_head = || {
            if width_free {
                let cap = capped.map_or(0.0, |(_, cap)| cap);
                let mut whole =
                    sparkflash_ops::tiled::TiledMatrix::whole(tail.head_weight, None, vocab, dim);
                whole.packed = self.dense.borrow().copy_of(&whole);
                let head = copy.unwrap_or(&whole);
                return self.width_free_head(rows, head, n, (scored, cap), head_noise);
            }
            self.cuda.launch(
                rows.kernels.lm_head,
                (n.div_ceil(HEAD_ROWS) as u32, chunks as u32, 1),
                (512, 1, 1),
                &[
                    b.lm_normed,
                    tail.head_weight.0,
                    b.lm_block_max,
                    b.lm_block_arg,
                    vocab as u64,
                    n as u64,
                    if any_truncated || any_constrained || any_scored || capped.is_some() {
                        b.logits
                    } else {
                        0
                    },
                    noise[0],
                    noise[1],
                    noise[2],
                    noise[3],
                    noise[4],
                ],
            )?;
            if let Some((kernel, cap)) = capped {
                use sparkflash_ops::roles::Launcher as _;
                RowsCx::<TiledLinear<'_>>::new(self.cuda, n, None)
                    .call(
                        kernel,
                        sparkflash_ops::calls::logit_softcap_scores(
                            (b.logits, b.lm_block_max, b.lm_block_arg),
                            (n, vocab, crate::tp4_tail::CHUNK as usize),
                            (scored, cap),
                            head_noise,
                        ),
                    )
                    .map_err(|error| format!("rows head: {error}"))?;
            }
            Ok::<(), String>(())
        };
        // A step with no constrained or truncated row wants only each row's best score (the
        // logit, or for a temperature-sampled row the logit through its noise), so the screen
        // leaves the head's arithmetic to the entries a bound cannot rule out (tp4_tail.rs
        // HeadScreen): the chunk maxima fold to the same value and index. Every other step needs
        // the raw logits and takes the head whole.
        // The tail opens no screen over a width-free head (rows_family::head_is_width_free).
        if width_free && tail.head_screen.is_some() {
            return Err(format!(
                "rows head: a head screen is open over the width-free head at {dim}"
            ));
        }
        match tail
            .head_screen
            .as_ref()
            .filter(|_| !any_truncated && !any_constrained && !any_scored && capped.is_none())
        {
            Some(screen) => {
                let maxima = (b.lm_block_max, b.lm_block_arg);
                screen.launch(
                    self.cuda,
                    (b.lm_normed, n),
                    tail.head_weight,
                    maxima,
                    noise,
                    screen.check,
                )?;
                if screen.check {
                    // The checked step: fold the screened maxima, then run the head whole over
                    // the same buffers and fold again. The step goes on from the full head's
                    // maxima, so a checked run's output is the unscreened path's by construction.
                    let screened = self.head_fold(rows, n)?;
                    screen.tally_checked(self.cuda, n)?;
                    full_head()?;
                    let whole = self.head_fold(rows, n)?;
                    if let Some(row) = (0..n).find(|&row| screened[row] != whole[row]) {
                        return Err(format!(
                            "head screen check: row {row} of {n} folds to {:?} behind the screen \
                             and to {:?} without it (value bits, index)",
                            screened[row], whole[row]
                        ));
                    }
                }
            }
            None => full_head()?,
        }
        if any_constrained {
            // The head was queued on the run's stream, so the copy below is ordered behind it.
            // Masked greedy: this rank keeps the best admitted logit inside its own vocabulary
            // slice and writes it into the row's block maxima, which the fold and the cross-rank
            // pick already reduce - so the answer is the masked argmax over the whole vocabulary
            // and not over one rank's slice. Only the constrained rows are touched: every other
            // row keeps the maxima its own sampler's path computed.
            let base = i64::try_from(id_base).unwrap_or(0);
            let span = i64::try_from(vocab).unwrap_or(0);
            let lo = u32::try_from(base.max(0)).unwrap_or(0);
            let hi = u32::try_from((base + span).min(i64::from(u32::MAX))).unwrap_or(u32::MAX);
            let all_constrained = constrained.iter().all(|&c| c);
            let mut all_raw = vec![0u8; n * vocab * 4];
            self.cuda.copy_dtoh(&mut all_raw, &Deviceptr(b.logits))?;
            let mut all_values = if all_constrained {
                vec![0u8; n * chunks * 4]
            } else {
                Vec::new()
            };
            let mut all_indices = if all_constrained {
                vec![0u8; n * chunks * 4]
            } else {
                Vec::new()
            };
            for row in 0..n {
                if !constrained[row] {
                    continue;
                }
                let Some(Some(constraint)) = constraints.get(row) else {
                    continue;
                };
                let raw = &all_raw[row * vocab * 4..(row + 1) * vocab * 4];
                let mut best = f32::NEG_INFINITY;
                let mut best_index = 0u32;
                constraint.for_each_allowed_in(lo, hi, |id| {
                    let local = i64::from(id) - base;
                    if local < 0 || local >= span {
                        return;
                    }
                    let at = local as usize * 4;
                    let Some(bytes) = raw.get(at..at + 4) else {
                        return;
                    };
                    let value = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    if value > best {
                        best = value;
                        best_index = local as u32;
                    }
                });
                // A slice holding no admitted id is ordinary, not an error: this rank owns none of
                // the tokens the automaton admits here, so it contributes -infinity and the
                // cross-rank pick takes the rank that does own one. (A byte-level vocabulary keeps
                // all 256 single-byte tokens in the lowest slice, so some rank can always continue.)
                // Chunk 0 carries the masked maximum; the fold reads strictly-greater replacements,
                // so -infinity everywhere else leaves chunk 0 the winner.
                if all_constrained {
                    let row_off = row * chunks * 4;
                    all_values[row_off..row_off + 4].copy_from_slice(&best.to_le_bytes());
                    all_indices[row_off..row_off + 4].copy_from_slice(&best_index.to_le_bytes());
                    for chunk in 1..chunks {
                        let at = row_off + chunk * 4;
                        all_values[at..at + 4].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
                    }
                } else {
                    let mut values = vec![0u8; chunks * 4];
                    let mut indices = vec![0u8; chunks * 4];
                    values[..4].copy_from_slice(&best.to_le_bytes());
                    indices[..4].copy_from_slice(&best_index.to_le_bytes());
                    for chunk in 1..chunks {
                        let at = chunk * 4;
                        values[at..at + 4].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
                    }
                    let row_at = (row * chunks * 4) as u64;
                    self.cuda
                        .copy_htod(&Deviceptr(b.lm_block_max + row_at), &values)?;
                    self.cuda
                        .copy_htod(&Deviceptr(b.lm_block_arg + row_at), &indices)?;
                }
            }
            if all_constrained {
                self.cuda
                    .copy_htod(&Deviceptr(b.lm_block_max), &all_values)?;
                self.cuda
                    .copy_htod(&Deviceptr(b.lm_block_arg), &all_indices)?;
            }
        }
        // The scored rows' whole vocabularies, gathered before the picks so every rank runs the
        // same collectives in the same order whatever its rows' samplers are.
        let mut scores = Vec::with_capacity(scored_rows.len());
        for &row in &scored_rows {
            let mut bytes = vec![0u8; vocab * 4];
            self.cuda
                .copy_dtoh(&mut bytes, &Deviceptr(b.logits + (row * vocab * 4) as u64))?;
            let local: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect();
            let call = rows.gathers.get();
            rows.gathers.set(call.wrapping_add(1));
            let gathered = crate::tp4_tail::gather_logits(
                transport,
                &local,
                ROWS_GATHER_SEQ.wrapping_sub(call % 0x1_0000),
            )
            .map_err(|error| format!("rows head: scoring row {row} of {n}: {error}"))?;
            scores.push(gathered.full);
        }
        let picks = self.head_picks(
            rows,
            transport,
            samplers,
            sampler,
            uniform,
            params,
            id_base,
            &truncated,
            any_truncated,
            sampled,
            n,
        )?;
        Ok((picks, scores))
    }

    /// The picks of a head whose logits and block maxima are written: the truncated rows' host
    /// cuts, then the device argmax (or the group gather's) for the rest.
    #[allow(clippy::too_many_arguments)]
    fn head_picks(
        &self,
        rows: &RowsState,
        transport: &dyn sparkflash_comm::transport::Transport,
        samplers: &[(super::sample::Sampler, usize)],
        sampler: super::sample::Sampler,
        uniform: bool,
        params: u64,
        id_base: usize,
        truncated: &[bool],
        any_truncated: bool,
        sampled: bool,
        n: usize,
    ) -> Result<Vec<(u32, f32)>, String> {
        let b = rows.b;
        let chunks = crate::tp4_tail::chunks_per_rank();
        let vocab = crate::plan::vocab_per_rank();
        let mut picked: Vec<Option<u32>> = vec![None; n];
        if any_truncated {
            let Some((world, rank)) = self.device_exchange() else {
                return Err(
                    "rows head: top-k / top-p sampling needs the device exchange (SPARKFLASH_DEVICE_GATHER)"
                        .to_owned(),
                );
            };
            let words = super::sample::TOPC_WORDS;
            self.cuda.launch(
                rows.kernels.topc,
                (n as u32, 1, 1),
                (1024, 1, 1),
                &[
                    b.logits,
                    vocab as u64,
                    u64::from(sampler.inv_t().to_bits()),
                    id_base as u64,
                    b.topc_gather + (rank * n * words * 4) as u64,
                    if uniform {
                        0
                    } else {
                        params + (R_MAX * 16) as u64
                    },
                ],
            )?;
            self.exchange_slots(b.topc_gather, n * words * 2, rank, "top-p gather")?;
            let mut bytes = vec![0u8; world * n * words * 4];
            self.cuda.copy_dtoh(&mut bytes, &Deviceptr(b.topc_gather))?;
            // The drain above is also what lets an aborted round through: a kernel whose peers never
            // published leaves its wait without folding and the copy hands back whatever is in the
            // buffer. Checked here, before a token is picked from it, because the head is the last
            // thing a step does and a later check would be no check at all.
            #[cfg(all(feature = "cuda", feature = "rdma"))]
            crate::rdma_exchange::check()?;
            let slots: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            for (row, (sampler, index)) in samplers.iter().enumerate() {
                if truncated[row] {
                    // A slot list with no candidate is a head that wrote nothing (or an exchange
                    // over no peer): refuse with the shape, rather than sample from an empty list.
                    picked[row] = Some(
                        sampler
                            .pick_truncated(&slots, n, row, world, *index as u32)
                            .ok_or_else(|| {
                                let at = row * words;
                                let m = slots.get(at).copied().map(f32::from_bits);
                                let z = slots.get(at + 1).copied().map(f32::from_bits);
                                let first_l = slots.get(at + 2).copied().map(f32::from_bits);
                                let first_id = slots.get(at + 3).copied();
                                format!(
                                    "rows head: the top-c slots hold no candidate for row {row} \
                                     of {n} over {world} rank(s); the head wrote no {} word slot \
                                     (rank0 m={m:?} z={z:?} slot0=({first_l:?}, {first_id:?}))",
                                    super::sample::TOPC_WORDS
                                )
                            })?,
                    );
                }
            }
            if truncated.iter().all(|&cut| cut) {
                return Ok(picked
                    .into_iter()
                    .map(|id| (id.unwrap_or(0), 0.0))
                    .collect());
            }
        }
        if sampled && self.device_exchange().is_none() {
            return Err(
                "rows head: sampling needs the device exchange (SPARKFLASH_DEVICE_GATHER)"
                    .to_owned(),
            );
        }
        // No refusal here. This fold reads the group's gather: it is the head's path on every run
        // whose reduce handle carries no device exchange (the device-gather arm is off, which is
        // the serving deployment's default), and the exchange has never claimed it - the exchange
        // replaces the per-layer one-shot all-reduce and the step's slot exchanges, not this. A
        // refusal keyed on the switch alone would fail the first step of every such run, which is
        // the arm the deployment asked for being reported as an error.
        if let Some((world, rank)) = self.device_exchange() {
            let picks = self.argmax_on_device(
                rows,
                b.lm_block_max,
                b.lm_block_arg,
                n,
                (world, rank),
                b.lm_picks,
                b.lm_picks + (n * 4) as u64,
            )?;
            let mut words = vec![0u8; n * 8];
            self.cuda.copy_dtoh(&mut words, &Deviceptr(picks))?;
            // As above: the copy drained, so an aborted round is visible now and not later.
            #[cfg(all(feature = "cuda", feature = "rdma"))]
            crate::rdma_exchange::check()?;
            let word = |at: usize| {
                u32::from_le_bytes([words[at], words[at + 1], words[at + 2], words[at + 3]])
            };
            return Ok((0..n)
                .map(|row| match picked[row] {
                    Some(id) => (id, 0.0),
                    None => (word(row * 4), f32::from_bits(word((n + row) * 4))),
                })
                .collect());
        }
        self.cuda.launch(
            rows.kernels.fold,
            (n as u32, 1, 1),
            (32, 1, 1),
            &[
                b.lm_block_max,
                b.lm_block_arg,
                chunks as u64,
                b.lm_value,
                b.lm_index,
            ],
        )?;
        let mut values = vec![0u8; n * 4];
        let mut indices = vec![0u8; n * 4];
        self.cuda.copy_dtoh(&mut values, &Deviceptr(b.lm_value))?;
        self.cuda.copy_dtoh(&mut indices, &Deviceptr(b.lm_index))?;
        let mut words = Vec::with_capacity(n * 4);
        for row in 0..n {
            let value =
                f32::from_le_bytes(values[row * 4..row * 4 + 4].try_into().unwrap_or([0; 4]));
            let index =
                u32::from_le_bytes(indices[row * 4..row * 4 + 4].try_into().unwrap_or([0; 4]));
            let bits = value.to_bits();
            words.extend_from_slice(&[
                (bits >> 16) as u16,
                bits as u16,
                (index >> 16) as u16,
                index as u16,
            ]);
        }
        let world = transport.world_size();
        let mut gathered = vec![0u16; world * n * 4];
        let call = rows.gathers.get();
        rows.gathers.set(call.wrapping_add(1));
        transport
            .all_gather_bf16(
                &words,
                &mut gathered,
                ROWS_GATHER_SEQ.wrapping_sub(call % 0x1_0000),
            )
            .map_err(|error| format!("rows argmax all-gather: {error}"))?;
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let mut winner = (f32::NEG_INFINITY, 0u32, false);
            for rank in 0..world {
                let w = &gathered[(rank * n + row) * 4..(rank * n + row) * 4 + 4];
                let value = f32::from_bits((u32::from(w[0]) << 16) | u32::from(w[1]));
                let index = ((u32::from(w[2]) << 16) | u32::from(w[3]))
                    + (rank * crate::plan::vocab_per_rank()) as u32;
                if !winner.2 || value > winner.0 {
                    winner = (value, index, true);
                }
            }
            out.push((winner.1, winner.0));
        }
        Ok(out)
    }
}
