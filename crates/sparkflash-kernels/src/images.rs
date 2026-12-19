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

//! The shared kernel images: every cubin the arms launch, behind one accessor each.
//!
//! Before the one-stack move, the Qwen3.8 and GLM-5.3 sources were compiled by the Qwen3.8
//! model crate's build script (the crate is gone, doc 11 C-del) and every other arm reached them
//! through it. The build script here compiles all ten images from kernels/ and exports the paths, so
//! a model crate carries no CUDA and no kernel build script and no model crate depends on another
//! for a kernel.

/// The CUDA architecture this build's kernels target (`SPARKFLASH_CUDA_ARCH`, default `sm_121a`).
///
/// The numerics registry keys every configuration by it: the same source compiled for another
/// architecture is a different arithmetic until a reference says otherwise.
pub const CUDA_ARCH: &str = env!("SPARKFLASH_BUILT_CUDA_ARCH");

/// One image the shared stack builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Image {
    /// The token-path norm, dense, hyper and stream kernels (first served by Qwen3.8).
    Token,
    /// The token-path attention, pooled-indexer and KV-cache kernels.
    TokenAttention,
    /// The token-path router and routed-expert (MoE) kernels.
    TokenExperts,
    /// The tensor-core bulk prefill (dense, hyper and routed-expert rows).
    BulkPrefill,
    /// The Gated DeltaNet / Kimi Delta Attention chunked scan.
    BulkScan,
    /// The DFlash 2 block-drafter kernels.
    Dflash2,
    /// The block-scaled FP8 bulk prefill (first served by GLM-5.3).
    BlockPrefill,
    /// The sparse MLA attention and its per-head projections.
    SparseMla,
    /// The block-scaled bulk routed-expert (MoE) kernels.
    BlockRoutedExperts,
    /// The decode/token kernels: hyper-connection mixers, router, indexer and absorbed MLA.
    Decode,
    /// The two-frame patch vision tower (GLM-5.3's): its patch embed, per-head norm, clamped
    /// SwiGLU and 2 x 2 merge,
    /// with the shared gemm, rope, attention and norm bodies exported from the same image.
    TemporalVision,
    /// The axial-rope vision tower (Inkling-2's ViT): its zero-padded patchify, biased LayerNorm,
    /// axial rotary and layer-scaled residual add, with the shared gemm and attention bodies and
    /// the span-row copy at its language model's width exported from the same image. Built
    /// beside `opt_vision_sm121` and loaded from the run-time cubin directory, as
    /// [`Image::TemporalVision`] is.
    AxialVision,
    /// Qwen's vision tower (Qwen4's and Qwen3.8's ViT): the two-frame patchify (its samples
    /// read from the host's normalised table), with the shared gemm (its tanh-GELU epilogue), biased
    /// LayerNorm, rope and attention at the tower's 1,152 width and 72-wide heads. Built beside
    /// `opt_vision_sm121` and loaded from the run-time cubin directory, as
    /// [`Image::AxialVision`] is.
    CentredVision,
    /// The routed-expert plan every arm shares.
    MoePlan,
    /// The relative-attention stack (first served by Inkling-2): relative attention, short
    /// convolution, block-attention residual, softcapped epilogues, per-expert-scaled routed
    /// experts and the block drafter's own stages.
    RelativeStack,
    /// The Dory1.0-4B nGPT token kernels.
    Dory,
    /// The DeepSeek kernels loaded from the shared PTX set.
    Deepseek,
    /// The RoCEnante one-shot collective.
    Rocenante,
}

#[cfg(sparkflash_model_cubin)]
const TOKEN_IMAGE: &[u8] = include_bytes!(env!("SPARKFLASH_TOKEN_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const TOKEN_IMAGE: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const TOKEN_ATTENTION_IMAGE: &[u8] = include_bytes!(env!("SPARKFLASH_TOKEN_ATTENTION_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const TOKEN_ATTENTION_IMAGE: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const TOKEN_EXPERTS_IMAGE: &[u8] = include_bytes!(env!("SPARKFLASH_TOKEN_EXPERTS_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const TOKEN_EXPERTS_IMAGE: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const BULK_PREFILL_IMAGE: &[u8] = include_bytes!(env!("SPARKFLASH_BULK_PREFILL_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const BULK_PREFILL_IMAGE: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const BULK_SCAN_IMAGE: &[u8] = include_bytes!(env!("SPARKFLASH_BULK_SCAN_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const BULK_SCAN_IMAGE: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const DFLASH2: &[u8] = include_bytes!(env!("SPARKFLASH_DFLASH2_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const DFLASH2: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const BLOCK_PREFILL: &[u8] = include_bytes!(env!("SPARKFLASH_BLOCK_PREFILL_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const BLOCK_PREFILL: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const SPARSE_MLA: &[u8] = include_bytes!(env!("SPARKFLASH_SPARSE_MLA_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const SPARSE_MLA: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const BLOCK_ROUTED_EXPERTS: &[u8] = include_bytes!(env!("SPARKFLASH_BLOCK_ROUTED_EXPERTS_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const BLOCK_ROUTED_EXPERTS: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const DECODE: &[u8] = include_bytes!(env!("SPARKFLASH_DECODE_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const DECODE: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const MOE_PLAN: &[u8] = include_bytes!(env!("SPARKFLASH_MOE_PLAN_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const MOE_PLAN: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const RELATIVE_STACK: &[u8] = include_bytes!(env!("SPARKFLASH_RELATIVE_STACK_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const RELATIVE_STACK: &[u8] = &[];

#[cfg(sparkflash_model_cubin)]
const DORY: &[u8] = include_bytes!(env!("SPARKFLASH_DORY_CUBIN"));
#[cfg(not(sparkflash_model_cubin))]
const DORY: &[u8] = &[];

/// The token image, empty on a CPU-only build.
#[must_use]
pub fn token_cubin() -> &'static [u8] {
    TOKEN_IMAGE
}

/// The token attention image, empty on a CPU-only build.
#[must_use]
pub fn token_attention_cubin() -> &'static [u8] {
    TOKEN_ATTENTION_IMAGE
}

/// The token routed-expert image, empty on a CPU-only build.
#[must_use]
pub fn token_experts_cubin() -> &'static [u8] {
    TOKEN_EXPERTS_IMAGE
}

/// The tensor-core bulk prefill image, empty on a CPU-only build.
#[must_use]
pub fn bulk_prefill_cubin() -> &'static [u8] {
    BULK_PREFILL_IMAGE
}

/// The bulk scan image, empty on a CPU-only build.
#[must_use]
pub fn bulk_scan_cubin() -> &'static [u8] {
    BULK_SCAN_IMAGE
}

/// The DFlash 2 drafter image, empty on a CPU-only build.
#[must_use]
pub fn dflash2_cubin() -> &'static [u8] {
    DFLASH2
}

/// The block-scaled bulk-prefill image, empty on a CPU-only build.
#[must_use]
pub fn block_prefill_cubin() -> &'static [u8] {
    BLOCK_PREFILL
}

/// The sparse MLA attention image, empty on a CPU-only build.
#[must_use]
pub fn sparse_mla_cubin() -> &'static [u8] {
    SPARSE_MLA
}

/// The block-scaled routed-expert image, empty on a CPU-only build.
#[must_use]
pub fn block_routed_experts_cubin() -> &'static [u8] {
    BLOCK_ROUTED_EXPERTS
}

/// The sparse-MLA decode/token image, empty on a CPU-only build.
#[must_use]
pub fn decode_cubin() -> &'static [u8] {
    DECODE
}

/// The routed-expert plan image every arm shares, empty on a CPU-only build.
#[must_use]
pub fn moe_plan_cubin() -> &'static [u8] {
    MOE_PLAN
}

/// The relative-attention, short-convolution and epilogue image, empty on a CPU-only build.
#[must_use]
pub fn relative_stack_cubin() -> &'static [u8] {
    RELATIVE_STACK
}

/// The Dory1.0-4B token image, empty on a CPU-only build.
#[must_use]
pub fn dory_cubin() -> &'static [u8] {
    DORY
}

impl Image {
    /// Every kernel symbol this image exports, by the name the driver loads.
    ///
    /// This is the registry the catalogue is checked against: a catalogue entry may
    /// name only a symbol that appears here for its image, so a renamed or misfiled
    /// kernel fails a CPU test instead of a launch.
    #[must_use]
    pub const fn exported_symbols(self) -> &'static [&'static str] {
        match self {
            Self::Token => &[
                "token_add",
                "token_add_held",
                "token_argmax_prob_slices",
                "token_argmax_slices",
                "token_copy_flat",
                "token_narrow_bf16",
                "token_copy_rows",
                "token_swiglu_held",
                "token_swiglu_held_parts",
                "token_combine_held",
                "token_combine_held_bf16y",
                "token_combine_held_summed",
                "token_combine_held_wide",
                "token_decode_f8e4m3",
                "token_deinterleave",
                "token_embed",
                "token_fold_streams",
                "token_gdn_conv",
                "token_gdn_recur",
                "token_gdn_recur_columns",
                "token_gemm_bf16",
                "token_gemm_reduce",
                "token_gemv4_bf16",
                "token_gemv4_packed",
                "token_gemv_bf16",
                "token_gemv_packed",
                "token_gemv_tiled_bf16",
                "token_gemv_tiled_e4m3",
                "token_gemv_tiled_e4m3_tile",
                "token_hyper_down",
                "token_hyper_down_tiled",
                "token_hyper_gates",
                "token_hyper_inject",
                "token_hyper_mix",
                "token_hyper_up",
                "token_hyper_up_tiled",
                "token_inject",
                "token_kda_decay",
                "token_pack_bf16",
                "token_ple_conv",
                "token_ple_gate",
                "token_quantize_e4m3_rows",
                "token_rmsnorm",
                "token_rmsnorm_bf16o",
                "token_rmsnorm_rows",
                "token_rope",
                "token_rope_mrope",
                "token_rope_table",
                "token_shared_gate_up",
                "token_sum_slots",
                "token_swiglu",
                "token_swiglu_clamped",
                "token_unpack_bf16",
                "token_widen_streams",
                "token_zero",
                // kernels/opt_exchange_sm121.cuh: the direct-RDMA exchange's device side, every
                // TP group's doorbell leg (sparkflash_ops::doorbell).
                "opt_exchange_collect",
                "opt_exchange_stage_bf16",
            ],
            Self::TokenAttention => &[
                "gqa_attn_mma128",
                "gqa_attn_mma16",
                "gqa_attn_mma256",
                "gqa_attn_mma64",
                "gqa_attn_mma_combine128",
                "gqa_attn_mma_combine16",
                "gqa_attn_mma_combine256",
                "gqa_attn_mma_combine64",
                "token_attn",
                "token_attn_full",
                "token_attn_full_combine",
                "token_attn_full_stats",
                "token_attn_full_typed",
                "token_attn_full_typed_combine",
                "token_attn_group",
                "token_attn_group6",
                "token_attn_group_mma",
                "token_cache_bf16",
                "token_cache_rows_bf16",
                "token_qsa_pick",
                "token_qsa_pool",
                "token_qsa_pool_mrope",
                "token_qsa_scores",
                "token_qsa_scores_mma",
            ],
            Self::TokenExperts => &[
                "token_expert_down",
                "token_expert_down_bf16",
                "token_expert_down_bf16_held",
                "token_expert_down_fp8",
                "token_expert_down_fp8_held",
                "token_expert_down_held",
                "token_expert_gate_up",
                "token_expert_gate_up_bf16",
                "token_expert_gate_up_bf16_clamped",
                "token_expert_gate_up_bf16_held",
                "token_expert_gate_up_bf16_held_clamped",
                "token_expert_gate_up_fp8",
                "token_expert_gate_up_fp8_clamped",
                "token_expert_gate_up_fp8_held",
                "token_expert_gate_up_fp8_held_clamped",
                "token_expert_gate_up_held",
                "token_moe_combine",
                "token_route",
                "token_router",
            ],
            Self::BulkPrefill => &[
                "bulk_dense_fp8",
                "bulk_dense_fp8_rows",
                "bulk_dense_mma",
                "bulk_dense_packed_rows",
                "bulk_dense_rows",
                "bulk_epilogue",
                "bulk_gemm_rows",
                "bulk_hyper_up_rows",
                "bulk_moe_down",
                "bulk_moe_down_bf16",
                "bulk_moe_down_bf16_rows16",
                "bulk_moe_down_bf16_rows32",
                "bulk_moe_down_fp8",
                "bulk_moe_down_head",
                "bulk_moe_down_head_tail",
                "bulk_moe_down_mx8",
                "bulk_moe_down_mx8_head",
                "bulk_moe_down_mxf8",
                "bulk_moe_down_mxf8_narrow",
                "bulk_moe_down_nvf4",
                "bulk_moe_down_nvf4_narrow",
                "bulk_moe_down_runs",
                "bulk_moe_down_runs_head",
                "bulk_moe_down_runs_mx8",
                "bulk_moe_down_runs_mx8_head",
                "bulk_moe_gate_up",
                "bulk_moe_gate_up_capped",
                "bulk_moe_gate_up_capped_head",
                "bulk_moe_gate_up_capped_mx8",
                "bulk_moe_gate_up_capped_mx8_head",
                "bulk_moe_gate_up_capped_mx8_typed",
                "bulk_moe_gate_up_capped_mxf8",
                "bulk_moe_gate_up_capped_nvf4",
                "bulk_moe_gate_up_capped_typed",
                "bulk_moe_gate_up_capped_typed_mxf8",
                "bulk_moe_gate_up_capped_typed_mxf8_narrow",
                "bulk_moe_gate_up_capped_typed_nvf4",
                "bulk_moe_gate_up_capped_typed_nvf4_narrow",
                "bulk_moe_gate_up_bf16",
                "bulk_moe_gate_up_bf16_rows16",
                "bulk_moe_gate_up_bf16_rows32",
                "bulk_moe_gate_up_fp8",
                "bulk_moe_gate_up_held_head",
                "bulk_moe_rows_down",
                "bulk_moe_rows_gate_up",
                "bulk_moe_rows_gate_up_capped",
                "bulk_moe_swiglu_fp8",
                "bulk_split_bf16",
            ],
            Self::BulkScan => &[
                "bulk_gdn_conv",
                "bulk_gdn_conv_held",
                "bulk_gdn_conv_state",
                "bulk_gdn_conv_typed",
                "bulk_gdn_gate",
                "bulk_gdn_gate_held",
                "bulk_gdn_gate_typed",
                "bulk_gdn_prep",
                "bulk_gdn_prep_held",
                "bulk_gdn_scan",
                "bulk_gdn_scan_128_256",
                "bulk_gdn_scan_64_64",
                "bulk_kda_prep",
                "bulk_kda_prep_held",
                "bulk_kda_scan",
                "bulk_kda_scan_128_256",
                "bulk_kda_scan_64_64",
                "bulk_residual_conv",
                "bulk_residual_conv_dynamic",
                "bulk_residual_conv_held",
                "bulk_residual_conv_state_bf16",
                "bulk_residual_conv_stream",
            ],
            Self::Dflash2 => &[
                "q4d_attn",
                "q4d_attn_span_chunk",
                "q4d_attn_span_merge",
                "q4d_block_embed",
                "q4d_capture",
                "q4d_conv",
                "q4d_kv_ring",
                "q4d_select",
                "q4d_topk_final",
                "q4d_topk_partial",
            ],
            Self::BlockPrefill => &[
                "block_prefill_bf16_mma",
                "block_prefill_bf16_mma_bf16a",
                "block_prefill_bf16_wide",
                "block_prefill_bf16_wide_bf16a",
                "block_prefill_bf16_wide_held",
                "block_prefill_bf16_wide_bf16a_held",
                "block_prefill_bf16_wide_mix",
                "block_prefill_bf16_wide_bf16a_mix",
                "block_prefill_bf16_wide_bf16a_mix16",
                "block_prefill_bf16_wide_a16",
                "block_prefill_fp8b128_mma",
                "block_prefill_fp8b128_mma_bf16a",
                "block_prefill_fp8b128_mma_held",
                "block_prefill_fp8b128_mma_bf16a_held",
                "block_prefill_exact_bf16",
                "block_prefill_skinny_bf16_1",
                "block_prefill_skinny_bf16_2",
                "block_prefill_skinny_bf16_3",
                "block_prefill_skinny_bf16_4",
                "block_prefill_skinny_bf16_a16_1",
                "block_prefill_skinny_bf16_a16_2",
                "block_prefill_skinny_bf16_a16_3",
                "block_prefill_skinny_bf16_a16_4",
                "block_prefill_q8_mma",
                "block_prefill_q8_mma_held",
                "block_quantise_rows",
            ],
            Self::SparseMla => &[
                "sparse_mla_heads_bf16_mma",
                "sparse_mla_heads_fp8b128_mma",
                "sparse_mla_index_scores",
                "sparse_mla_attend",
                "sparse_mla_attend_bf16a",
            ],
            Self::BlockRoutedExperts => &[
                "block_experts_fp8b128_mma",
                "block_experts_fp8b128_mma_bf16a",
                "block_experts_q8_mma",
                "block_experts_q8_mma_bf16o",
                "block_experts_swiglu",
                "block_experts_swiglu_q8",
                "block_experts_q8_swiglu_mma",
            ],
            Self::TemporalVision => &[
                "opt_vision_attn",
                "opt_vision_gemm",
                "opt_vision_head_rmsnorm",
                "opt_vision_layernorm_gelu",
                "opt_vision_swiglu_merger",
                "opt_vision_merge_2x2",
                "opt_vision_patchify_temporal",
                "opt_vision_rmsnorm_eps",
                "opt_vision_rope",
                "opt_vision_swiglu_clamped",
            ],
            Self::AxialVision => &[
                "opt_vision_attn",
                "opt_vision_gemm",
                "opt_vision_layer_scale_add",
                "opt_vision_layernorm_bias",
                "opt_vision_patchify_padded",
                "opt_vision_rope_axial",
                "opt_vision_span_rows",
            ],
            Self::CentredVision => &[
                "opt_vision_attn",
                "opt_vision_gemm",
                "opt_vision_layernorm_bias",
                "opt_vision_patchify_temporal_centred",
                "opt_vision_rope",
            ],
            Self::Decode => &[
                "decode_fp8b128_rows",
                "token_expert_gemv_e4m3_block",
                "token_gemv_tiled_bf16_mma_n1",
                "token_gemv_tiled_bf16_mma_n2",
                "token_gemv_tiled_bf16_mma_n4",
                "token_gemv_tiled_bf16_parts",
                "token_gemv_tiled_e4m3_block",
                "token_gemv_tiled_e4m3_block_mma_n1",
                "token_gemv_tiled_e4m3_block_mma_n2",
                "token_gemv_tiled_e4m3_block_mma_n4",
                "token_gemv_tiled_packed_mma_n1",
                "token_gemv_tiled_packed_mma_n2",
                "token_gemv_tiled_packed_mma_n4",
                "token_gemv_tiled_packed_parts",
                "token_sparse_index_scores",
                "token_sparse_mla_absorb",
                "token_sparse_mla_attend",
                "token_sparse_mla_cache",
                "token_sparse_mla_cache_fp8",
                "token_sparse_mla_mix",
                "token_sparse_mla_project",
                "token_sparse_mla_scores",
                "token_sparse_mla_softmax",
                "token_sparse_pick",
                "token_sparse_pool",
                "token_layer_norm",
                "token_mhc_head",
                "token_mhc_in",
                "token_mhc_post",
                "token_noaux_router",
                "token_prefetch_l2",
                "token_quantise_e4m3_blocks",
                "token_swiglu_limited",
            ],
            Self::MoePlan => &["moe_plan"],
            Self::RelativeStack => &[
                // kernels/relative_attention_sm121.cu: the relative attention.
                "relative_attn_decode",
                "relative_attn_key_scales",
                "relative_attn_merge",
                "relative_attn_mix",
                "relative_attn_mma",
                "relative_attn_mma_bf16",
                "relative_attn_part",
                "relative_attn_prefill",
                "relative_attn_prepare",
                "relative_attn_scored_part",
                "relative_attn_scores",
                "relative_attn_window",
                "relative_gate_rows",
                "relative_typed_rows",
                // kernels/short_conv_sm121.cu: the short convolutions and the block-attention
                // residual.
                "block_residual",
                "block_residual_chain_q1_n0",
                "block_residual_chain_q1_n1",
                "block_residual_chain_q1_n3",
                "block_residual_chain_q3_n0",
                "block_residual_chain_q3_n1",
                "block_residual_chain_q3_n3",
                "block_residual_mix",
                "block_residual_retire",
                "block_residual_stats",
                "short_conv",
                "short_conv_decode",
                "short_conv_dynamic",
                "short_conv_dynamic_decode",
                "short_conv_history_copy",
                "short_conv_history_restore",
                // kernels/softcap_epilogue_sm121.cu: the softcapped epilogues and the seam kernels.
                "epilogue_amax_fold",
                "epilogue_expert_mix",
                "epilogue_expert_mix_wire",
                "epilogue_expert_mix_wire_narrow",
                "epilogue_join_pieces",
                "epilogue_kv_store",
                "epilogue_logit_softcap",
                "epilogue_logit_softcap_scores",
                "epilogue_pack_mxfp8_rows",
                "epilogue_pack_nvfp4_rows",
                "epilogue_position_taus",
                "epilogue_quantize_mxfp8_rows",
                "epilogue_quantize_nvfp4_rows",
                "epilogue_quantize_nvfp4_static_rows",
                "epilogue_residual_add",
                "epilogue_residual_add_held",
                "epilogue_row_amax",
                "epilogue_softcapped_swiglu",
                "epilogue_summary_push",
                "epilogue_widen_f32",
                // kernels/scaled_experts_sm121.cu: the routed experts' own formats and the sigmoid
                // router.
                "expert_band_shares",
                "expert_mxfp8_band",
                "expert_mxfp8_items",
                "expert_mxfp8_matvec",
                "expert_mxfp8_pairs",
                "expert_nvfp4_band",
                "expert_nvfp4_items",
                "expert_nvfp4_matvec",
                "expert_nvfp4_pairs",
                "expert_router_topk",
                // kernels/draft_round_sm121.cu: the DSpark drafter's own stages.
                "draft_add_round",
                "draft_capture",
                "draft_context",
                "draft_markov_gates",
                "draft_markov_input",
                "draft_markov_last",
                "draft_markov_local",
                "draft_markov_logits",
                "draft_masks",
                "draft_mix_norm",
                "draft_norm",
                "draft_rope",
                "draft_round",
                "draft_swiglu",
                // kernels/opt_exchange_sm121.cuh: the direct-RDMA exchange's device side.
                "opt_exchange_collect",
                "opt_exchange_stage_bf16",
                // kernels/opt_vision_sm121.cu: the vision tower's bodies, the GEMM and attention
                // DeepSeek's tower runs and the four stages Inkling-2's ViT adds.
                "opt_vision_attn",
                "opt_vision_gemm",
                "opt_vision_layer_scale_add",
                "opt_vision_layernorm_bias",
                "opt_vision_patchify_padded",
                "opt_vision_rope_axial",
            ],
            Self::Dory => &[
                "dory_attn_combine",
                "dory_attn_mma128",
                "dory_attn_mma16",
                "dory_attn_mma256",
                "dory_attn_mma64",
                "dory_attn_split",
                "dory_justnorm",
                "dory_logit_scale",
                "dory_loop_combine",
                "dory_mlp_epilogue",
                "dory_mma_wide",
                "dory_mma_wide4",
                "dory_rope_norm",
                "dory_rope_norm_lanes",
                "dory_slerp",
            ],
            Self::Rocenante => &["rocenante_oneshot_allreduce_bf16_tp4"],
            Self::Deepseek => &[
                "b12x_bf16a_mxfp8w_dense_sm121",
                "b12x_bf16a_mxfp8w_wo_a_sm121",
                "b12x_hostw_gemv_m1_bf16w_f32o_sm121",
                "b12x_hostw_gemv_m1_bf16w_sm121",
                "b12x_hostw_gemv_m1_f32w_f32o_sm121",
                "b12x_mxfp4_moe_sm121",
                "b12x_mxfp4_moe_stored_sm121",
                "b12x_mxfp8_dense_m1_sm121",
                "b12x_mxfp8_dense_par_k_sm121",
                "b12x_mxfp8_dense_sm121",
                "b12x_mxfp8_dense_split_k_combine_sm121",
                "b12x_mxfp8_dense_split_k_sm121",
                "b12x_mxfp8_dense_tile_sm121",
                "b12x_mxfp8_dense_warp_sm121",
                "b12x_mxfp8_gemv_m1_f32a_f32o_sm121",
                "b12x_mxfp8_gemv_m1_nf_f32a_sm121",
                "b12x_mxfp8_gemv_m1_nf_sm121",
                "b12x_mxfp8_gemv_m1_sm121",
                "b12x_mxfp8_wo_a_batched_perrow_sm121",
                "b12x_mxfp8_wo_a_batched_sm121",
                "b12x_mxfp8_wo_a_sm121",
                "b12x_mxfp8_wo_a_tile_sm121",
                "b12x_mxfp8_wo_a_warp_sm121",
                "cert_lm_head_batched_sm121",
                "cert_lm_head_sm121",
                "compressed_append_sm121",
                "compressed_selected_fill_sm121",
                "engram_embed_sm121",
                "engram_gate_write_sm121",
                "engram_narrow_bf16",
                "engram_widen_f32",
                "engram_wkv_sm121",
                "engram_write_bf16",
                "flash_mla_csa2_ring_sm121",
                "flash_mla_csa2_seq_batched_sm121",
                "flash_mla_csa2_seq_sm121",
                "flash_mla_csa2_sm121",
                "fp4_round_trip_bf16_to_f32",
                "hc_pre_collapse_bf16",
                "k_norm_f32_to_bf16",
                "kv_append_bf16",
                "kv_norm_rope_bf16",
                "lm_head_reduce_batched_sm121",
                "lm_head_reduce_sm121",
                "mega_mhc_fused_bf16_batched_sm121",
                "mega_mhc_fused_bf16_sm121",
                "mega_mhc_init_sm121",
                "mhc_attn_residual",
                "mhc_entry_bf16",
                "mhc_ffn_epilogue",
                "mhc_ffn_seams",
                "moe_expert_stage_sm121",
                "moe_plan",
                "moe_routed_combine_sm121",
                "moe_router_sm121",
                "moe_router_topk_sm121",
                "mxfp8_quantize_activations_sm121",
                // kernels/routed_format_sm121.cu: the stored-format routed-expert route, one
                // gate/up and down pair a stored format and tensor-wide convention, plus the
                // row widener the BF16-activation arms read.
                "routed_format_down_fp8_bf16_sm121",
                "routed_format_down_fp8_sm121",
                "routed_format_down_mxfp8_row_sm121",
                "routed_format_down_nvfp4_outer_sm121",
                "routed_format_down_nvfp4_folded_sm121",
                "routed_format_gate_up_fp8_bf16_sm121",
                "routed_format_gate_up_fp8_sm121",
                "routed_format_gate_up_mxfp8_row_sm121",
                "routed_format_gate_up_nvfp4_outer_sm121",
                "routed_format_gate_up_nvfp4_folded_sm121",
                "routed_format_widen_sm121",
                "opt_bulk_attn",
                "opt_bulk_engram_embed",
                "opt_bulk_engram_post",
                "opt_bulk_fp4_pack",
                "opt_bulk_mhc_partials",
                "opt_bulk_mhc_post_partials",
                "opt_bulk_mhc_tail",
                "opt_bulk_seam_derive",
                "opt_draft_attn",
                "opt_draft_embed_blocks",
                "opt_draft_fold_prob",
                "opt_draft_fold_seqs",
                "opt_draft_head_fp8",
                "opt_draft_head_fp4t",
                "opt_draft_head_fp8t",
                "opt_draft_logits",
                "opt_draft_logits_fp8",
                "opt_draft_markov",
                "opt_draft_markov_fold_seqs_mma",
                "opt_draft_markov_seqs",
                "opt_draft_markov_seqs_mma",
                "opt_draft_norm_quant",
                "opt_draft_norm_quant_normed",
                "opt_draft_pick_prob",
                "opt_draft_pick_seqs",
                "opt_draft_taps",
                "opt_engram_gate_write",
                "opt_engram_wkv",
                "opt_exchange_collect",
                "opt_exchange_stage_bf16",
                "opt_flash_mla_csa2_seq",
                "opt_gemv_bf16a_bf16o_t1",
                "opt_gemv_bf16a_bf16o_t2",
                "opt_gemv_bf16a_bf16o_t4",
                "opt_gemv_bf16a_bf16o_t8",
                "opt_gemv_f32a_bf16o_t1",
                "opt_gemv_f32a_bf16o_t2",
                "opt_gemv_f32a_bf16o_t4",
                "opt_gemv_f32a_bf16o_t8",
                "opt_gemv_f32a_f32o_t1",
                "opt_gemv_f32a_f32o_t2",
                "opt_gemv_f32a_f32o_t4",
                "opt_gemv_f32a_f32o_t8",
                "opt_gemv_fp8a_bf16o_t1",
                "opt_gemv_fp8a_bf16o_t2",
                "opt_gemv_fp8a_bf16o_t4",
                "opt_gemv_fp8a_bf16o_t8",
                "opt_gemv_fp8a_f32o_t1",
                "opt_gemv_fp8a_f32o_t8",
                "opt_gemv_mma_bf16a_bf16o_m1",
                "opt_gemv_mma_bf16a_bf16o_m2",
                "opt_gemv_mma_bf16a_fp8q_m1",
                "opt_gemv_mma_bf16a_fp8q_m2",
                "opt_gemv_mma_fp8a_bf16o_m1",
                "opt_gemv_mma_fp8a_bf16o_m1_p7",
                "opt_gemv_mma_fp8a_f32o_m1",
                "opt_gemv_mma_fp8a_f32o_m1_p7",
                "opt_gemv_mma_fp8a_swiglu_fp8o_m1",
                "opt_gemv_rows_bf16a_bf16o_r8c1",
                "opt_gemv_rows_bf16a_bf16o_r8c2",
                "opt_gemv_rows_f32a_f32o_r4c1",
                "opt_gemv_rows_f32a_f32o_r4c2",
                "opt_gemv_rows_fp8a_bf16o_r4c1",
                "opt_gemv_rows_fp8a_bf16o_r8c1",
                "opt_gemv_rows_fp8a_bf16o_r8c2",
                "opt_k_norm_rows",
                "opt_kv_norm_rope",
                "opt_head_screen_build",
                "opt_head_screen_exact",
                "opt_head_screen_fp8t_build",
                "opt_head_screen_fp8t_mma",
                "opt_head_screen_fp8t_rows",
                "opt_head_screen_mma",
                "opt_head_screen_mma_m8",
                "opt_head_screen_rows",
                "opt_lm_head",
                "opt_mhc_post",
                "opt_mhc_seam",
                "opt_mma_bf16a_bf16o",
                "opt_mma_bf16a_f32o",
                "opt_mma_bf16a_fp8row_f32o",
                "opt_mma_f32a_bf16o",
                "opt_mma_f32a_f32o",
                "opt_mma_fp8_bf16o",
                "opt_mma_fp8_f32o",
                "opt_mma_fp8_rows_bf16o",
                "opt_mma_fp8_rowscale_f32o",
                "opt_mma_head_fp4t_f32o",
                "opt_mma_head_fp4t_m16_f32o",
                "opt_mma_head_fp8t_f32o",
                "opt_mma_hostw_bf16a_bf16w",
                "opt_mma_hostw_bf16a_bf16w_f32o",
                "opt_mma_hostw_bf16a_f32w_f32o",
                "opt_mma_hostw_bf16w",
                "opt_mma_hostw_bf16w_f32o",
                "opt_mma_hostw_f32w_f32o",
                "opt_mma_index_scores",
                "opt_mma_index_scores_cert",
                "opt_mma_moe_combine",
                "opt_mma_moe_down",
                "opt_mma_moe_gate_up",
                "opt_mma_router_dots",
                "opt_mma_router_topk",
                "opt_moe_combine_k3_sm121",
                "opt_moe_combine_sm121",
                "opt_moe_down_combine_k3_sm121",
                "opt_moe_down_combine_sm121",
                "opt_moe_down_dedup_mma_sm121",
                "opt_moe_down_dedup_sm121",
                "opt_moe_gate_up_dedup_k3_mma_sm121",
                "opt_moe_gate_up_dedup_k3_sm121",
                "opt_moe_gate_up_dedup_mma_sm121",
                "opt_moe_gate_up_dedup_sm121",
                "opt_moe_gate_up_k3_sm121",
                "opt_moe_gate_up_sm121",
                "opt_moe_plan_sm121",
                "opt_moe_scale_records_sm121",
                "opt_pool_rows",
                "opt_ref_select",
                "opt_ref_select_fast",
                "opt_ref_select_pre",
                "opt_rmsnorm_bf16",
                "opt_rmsnorm_quant_bf16",
                "opt_rope_heads_bf16",
                "opt_router_e128k3_sm121",
                "opt_router_mma_stage1_sm121",
                "opt_router_sm121",
                "opt_router_stage1_e128_sm121",
                "opt_router_stage1_sm121",
                "opt_router_stage2_e128k3_sm121",
                "opt_router_stage2_sm121",
                "opt_rows_argmax_fold",
                "opt_rows_argmax_pick",
                "opt_rows_attn",
                "opt_rows_attn_scores",
                "opt_rows_attn_softmax",
                "opt_rows_attn_values",
                "opt_rows_attn_values_rope",
                "opt_rows_embed_own",
                "opt_rows_embed_stream",
                "opt_rows_embed_table",
                "opt_rows_engram_post",
                "opt_rows_engram_wkv",
                "opt_rows_engram_wkv_s",
                "opt_rows_group_append",
                "opt_rows_group_keys",
                "opt_rows_group_pool",
                "opt_rows_hc_pre_collapse",
                "opt_rows_hostw_bf16w",
                "opt_rows_hostw_bf16w_f32o",
                "opt_rows_hostw_bf16w_f32o_ring",
                "opt_rows_hostw_f32w_f32o",
                "opt_rows_hostw_f32w_f32o_ring",
                "opt_rows_inv_rope",
                "opt_rows_kv",
                "opt_rows_kv_rope",
                "opt_rows_lm_head",
                "opt_rows_mhc_partials_rb1",
                "opt_rows_mhc_partials_rb2",
                "opt_rows_mhc_partials_rb4",
                "opt_rows_mhc_post_partials_rb1",
                "opt_rows_mhc_post_partials_rb2",
                "opt_rows_mhc_post_partials_rb4",
                "opt_rows_mhc_post_partials_ranks_rb1",
                "opt_rows_mhc_post_partials_ranks_rb2",
                "opt_rows_mhc_post",
                "opt_rows_mhc_post_ranks",
                "opt_rows_mhc_seam",
                "opt_rows_mhc_tail",
                "opt_rows_prefetch_l2",
                "opt_rows_prologue_bf16",
                "opt_rows_rank_permute",
                "opt_rows_shared_swiglu",
                "opt_rows_shared_swiglu_fp8",
                "opt_rows_store_u32",
                "opt_rows_topc",
                "opt_select_rows",
                "opt_select_rows_bf16",
                "opt_select_rows_tab",
                "opt_select_scores",
                "opt_select_scores_rows",
                "opt_select_scores_seg",
                "opt_select_scores_segs",
                "opt_sum_ranks_bf16",
                "opt_vision_attn",
                "opt_vision_gemm",
                "opt_vision_patchify",
                "opt_vision_patchify_16",
                "opt_vision_rmsnorm",
                "opt_vision_rope",
                "opt_vision_route",
                "opt_vision_span_rows",
                "opt_vision_swiglu",
                "opt_vision_unfold",
                "pool_group_f32",
                "ref_select_sm121",
                "rmsnorm_sm121",
                "rope_rotate_bf16",
                "rope_rotate_rows_bf16",
                "routed_gate_up_sm121",
                "scale_index_weights_bf16_to_f32",
                "shared_swiglu_f32",
                "swiglu_mxfp8_quant_sm121",
                "swiglu_mxfp8_quant_weighted_sm121",
                "w8a8_prologue_bf16_e4m3",
                "w8a8_prologue_e4m3",
                "window_quant_fp8_bf16",
                "dense_format_bf16a_bf16o_bf16_sm121",
                "dense_format_bf16a_bf16o_fp8_bf16_sm121",
                "dense_format_bf16a_bf16o_fp8_sm121",
                "dense_format_bf16a_f32o_bf16_sm121",
                "dense_format_bf16a_f32o_fp8_bf16_sm121",
                "dense_format_bf16a_f32o_fp8_sm121",
                "dense_format_f32a_bf16o_bf16_sm121",
                "dense_format_f32a_bf16o_fp8_bf16_sm121",
                "dense_format_f32a_bf16o_fp8_sm121",
                "dense_format_f32a_f32o_bf16_sm121",
                "dense_format_f32a_f32o_fp8_bf16_sm121",
                "dense_format_f32a_f32o_fp8_sm121",
                "routed_format_down_fp8_bf16_sm121",
                "routed_format_down_fp8_sm121",
                "routed_format_down_mxfp8_row_sm121",
                "routed_format_down_nvfp4_outer_sm121",
                "routed_format_down_nvfp4_folded_sm121",
                "routed_format_gate_up_fp8_bf16_sm121",
                "routed_format_gate_up_fp8_sm121",
                "routed_format_gate_up_mxfp8_row_sm121",
                "routed_format_gate_up_nvfp4_outer_sm121",
                "routed_format_gate_up_nvfp4_folded_sm121",
                "routed_format_widen_sm121",
            ],
        }
    }
    /// The block-drafter domain image (`Dflash2`).
    pub const DRAFTER: Self = Self::Dflash2;

    /// The image's bytes, empty when this build or this process carries none.
    #[must_use]
    pub fn bytes(self) -> &'static [u8] {
        match self {
            Self::Token => token_cubin(),
            Self::TokenAttention => token_attention_cubin(),
            Self::TokenExperts => token_experts_cubin(),
            Self::BulkPrefill => bulk_prefill_cubin(),
            Self::BulkScan => bulk_scan_cubin(),
            Self::Dflash2 => dflash2_cubin(),
            Self::BlockPrefill => block_prefill_cubin(),
            Self::SparseMla => sparse_mla_cubin(),
            Self::BlockRoutedExperts => block_routed_experts_cubin(),
            Self::Decode => decode_cubin(),
            Self::MoePlan => moe_plan_cubin(),
            Self::RelativeStack => relative_stack_cubin(),
            Self::Dory => dory_cubin(),
            // DeepSeek loads its kernels through the shared driver from the PTX set; the GLM,
            // axial and Qwen vision towers' images are built beside it by scripts/build-cubins.sh
            // and loaded from the same run-time directory; the RoCEnante path compiles its own
            // image at run time.
            Self::Deepseek
            | Self::TemporalVision
            | Self::AxialVision
            | Self::CentredVision
            | Self::Rocenante => &[],
        }
    }

    /// Whether this build embeds the image.
    #[must_use]
    pub fn available(self) -> bool {
        !self.bytes().is_empty()
    }

    /// The image's stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Token => "token_sm121",
            Self::TokenAttention => "token_attention_sm121",
            Self::TokenExperts => "token_experts_sm121",
            Self::BulkPrefill => "bulk_prefill_sm121",
            Self::BulkScan => "bulk_scan_sm121",
            Self::Dflash2 => "dflash2_sm121",
            Self::BlockPrefill => "block_prefill_sm121",
            Self::SparseMla => "sparse_mla_sm121",
            Self::BlockRoutedExperts => "block_routed_experts_sm121",
            Self::Decode => "decode_sm121",
            Self::TemporalVision => "temporal_vision_sm121",
            Self::AxialVision => "axial_vision_sm121",
            Self::CentredVision => "centred_vision_sm121",
            Self::MoePlan => "moe_plan_sm121",
            Self::RelativeStack => "relative_stack_sm121",
            Self::Dory => "dory_sm121",
            Self::Deepseek => "deepseek_ptx",
            Self::Rocenante => "rocenante_oneshot_sm121",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_image_has_a_stable_name_and_a_consistent_availability_bit() {
        for image in [
            Image::Token,
            Image::TokenAttention,
            Image::TokenExperts,
            Image::BulkPrefill,
            Image::BulkScan,
            Image::Dflash2,
            Image::BlockPrefill,
            Image::SparseMla,
            Image::BlockRoutedExperts,
            Image::Decode,
            Image::Deepseek,
            Image::Dory,
            Image::RelativeStack,
            Image::Rocenante,
            Image::TemporalVision,
            Image::AxialVision,
            Image::CentredVision,
        ] {
            assert!(!image.name().is_empty());
            assert_eq!(image.available(), !image.bytes().is_empty());
        }
        assert_eq!(Image::DRAFTER, Image::Dflash2);
    }
}
