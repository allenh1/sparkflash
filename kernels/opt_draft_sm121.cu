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

// kernels/opt_draft_sm121.cu
//
// The on-device DSpark drafter's own kernels (crates/sparkflash-cli/src/tp4_forward/draft.rs). The
// drafter does not have to match a reference bit for bit: only its acceptance length matters, so
// these follow the reference's operations (forward/mtp.rs, attention.rs dspark_attention_forward)
// without the per-expression rounding contract of the verify kernels.
//
//   opt_draft_taps        the hc-mean of a row's stream into one tap slot (grid 20 x rows).
//   opt_draft_norm_quant  RMSNorm of f32 rows by a bf16 weight, then the MX FP8 activation codes
//                         (grid rows). opt_draft_norm_quant_normed also writes the normed rows as
//                         f32 for the dense format route, from its own cubin (opt_draft_dense).
//   opt_draft_attn        the block attention: every row of the block attends the stage ring's last
//                         min(d, 128) positions and all of the block's own rows (grid heads x rows;
//                         with a row table, several sequences' blocks).
//   opt_draft_logits      the head logits of a pass's rows over the rank's vocabulary slice.
//   opt_draft_head_fp8    the head slice as E4M3 codes + ue8m0 per 32 (once, at the first draft).
//   opt_draft_logits_fp8  opt_draft_logits over that copy: half the bytes of the bf16 head.
//   opt_draft_head_fp8t   the same copy in opt_mma_head_fp8t_f32o's 128-entry tiles.
//   opt_draft_markov      one sequential draft step: base logits of row i plus the Markov bias of
//                         ids[i], chunk maxima for opt_rows_argmax_fold and each chunk's softmax mass.
//   opt_draft_fold_prob   the chunk maxima and masses of one step folded into this rank's slot.
//   opt_draft_pick_prob   the cross-rank pick (opt_rows_argmax_pick's rule) and the pick's softmax
//                         probability, which the host uses to choose the verify depth.
//   opt_draft_embed_blocks, opt_draft_markov_seqs, opt_draft_fold_seqs, opt_draft_pick_seqs
//                         several sequences' blocks in one pass: the anchors' rows, and each Markov
//                         step over every sequence at once (one read of the Markov head).

#include "opt_pdl_sm121.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "m4_common_sm121.cuh"
#include "opt_common_sm121.cuh"

// The shared header's helpers, under the names this image used.
#define od_e4m3x4 opt_e4m3x4
#define od_warp_sum opt_warp_sum
#define od_ldw opt_ldw
#define od_dot8 opt_dot8_bf16
#include "opt_sample_sm121.cuh"
#include "m4_activation_quant_sm121.cuh"

// The model shapes are instance arguments (kernels/instances.toml): the source has no default
// width, stream count, tap count, attention latent, window or Markov rank. Each entry below is
// gated on its own instance's macros, so the released cubin keeps exactly the symbols the forward
// loads and a second shape can be built into a cubin of its own.
#if     !defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_NORM_QUANT_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_NORM_QUANT_NORMED_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_ATTN_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_HEAD_FP8_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_HEAD_FP8T_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_FP8_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_FOLD_PROB_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_PICK_PROB_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_EMBED_BLOCKS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_MMA_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_FOLD_SEQS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_PICK_SEQS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_NORMS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_BOUND_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_MMA_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_BASE_LOGITS_MAX_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_S0_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_WAVE_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_TOP2_CS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_PICK_TOP2_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_TOPK_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_RESCORE_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_4096H2C2T_SM121_HIDDEN)
#error "opt_draft_sm121.cu: no instance macros; every shape is an argument from kernels/instances.toml"
#endif

__device__ __forceinline__ float od_bf16lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float od_bf16hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }




// Row y: taps_all + y * TAPS * HIDDEN + tap * HIDDEN = mean over the hc copies of
// stream_all + y * HC * HIDDEN.
#define OD_TAPS_ENTRY(NAME)                                                                   \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                   \
        const float *__restrict__ stream_all, float *__restrict__ taps_all,                   \
        const uint32_t tap) {                                                                 \
        OPT_PDL_ENTRY();                                                                      \
        const uint32_t column = blockIdx.x * 256u + threadIdx.x;                              \
        if (column >= OD_HIDDEN) return;                                                      \
        const uint32_t y = blockIdx.y;                                                        \
        const float *stream = stream_all + (uint64_t)y * OD_HC * OD_HIDDEN;                   \
        float sum = 0.0f;                                                                     \
        _Pragma("unroll")                                                                     \
        for (uint32_t c = 0; c < OD_HC; ++c) sum += stream[c * OD_HIDDEN + column];           \
        taps_all[(uint64_t)y * OD_TAPS * OD_HIDDEN + tap * OD_HIDDEN + column] =               \
            sum / (float)OD_HC;                                                               \
    }

#if defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_HC) && defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_TAPS)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_TAPS_HIDDEN
#define OD_HC SPARK_INSTANCE_OPT_DRAFT_TAPS_HC
#define OD_TAPS SPARK_INSTANCE_OPT_DRAFT_TAPS_TAPS
static_assert(OD_HIDDEN % 32u == 0u, "the quantiser blocks are 32 wide");
static_assert(OD_HC > 0u, "the stream count is positive");
static_assert(OD_TAPS > 0u, "the tap count is positive");
OD_TAPS_ENTRY(opt_draft_taps)
#undef OD_TAPS
#undef OD_HC
#undef OD_HIDDEN
#endif

// The second-shape build proof (kernels/instances.toml): a 4096-wide stream with two copies and
// two taps, into its own cubin. Nothing loads it; it shows the same body takes other values.
#if defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_4096H2C2T_SM121_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_4096H2C2T_SM121_HC) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_TAPS_4096H2C2T_SM121_TAPS)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_TAPS_4096H2C2T_SM121_HIDDEN
#define OD_HC SPARK_INSTANCE_OPT_DRAFT_TAPS_4096H2C2T_SM121_HC
#define OD_TAPS SPARK_INSTANCE_OPT_DRAFT_TAPS_4096H2C2T_SM121_TAPS
static_assert(OD_HIDDEN % 32u == 0u, "the quantiser blocks are 32 wide");
static_assert(OD_HC > 0u, "the stream count is positive");
static_assert(OD_TAPS > 0u, "the tap count is positive");
OD_TAPS_ENTRY(opt_draft_taps_4096h2c2t_sm121)
#undef OD_TAPS
#undef OD_HC
#undef OD_HIDDEN
#endif

#undef OD_TAPS_ENTRY

// Row y: x_all + y * HIDDEN normalised by weight, rounded to bf16, then quantised in 32-value
// blocks (UE8M0 scale, E4M3 codes) into codes_all + y * HIDDEN and scales_all + y * HIDDEN/32.
// The one body serves both entries: the released opt_draft_norm_quant, and the dense format
// route's opt_draft_norm_quant_normed, which also writes the unquantised (BF16-rounded) row to
// normed_all. That row may be x itself: each value is read and written by the one thread, in
// that order, so the normed entry's x is not __restrict__. The normed entry is compiled into
// its own cubin, so the released cubin keeps its bytes.
template <uint32_t HIDDEN, bool NORMED>
__device__ __forceinline__ void od_norm_quant_rows(
    const float *x_all,
    const __nv_bfloat16 *__restrict__ weight,
    const float eps,
    uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all,
    float *normed_all) {
    static_assert(HIDDEN % 32u == 0u, "the quantiser blocks are 32 wide");
    __shared__ float s_part[8];
    const uint32_t y = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const float *x = x_all + (uint64_t)y * HIDDEN;
    float sum = 0.0f;
    for (uint32_t c = t; c < HIDDEN; c += 256u) sum = fmaf(x[c], x[c], sum);
    sum = od_warp_sum(sum);
    if (lane == 0u) s_part[warp] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_part[w];
    const float inv = rsqrtf(total / (float)HIDDEN + eps);
    uint8_t *codes = codes_all + (uint64_t)y * HIDDEN;
    uint8_t *scales = scales_all + (uint64_t)y * (HIDDEN / 32u);
    for (uint32_t qb = warp; qb < HIDDEN / 32u; qb += 8u) {
        const uint32_t c = qb * 32u + lane;
        const float v = __bfloat162float(__float2bfloat16_rn(x[c] * inv * __bfloat162float(weight[c])));
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t scale = spark_act_quant_scale_code(amax);
        const float inv_scale = 1.0f / spark_ue8m0_decode(scale);
        codes[c] = spark_fp8_e4m3_encode(v * inv_scale);
        if (lane == 0u) scales[qb] = scale;
        if constexpr (NORMED) normed_all[(uint64_t)y * HIDDEN + c] = v;
    }
}

#if defined(SPARK_INSTANCE_OPT_DRAFT_NORM_QUANT_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_draft_norm_quant(
    const float *__restrict__ x_all,
    const __nv_bfloat16 *__restrict__ weight,
    const float eps,
    uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all) {
    OPT_PDL_ENTRY();
    od_norm_quant_rows<SPARK_INSTANCE_OPT_DRAFT_NORM_QUANT_HIDDEN, false>(
        x_all, weight, eps, codes_all, scales_all, nullptr);
}
#endif

#if defined(SPARK_INSTANCE_OPT_DRAFT_NORM_QUANT_NORMED_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_draft_norm_quant_normed(
    const float *x_all,
    const __nv_bfloat16 *__restrict__ weight,
    const float eps,
    uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all,
    float *normed_all) {
    OPT_PDL_ENTRY();
    od_norm_quant_rows<SPARK_INSTANCE_OPT_DRAFT_NORM_QUANT_NORMED_HIDDEN, true>(
        x_all, weight, eps, codes_all, scales_all, normed_all);
}
#endif

// ---------------------------------------------------------------------------------------------
// Block attention. The stage ring is linear (slot = position): the main rows' KV at their own
// positions, and the block's rows written at d .. d + rows - 1 just before this launch, so the keys
// of every row are the one contiguous range [max(d, 128) - 128, d + rows). The block is not causal
// inside itself (model.py:1021-1029). With a row table (several sequences' blocks in one launch, as
// opt_rows_kv reads it: row y's {lane offset in bytes, position}) row y's block is rows
// y - y % block_rows .. + block_rows, at its first row's position in the ring at row y's offset.
// ---------------------------------------------------------------------------------------------
#define OD_A_THREADS 256u
#define OD_A_WARPS 8u

#if defined(SPARK_INSTANCE_OPT_DRAFT_ATTN_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_ATTN_HC) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_ATTN_TAPS) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_ATTN_LATENT) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_ATTN_WINDOW) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_ATTN_MARKOV_RANK)
#define OD_A_LATENT SPARK_INSTANCE_OPT_DRAFT_ATTN_LATENT
#define OD_A_WINDOW SPARK_INSTANCE_OPT_DRAFT_ATTN_WINDOW
#define OD_A_WSCALES (OD_A_LATENT / 32u)
#define OD_A_MAX_KEYS (OD_A_WINDOW + 32u)
static_assert(OD_A_LATENT % 32u == 0u, "the KV scale blocks are 32 values");
static_assert(OD_A_LATENT % 128u == 0u, "a lane holds latent/32 values, four to a float4");
static_assert(OD_A_LATENT % OD_A_THREADS == 0u, "the latent divides the block");
static_assert(OD_A_WINDOW > 0u, "the attention window is positive");

// One slot of the ring: latent/32 E4M3 codes per lane, scaled by the slot's ue8m0 code.
__device__ __forceinline__ void od_row16(const uint8_t *__restrict__ codes_base,
                                         const uint8_t *__restrict__ scales_base, uint32_t slot,
                                         uint32_t lane, float k[OD_A_LATENT / 32u]) {
    constexpr uint32_t VALUES = OD_A_LATENT / 32u;
    const uint4 codes = __ldg(reinterpret_cast<const uint4 *>(codes_base + (uint64_t)slot * OD_A_LATENT) + lane);
    const float scale = spark_ue8m0_decode(scales_base[(uint64_t)slot * OD_A_WSCALES + (lane >> 1)]);
    od_e4m3x4(codes.x, k);
    od_e4m3x4(codes.y, k + 4);
    od_e4m3x4(codes.z, k + 8);
    od_e4m3x4(codes.w, k + 12);
#pragma unroll
    for (uint32_t i = 0; i < VALUES; ++i) k[i] = __bfloat162float(__float2bfloat16_rn(k[i] * scale));
}

extern "C" __global__ void __launch_bounds__(OD_A_THREADS) opt_draft_attn(
    const __nv_bfloat16 *__restrict__ q_all,  // [rows][heads][512], rotated
    const uint8_t *__restrict__ ring_codes,   // the stage ring, slot = position
    const uint8_t *__restrict__ ring_scales,
    const float *__restrict__ sink,           // [heads] of this rank
    __nv_bfloat16 *__restrict__ out_all,      // [rows][heads][512]
    const uint32_t block_d,
    const uint64_t *__restrict__ row_tab,     // null, or the batched rows' {lane offset, position}
    const uint32_t block_rows) {
    OPT_PDL_ENTRY();
    const uint32_t head = blockIdx.x;
    const uint32_t heads = gridDim.x;
    const uint32_t y = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    uint32_t d = block_d, rows = gridDim.y;
    uint64_t lane_offset = 0u;
    if (row_tab != nullptr) {
        lane_offset = __ldg(row_tab + 2u * y);
        d = (uint32_t)__ldg(row_tab + 2u * (y - y % block_rows) + 1u);
        rows = block_rows;
    }
    const uint32_t start = d > OD_A_WINDOW ? d - OD_A_WINDOW : 0u;
    uint32_t keys = d + rows - start;
    keys = keys < OD_A_MAX_KEYS ? keys : OD_A_MAX_KEYS;
    const uint8_t *codes = ring_codes + lane_offset + (uint64_t)start * OD_A_LATENT;
    const uint8_t *scales = ring_scales + lane_offset + (uint64_t)start * OD_A_WSCALES;
    const __nv_bfloat16 *q = q_all + ((uint64_t)y * heads + head) * OD_A_LATENT;
    __nv_bfloat16 *out = out_all + ((uint64_t)y * heads + head) * OD_A_LATENT;

    __shared__ float s_scores[OD_A_MAX_KEYS];
    __shared__ __align__(16) float s_q[OD_A_LATENT];
    __shared__ __align__(16) float s_red[OD_A_WARPS][OD_A_LATENT];
    __shared__ float s_wmax[OD_A_WARPS];
    __shared__ float s_wsum[OD_A_WARPS];
    constexpr uint32_t CHUNKS = OD_A_LATENT / OD_A_THREADS;
    constexpr uint32_t QUADS = OD_A_LATENT / 128u;
#pragma unroll
    for (uint32_t r = 0; r < CHUNKS; ++r) {
        s_q[t + r * OD_A_THREADS] = __bfloat162float(q[t + r * OD_A_THREADS]);
    }
    __syncthreads();
    float qv[OD_A_LATENT / 32u];
#pragma unroll
    for (uint32_t j = 0; j < QUADS; ++j) {
        const float4 v = reinterpret_cast<const float4 *>(s_q)[4u * lane + j];
        qv[4 * j] = v.x; qv[4 * j + 1] = v.y; qv[4 * j + 2] = v.z; qv[4 * j + 3] = v.w;
    }
    float wmax = -3.402823466e38f;
    for (uint32_t slot = warp; slot < keys; slot += OD_A_WARPS) {
        float k[OD_A_LATENT / 32u];
        od_row16(codes, scales, slot, lane, k);
        float partial = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < OD_A_LATENT / 32u; ++i) partial = fmaf(qv[i], k[i], partial);
        const float score = od_warp_sum(partial) * SPARK_M4_MLA_SCORE_SCALE;
        if (lane == 0u) s_scores[slot] = score;
        wmax = score > wmax ? score : wmax;
    }
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();
    float smax = s_wmax[0];
#pragma unroll
    for (uint32_t w = 1; w < OD_A_WARPS; ++w) smax = s_wmax[w] > smax ? s_wmax[w] : smax;
    float lsum = 0.0f;
    for (uint32_t slot = t; slot < keys; slot += OD_A_THREADS) {
        const float probability = spark_exp(s_scores[slot] - smax);
        s_scores[slot] = __bfloat162float(__float2bfloat16_rn(probability));
        lsum += probability;
    }
    lsum = od_warp_sum(lsum);
    if (lane == 0u) s_wsum[warp] = lsum;
    __syncthreads();
    float ssum = spark_exp(sink[head] - smax);
#pragma unroll
    for (uint32_t w = 0; w < OD_A_WARPS; ++w) ssum += s_wsum[w];
    ssum = ssum > 0.0f ? ssum : 1.0f;
    float acc[OD_A_LATENT / 32u];
#pragma unroll
    for (uint32_t i = 0; i < OD_A_LATENT / 32u; ++i) acc[i] = 0.0f;
    for (uint32_t slot = warp; slot < keys; slot += OD_A_WARPS) {
        const float prob = s_scores[slot];
        float v[OD_A_LATENT / 32u];
        od_row16(codes, scales, slot, lane, v);
#pragma unroll
        for (uint32_t i = 0; i < OD_A_LATENT / 32u; ++i) acc[i] = fmaf(prob, v[i], acc[i]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        reinterpret_cast<float4 *>(s_red[warp])[4u * lane + j] =
            make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t r = 0; r < CHUNKS; ++r) {
        const uint32_t i = t + r * OD_A_THREADS;
        float total = s_red[0][i];
#pragma unroll
        for (uint32_t w = 1; w < OD_A_WARPS; ++w) total += s_red[w][i];
        out[i] = __float2bfloat16_rn(total / ssum);
    }
}
#undef OD_A_MAX_KEYS
#undef OD_A_WSCALES
#undef OD_A_WINDOW
#undef OD_A_LATENT
#endif

// ---------------------------------------------------------------------------------------------
// Head logits and the Markov step.
// ---------------------------------------------------------------------------------------------
#define OD_LM_THREADS 512u
#define OD_LM_WARPS (OD_LM_THREADS / 32u)
#define OD_LM_CHUNK 1024u
// The head's rows go OD_LM_GROUP at a time through the unrolled row loop, the weights staying in
// registers: a pass over four sequences' blocks is one group, over eight (draft.rs DRAFT_ROWS) two.
// A wider group spills, and so does opt_draft_logits with a loop over groups: it takes at most one
// group a launch (draft.rs LOGITS_GROUP).
#define OD_LM_GROUP 20u

// Warp w of block x scores vocabulary entry x * 16 + w of the slice, then every gridDim.x * 16
// entries on, for every row: logits_all + y * vocab + entry. An entry's dot product is one warp's
// whatever the grid, so the grid only sets how many SMs stream the head (one block per SM).
#if defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_HIDDEN)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_LOGITS_HIDDEN
static_assert(OD_HIDDEN % 256u == 0u, "a warp step is 256 values");
extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_logits(
    const __nv_bfloat16 *__restrict__ hidden_all,  // [rows][HIDDEN]
    const __nv_bfloat16 *__restrict__ w,           // [vocab][HIDDEN], the rank's slice
    float *__restrict__ logits_all,                // [rows][vocab]
    const uint32_t vocab,
    const uint32_t rows) {
    OPT_PDL_ENTRY();
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t per = OD_HIDDEN / 8u;
    const uint4 *hidden4 = reinterpret_cast<const uint4 *>(hidden_all);
    for (uint32_t entry = blockIdx.x * OD_LM_WARPS + warp; entry < vocab; entry += gridDim.x * OD_LM_WARPS) {
        const uint4 *row = reinterpret_cast<const uint4 *>(w + (uint64_t)entry * OD_HIDDEN);
        uint4 wv[OD_HIDDEN / 256u];
#pragma unroll
        for (uint32_t i = 0; i < OD_HIDDEN / 256u; ++i) wv[i] = od_ldw(row + lane + 32u * i);
#pragma unroll
        for (uint32_t y = 0; y < OD_LM_GROUP; ++y) {
            if (y < rows) {
                const uint4 *h = hidden4 + y * per;
                float acc = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < OD_HIDDEN / 256u; ++i) acc = od_dot8(wv[i], __ldg(h + lane + 32u * i), acc);
                acc = od_warp_sum(acc);
                if (lane == 0u) logits_all[(uint64_t)y * vocab + entry] = acc;
            }
        }
    }
}
#undef OD_HIDDEN
#endif

// Row v of w (bf16 [vocab][HIDDEN]) as E4M3 codes [vocab][HIDDEN] and ue8m0 scales
// [vocab][HIDDEN/32], the
// activation quantiser's rule per 32-value block. Grid vocab, 256 threads (warp per block of 32).
#if defined(SPARK_INSTANCE_OPT_DRAFT_HEAD_FP8_HIDDEN)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_HEAD_FP8_HIDDEN
static_assert(OD_HIDDEN % 32u == 0u, "the quantiser blocks are 32 wide");
extern "C" __global__ void __launch_bounds__(256) opt_draft_head_fp8(
    const __nv_bfloat16 *__restrict__ w, uint8_t *__restrict__ codes, uint8_t *__restrict__ scales) {
    // It reads nothing the previous kernel writes, but it must still wait: logits_fp8 waits only on
    // this grid, so skipping the wait here would let it run ahead of the rmsnorm that fills lm_normed.
    OPT_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint64_t row = blockIdx.x;
    for (uint32_t b = warp; b < OD_HIDDEN / 32u; b += 8u) {
        const uint64_t i = row * OD_HIDDEN + b * 32u + lane;
        const float v = __bfloat162float(w[i]);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t scale = spark_act_quant_scale_code(amax);
        codes[i] = spark_fp8_e4m3_encode(v * (1.0f / spark_ue8m0_decode(scale)));
        if (lane == 0u) scales[row * (OD_HIDDEN / 32u) + b] = scale;
    }
}
#undef OD_HIDDEN
#endif

// opt_draft_head_fp8 into opt_mma_head_fp8t_f32o's tiles: entry v's codes of K block b at
// ((v / 128 * 160 + b) * 128 + v % 128) * 32 and its scale at (v / 128 * 160 + b) * 128 + v % 128.
// Grid vocab rounded up to 128 (the entries past the slice write zero codes and scale 0), 256
// threads.
#if defined(SPARK_INSTANCE_OPT_DRAFT_HEAD_FP8T_HIDDEN)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_HEAD_FP8T_HIDDEN
static_assert(OD_HIDDEN % 32u == 0u, "the quantiser blocks are 32 wide");
extern "C" __global__ void __launch_bounds__(256) opt_draft_head_fp8t(
    const __nv_bfloat16 *__restrict__ w, uint8_t *__restrict__ codes, uint8_t *__restrict__ scales,
    const uint32_t vocab) {
    OPT_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint64_t row = blockIdx.x;
    const uint64_t tile = row >> 7;
    const uint32_t col = (uint32_t)row & 127u;
    for (uint32_t b = warp; b < OD_HIDDEN / 32u; b += 8u) {
        const uint64_t at = (tile * (OD_HIDDEN / 32u) + b) * 128u + col;
        if (row >= vocab) {
            codes[at * 32u + lane] = 0u;
            if (lane == 0u) scales[at] = 0u;
            continue;
        }
        const float v = __bfloat162float(w[row * OD_HIDDEN + b * 32u + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t scale = spark_act_quant_scale_code(amax);
        codes[at * 32u + lane] = spark_fp8_e4m3_encode(v * (1.0f / spark_ue8m0_decode(scale)));
        if (lane == 0u) scales[at] = scale;
    }
}
#undef OD_HIDDEN
#endif


// opt_draft_head_fp4t: opt_draft_head_fp8t's tiles in MXFP4. Entry v's codes of K block b at
// ((v / 128 * k_blocks + b) * 128 + v % 128) * 16 -- 16 bytes, two nibbles a byte, low nibble
// first -- and its scale at (v / 128 * k_blocks + b) * 128 + v % 128. The scale is
// the smallest UE8M0 power of two >= amax / 6.0 so every element of the raw bf16 block fits
// E2M1 [-6, 6] without clipping (matching opt_rows_group_keys). Grid vocab rounded up to 128
// (the entries past the slice write zero codes and scale 0), 256 threads: one thread a 32-value
// block, so the block's largest magnitude is a register reduction.
#if defined(SPARK_INSTANCE_OPT_DRAFT_HEAD_FP4T_HIDDEN)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_HEAD_FP4T_HIDDEN
static_assert(OD_HIDDEN % 32u == 0u, "the quantiser blocks are 32 wide");
extern "C" __global__ void __launch_bounds__(256) opt_draft_head_fp4t(
    const __nv_bfloat16 *__restrict__ w, uint8_t *__restrict__ codes, uint8_t *__restrict__ scales,
    const uint32_t vocab) {
    OPT_PDL_ENTRY();
    const uint64_t row = blockIdx.x;
    const uint64_t tile = row >> 7;
    const uint32_t col = (uint32_t)row & 127u;
    for (uint32_t b = threadIdx.x; b < OD_HIDDEN / 32u; b += 256u) {
        const uint64_t at = (tile * (OD_HIDDEN / 32u) + b) * 128u + col;
        if (row >= vocab) {
            *reinterpret_cast<uint4 *>(codes + at * 16u) = make_uint4(0u, 0u, 0u, 0u);
            scales[at] = 0u;
            continue;
        }
        const __nv_bfloat16 *src = w + row * OD_HIDDEN + b * 32u;
        float x[32];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            x[i] = __bfloat162float(src[i]);
            amax = fmaxf(amax, fabsf(x[i]));
        }
        const float floor_val = 6.0f * spark_bits_float(0x00800000u);
        const float floored = amax > floor_val ? amax : floor_val;
        const float product = floored * (1.0f / 6.0f);
        const uint32_t pbits = spark_float_bits(product);
        const uint32_t field = (pbits >> 23) & 0xFFu;
        const int exponent = (int)field - 127 + ((pbits & 0x007FFFFFu) != 0u ? 1 : 0);
        const int code = amax > 0.0f ? max(1, min(254, exponent + 127)) : 127;
        const float inv = 1.0f / spark_ue8m0_decode((uint8_t)code);
        uint32_t packed[4];
#pragma unroll
        for (int wd = 0; wd < 4; ++wd) {
            uint32_t word = 0u;
#pragma unroll
            for (int n = 0; n < 8; ++n)
                word |= (uint32_t)spark_fp4_e2m1_encode_fallback(x[8 * wd + n] * inv) << (4 * n);
            packed[wd] = word;
        }
        *reinterpret_cast<uint4 *>(codes + at * 16u) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        scales[at] = (uint8_t)code;
    }
}
#undef OD_HIDDEN
#endif
// 16 E4M3 codes dotted with 16 bf16 values (two uint4), sequential FMAs from zero.
__device__ __forceinline__ float od_dot16_fp8(uint4 w, uint4 h0, uint4 h1) {
    const uint32_t c[4] = {w.x, w.y, w.z, w.w};
    const uint32_t h[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __nv_fp8x2_storage_t pair = (__nv_fp8x2_storage_t)((c[k >> 1] >> (16u * (k & 1))) & 0xffffu);
        const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3)));
        acc = fmaf(f.x, od_bf16lo(h[k]), acc);
        acc = fmaf(f.y, od_bf16hi(h[k]), acc);
    }
    return acc;
}

// opt_draft_logits over the E4M3 copy (the same entry walk): lane l reads 16-byte chunks l + 32 i
// (K-block chunk / 2).
#if defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_FP8_HIDDEN)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_LOGITS_FP8_HIDDEN
static_assert(OD_HIDDEN % 512u == 0u, "a lane step is 512 values");
extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_logits_fp8(
    const __nv_bfloat16 *__restrict__ hidden_all,  // [rows][HIDDEN]
    const uint8_t *__restrict__ codes,             // [vocab][HIDDEN]
    const uint8_t *__restrict__ scales,            // [vocab][HIDDEN/32]
    float *__restrict__ logits_all,                // [rows][vocab]
    const uint32_t vocab,
    const uint32_t rows) {
    OPT_PDL_ENTRY();
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t per = OD_HIDDEN / 8u;
    const uint4 *hidden4 = reinterpret_cast<const uint4 *>(hidden_all);
    for (uint32_t entry = blockIdx.x * OD_LM_WARPS + warp; entry < vocab; entry += gridDim.x * OD_LM_WARPS) {
        const uint4 *row = reinterpret_cast<const uint4 *>(codes + (uint64_t)entry * OD_HIDDEN);
        const uint8_t *srow = scales + (uint64_t)entry * (OD_HIDDEN / 32u);
        uint4 wv[OD_HIDDEN / 512u];
        float sv[OD_HIDDEN / 512u];
#pragma unroll
        for (uint32_t i = 0; i < OD_HIDDEN / 512u; ++i) wv[i] = od_ldw(row + lane + 32u * i);
#pragma unroll
        for (uint32_t i = 0; i < OD_HIDDEN / 512u; ++i) sv[i] = spark_ue8m0_decode(__ldg(srow + ((lane + 32u * i) >> 1)));
#pragma unroll 1
        for (uint32_t y0 = 0; y0 < rows; y0 += OD_LM_GROUP) {
#pragma unroll
            for (uint32_t j = 0; j < OD_LM_GROUP; ++j) {
                const uint32_t y = y0 + j;
                if (y < rows) {
                    const uint4 *h = hidden4 + y * per;
                    float acc = 0.0f;
#pragma unroll
                    for (uint32_t i = 0; i < OD_HIDDEN / 512u; ++i) {
                        const uint32_t chunk = lane + 32u * i;
                        acc = fmaf(od_dot16_fp8(wv[i], __ldg(h + 2u * chunk), __ldg(h + 2u * chunk + 1u)), sv[i], acc);
                    }
                    acc = od_warp_sum(acc);
                    if (lane == 0u) logits_all[(uint64_t)y * vocab + entry] = acc;
                }
            }
        }
    }
}
#undef OD_HIDDEN
#endif

// Draft step i: logit(v) = logits_all[i][v] + markov_head[v] . markov_embed[ids[i]] over the rank's
// slice (markov_head already offset to the slice's first row), block maxima over 1024 entries, ties
// to the lower index (the reference's argmax). With inv_t != 0 the value is logit * inv_t plus the
// serving sampler's noise at the position the step drafts (pos0 + step), opt_rows_lm_head's rule,
// so the draft is a sample under the same noise the verify head will use.
#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_MARKOV_RANK)
#define OD_MARKOV_RANK SPARK_INSTANCE_OPT_DRAFT_MARKOV_MARKOV_RANK
static_assert(OD_MARKOV_RANK % 256u == 0u, "a warp's dot covers 256 values");
extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_markov(
    const float *__restrict__ logits_all,          // [rows][vocab]
    const uint32_t *__restrict__ ids,              // [block + 1] global ids
    const uint32_t step,
    const __nv_bfloat16 *__restrict__ markov_head, // [vocab][256], the rank's slice
    const __nv_bfloat16 *__restrict__ markov_embed,// [full vocab][256]
    float *__restrict__ block_max,                 // [chunks]
    uint32_t *__restrict__ block_arg,              // [chunks], slice-local index
    const uint32_t vocab,
    float *__restrict__ block_sum,                 // [chunks], sum of exp(logit - block_max)
    const float inv_t,
    const uint64_t seed,
    const uint32_t pos0,
    const uint32_t id_base) {
    OPT_PDL_ENTRY();
    __shared__ float s_best[OD_LM_WARPS];
    __shared__ float s_sum[OD_LM_WARPS];
    __shared__ uint32_t s_best_i[OD_LM_WARPS];
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t token = ids[step];
    constexpr uint32_t SPANS = OD_MARKOV_RANK / 256u;
    uint4 e[SPANS];
    if constexpr (SPANS == 1u) {
        e[0] = __ldg(reinterpret_cast<const uint4 *>(markov_embed + (uint64_t)token * OD_MARKOV_RANK) + lane);
    } else {
#pragma unroll
        for (uint32_t s = 0; s < SPANS; ++s) {
            e[s] = __ldg(reinterpret_cast<const uint4 *>(markov_embed + (uint64_t)token * OD_MARKOV_RANK) +
                         s * 32u + lane);
        }
    }
    const float *logits = logits_all + (uint64_t)step * vocab;
    const uint32_t base = blockIdx.x * OD_LM_CHUNK;
    float best = -3.402823466e38f;
    float sum = 0.0f;  // sum of exp(value - best) over the warp's entries so far
    uint32_t best_i = 0xffffffffu;
    for (uint32_t r = warp; r < OD_LM_CHUNK; r += OD_LM_WARPS) {
        const uint32_t entry = base + r;
        if (entry >= vocab) break;
        float bias = 0.0f;
        if constexpr (SPANS == 1u) {
            const uint4 h = od_ldw(reinterpret_cast<const uint4 *>(markov_head + (uint64_t)entry * OD_MARKOV_RANK) + lane);
            bias = od_warp_sum(od_dot8(h, e[0], 0.0f));
        } else {
#pragma unroll
            for (uint32_t s = 0; s < SPANS; ++s) {
                const uint4 h = od_ldw(reinterpret_cast<const uint4 *>(
                    markov_head + (uint64_t)entry * OD_MARKOV_RANK) + s * 32u + lane);
                bias += od_warp_sum(od_dot8(h, e[s], 0.0f));
            }
        }
        const float logit = logits[entry] + bias;
        const float value =
            inv_t == 0.0f ? logit : fmaf(logit, inv_t, opt_sample_gumbel(seed, pos0 + step, id_base + entry));
        if (best_i == 0xffffffffu) {
            best = value; best_i = entry; sum = 1.0f;
        } else if (value > best) {
            sum = sum * __expf(best - value) + 1.0f; best = value; best_i = entry;
        } else {
            sum += __expf(value - best);
        }
    }
    if (lane == 0u) { s_best[warp] = best; s_sum[warp] = sum; s_best_i[warp] = best_i; }
    __syncthreads();
    if (t == 0u) {
        float v = s_best[0];
        uint32_t idx = s_best_i[0];
        for (uint32_t k = 1; k < OD_LM_WARPS; ++k) {
            const uint32_t oi = s_best_i[k];
            if (oi == 0xffffffffu) continue;
            if (idx == 0xffffffffu || s_best[k] > v || (s_best[k] == v && oi < idx)) { v = s_best[k]; idx = oi; }
        }
        float mass = 0.0f;
        for (uint32_t k = 0; k < OD_LM_WARPS; ++k) {
            if (s_best_i[k] != 0xffffffffu) mass += s_sum[k] * __expf(s_best[k] - v);
        }
        block_max[blockIdx.x] = v;
        block_arg[blockIdx.x] = idx == 0xffffffffu ? 0u : idx;
        block_sum[blockIdx.x] = mass;
    }
}
#undef OD_MARKOV_RANK
#endif

// One step's chunk maxima and masses into this rank's slot of the gather: [value, index, mass],
// the value and index by opt_rows_argmax_fold's rule (strictly greater replaces), the mass relative
// to the value. One thread.
#if defined(SPARK_INSTANCE_OPT_DRAFT_FOLD_PROB_HIDDEN)
extern "C" __global__ void opt_draft_fold_prob(
    const float *__restrict__ block_max,
    const uint32_t *__restrict__ block_arg,
    const float *__restrict__ block_sum,
    const uint32_t chunks,
    uint32_t *__restrict__ slot) {
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    float best = block_max[0];
    uint32_t index = block_arg[0];
    for (uint32_t c = 1; c < chunks; ++c) {
        if (block_max[c] > best) { best = block_max[c]; index = block_arg[c]; }
    }
    float mass = 0.0f;
    for (uint32_t c = 0; c < chunks; ++c) mass += block_sum[c] * __expf(block_max[c] - best);
    slot[0] = __float_as_uint(best);
    slot[1] = index;
    slot[2] = __float_as_uint(mass);
}
#endif

// The cross-rank pick over the exchanged slots ([world][value, index, mass]): opt_rows_argmax_pick's
// winner (the first rank holding the greatest value), ids_out[0] its global id, probs_out[0] its
// softmax probability over the whole vocabulary. One thread.
#if defined(SPARK_INSTANCE_OPT_DRAFT_PICK_PROB_HIDDEN)
extern "C" __global__ void opt_draft_pick_prob(
    const uint32_t *__restrict__ gather,
    const uint32_t world,
    const uint32_t vocab,
    uint32_t *__restrict__ ids_out,
    float *__restrict__ probs_out) {
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    float best = __uint_as_float(gather[0]);
    uint32_t index = gather[1];
    for (uint32_t k = 1; k < world; ++k) {
        const float v = __uint_as_float(gather[3u * k]);
        if (v > best) { best = v; index = gather[3u * k + 1u] + k * vocab; }
    }
    float mass = 0.0f;
    for (uint32_t k = 0; k < world; ++k) {
        mass += __uint_as_float(gather[3u * k + 2u]) * __expf(__uint_as_float(gather[3u * k]) - best);
    }
    ids_out[0] = index;
    probs_out[0] = 1.0f / mass;
}
#endif

// ---------------------------------------------------------------------------------------------
// Several sequences' draft blocks in one pass: rows g * block .. g * block + block - 1 are sequence
// g's block, each sequence's ids (anchor, then the drafts) and probabilities at ids + g * ids_stride
// and ids + g * ids_stride + block + 1. Each sequence's values are the one-sequence kernels' bits.
// ---------------------------------------------------------------------------------------------
#define OD_MAX_SEQS 16u
// opt_draft_markov_seqs keeps a sequence's state in registers: past eight it spills, so a pass that
// takes it holds at most eight sequences (draft.rs DraftState::pass_seqs).
#define OD_SIMT_SEQS 8u

// Row r of seqs * block rows: a block's first row is its anchor's embedding row from the owner's
// slot of the exchanged gather ([world][seqs][hidden] bf16, opt_rows_embed_own over the anchors),
// the others are `noise` (f32); each is widened and copied over the hc axis with the identity pre
// mix (opt_rows_embed_stream's rows), and the anchor lands in its sequence's ids[0]. With `table`
// set, `gather` is the whole embedding table on this rank (`[vocab][hidden]`) and the anchor's row
// is read from it. grid rows, block 256.
#if defined(SPARK_INSTANCE_OPT_DRAFT_EMBED_BLOCKS_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_EMBED_BLOCKS_HC)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_EMBED_BLOCKS_HIDDEN
#define OD_HC SPARK_INSTANCE_OPT_DRAFT_EMBED_BLOCKS_HC
static_assert(OD_HIDDEN % 4u == 0u, "the stream copy is one float4 per quad");
static_assert(OD_HC > 0u, "the stream count is positive");
extern "C" __global__ void opt_draft_embed_blocks(
    const uint2 *__restrict__ gather,
    const uint32_t *__restrict__ anchors,  // [seqs]
    const uint32_t seqs,
    const uint32_t block,
    const uint32_t vocab,
    const float4 *__restrict__ noise,
    float4 *__restrict__ stream,
    float *__restrict__ pre_mix,
    uint32_t *__restrict__ ids,
    const uint32_t ids_stride,
    const uint32_t table) {
    OPT_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    const uint32_t g = r / block;
    const uint32_t quads = OD_HIDDEN / 4u;
    float4 *dst = stream + (uint64_t)r * OD_HC * quads;
    const uint2 *src = nullptr;
    if (r % block == 0u) {
        const uint32_t anchor = anchors[g];
        src = gather + (table != 0u ? (uint64_t)anchor : (uint64_t)(anchor / vocab) * seqs + g) * quads;
        if (threadIdx.x == 0u) ids[g * ids_stride] = anchor;
    }
    for (uint32_t q = threadIdx.x; q < quads; q += blockDim.x) {
        float4 v;
        if (src != nullptr) {
            const uint2 w = src[q];
            v = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
        } else {
            v = noise[q];
        }
#pragma unroll
        for (uint32_t c = 0; c < OD_HC; ++c) dst[c * quads + q] = v;
    }
    if (threadIdx.x < OD_HC) pre_mix[r * OD_HC + threadIdx.x] = threadIdx.x == 0u ? 1.0f : 0.0f;
}
#undef OD_HC
#undef OD_HIDDEN
#endif

// opt_draft_markov over `seqs` sequences, the Markov head's rows read once for all: sequence g's
// step reads logits row g * rows_per_seq + step and the bias of its ids[step], takes its noise from
// params + 4 g ([inv_t bits, seed lo, seed hi, pos0]) and writes its chunk value, index and mass at
// g * gridDim.x + blockIdx.x.
#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_MARKOV_RANK)
#define OD_MARKOV_RANK SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_MARKOV_RANK
// This body's warp dot is the whole head: 32 lanes of eight bf16 values.
static_assert(OD_MARKOV_RANK == 256u, "one warp's dot covers the whole Markov head");
extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_markov_seqs(
    const float *__restrict__ logits_all,          // [seqs * rows_per_seq][vocab]
    const uint32_t *__restrict__ ids,
    const uint32_t ids_stride,
    const uint32_t step,
    const __nv_bfloat16 *__restrict__ markov_head, // [vocab][256], the rank's slice
    const __nv_bfloat16 *__restrict__ markov_embed,// [full vocab][256]
    float *__restrict__ block_max,                 // [seqs][chunks]
    uint32_t *__restrict__ block_arg,              // [seqs][chunks], slice-local index
    const uint32_t vocab,
    float *__restrict__ block_sum,                 // [seqs][chunks]
    const uint32_t *__restrict__ params,           // [seqs][4]
    const uint32_t seqs,
    const uint32_t rows_per_seq,
    const uint32_t id_base) {
    OPT_PDL_ENTRY();
    __shared__ float s_best[OD_SIMT_SEQS][OD_LM_WARPS];
    __shared__ float s_sum[OD_SIMT_SEQS][OD_LM_WARPS];
    __shared__ uint32_t s_best_i[OD_SIMT_SEQS][OD_LM_WARPS];
    // The noise parameters live in shared memory and each logits row is addressed in place: eight
    // sequences' worth in registers spills.
    __shared__ float s_inv_t[OD_SIMT_SEQS];
    __shared__ uint64_t s_seed[OD_SIMT_SEQS];
    __shared__ uint32_t s_pos[OD_SIMT_SEQS];
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    if (t < seqs) {
        s_inv_t[t] = __uint_as_float(params[4u * t]);
        s_seed[t] = (uint64_t)params[4u * t + 1u] | ((uint64_t)params[4u * t + 2u] << 32);
        s_pos[t] = params[4u * t + 3u] + step;
    }
    uint4 e[OD_SIMT_SEQS];
    float best[OD_SIMT_SEQS], sum[OD_SIMT_SEQS];
    uint32_t best_i[OD_SIMT_SEQS];
#pragma unroll
    for (uint32_t g = 0; g < OD_SIMT_SEQS; ++g) {
        best[g] = -3.402823466e38f;
        sum[g] = 0.0f;
        best_i[g] = 0xffffffffu;
        if (g < seqs) {
            const uint32_t token = ids[g * ids_stride + step];
            e[g] = __ldg(reinterpret_cast<const uint4 *>(markov_embed + (uint64_t)token * OD_MARKOV_RANK) + lane);
        }
    }
    __syncthreads();
    const uint32_t base = blockIdx.x * OD_LM_CHUNK;
    for (uint32_t r = warp; r < OD_LM_CHUNK; r += OD_LM_WARPS) {
        const uint32_t entry = base + r;
        if (entry >= vocab) break;
        const uint4 h = od_ldw(reinterpret_cast<const uint4 *>(markov_head + (uint64_t)entry * OD_MARKOV_RANK) + lane);
#pragma unroll
        for (uint32_t g = 0; g < OD_SIMT_SEQS; ++g) {
            if (g < seqs) {
                const float bias = od_warp_sum(od_dot8(h, e[g], 0.0f));
                const float logit = logits_all[(uint64_t)(g * rows_per_seq + step) * vocab + entry] + bias;
                const float inv_t = s_inv_t[g];
                const float value =
                    inv_t == 0.0f ? logit : fmaf(logit, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + entry));
                if (best_i[g] == 0xffffffffu) {
                    best[g] = value; best_i[g] = entry; sum[g] = 1.0f;
                } else if (value > best[g]) {
                    sum[g] = sum[g] * __expf(best[g] - value) + 1.0f; best[g] = value; best_i[g] = entry;
                } else {
                    sum[g] += __expf(value - best[g]);
                }
            }
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t g = 0; g < OD_SIMT_SEQS; ++g) {
            s_best[g][warp] = best[g]; s_sum[g][warp] = sum[g]; s_best_i[g][warp] = best_i[g];
        }
    }
    __syncthreads();
    if (t < seqs) {
        const uint32_t g = t;
        float v = s_best[g][0];
        uint32_t idx = s_best_i[g][0];
        for (uint32_t k = 1; k < OD_LM_WARPS; ++k) {
            const uint32_t oi = s_best_i[g][k];
            if (oi == 0xffffffffu) continue;
            if (idx == 0xffffffffu || s_best[g][k] > v || (s_best[g][k] == v && oi < idx)) { v = s_best[g][k]; idx = oi; }
        }
        float mass = 0.0f;
        for (uint32_t k = 0; k < OD_LM_WARPS; ++k) {
            if (s_best_i[g][k] != 0xffffffffu) mass += s_sum[g][k] * __expf(s_best[g][k] - v);
        }
        const uint32_t out = g * gridDim.x + blockIdx.x;
        block_max[out] = v;
        block_arg[out] = idx == 0xffffffffu ? 0u : idx;
        block_sum[out] = mass;
    }
}
#undef OD_MARKOV_RANK
#endif

// opt_draft_markov_seqs with the biases on the tensor cores: the sixteen sequences' Markov
// embeddings are the rows of A (m16n8k16 bf16, rows past `seqs` zero) and each n8 tile of the head
// the columns of B, so a warp reads a head row once for all the sequences instead of a warp sum per
// sequence and entry. Lane l holds sequences l / 4 and l / 4 + 8's biases of two entries per tile;
// the K order inside a 32-wide span is permuted alike in A and B (lane q's 16 bytes of a row are
// k 8q .. 8q + 7), which the sum does not see. The argmax keeps the lowest index of equal values
// and the mass is folded as the one-row kernel's (not its bits: the drafter only has to draft
// well). Same arguments and grid.
__device__ __forceinline__ void od_mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// (best, index, mass) of `other` folded into the running triple: the greater value wins, equal
// values keep the lower index, and the masses rescale to the winner's value.
__device__ __forceinline__ void od_fold(float &best, uint32_t &best_i, float &sum, float o_best, uint32_t o_i, float o_sum) {
    if (o_i == 0xffffffffu) return;
    if (best_i == 0xffffffffu) {
        best = o_best; best_i = o_i; sum = o_sum;
    } else if (o_best > best || (o_best == best && o_i < best_i)) {
        sum = sum * __expf(best - o_best) + o_sum; best = o_best; best_i = o_i;
    } else {
        sum += o_sum * __expf(o_best - best);
    }
}

__device__ __forceinline__ void od_fold_warp(
    const float *__restrict__ block_max,
    const uint32_t *__restrict__ block_arg,
    const float *__restrict__ block_sum,
    const uint32_t chunks,
    const uint32_t g,
    uint32_t *__restrict__ slots) {
    const uint32_t lane = threadIdx.x & 31u;
    const bool live = lane < chunks;
    const float value = live ? block_max[g * chunks + lane] : -3.402823466e38f;
    const uint32_t arg = live ? block_arg[g * chunks + lane] : 0u;
    const float part = live ? block_sum[g * chunks + lane] : 0.0f;
    float best = value;
    uint32_t at = live ? lane : 0xffffffffu;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, best, o);
        const uint32_t other_at = __shfl_xor_sync(0xffffffffu, at, o);
        if (other_at != 0xffffffffu &&
            (at == 0xffffffffu || other > best || (other == best && other_at < at))) {
            best = other;
            at = other_at;
        }
    }
    const uint32_t index = __shfl_sync(0xffffffffu, arg, at);
    const float scaled = live ? __expf(value - best) : 0.0f;
    float mass = 0.0f;
    for (uint32_t c = 0; c < chunks; ++c) {
        mass += __shfl_sync(0xffffffffu, part, c) * __shfl_sync(0xffffffffu, scaled, c);
    }
    if (lane == 0u) {
        slots[3u * g] = __float_as_uint(best);
        slots[3u * g + 1u] = index;
        slots[3u * g + 2u] = __float_as_uint(mass);
    }
}

#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_MMA_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_MMA_MARKOV_RANK)
#define OD_MARKOV_RANK SPARK_INSTANCE_OPT_DRAFT_MARKOV_SEQS_MMA_MARKOV_RANK
static_assert(OD_MARKOV_RANK % 32u == 0u, "the MMA spans are 32 values");
static_assert(OD_LM_WARPS >= OD_MAX_SEQS, "every sequence folds in one warp");

template <bool FUSE_FOLD>
__device__ __forceinline__ void od_markov_seqs_mma_body(
    const float *__restrict__ logits_all,          // [seqs * rows_per_seq][vocab]
    const uint32_t *__restrict__ ids,
    const uint32_t ids_stride,
    const uint32_t step,
    const __nv_bfloat16 *__restrict__ markov_head, // [vocab][256], the rank's slice
    const __nv_bfloat16 *__restrict__ markov_embed,// [full vocab][256]
    float *__restrict__ block_max,                 // [seqs][chunks]
    uint32_t *__restrict__ block_arg,              // [seqs][chunks], slice-local index
    const uint32_t vocab,
    float *__restrict__ block_sum,                 // [seqs][chunks]
    const uint32_t *__restrict__ params,           // [seqs][4]
    const uint32_t seqs,
    const uint32_t rows_per_seq,
    const uint32_t id_base,
    uint32_t *__restrict__ slots_out,
    uint32_t *__restrict__ done) {
    constexpr uint32_t SPANS = OD_MARKOV_RANK / 32u;
    constexpr uint32_t TILES = OD_LM_CHUNK / 8u / OD_LM_WARPS;  // n8 tiles a warp
    __shared__ float s_best[OD_MAX_SEQS][OD_LM_WARPS];
    __shared__ float s_sum[OD_MAX_SEQS][OD_LM_WARPS];
    __shared__ uint32_t s_best_i[OD_MAX_SEQS][OD_LM_WARPS];
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t q = lane & 3u;
    // This lane's sequences: A rows lane / 4 (c[0], c[1]) and lane / 4 + 8 (c[2], c[3]).
    bool live[2];
    float inv_t[2], best[2], sum[2];
    uint64_t seed[2];
    uint32_t pos[2], best_i[2];
    const float *logits[2];
    uint4 e[2][SPANS];
#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint32_t g = (lane >> 2) + 8u * h;
        live[h] = g < seqs;
        inv_t[h] = 0.0f;
        seed[h] = 0;
        pos[h] = 0;
        best[h] = -3.402823466e38f;
        sum[h] = 0.0f;
        best_i[h] = 0xffffffffu;
        logits[h] = logits_all + (uint64_t)(g * rows_per_seq + step) * vocab;
        if (live[h]) {
            inv_t[h] = __uint_as_float(params[4u * g]);
            seed[h] = (uint64_t)params[4u * g + 1u] | ((uint64_t)params[4u * g + 2u] << 32);
            pos[h] = params[4u * g + 3u] + step;
            const uint32_t token = ids[g * ids_stride + step];
            const uint4 *src = reinterpret_cast<const uint4 *>(markov_embed + (uint64_t)token * OD_MARKOV_RANK);
#pragma unroll
            for (uint32_t s = 0; s < SPANS; ++s) e[h][s] = __ldg(src + 4u * s + q);
        } else {
#pragma unroll
            for (uint32_t s = 0; s < SPANS; ++s) e[h][s] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint32_t base = blockIdx.x * OD_LM_CHUNK + warp * TILES * 8u;
#pragma unroll 2
    for (uint32_t tile = 0; tile < TILES; ++tile) {
        const uint32_t n0 = base + tile * 8u;
        if (n0 >= vocab) break;
        const uint32_t row = min(n0 + (lane >> 2), vocab - 1u);
        const uint4 *w = reinterpret_cast<const uint4 *>(markov_head + (uint64_t)row * OD_MARKOV_RANK);
        uint4 b[SPANS];
#pragma unroll
        for (uint32_t s = 0; s < SPANS; ++s) b[s] = od_ldw(w + 4u * s + q);
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t s = 0; s < SPANS; ++s) {
            od_mma_bf16(c, e[0][s].x, e[1][s].x, e[0][s].y, e[1][s].y, b[s].x, b[s].y);
            od_mma_bf16(c, e[0][s].z, e[1][s].z, e[0][s].w, e[1][s].w, b[s].z, b[s].w);
        }
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            if (live[h]) {
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    const uint32_t entry = n0 + 2u * q + i;
                    if (entry < vocab) {
                        const float logit = logits[h][entry] + c[2u * h + i];
                        const float value = inv_t[h] == 0.0f
                            ? logit
                            : fmaf(logit, inv_t[h], opt_sample_gumbel(seed[h], pos[h], id_base + entry));
                        od_fold(best[h], best_i[h], sum[h], value, entry, 1.0f);
                    }
                }
            }
        }
    }
    // The quad's four lanes hold one sequence's entries.
#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
            const float o_best = __shfl_xor_sync(0xffffffffu, best[h], o);
            const uint32_t o_i = __shfl_xor_sync(0xffffffffu, best_i[h], o);
            const float o_sum = __shfl_xor_sync(0xffffffffu, sum[h], o);
            od_fold(best[h], best_i[h], sum[h], o_best, o_i, o_sum);
        }
        if (q == 0u) {
            const uint32_t g = (lane >> 2) + 8u * h;
            s_best[g][warp] = best[h]; s_sum[g][warp] = sum[h]; s_best_i[g][warp] = best_i[h];
        }
    }
    __syncthreads();
    if (t < seqs) {
        float v = -3.402823466e38f, mass = 0.0f;
        uint32_t idx = 0xffffffffu;
        for (uint32_t k = 0; k < OD_LM_WARPS; ++k) od_fold(v, idx, mass, s_best[t][k], s_best_i[t][k], s_sum[t][k]);
        const uint32_t out = t * gridDim.x + blockIdx.x;
        block_max[out] = v;
        block_arg[out] = idx == 0xffffffffu ? 0u : idx;
        block_sum[out] = mass;
    }
    if constexpr (FUSE_FOLD) {
        __syncthreads();
        __shared__ uint32_t s_last;
        if (t == 0u) {
            __threadfence();
            s_last = (atomicAdd(&done[step], 1u) == gridDim.x - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (s_last != 0u) {
            if (t == 0u) {
                done[step] = 0u;
            }
            if (warp < seqs) {
                od_fold_warp(block_max, block_arg, block_sum, gridDim.x, warp, slots_out);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_markov_seqs_mma(
    const float *__restrict__ logits_all,          // [seqs * rows_per_seq][vocab]
    const uint32_t *__restrict__ ids,
    const uint32_t ids_stride,
    const uint32_t step,
    const __nv_bfloat16 *__restrict__ markov_head, // [vocab][256], the rank's slice
    const __nv_bfloat16 *__restrict__ markov_embed,// [full vocab][256]
    float *__restrict__ block_max,                 // [seqs][chunks]
    uint32_t *__restrict__ block_arg,              // [seqs][chunks], slice-local index
    const uint32_t vocab,
    float *__restrict__ block_sum,                 // [seqs][chunks]
    const uint32_t *__restrict__ params,           // [seqs][4]
    const uint32_t seqs,
    const uint32_t rows_per_seq,
    const uint32_t id_base) {
    OPT_PDL_ENTRY();
    od_markov_seqs_mma_body<false>(
        logits_all, ids, ids_stride, step, markov_head, markov_embed,
        block_max, block_arg, vocab, block_sum, params, seqs, rows_per_seq, id_base,
        nullptr, nullptr);
}

#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_FOLD_SEQS_MMA_HIDDEN)
extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_markov_fold_seqs_mma(
    const float *__restrict__ logits_all,
    const uint32_t *__restrict__ ids,
    const uint32_t ids_stride,
    const uint32_t step,
    const __nv_bfloat16 *__restrict__ markov_head,
    const __nv_bfloat16 *__restrict__ markov_embed,
    float *__restrict__ block_max,
    uint32_t *__restrict__ block_arg,
    const uint32_t vocab,
    float *__restrict__ block_sum,
    const uint32_t *__restrict__ params,
    const uint32_t seqs,
    const uint32_t rows_per_seq,
    const uint32_t id_base,
    uint32_t *__restrict__ slots_out,
    uint32_t *__restrict__ done) {
    OPT_PDL_ENTRY();
    od_markov_seqs_mma_body<true>(
        logits_all, ids, ids_stride, step, markov_head, markov_embed,
        block_max, block_arg, vocab, block_sum, params, seqs, rows_per_seq, id_base,
        slots_out, done);
}
#endif
#undef OD_MARKOV_RANK
#endif

// opt_draft_fold_prob for `seqs` sequences, a warp each (grid seqs, block 32, chunks <= 32): lane c
// loads chunk c, the value and index are the first greatest (the strictly-greater-replaces fold),
// and the mass sums the chunks in order, so each slot (slots + 3 g) holds the one-thread fold's
// bits.
#if defined(SPARK_INSTANCE_OPT_DRAFT_FOLD_SEQS_HIDDEN)
extern "C" __global__ void opt_draft_fold_seqs(
    const float *__restrict__ block_max,
    const uint32_t *__restrict__ block_arg,
    const float *__restrict__ block_sum,
    const uint32_t chunks,
    uint32_t *__restrict__ slots) {
    OPT_PDL_ENTRY();
    od_fold_warp(block_max, block_arg, block_sum, chunks, blockIdx.x, slots);
}
#endif

// opt_draft_pick_prob for `seqs` sequences (grid seqs, one thread each): rank k's slots for
// sequence g are gather + 3 (k * seqs + g); the pick lands in g's ids[step + 1] and its
// probability in g's probabilities[step + 1].
#if defined(SPARK_INSTANCE_OPT_DRAFT_PICK_SEQS_HIDDEN)
extern "C" __global__ void opt_draft_pick_seqs(
    const uint32_t *__restrict__ gather,
    const uint32_t world,
    const uint32_t vocab,
    const uint32_t seqs,
    uint32_t *__restrict__ ids,
    const uint32_t ids_stride,
    const uint32_t probs_offset,
    const uint32_t step) {
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    const uint32_t g = blockIdx.x;
    const uint32_t *slot = gather + 3u * g;
    const uint32_t stride = 3u * seqs;
    float best = __uint_as_float(slot[0]);
    uint32_t index = slot[1];
    for (uint32_t k = 1; k < world; ++k) {
        const float v = __uint_as_float(slot[stride * k]);
        if (v > best) { best = v; index = slot[stride * k + 1u] + k * vocab; }
    }
    float mass = 0.0f;
    for (uint32_t k = 0; k < world; ++k) {
        mass += __uint_as_float(slot[stride * k + 2u]) * __expf(__uint_as_float(slot[stride * k]) - best);
    }
    uint32_t *mine = ids + g * ids_stride;
    mine[step + 1u] = index;
    reinterpret_cast<float *>(mine)[probs_offset + step + 1u] = 1.0f / mass;
}
#endif

// ---------------------------------------------------------------------------------------------
// D2: Cauchy-Schwarz certified Markov shortlist + speculative Jacobi m16 multi-step collapse.
// ---------------------------------------------------------------------------------------------

#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_NORMS_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_NORMS_MARKOV_RANK)
#define OD_MARKOV_RANK SPARK_INSTANCE_OPT_DRAFT_MARKOV_NORMS_MARKOV_RANK
static_assert(OD_MARKOV_RANK % 256u == 0u, "one warp covers 256 values per span");
extern "C" __global__ void __launch_bounds__(256) opt_draft_markov_norms(
    const __nv_bfloat16 *__restrict__ rows_bf16,
    float *__restrict__ norms_out,
    const uint32_t row_count,
    const float guard_scale,
    const float guard_eps) {
    OPT_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= row_count) return;
    constexpr uint32_t SPANS = OD_MARKOV_RANK / 256u;
    float sq = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < SPANS; ++s) {
        const uint4 v =
            __ldg(reinterpret_cast<const uint4 *>(rows_bf16 + (uint64_t)row * OD_MARKOV_RANK) +
                  s * 32u + lane);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float lo = od_bf16lo(w[k]);
            const float hi = od_bf16hi(w[k]);
            sq = fmaf(lo, lo, fmaf(hi, hi, sq));
        }
    }
    sq = od_warp_sum(sq);
    if (lane == 0u) {
        norms_out[row] = sqrtf(sq) * guard_scale + guard_eps;
    }
}
#undef OD_MARKOV_RANK
#endif

// Batched Cauchy-Schwarz bound pass over up to OD_MAX_SEQS sequence rows (reading only base
// logits + precomputed L2 row norms). Writes per-chunk [seqs][chunks] (max base utility u_top
// and conservative lower bound max_v (b(v) - slack(v))). When extra_steps > 0, also folds
// steps s = 1..extra_steps across block 0..chunks-1 into extra_chunk_vals/args.
#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_BOUND_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_BOUND_MARKOV_RANK)
extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_markov_cs_bound(
    const float *__restrict__ logits_all,      // [rows][vocab]
    const uint32_t *__restrict__ row_steps,    // [seqs] logit row index per sequence
    const uint32_t *__restrict__ tokens,       // [seqs] prev token IDs
    const float *__restrict__ head_norm,       // [vocab]
    const float *__restrict__ embed_norm,      // [full_vocab]
    const uint32_t *__restrict__ params,       // [seqs][4]: inv_t, seed_lo, seed_hi, pos0
    const uint32_t vocab,
    const uint32_t seqs,
    const uint32_t id_base,
    float *__restrict__ chunk_b_val,           // [seqs][chunks]
    uint32_t *__restrict__ chunk_b_arg,        // [seqs][chunks]
    float *__restrict__ chunk_lb,              // [seqs][chunks]
    const uint32_t extra_steps,
    const uint32_t extra_step0,
    float *__restrict__ extra_b_val,           // [extra_steps][chunks]
    uint32_t *__restrict__ extra_b_arg,        // [extra_steps][chunks]
    float *__restrict__ lb_out,                // optional [seqs] rank-local max lb (for 20B global lb exchange)
    uint32_t *__restrict__ lb_done,            // optional completion counter
    const uint32_t lb_done_slot) {
    OPT_PDL_ENTRY();
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t base = blockIdx.x * OD_LM_CHUNK;
    __shared__ float s_bval[OD_MAX_SEQS][OD_LM_WARPS];
    __shared__ uint32_t s_barg[OD_MAX_SEQS][OD_LM_WARPS];
    __shared__ float s_lb[OD_MAX_SEQS][OD_LM_WARPS];
    __shared__ float s_eval[4][OD_LM_WARPS];
    __shared__ uint32_t s_earg[4][OD_LM_WARPS];

    for (uint32_t g = 0; g < seqs; ++g) {
        const float inv_t = __uint_as_float(params[4u * g]);
        const uint64_t seed = (uint64_t)params[4u * g + 1u] | ((uint64_t)params[4u * g + 2u] << 32);
        const uint32_t step = row_steps[g];
        const uint32_t pos = params[4u * g + 3u] + step;
        const float *logits = logits_all + (uint64_t)step * vocab;
        const float e_nrm = embed_norm[tokens[g]];
        const float eff_inv_t = inv_t == 0.0f ? 1.0f : inv_t;

        float best_b = -3.402823466e38f;
        uint32_t best_u = 0xffffffffu;
        float best_lb = -3.402823466e38f;
        for (uint32_t idx = base + t; idx < min(base + OD_LM_CHUNK, vocab); idx += OD_LM_THREADS) {
            const float raw = logits[idx];
            const float b = inv_t == 0.0f ? raw : fmaf(raw, inv_t, opt_sample_gumbel(seed, pos, id_base + idx));
            const float slack = head_norm[idx] * e_nrm * eff_inv_t;
            const float lb = b - slack;
            if (best_u == 0xffffffffu || b > best_b || (b == best_b && idx < best_u)) {
                best_b = b;
                best_u = idx;
            }
            if (lb > best_lb) best_lb = lb;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best_b, o);
            const uint32_t ou = __shfl_xor_sync(0xffffffffu, best_u, o);
            const float ol = __shfl_xor_sync(0xffffffffu, best_lb, o);
            if (ou != 0xffffffffu && (best_u == 0xffffffffu || ob > best_b || (ob == best_b && ou < best_u))) {
                best_b = ob;
                best_u = ou;
            }
            if (ol > best_lb) best_lb = ol;
        }
        if (lane == 0u) {
            s_bval[g][warp] = best_b;
            s_barg[g][warp] = best_u;
            s_lb[g][warp] = best_lb;
        }
    }
    for (uint32_t e = 0; e < extra_steps; ++e) {
        const float inv_t = __uint_as_float(params[0]);
        const uint64_t seed = (uint64_t)params[1] | ((uint64_t)params[2] << 32);
        const uint32_t step = extra_step0 + e;
        const uint32_t pos = params[3] + step;
        const float *logits = logits_all + (uint64_t)step * vocab;
        float best_b = -3.402823466e38f;
        uint32_t best_u = 0xffffffffu;
        for (uint32_t idx = base + t; idx < min(base + OD_LM_CHUNK, vocab); idx += OD_LM_THREADS) {
            const float raw = logits[idx];
            const float b = inv_t == 0.0f ? raw : fmaf(raw, inv_t, opt_sample_gumbel(seed, pos, id_base + idx));
            if (best_u == 0xffffffffu || b > best_b || (b == best_b && idx < best_u)) {
                best_b = b;
                best_u = idx;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best_b, o);
            const uint32_t ou = __shfl_xor_sync(0xffffffffu, best_u, o);
            if (ou != 0xffffffffu && (best_u == 0xffffffffu || ob > best_b || (ob == best_b && ou < best_u))) {
                best_b = ob;
                best_u = ou;
            }
        }
        if (lane == 0u) {
            s_eval[e][warp] = best_b;
            s_earg[e][warp] = best_u;
        }
    }
    __syncthreads();
    if (warp == 0u && lane < seqs) {
        const uint32_t g = lane;
        float vb = -3.402823466e38f, vl = -3.402823466e38f;
        uint32_t vu = 0xffffffffu;
        for (uint32_t w = 0; w < OD_LM_WARPS; ++w) {
            const uint32_t ou = s_barg[g][w];
            if (ou != 0xffffffffu && (vu == 0xffffffffu || s_bval[g][w] > vb || (s_bval[g][w] == vb && ou < vu))) {
                vb = s_bval[g][w];
                vu = ou;
            }
            if (s_lb[g][w] > vl) vl = s_lb[g][w];
        }
        const uint32_t out = g * gridDim.x + blockIdx.x;
        chunk_b_val[out] = vb;
        chunk_b_arg[out] = vu == 0xffffffffu ? 0u : vu;
        chunk_lb[out] = vl;
    }
    if (warp == 1u && lane < extra_steps) {
        const uint32_t e = lane;
        float vb = -3.402823466e38f;
        uint32_t vu = 0xffffffffu;
        for (uint32_t w = 0; w < OD_LM_WARPS; ++w) {
            const uint32_t ou = s_earg[e][w];
            if (ou != 0xffffffffu && (vu == 0xffffffffu || s_eval[e][w] > vb || (s_eval[e][w] == vb && ou < vu))) {
                vb = s_eval[e][w];
                vu = ou;
            }
        }
        const uint32_t out = e * gridDim.x + blockIdx.x;
        extra_b_val[out] = vb;
        extra_b_arg[out] = vu == 0xffffffffu ? 0u : vu;
    }
    if (lb_out != nullptr && lb_done != nullptr) {
        __syncthreads();
        __threadfence();
        __shared__ uint32_t s_last;
        if (t == 0u) {
            s_last = atomicAdd(lb_done + lb_done_slot, 1u);
        }
        __syncthreads();
        if (s_last + 1u == gridDim.x) {
            if (warp < seqs) {
                const uint32_t g = warp;
                float vl = -3.402823466e38f;
                for (uint32_t c = lane; c < gridDim.x; c += 32u) {
                    vl = fmaxf(vl, chunk_lb[g * gridDim.x + c]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    vl = fmaxf(vl, __shfl_xor_sync(0xffffffffu, vl, o));
                }
                if (lane == 0u) {
                    lb_out[g] = vl;
                }
            }
            if (t == 0u) {
                lb_done[lb_done_slot] = 0u;
            }
        }
    }
}
#endif

// Exact BF16 warp-parallel dot product <a_row, w_row> for fused post-Markov D14a rescoring.
template <uint32_t HIDDEN>
__device__ __forceinline__ float od_bf16_dot_warp(
    const __nv_bfloat16 *__restrict__ a_row,
    const __nv_bfloat16 *__restrict__ w_row,
    const uint32_t lane) {
    const uint4 *ap = reinterpret_cast<const uint4 *>(a_row);
    const uint4 *wp = reinterpret_cast<const uint4 *>(w_row);
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t i = lane; i < (HIDDEN >> 3); i += 32u) {
        acc = opt_dot8_fma(__ldg(wp + i), __ldg(ap + i), acc);
    }
    return od_warp_sum(acc);
}

// Batched exact BF16 warp-parallel dot product reading `w_row` ONCE for up to 4 surviving rows.
template <uint32_t HIDDEN>
__device__ __forceinline__ void od_bf16_dot_warp4(
    const __nv_bfloat16 *__restrict__ a_all,
    const __nv_bfloat16 *__restrict__ w_row,
    const uint32_t steps[4],
    const uint32_t count,
    const uint32_t lane,
    float out[4]) {
    const uint4 *wp = reinterpret_cast<const uint4 *>(w_row);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (uint32_t i = lane; i < (HIDDEN >> 3); i += 32u) {
        const uint4 wv = __ldg(wp + i);
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (k < count) {
                const uint4 *ap = reinterpret_cast<const uint4 *>(a_all + (uint64_t)steps[k] * HIDDEN);
                acc[k] = opt_dot8_fma(wv, __ldg(ap + i), acc[k]);
            }
        }
    }
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (k < count) out[k] = od_warp_sum(acc[k]);
    }
}

// Exact Cauchy-Schwarz filtered Markov scorer + fused cross-chunk fold:
// Skips markov_head reads whenever b(v) + head_norm(v)*||e|| < LB - tail_margin, guaranteeing
// bit-identical best and best_i across all active sequences `g < seqs`.
#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_MMA_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_MMA_MARKOV_RANK)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_MMA_HIDDEN
#define OD_MARKOV_RANK SPARK_INSTANCE_OPT_DRAFT_MARKOV_CS_MMA_MARKOV_RANK
static_assert(OD_MARKOV_RANK % 256u == 0u, "one warp covers 256 values per span");
static_assert(OD_LM_WARPS >= OD_MAX_SEQS, "one warp per sequence");
extern "C" __global__ void __launch_bounds__(OD_LM_THREADS) opt_draft_markov_cs_mma(
    const float *__restrict__ logits_all,          // [rows][vocab]
    const uint32_t *__restrict__ row_steps,        // [seqs]
    const uint32_t *__restrict__ tokens,           // [seqs]
    const __nv_bfloat16 *__restrict__ markov_head, // [vocab][OD_MARKOV_RANK]
    const __nv_bfloat16 *__restrict__ markov_embed,// [full_vocab][OD_MARKOV_RANK]
    const float *__restrict__ head_norm,           // [vocab]
    const float *__restrict__ embed_norm,          // [full_vocab]
    const float *__restrict__ chunk_b_val,         // [seqs][chunks]
    const uint32_t *__restrict__ chunk_b_arg,      // [seqs][chunks]
    const float *__restrict__ chunk_lb,            // [seqs][chunks]
    float *__restrict__ block_max,                 // [seqs][chunks]
    uint32_t *__restrict__ block_arg,              // [seqs][chunks]
    float *__restrict__ block_sum,                 // [seqs][chunks]
    const uint32_t vocab,
    const uint32_t *__restrict__ params,           // [seqs][4]
    const uint32_t seqs,
    const uint32_t id_base,
    const float tail_margin,
    uint32_t *__restrict__ slots_out,              // [seqs][3]
    uint32_t *__restrict__ done,
    const uint32_t done_slot,
    const __nv_bfloat16 *__restrict__ head_a,      // optional [rows][OD_HIDDEN] for BF16 rescore
    const __nv_bfloat16 *__restrict__ head_w,      // optional [vocab][OD_HIDDEN] for BF16 rescore
    const float *__restrict__ global_lb_all,       // optional [world][seqs] gathered lb across ranks
    const uint32_t world) {
    OPT_PDL_ENTRY();
    constexpr uint32_t SPANS = OD_MARKOV_RANK / 256u;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t base = blockIdx.x * OD_LM_CHUNK;
    const bool do_rescore = (head_a != nullptr && head_w != nullptr);
    const float eff_margin = do_rescore ? (tail_margin + 0.8f) : tail_margin;

    __shared__ float s_lb[OD_MAX_SEQS];
    __shared__ float s_inv_t[OD_MAX_SEQS];
    __shared__ uint64_t s_seed[OD_MAX_SEQS];
    __shared__ uint32_t s_pos[OD_MAX_SEQS];
    __shared__ uint32_t s_step[OD_MAX_SEQS];
    __shared__ float s_e_scale[OD_MAX_SEQS];
    __shared__ uint4 s_emb[OD_MAX_SEQS][SPANS][32];
    __shared__ float s_w_best[OD_MAX_SEQS][OD_LM_WARPS];
    __shared__ float s_w_sum[OD_MAX_SEQS][OD_LM_WARPS];
    __shared__ uint32_t s_w_argi[OD_MAX_SEQS][OD_LM_WARPS];

    // Step 1: reduce chunk bounds for all seqs and evaluate exact score of each seq's u_top.
    if (warp < seqs) {
        const uint32_t g = warp;
        const bool active_c = lane < gridDim.x;
        float vb = active_c ? chunk_b_val[g * gridDim.x + lane] : -3.402823466e38f;
        uint32_t vu = active_c ? chunk_b_arg[g * gridDim.x + lane] : 0xffffffffu;
        float vl = active_c ? chunk_lb[g * gridDim.x + lane] : -3.402823466e38f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, vb, o);
            const uint32_t ou = __shfl_xor_sync(0xffffffffu, vu, o);
            const float ol = __shfl_xor_sync(0xffffffffu, vl, o);
            if (ou != 0xffffffffu && (vu == 0xffffffffu || ob > vb || (ob == vb && ou < vu))) {
                vb = ob;
                vu = ou;
            }
            if (ol > vl) vl = ol;
        }
        const uint32_t tok = tokens[g];
        const float inv_t = __uint_as_float(params[4u * g]);
        const uint64_t seed = (uint64_t)params[4u * g + 1u] | ((uint64_t)params[4u * g + 2u] << 32);
        const uint32_t step = row_steps[g];
        const uint32_t pos = params[4u * g + 3u] + step;
        const float eff_inv_t = inv_t == 0.0f ? 1.0f : inv_t;
        const uint4 *emb_src =
            reinterpret_cast<const uint4 *>(markov_embed + (uint64_t)tok * OD_MARKOV_RANK);
        const uint4 *top_src =
            reinterpret_cast<const uint4 *>(markov_head + (uint64_t)vu * OD_MARKOV_RANK);
        float top_dot = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < SPANS; ++s) {
            const uint4 ev = __ldg(emb_src + s * 32u + lane);
            s_emb[g][s][lane] = ev;
            const uint4 hv = __ldg(top_src + s * 32u + lane);
            top_dot = od_dot8(hv, ev, top_dot);
        }
        top_dot = od_warp_sum(top_dot);
        float top_base = logits_all[(uint64_t)step * vocab + vu];
        if (do_rescore) {
            top_base = od_bf16_dot_warp<OD_HIDDEN>(
                head_a + (uint64_t)step * OD_HIDDEN, head_w + (uint64_t)vu * OD_HIDDEN, lane);
        }
        if (lane == 0u) {
            const float top_raw = top_base + top_dot;
            const float top_val =
                inv_t == 0.0f ? top_raw : fmaf(top_raw, inv_t, opt_sample_gumbel(seed, pos, id_base + vu));
            float glb = do_rescore ? (vl - 0.8f) : vl;
            if (global_lb_all != nullptr) {
                for (uint32_t r = 0u; r < world; ++r) {
                    const float rlb = global_lb_all[r * seqs + g];
                    glb = fmaxf(glb, do_rescore ? (rlb - 0.8f) : rlb);
                }
            }
            s_lb[g] = fmaxf(glb, top_val);
            s_inv_t[g] = inv_t;
            s_seed[g] = seed;
            s_pos[g] = pos;
            s_step[g] = step;
            s_e_scale[g] = embed_norm[tok] * eff_inv_t;
        }
    }
    __syncthreads();

    float best[OD_MAX_SEQS];
    float sum[OD_MAX_SEQS];
    uint32_t best_i[OD_MAX_SEQS];
    for (uint32_t g = 0; g < seqs; ++g) {
        best[g] = -3.402823466e38f;
        sum[g] = 0.0f;
        best_i[g] = 0xffffffffu;
    }

    // Step 2: 32-entry coalesced screen; skip markov_head cleanly unless any seq survives CS.
    for (uint32_t g0 = base + warp * 32u; g0 < min(base + OD_LM_CHUNK, vocab); g0 += OD_LM_WARPS * 32u) {
        const uint32_t entry = g0 + lane;
        const bool in_range = entry < vocab;
        const float hnorm = in_range ? head_norm[entry] : 0.0f;
        uint32_t survive_bits = 0u;
        for (uint32_t g = 0; g < seqs; ++g) {
            if (in_range) {
                const float raw = logits_all[(uint64_t)s_step[g] * vocab + entry];
                const float inv_t = s_inv_t[g];
                const float b = inv_t == 0.0f
                    ? raw
                    : fmaf(raw, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + entry));
                const float upper = b + hnorm * s_e_scale[g];
                if (upper >= s_lb[g] - eff_margin) {
                    survive_bits |= (1u << g);
                }
            }
        }
        uint32_t mask = __ballot_sync(0xffffffffu, survive_bits != 0u);
        while (mask != 0u) {
            const uint32_t j = (uint32_t)(__ffs((int)mask) - 1);
            mask &= mask - 1u;
            const uint32_t e_row = g0 + j;
            uint32_t row_bits = __shfl_sync(0xffffffffu, survive_bits, (int)j);
            const uint4 *h_src =
                reinterpret_cast<const uint4 *>(markov_head + (uint64_t)e_row * OD_MARKOV_RANK);
            uint4 hv[SPANS];
#pragma unroll
            for (uint32_t s = 0; s < SPANS; ++s) hv[s] = od_ldw(h_src + s * 32u + lane);
            if (!do_rescore) {
                while (row_bits != 0u) {
                    const uint32_t g = (uint32_t)(__ffs((int)row_bits) - 1);
                    row_bits &= row_bits - 1u;
                    float dot = 0.0f;
#pragma unroll
                    for (uint32_t s = 0; s < SPANS; ++s) dot = od_dot8(hv[s], s_emb[g][s][lane], dot);
                    dot = od_warp_sum(dot);
                    if (lane == 0u) {
                        const float logit = logits_all[(uint64_t)s_step[g] * vocab + e_row] + dot;
                        const float inv_t = s_inv_t[g];
                        const float value = inv_t == 0.0f
                            ? logit
                            : fmaf(logit, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + e_row));
                        od_fold(best[g], best_i[g], sum[g], value, e_row, 1.0f);
                    }
                }
            } else {
                constexpr float RESCORE_BAND = 3.0f;
                uint32_t gs_r[OD_MAX_SEQS];
                uint32_t steps_r[OD_MAX_SEQS];
                float dots_r[OD_MAX_SEQS];
                uint32_t rc = 0u;
                while (row_bits != 0u) {
                    const uint32_t g = (uint32_t)(__ffs((int)row_bits) - 1);
                    row_bits &= row_bits - 1u;
                    float dot = 0.0f;
#pragma unroll
                    for (uint32_t s = 0; s < SPANS; ++s) dot = od_dot8(hv[s], s_emb[g][s][lane], dot);
                    dot = od_warp_sum(dot);
                    int need_l0 = 0;
                    if (lane == 0u) {
                        const float approx = logits_all[(uint64_t)s_step[g] * vocab + e_row] + dot;
                        const float inv_t = s_inv_t[g];
                        const float approx_val = inv_t == 0.0f
                            ? approx
                            : fmaf(approx, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + e_row));
                        const float ref_lb = fmaxf(s_lb[g], best[g]);
                        if (approx_val >= ref_lb - RESCORE_BAND) {
                            need_l0 = 1;
                        } else {
                            od_fold(best[g], best_i[g], sum[g], approx_val, e_row, 1.0f);
                        }
                    }
                    if (__shfl_sync(0xffffffffu, need_l0, 0) != 0) {
                        gs_r[rc] = g;
                        steps_r[rc] = s_step[g];
                        dots_r[rc] = dot;
                        ++rc;
                    }
                }
                if (rc > 0u) {
                    const __nv_bfloat16 *w_row = head_w + (uint64_t)e_row * OD_HIDDEN;
                    for (uint32_t off = 0u; off < rc; off += 4u) {
                        const uint32_t cnt = (rc - off) < 4u ? (rc - off) : 4u;
                        float base_dots[4];
                        od_bf16_dot_warp4<OD_HIDDEN>(head_a, w_row, steps_r + off, cnt, lane, base_dots);
                        if (lane == 0u) {
                            for (uint32_t k = 0u; k < cnt; ++k) {
                                const uint32_t g = gs_r[off + k];
                                const float logit = base_dots[k] + dots_r[off + k];
                                const float inv_t = s_inv_t[g];
                                const float value = inv_t == 0.0f
                                    ? logit
                                    : fmaf(logit, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + e_row));
                                od_fold(best[g], best_i[g], sum[g], value, e_row, 1.0f);
                            }
                        }
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t g = 0; g < seqs; ++g) {
            s_w_best[g][warp] = best[g];
            s_w_sum[g][warp] = sum[g];
            s_w_argi[g][warp] = best_i[g];
        }
    }
    __syncthreads();

    if (t < seqs) {
        float v = -3.402823466e38f, mass = 0.0f;
        uint32_t idx = 0xffffffffu;
        for (uint32_t k = 0; k < OD_LM_WARPS; ++k) {
            od_fold(v, idx, mass, s_w_best[t][k], s_w_argi[t][k], s_w_sum[t][k]);
        }
        const uint32_t out = t * gridDim.x + blockIdx.x;
        block_max[out] = v;
        block_arg[out] = idx == 0xffffffffu ? 0u : idx;
        block_sum[out] = mass;
    }
    __syncthreads();
    __shared__ uint32_t s_last;
    if (t == 0u) {
        __threadfence();
        s_last = (atomicAdd(&done[done_slot], 1u) == gridDim.x - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last != 0u) {
        if (t == 0u) done[done_slot] = 0u;
        if (warp < seqs) {
            od_fold_warp(block_max, block_arg, block_sum, gridDim.x, warp, slots_out);
        }
    }
}
#undef OD_HIDDEN
#undef OD_MARKOV_RANK
#endif

// Fold extra_steps base-logit rank chunks & copy Step 0 rank slots + base guesses into
// single gather[rank] slot so one exchange_slots transfers all guesses for Wave 1.
#if defined(SPARK_INSTANCE_OPT_DRAFT_BASE_LOGITS_MAX_HIDDEN)
extern "C" __global__ void opt_draft_base_logits_max(
    const float *__restrict__ extra_b_val,
    const uint32_t *__restrict__ extra_b_arg,
    const uint32_t chunks,
    const uint32_t extra_steps,
    const uint32_t *__restrict__ s0_slot,   // [3]
    uint32_t *__restrict__ rank_gather) {   // [3 + 2 * extra_steps] u32
    OPT_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (warp == 0u && lane < 3u) {
        rank_gather[lane] = s0_slot[lane];
    }
    if (warp >= 1u && (warp - 1u) < extra_steps) {
        const uint32_t e = warp - 1u;
        const bool live = lane < chunks;
        float vb = live ? extra_b_val[e * chunks + lane] : -3.402823466e38f;
        uint32_t vu = live ? extra_b_arg[e * chunks + lane] : 0xffffffffu;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, vb, o);
            const uint32_t ou = __shfl_xor_sync(0xffffffffu, vu, o);
            if (ou != 0xffffffffu && (vu == 0xffffffffu || ob > vb || (ob == vb && ou < vu))) {
                vb = ob;
                vu = ou;
            }
        }
        if (lane == 0u) {
            rank_gather[3u + 2u * e] = __float_as_uint(vb);
            rank_gather[3u + 2u * e + 1u] = vu == 0xffffffffu ? 0u : vu;
        }
    }
}
#endif

// Pick Step 0 winner (t_1) + extract speculative [hat_t2, ...] from the combined Step-0 exchange,
// seeding Wave 1 tokens[] and steps[].
#if defined(SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_S0_HIDDEN)
extern "C" __global__ void opt_draft_pick_jacobi_s0(
    const uint32_t *__restrict__ gather,
    const uint32_t world,
    const uint32_t vocab,
    const uint32_t stride_u32,         // 3 + 2 * extra_steps
    const uint32_t extra_steps,        // k - 2 (typically 3 for k = 5)
    uint32_t *__restrict__ ids,
    float *__restrict__ probs,
    uint32_t *__restrict__ j_tokens,   // [1 + extra_steps]
    uint32_t *__restrict__ j_steps,    // [1 + extra_steps]
    uint32_t *__restrict__ j_params,   // [1 + extra_steps][4]
    const uint32_t *__restrict__ base_params) {
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    float best = __uint_as_float(gather[0]);
    uint32_t index = gather[1];
    for (uint32_t r = 1u; r < world; ++r) {
        const float v = __uint_as_float(gather[r * stride_u32]);
        if (v > best) {
            best = v;
            index = gather[r * stride_u32 + 1u] + r * vocab;
        }
    }
    float mass = 0.0f;
    for (uint32_t r = 0u; r < world; ++r) {
        mass += __uint_as_float(gather[r * stride_u32 + 2u]) *
                __expf(__uint_as_float(gather[r * stride_u32]) - best);
    }
    ids[1] = index;
    probs[1] = 1.0f / mass;
    j_tokens[0] = index;
    j_steps[0] = 1u;
    for (uint32_t e = 0; e < extra_steps; ++e) {
        float eb = __uint_as_float(gather[3u + 2u * e]);
        uint32_t ei = gather[3u + 2u * e + 1u];
        for (uint32_t r = 1u; r < world; ++r) {
            const float ev = __uint_as_float(gather[r * stride_u32 + 3u + 2u * e]);
            if (ev > eb) {
                eb = ev;
                ei = gather[r * stride_u32 + 3u + 2u * e + 1u] + r * vocab;
            }
        }
        j_tokens[1u + e] = ei;
        j_steps[1u + e] = 2u + e;
    }
    const uint32_t rows = 1u + extra_steps;
    for (uint32_t g = 0; g < rows; ++g) {
        j_params[4u * g] = base_params[0];
        j_params[4u * g + 1u] = base_params[1];
        j_params[4u * g + 2u] = base_params[2];
        j_params[4u * g + 3u] = base_params[3];
    }
}
#endif

// Reduce Wave 1 speculative results across ranks, verify contiguous matched prefix starting at
// step 1, commit verified tokens/probs to ids/probs, and report next_step (<= k) to finish.
#if defined(SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_WAVE_HIDDEN)
extern "C" __global__ void opt_draft_pick_jacobi_wave(
    const uint32_t *__restrict__ gather,   // [world][rows][3]
    const uint32_t world,
    const uint32_t vocab,
    const uint32_t rows,                   // k - 1
    const uint32_t *__restrict__ j_tokens, // [rows]
    uint32_t *__restrict__ ids,
    float *__restrict__ probs,
    uint32_t *__restrict__ status_out) {   // [1]: first unresolved step index (2..=k)
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    const uint32_t stride = 3u * rows;
    uint32_t next_step = 1u;
    bool prefix_alive = true;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t step = 1u + row;
        if (row > 0u && ids[step] != j_tokens[row]) {
            prefix_alive = false;
        }
        if (!prefix_alive) break;
        const uint32_t *slot = gather + 3u * row;
        float best = __uint_as_float(slot[0]);
        uint32_t index = slot[1];
        for (uint32_t r = 1u; r < world; ++r) {
            const float v = __uint_as_float(slot[stride * r]);
            if (v > best) {
                best = v;
                index = slot[stride * r + 1u] + r * vocab;
            }
        }
        float mass = 0.0f;
        for (uint32_t r = 0u; r < world; ++r) {
            mass += __uint_as_float(slot[stride * r + 2u]) *
                    __expf(__uint_as_float(slot[stride * r]) - best);
        }
        ids[step + 1u] = index;
        probs[step + 1u] = 1.0f / mass;
        next_step = step + 1u;
    }
    status_out[0] = next_step;
}
#endif

// ---------------------------------------------------------------------------------------------
// D1: Top-2 branch extractor over existing CS bounds (for <= 15-node speculative token tree).
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void od_fold_top2(
    float &b1, uint32_t &i1, float &b2, uint32_t &i2, float &sum,
    float ov1, uint32_t oi1, float ov2, uint32_t oi2, float o_sum) {
    auto push_one = [&](float v, uint32_t idx) {
        if (idx == 0xffffffffu) return;
        if (i1 == 0xffffffffu || v > b1 || (v == b1 && idx < i1)) {
            if (i1 != 0xffffffffu && i1 != idx) {
                b2 = b1;
                i2 = i1;
            }
            b1 = v;
            i1 = idx;
        } else if (idx != i1 && (i2 == 0xffffffffu || v > b2 || (v == b2 && idx < i2))) {
            b2 = v;
            i2 = idx;
        }
    };
    if (oi1 != 0xffffffffu) {
        if (i1 == 0xffffffffu) {
            sum = o_sum;
        } else if (oi1 != i1 && ov1 > b1) {
            sum = sum * __expf(b1 - ov1) + o_sum;
        } else {
            sum += o_sum * __expf(ov1 - b1);
        }
    }
    push_one(ov1, oi1);
    push_one(ov2, oi2);
}

#if defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_TOP2_CS_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_MARKOV_TOP2_CS_MARKOV_RANK)
#define OD_HIDDEN SPARK_INSTANCE_OPT_DRAFT_MARKOV_TOP2_CS_HIDDEN
#define OD_MARKOV_RANK SPARK_INSTANCE_OPT_DRAFT_MARKOV_TOP2_CS_MARKOV_RANK
extern "C" __global__ void __launch_bounds__(256) opt_draft_markov_top2_cs(
    const float *__restrict__ logits_all,
    const uint32_t *__restrict__ row_steps,
    const uint32_t *__restrict__ tokens,
    const __nv_bfloat16 *__restrict__ markov_head,
    const __nv_bfloat16 *__restrict__ markov_embed,
    const float *__restrict__ head_norm,
    const float *__restrict__ embed_norm,
    const float *__restrict__ chunk_b_val,
    const uint32_t *__restrict__ chunk_b_arg,
    const float *__restrict__ chunk_lb,
    const uint32_t vocab,
    const uint32_t *__restrict__ params,
    const uint32_t seqs,
    const uint32_t id_base,
    const float tail_margin,
    float *__restrict__ top2_b1,
    uint32_t *__restrict__ top2_i1,
    float *__restrict__ top2_b2,
    uint32_t *__restrict__ top2_i2,
    float *__restrict__ top2_sum,
    uint32_t *__restrict__ slots_out,  // [seqs][5] u32
    uint32_t *__restrict__ done,
    const uint32_t done_slot,
    const __nv_bfloat16 *__restrict__ head_a,
    const __nv_bfloat16 *__restrict__ head_w,
    const float *__restrict__ global_lb_all,
    const uint32_t world) {
    OPT_PDL_ENTRY();
    constexpr uint32_t SPANS = OD_MARKOV_RANK / 256u;
    constexpr uint32_t TOP2_WARPS = 8u;
    constexpr uint32_t PIPE = 4u;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t n_bound = (vocab + OD_LM_CHUNK - 1u) / OD_LM_CHUNK;
    const uint32_t span = (vocab + gridDim.x - 1u) / gridDim.x;
    const uint32_t base = blockIdx.x * span;
    const uint32_t end = min(base + span, vocab);
    const bool do_rescore = (head_a != nullptr && head_w != nullptr);
    const float eff_margin = do_rescore ? (tail_margin + 0.8f) : tail_margin;

    __shared__ float s_lb[OD_MAX_SEQS];
    __shared__ float s_inv_t[OD_MAX_SEQS];
    __shared__ uint64_t s_seed[OD_MAX_SEQS];
    __shared__ uint32_t s_pos[OD_MAX_SEQS];
    __shared__ uint32_t s_step[OD_MAX_SEQS];
    __shared__ float s_e_scale[OD_MAX_SEQS];
    __shared__ uint4 s_emb[OD_MAX_SEQS][SPANS][32];
    __shared__ float s_w1[OD_MAX_SEQS][TOP2_WARPS];
    __shared__ uint32_t s_i1[OD_MAX_SEQS][TOP2_WARPS];
    __shared__ float s_w2[OD_MAX_SEQS][TOP2_WARPS];
    __shared__ uint32_t s_i2[OD_MAX_SEQS][TOP2_WARPS];
    __shared__ float s_ws[OD_MAX_SEQS][TOP2_WARPS];
    __shared__ uint32_t s_rg[TOP2_WARPS][OD_MAX_SEQS];
    __shared__ uint32_t s_rs[TOP2_WARPS][OD_MAX_SEQS];
    __shared__ float s_rd[TOP2_WARPS][OD_MAX_SEQS];

    for (uint32_t g = warp; g < seqs; g += TOP2_WARPS) {
        float vb = -3.402823466e38f;
        uint32_t vu = 0xffffffffu;
        float vl = -3.402823466e38f;
        for (uint32_t c = lane; c < n_bound; c += 32u) {
            const float cb = chunk_b_val[g * n_bound + c];
            const uint32_t cu = chunk_b_arg[g * n_bound + c];
            const float cl = chunk_lb[g * n_bound + c];
            if (cu != 0xffffffffu && (vu == 0xffffffffu || cb > vb || (cb == vb && cu < vu))) {
                vb = cb; vu = cu;
            }
            if (cl > vl) vl = cl;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, vb, o);
            const uint32_t ou = __shfl_xor_sync(0xffffffffu, vu, o);
            const float ol = __shfl_xor_sync(0xffffffffu, vl, o);
            if (ou != 0xffffffffu && (vu == 0xffffffffu || ob > vb || (ob == vb && ou < vu))) {
                vb = ob; vu = ou;
            }
            if (ol > vl) vl = ol;
        }
        if (vu == 0xffffffffu) vu = 0u;
        const uint32_t tok = tokens[g];
        const float inv_t = __uint_as_float(params[4u * g]);
        const uint64_t seed = (uint64_t)params[4u * g + 1u] | ((uint64_t)params[4u * g + 2u] << 32);
        const uint32_t step = row_steps[g];
        const uint32_t pos = params[4u * g + 3u] + step;
        const float eff_inv_t = inv_t == 0.0f ? 1.0f : inv_t;
        const uint4 *emb_src =
            reinterpret_cast<const uint4 *>(markov_embed + (uint64_t)tok * OD_MARKOV_RANK);
        const uint4 *top_src =
            reinterpret_cast<const uint4 *>(markov_head + (uint64_t)vu * OD_MARKOV_RANK);
        float top_dot = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < SPANS; ++s) {
            const uint4 ev = __ldg(emb_src + s * 32u + lane);
            s_emb[g][s][lane] = ev;
            const uint4 hv = __ldg(top_src + s * 32u + lane);
            top_dot = od_dot8(hv, ev, top_dot);
        }
        top_dot = od_warp_sum(top_dot);
        float top_base = logits_all[(uint64_t)step * vocab + vu];
        if (do_rescore) {
            top_base = od_bf16_dot_warp<OD_HIDDEN>(
                head_a + (uint64_t)step * OD_HIDDEN, head_w + (uint64_t)vu * OD_HIDDEN, lane);
        }
        if (lane == 0u) {
            const float top_raw = top_base + top_dot;
            const float top_val =
                inv_t == 0.0f ? top_raw : fmaf(top_raw, inv_t, opt_sample_gumbel(seed, pos, id_base + vu));
            float glb = do_rescore ? (vl - 0.8f) : vl;
            if (global_lb_all != nullptr) {
                for (uint32_t r = 0u; r < world; ++r) {
                    const float rlb = global_lb_all[r * seqs + g];
                    glb = fmaxf(glb, do_rescore ? (rlb - 0.8f) : rlb);
                }
            }
            s_lb[g] = fmaxf(glb, top_val);
            s_inv_t[g] = inv_t;
            s_seed[g] = seed;
            s_pos[g] = pos;
            s_step[g] = step;
            s_e_scale[g] = embed_norm[tok] * eff_inv_t;
        }
    }
    if (lane == 0u) {
        for (uint32_t g = 0; g < seqs; ++g) {
            s_w1[g][warp] = -3.402823466e38f;
            s_w2[g][warp] = -3.402823466e38f;
            s_ws[g][warp] = 0.0f;
            s_i1[g][warp] = 0xffffffffu;
            s_i2[g][warp] = 0xffffffffu;
        }
    }
    __syncthreads();

    for (uint32_t g0 = base + warp * 32u; g0 < end; g0 += TOP2_WARPS * 32u) {
        const uint32_t entry = g0 + lane;
        const bool in_range = entry < end;
        const float hnorm = in_range ? __ldg(head_norm + entry) : 0.0f;
        uint32_t survive_bits = 0u;
        for (uint32_t g = 0; g < seqs; ++g) {
            if (in_range) {
                const float raw = __ldg(logits_all + (uint64_t)s_step[g] * vocab + entry);
                const float inv_t = s_inv_t[g];
                const float b = inv_t == 0.0f
                    ? raw
                    : fmaf(raw, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + entry));
                if (b + hnorm * s_e_scale[g] >= s_lb[g] - eff_margin) survive_bits |= (1u << g);
            }
        }
        uint32_t mask = __ballot_sync(0xffffffffu, survive_bits != 0u);
        if (!do_rescore) {
            while (mask != 0u) {
                uint32_t e_rows[PIPE];
                uint32_t r_bits[PIPE];
                uint32_t cnt = 0u;
#pragma unroll
                for (uint32_t p = 0u; p < PIPE; ++p) {
                    if (mask != 0u) {
                        const uint32_t j = (uint32_t)(__ffs((int)mask) - 1);
                        mask &= mask - 1u;
                        e_rows[p] = g0 + j;
                        r_bits[p] = __shfl_sync(0xffffffffu, survive_bits, (int)j);
                        ++cnt;
                    } else {
                        e_rows[p] = 0u;
                        r_bits[p] = 0u;
                    }
                }
                uint4 hv[PIPE][SPANS];
#pragma unroll
                for (uint32_t p = 0u; p < PIPE; ++p) {
                    if (p < cnt) {
                        const uint4 *h_src = reinterpret_cast<const uint4 *>(
                            markov_head + (uint64_t)e_rows[p] * OD_MARKOV_RANK);
#pragma unroll
                        for (uint32_t s = 0u; s < SPANS; ++s) {
                            hv[p][s] = od_ldw(h_src + s * 32u + lane);
                        }
                    }
                }
#pragma unroll
                for (uint32_t p = 0u; p < PIPE; ++p) {
                    if (p < cnt) {
                        uint32_t row_bits = r_bits[p];
                        const uint32_t e_row = e_rows[p];
                        while (row_bits != 0u) {
                            const uint32_t g = (uint32_t)(__ffs((int)row_bits) - 1);
                            row_bits &= row_bits - 1u;
                            float dot = 0.0f;
#pragma unroll
                            for (uint32_t s = 0u; s < SPANS; ++s) {
                                dot = od_dot8(hv[p][s], s_emb[g][s][lane], dot);
                            }
                            dot = od_warp_sum(dot);
                            if (lane == 0u) {
                                const float logit =
                                    __ldg(logits_all + (uint64_t)s_step[g] * vocab + e_row) + dot;
                                const float inv_t = s_inv_t[g];
                                const float value = inv_t == 0.0f
                                    ? logit
                                    : fmaf(logit, inv_t,
                                           opt_sample_gumbel(s_seed[g], s_pos[g], id_base + e_row));
                                od_fold_top2(s_w1[g][warp], s_i1[g][warp], s_w2[g][warp],
                                             s_i2[g][warp], s_ws[g][warp], value, e_row,
                                             -3.402823466e38f, 0xffffffffu, 1.0f);
                            }
                        }
                    }
                }
            }
        } else {
            while (mask != 0u) {
                const uint32_t j = (uint32_t)(__ffs((int)mask) - 1);
                mask &= mask - 1u;
                const uint32_t e_row = g0 + j;
                uint32_t row_bits = __shfl_sync(0xffffffffu, survive_bits, (int)j);
                const uint4 *h_src =
                    reinterpret_cast<const uint4 *>(markov_head + (uint64_t)e_row * OD_MARKOV_RANK);
                uint4 hv[SPANS];
#pragma unroll
                for (uint32_t s = 0; s < SPANS; ++s) hv[s] = od_ldw(h_src + s * 32u + lane);
                constexpr float RESCORE_BAND = 3.5f;
                uint32_t rc = 0u;
                while (row_bits != 0u) {
                    const uint32_t g = (uint32_t)(__ffs((int)row_bits) - 1);
                    row_bits &= row_bits - 1u;
                    float dot = 0.0f;
#pragma unroll
                    for (uint32_t s = 0; s < SPANS; ++s) dot = od_dot8(hv[s], s_emb[g][s][lane], dot);
                    dot = od_warp_sum(dot);
                    int need_l0 = 0;
                    if (lane == 0u) {
                        const float approx =
                            __ldg(logits_all + (uint64_t)s_step[g] * vocab + e_row) + dot;
                        const float inv_t = s_inv_t[g];
                        const float approx_val = inv_t == 0.0f
                            ? approx
                            : fmaf(approx, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + e_row));
                        const float ref_lb = fmaxf(s_lb[g], s_w1[g][warp]);
                        if (approx_val >= ref_lb - RESCORE_BAND) {
                            need_l0 = 1;
                            s_rg[warp][rc] = g;
                            s_rs[warp][rc] = s_step[g];
                            s_rd[warp][rc] = dot;
                        } else {
                            od_fold_top2(s_w1[g][warp], s_i1[g][warp], s_w2[g][warp], s_i2[g][warp],
                                         s_ws[g][warp], approx_val, e_row,
                                         -3.402823466e38f, 0xffffffffu, 1.0f);
                        }
                    }
                    if (__shfl_sync(0xffffffffu, need_l0, 0) != 0) {
                        ++rc;
                    }
                }
                if (rc > 0u) {
                    const __nv_bfloat16 *w_row = head_w + (uint64_t)e_row * OD_HIDDEN;
                    for (uint32_t off = 0u; off < rc; off += 4u) {
                        const uint32_t cnt = (rc - off) < 4u ? (rc - off) : 4u;
                        float base_dots[4];
                        od_bf16_dot_warp4<OD_HIDDEN>(head_a, w_row, &s_rs[warp][off], cnt, lane, base_dots);
                        if (lane == 0u) {
                            for (uint32_t k = 0u; k < cnt; ++k) {
                                const uint32_t g = s_rg[warp][off + k];
                                const float logit = base_dots[k] + s_rd[warp][off + k];
                                const float inv_t = s_inv_t[g];
                                const float value = inv_t == 0.0f
                                    ? logit
                                    : fmaf(logit, inv_t, opt_sample_gumbel(s_seed[g], s_pos[g], id_base + e_row));
                                od_fold_top2(s_w1[g][warp], s_i1[g][warp], s_w2[g][warp], s_i2[g][warp],
                                             s_ws[g][warp], value, e_row,
                                             -3.402823466e38f, 0xffffffffu, 1.0f);
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (t < seqs) {
        float v1 = -3.402823466e38f, v2 = -3.402823466e38f, m = 0.0f;
        uint32_t k1 = 0xffffffffu, k2 = 0xffffffffu;
        for (uint32_t w = 0; w < TOP2_WARPS; ++w) {
            od_fold_top2(v1, k1, v2, k2, m, s_w1[t][w], s_i1[t][w], s_w2[t][w], s_i2[t][w], s_ws[t][w]);
        }
        const uint32_t out = t * gridDim.x + blockIdx.x;
        top2_b1[out] = v1; top2_i1[out] = k1;
        top2_b2[out] = v2; top2_i2[out] = k2;
        top2_sum[out] = m;
    }
    __syncthreads();
    __shared__ uint32_t s_last;
    if (t == 0u) {
        __threadfence();
        s_last = (atomicAdd(&done[done_slot], 1u) == gridDim.x - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last != 0u) {
        if (t == 0u) done[done_slot] = 0u;
        for (uint32_t g = warp; g < seqs; g += TOP2_WARPS) {
            if (lane == 0u) {
                float v1 = -3.402823466e38f, v2 = -3.402823466e38f, m = 0.0f;
                uint32_t k1 = 0xffffffffu, k2 = 0xffffffffu;
                for (uint32_t c = 0; c < gridDim.x; ++c) {
                    const uint32_t idx = g * gridDim.x + c;
                    od_fold_top2(v1, k1, v2, k2, m, top2_b1[idx], top2_i1[idx], top2_b2[idx], top2_i2[idx], top2_sum[idx]);
                }
                uint32_t *slot = slots_out + 5u * g;
                slot[0] = __float_as_uint(v1);
                slot[1] = k1 == 0xffffffffu ? 0u : k1;
                slot[2] = __float_as_uint(v2);
                slot[3] = k2 == 0xffffffffu ? 0u : k2;
                slot[4] = __float_as_uint(m);
            }
        }
    }
}
#undef OD_HIDDEN
#undef OD_MARKOV_RANK
#endif

#if defined(SPARK_INSTANCE_OPT_DRAFT_PICK_TOP2_HIDDEN)
extern "C" __global__ void opt_draft_pick_top2(
    const uint32_t *__restrict__ gather, // [world][seqs][5]
    const uint32_t world,
    const uint32_t vocab,
    const uint32_t seqs,
    uint32_t *__restrict__ out_ids,      // [seqs][2]: global [top1, top2]
    float *__restrict__ out_probs) {     // [seqs][2]: softmax [prob1, prob2]
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    const uint32_t g = blockIdx.x;
    const uint32_t stride = 5u * seqs;
    float b1 = -3.402823466e38f, b2 = -3.402823466e38f;
    uint32_t i1 = 0xffffffffu, i2 = 0xffffffffu;
    for (uint32_t r = 0; r < world; ++r) {
        const uint32_t *s = gather + stride * r + 5u * g;
        const float v1 = __uint_as_float(s[0]);
        const uint32_t k1 = s[1] + r * vocab;
        const float v2 = __uint_as_float(s[2]);
        const uint32_t k2 = s[3] + r * vocab;
        auto push = [&](float v, uint32_t idx) {
            if (v <= -3.0e38f) return;
            if (i1 == 0xffffffffu || v > b1 || (v == b1 && idx < i1)) {
                if (i1 != 0xffffffffu) { b2 = b1; i2 = i1; }
                b1 = v; i1 = idx;
            } else if (i2 == 0xffffffffu || v > b2 || (v == b2 && idx < i2)) {
                b2 = v; i2 = idx;
            }
        };
        push(v1, k1);
        push(v2, k2);
    }
    float mass = 0.0f;
    for (uint32_t r = 0; r < world; ++r) {
        const uint32_t *s = gather + stride * r + 5u * g;
        mass += __uint_as_float(s[4]) * __expf(__uint_as_float(s[0]) - b1);
    }
    out_ids[2u * g] = i1 == 0xffffffffu ? 0u : i1;
    out_ids[2u * g + 1u] = i2 == 0xffffffffu ? out_ids[2u * g] : i2;
    out_probs[2u * g] = 1.0f / mass;
    out_probs[2u * g + 1u] = (i2 == 0xffffffffu) ? 0.0f : (__expf(b2 - b1) / mass);
}
#endif

// ---------------------------------------------------------------------------------------------
// D14: Exact BF16 top-K rescoring after MXFP4 draft head screening.
// ---------------------------------------------------------------------------------------------

#if defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_TOPK_HIDDEN)
extern "C" __global__ void __launch_bounds__(512) opt_draft_logits_topk(
    const float *__restrict__ logits_all, // [n][vocab]
    const uint32_t vocab,
    const uint32_t k_max,                 // <= 128
    uint32_t *__restrict__ out_idx,       // [n][k_max]
    uint32_t *__restrict__ out_count) {   // [n]
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float *logits = logits_all + (uint64_t)row * vocab;

    float local_max = -3.402823466e38f;
    for (uint32_t idx = tid; idx < vocab; idx += 512u) {
        const float v = logits[idx];
        if (isfinite(v) && v > local_max) local_max = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    __shared__ float s_wmax[16];
    __shared__ float s_max;
    if (lane == 0u) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 16u) ? s_wmax[lane] : -3.402823466e38f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0u) s_max = v;
    }
    __syncthreads();
    if (s_max <= -3.0e38f) {
        if (tid == 0u) out_count[row] = 0u;
        return;
    }

    __shared__ uint32_t s_hist[64];
    __shared__ uint32_t s_cut_bin;
    __shared__ uint32_t s_strict_cum;
    __shared__ uint32_t s_fill;
    if (tid < 64u) s_hist[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < vocab; idx += 512u) {
        const float v = logits[idx];
        if (isfinite(v)) {
            const float gap = s_max - v;
            if (gap < 15.75f) {
                const uint32_t b = gap <= 0.0f ? 0u : min(63u, (uint32_t)(gap * 4.0f));
                atomicAdd(&s_hist[b], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t cum = 0u, cut = 64u, strict = 0u;
        for (uint32_t b = 0u; b < 64u; ++b) {
            const uint32_t c = s_hist[b];
            if (cum + c >= k_max) {
                cut = b;
                strict = cum;
                break;
            }
            cum += c;
        }
        if (cut == 64u) strict = cum;
        s_cut_bin = cut;
        s_strict_cum = strict;
        s_fill = 0u;
    }
    __syncthreads();

    // Bins below the cut are taken whole (a fixed set; slot order is free). The cut bin fills the
    // remaining slots lowest vocab index first, so the rescored set is the same every run: each
    // 512-index pass ranks its cut-bin hits by a block prefix over warp ballots.
    __shared__ uint32_t s_wcut[2][16];
    uint32_t *dst = out_idx + (uint64_t)row * k_max;
    const uint32_t cut_bin = s_cut_bin;
    const uint32_t strict_cum = s_strict_cum;
    const uint32_t need = cut_bin < 64u ? k_max - strict_cum : 0u;
    uint32_t cut_seen = 0u; // block-uniform: every thread sums the same counts
    uint32_t pass = 0u;
    for (uint32_t base = 0u; base < vocab; base += 512u, ++pass) {
        const uint32_t idx = base + tid;
        bool in_cut = false;
        if (idx < vocab) {
            const float v = logits[idx];
            const float gap = s_max - v;
            if (isfinite(v) && gap < 15.75f) {
                const uint32_t b = gap <= 0.0f ? 0u : min(63u, (uint32_t)(gap * 4.0f));
                if (b < cut_bin) {
                    const uint32_t pos = atomicAdd(&s_fill, 1u);
                    if (pos < strict_cum) dst[pos] = idx;
                } else if (b == cut_bin) {
                    in_cut = true;
                }
            }
        }
        if (cut_seen < need) {
            const uint32_t ballot = __ballot_sync(0xffffffffu, in_cut);
            uint32_t *wcut = s_wcut[pass & 1u];
            if (lane == 0u) wcut[warp] = __popc(ballot);
            __syncthreads();
            uint32_t before = 0u, total = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t c = wcut[w];
                before += w < warp ? c : 0u;
                total += c;
            }
            if (in_cut) {
                const uint32_t rank = cut_seen + before + __popc(ballot & ((1u << lane) - 1u));
                if (rank < need) dst[strict_cum + rank] = idx;
            }
            cut_seen += total;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        out_count[row] = min(k_max, min(s_fill, strict_cum) + min(cut_seen, need));
    }
}
#endif

#if defined(SPARK_INSTANCE_OPT_DRAFT_LOGITS_RESCORE_HIDDEN)
// The row width comes from the launch, not the instance: one cubin name serves every hidden width.
extern "C" __global__ void __launch_bounds__(256) opt_draft_logits_rescore(
    const __nv_bfloat16 *__restrict__ a,           // [n][hidden]
    const __nv_bfloat16 *__restrict__ head_weight, // [vocab][hidden]
    const uint32_t *__restrict__ cand_idx,         // [n][k_max]
    const uint32_t *__restrict__ cand_count,       // [n]
    float *__restrict__ logits_all,                // [n][vocab]
    const uint32_t vocab,
    const uint32_t k_max,
    const uint64_t hidden) {                       // a multiple of 8
    OPT_PDL_ENTRY();
    const uint32_t cand = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (cand >= cand_count[row]) return;
    const uint32_t tok = cand_idx[(uint64_t)row * k_max + cand];
    if (tok >= vocab) return;
    const uint4 *ap = reinterpret_cast<const uint4 *>(a + (uint64_t)row * hidden);
    const uint4 *wp = reinterpret_cast<const uint4 *>(head_weight + (uint64_t)tok * hidden);
    float acc = 0.0f;
    const uint32_t blocks = (uint32_t)(hidden >> 3);
    for (uint32_t i = threadIdx.x; i < blocks; i += 256u) {
        acc = opt_dot8_fma(__ldg(wp + i), ap[i], acc);
    }
    acc = od_warp_sum(acc);
    __shared__ float s_w[8];
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) total += s_w[w];
        logits_all[(uint64_t)row * vocab + tok] = total;
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// D11: Fused Top-2 + Markov-warm-started Jacobi collapse.
// ---------------------------------------------------------------------------------------------

#if defined(SPARK_INSTANCE_OPT_DRAFT_BASE_LOGITS_TOPK_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_draft_base_logits_topk(
    const float *__restrict__ extra_b_val,   // [extra_steps][chunks]
    const uint32_t *__restrict__ extra_b_arg,// [extra_steps][chunks]
    const uint32_t chunks,
    const uint32_t extra_steps,              // <= 4
    const uint32_t *__restrict__ s0_slot,    // [5]: Step 0 [b1, i1, b2, i2, sum]
    uint32_t *__restrict__ rank_gather,      // [5 + 16 * extra_steps] u32
    const float *__restrict__ logits_all,    // optional [n][vocab] for exact rescore top-8 (greedy)
    const uint32_t *__restrict__ rescore_idx,// optional [n][rescore_k]
    const uint32_t *__restrict__ rescore_cnt,// optional [n]
    const uint32_t rescore_k,
    const uint32_t vocab) {
    OPT_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (warp == 0u && lane < 5u) {
        rank_gather[lane] = s0_slot[lane];
    }
    if (warp >= 1u && (warp - 1u) < extra_steps) {
        const uint32_t e = warp - 1u;
        const uint32_t row = 1u + e;
        const uint32_t rcnt = (logits_all != nullptr && rescore_idx != nullptr && rescore_cnt != nullptr && rescore_k > 0u)
            ? min(rescore_cnt[row], min(rescore_k, 64u))
            : 0u;
        if (rcnt > 0u) {
            const uint32_t *r_idx = rescore_idx + (uint64_t)row * rescore_k;
            const float *r_log = logits_all + (uint64_t)row * vocab;
            uint32_t u0 = (lane < rcnt) ? r_idx[lane] : 0xffffffffu;
            float v0 = (u0 != 0xffffffffu && u0 < vocab) ? __ldg(r_log + u0) : -3.402823466e38f;
            if (u0 >= vocab) u0 = 0xffffffffu;
            uint32_t u1 = (lane + 32u < rcnt) ? r_idx[lane + 32u] : 0xffffffffu;
            float v1 = (u1 != 0xffffffffu && u1 < vocab) ? __ldg(r_log + u1) : -3.402823466e38f;
            if (u1 >= vocab) u1 = 0xffffffffu;
            bool used0 = (u0 == 0xffffffffu);
            bool used1 = (u1 == 0xffffffffu);
            for (uint32_t j = 0u; j < 8u; ++j) {
                float tv = -3.402823466e38f;
                uint32_t tu = 0xffffffffu;
                if (!used0) { tv = v0; tu = u0; }
                if (!used1 && (tu == 0xffffffffu || v1 > tv || (v1 == tv && u1 < tu))) {
                    tv = v1; tu = u1;
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, tv, o);
                    const uint32_t ou = __shfl_xor_sync(0xffffffffu, tu, o);
                    if (ou != 0xffffffffu && (tu == 0xffffffffu || ov > tv || (ov == tv && ou < tu))) {
                        tv = ov;
                        tu = ou;
                    }
                }
                if (lane == 0u) {
                    rank_gather[5u + 16u * e + 2u * j] = __float_as_uint(tv);
                    rank_gather[5u + 16u * e + 2u * j + 1u] = tu;
                }
                if (tu != 0xffffffffu) {
                    if (!used0 && u0 == tu) used0 = true;
                    if (!used1 && u1 == tu) used1 = true;
                }
            }
        } else {
            float vb = -3.402823466e38f;
            uint32_t vu = 0xffffffffu;
            for (uint32_t c = lane; c < chunks; c += 32u) {
                const float cv = extra_b_val[e * chunks + c];
                const uint32_t cu = extra_b_arg[e * chunks + c];
                if (cu != 0xffffffffu && (vu == 0xffffffffu || cv > vb || (cv == vb && cu < vu))) {
                    vb = cv;
                    vu = cu;
                }
            }
            bool used = (vu == 0xffffffffu);
            for (uint32_t j = 0u; j < 8u; ++j) {
                float tv = used ? -3.402823466e38f : vb;
                uint32_t tu = used ? 0xffffffffu : vu;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, tv, o);
                    const uint32_t ou = __shfl_xor_sync(0xffffffffu, tu, o);
                    if (ou != 0xffffffffu && (tu == 0xffffffffu || ov > tv || (ov == tv && ou < tu))) {
                        tv = ov;
                        tu = ou;
                    }
                }
                if (lane == 0u) {
                    rank_gather[5u + 16u * e + 2u * j] = __float_as_uint(tv);
                    rank_gather[5u + 16u * e + 2u * j + 1u] = tu;
                }
                if (tu != 0xffffffffu && vu == tu) {
                    used = true;
                }
            }
        }
    }
}
#endif

#if defined(SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_S0_TOP2_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_S0_TOP2_MARKOV_RANK)
#define OD_MARKOV_RANK SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_S0_TOP2_MARKOV_RANK
static_assert(OD_MARKOV_RANK % 256u == 0u, "one warp covers 256 values per span");
extern "C" __global__ void __launch_bounds__(256) opt_draft_pick_jacobi_s0_top2(
    const uint32_t *__restrict__ gather,           // [world][stride_u32]
    const uint32_t world,
    const uint32_t vocab,
    const uint32_t stride_u32,                     // 5 + 16 * extra_steps
    const uint32_t extra_steps,
    const __nv_bfloat16 *__restrict__ markov_head_full, // [full_vocab][OD_MARKOV_RANK]
    const __nv_bfloat16 *__restrict__ markov_embed,     // [full_vocab][OD_MARKOV_RANK]
    uint32_t *__restrict__ ids,
    float *__restrict__ probs,
    uint32_t *__restrict__ top2_ids,               // [2 * k]
    float *__restrict__ top2_probs,                // [2 * k]
    uint32_t *__restrict__ j_tokens,               // [1 + extra_steps]
    uint32_t *__restrict__ j_steps,                // [1 + extra_steps]
    uint32_t *__restrict__ j_params,               // [1 + extra_steps][4]
    const uint32_t *__restrict__ base_params,
    uint32_t *__restrict__ jacobi_cand,            // optional [world * stride_u32] saved on start_step == 0
    const uint32_t start_step) {                   // 0 = Wave-1 after s0; >=2 = Wave-2 from ids[start_step]
    OPT_PDL_ENTRY();
    constexpr uint32_t SPANS = OD_MARKOV_RANK / 256u;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    __shared__ uint32_t s_prev;
    __shared__ uint4 s_emb[SPANS][32];
    __shared__ float s_cand_v[64];
    __shared__ uint32_t s_cand_i[64];

    if (start_step == 0u && jacobi_cand != nullptr) {
        const uint32_t total = world * stride_u32;
        for (uint32_t idx = t; idx < total; idx += 256u) {
            jacobi_cand[idx] = gather[idx];
        }
    }

    if (t == 0u) {
        if (start_step == 0u) {
            float b1 = -3.402823466e38f, b2 = -3.402823466e38f;
            uint32_t i1 = 0xffffffffu, i2 = 0xffffffffu;
            for (uint32_t r = 0u; r < world; ++r) {
                const uint32_t *s = gather + r * stride_u32;
                const float v1 = __uint_as_float(s[0]);
                const uint32_t k1 = s[1] + r * vocab;
                const float v2 = __uint_as_float(s[2]);
                const uint32_t k2 = s[3] + r * vocab;
                auto push = [&](float v, uint32_t idx) {
                    if (v <= -3.0e38f) return;
                    if (i1 == 0xffffffffu || v > b1 || (v == b1 && idx < i1)) {
                        if (i1 != 0xffffffffu) { b2 = b1; i2 = i1; }
                        b1 = v; i1 = idx;
                    } else if (i2 == 0xffffffffu || v > b2 || (v == b2 && idx < i2)) {
                        b2 = v; i2 = idx;
                    }
                };
                push(v1, k1);
                push(v2, k2);
            }
            float mass = 0.0f;
            for (uint32_t r = 0u; r < world; ++r) {
                const uint32_t *s = gather + r * stride_u32;
                mass += __uint_as_float(s[4]) * __expf(__uint_as_float(s[0]) - b1);
            }
            const uint32_t out1 = (i1 == 0xffffffffu) ? 0u : i1;
            const uint32_t out2 = (i2 == 0xffffffffu) ? out1 : i2;
            const float p1 = 1.0f / mass;
            const float p2 = (i2 == 0xffffffffu) ? 0.0f : (__expf(b2 - b1) / mass);
            ids[1] = out1;
            probs[1] = p1;
            top2_ids[0] = out1;
            top2_ids[1] = out2;
            top2_probs[0] = p1;
            top2_probs[1] = p2;
            j_tokens[0] = out1;
            j_steps[0] = 1u;
            s_prev = out1;
            const uint32_t rows = 1u + extra_steps;
            for (uint32_t g = 0u; g < rows; ++g) {
                j_params[4u * g] = base_params[0];
                j_params[4u * g + 1u] = base_params[1];
                j_params[4u * g + 2u] = base_params[2];
                j_params[4u * g + 3u] = base_params[3];
            }
        } else {
            const uint32_t seed_tok = ids[start_step];
            j_tokens[0] = seed_tok;
            j_steps[0] = start_step;
            s_prev = seed_tok;
            const uint32_t e_start = start_step - 1u;
            const uint32_t rows = 1u + (extra_steps > e_start ? (extra_steps - e_start) : 0u);
            for (uint32_t g = 0u; g < rows; ++g) {
                j_params[4u * g] = base_params[0];
                j_params[4u * g + 1u] = base_params[1];
                j_params[4u * g + 2u] = base_params[2];
                j_params[4u * g + 3u] = base_params[3];
            }
        }
    }
    __syncthreads();

    const float inv_t = __uint_as_float(base_params[0]);
    const float eff_inv_t = (inv_t == 0.0f) ? 1.0f : inv_t;
    const uint32_t n_cand = min(world * 8u, 64u);
    const uint32_t e_start = (start_step == 0u) ? 0u : (start_step - 1u);
    for (uint32_t e = e_start; e < extra_steps; ++e) {
        const uint4 *emb_src = reinterpret_cast<const uint4 *>(
            markov_embed + (uint64_t)s_prev * OD_MARKOV_RANK);
        for (uint32_t s = warp; s < SPANS; s += 8u) {
            s_emb[s][lane] = __ldg(emb_src + s * 32u + lane);
        }
        __syncthreads();
        for (uint32_t c = warp; c < n_cand; c += 8u) {
            const uint32_t r = c >> 3u;
            const uint32_t j = c & 7u;
            const uint32_t *slot = gather + r * stride_u32 + 5u + 16u * e + 2u * j;
            const float eb = __uint_as_float(slot[0]);
            const uint32_t local_id = slot[1];
            if (local_id != 0xffffffffu && eb > -3.0e38f) {
                const uint32_t gi = r * vocab + local_id;
                const uint4 *h_src = reinterpret_cast<const uint4 *>(
                    markov_head_full + (uint64_t)gi * OD_MARKOV_RANK);
                float dot = 0.0f;
#pragma unroll
                for (uint32_t s = 0u; s < SPANS; ++s) {
                    dot = od_dot8(__ldg(h_src + s * 32u + lane), s_emb[s][lane], dot);
                }
                dot = od_warp_sum(dot);
                if (lane == 0u) {
                    s_cand_v[c] = fmaf(dot, eff_inv_t, eb);
                    s_cand_i[c] = gi;
                }
            } else if (lane == 0u) {
                s_cand_v[c] = -3.402823466e38f;
                s_cand_i[c] = 0xffffffffu;
            }
        }
        __syncthreads();
        if (t == 0u) {
            float best_v = -3.402823466e38f;
            uint32_t best_i = 0xffffffffu;
            for (uint32_t c = 0u; c < n_cand; ++c) {
                const float cv = s_cand_v[c];
                const uint32_t ci = s_cand_i[c];
                if (ci != 0xffffffffu && (best_i == 0xffffffffu || cv > best_v || (cv == best_v && ci < best_i))) {
                    best_v = cv;
                    best_i = ci;
                }
            }
            const uint32_t pick = (best_i == 0xffffffffu) ? 0u : best_i;
            const uint32_t out_idx = 1u + (e - e_start);
            j_tokens[out_idx] = pick;
            j_steps[out_idx] = 2u + e;
            s_prev = pick;
        }
        __syncthreads();
    }
}
#undef OD_MARKOV_RANK
#endif

#if defined(SPARK_INSTANCE_OPT_DRAFT_PICK_JACOBI_WAVE_TOP2_HIDDEN)
extern "C" __global__ void __launch_bounds__(32) opt_draft_pick_jacobi_wave_top2(
    const uint32_t *__restrict__ gather,   // [world][rows][5]
    const uint32_t world,
    const uint32_t vocab,
    const uint32_t rows,
    const uint32_t step0,
    const uint32_t *__restrict__ j_tokens, // [rows] when step0 == 1
    uint32_t *__restrict__ ids,
    float *__restrict__ probs,
    uint32_t *__restrict__ top2_ids,       // [2 * k]
    float *__restrict__ top2_probs,        // [2 * k]
    uint32_t *__restrict__ status_out) {
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    const uint32_t stride = 5u * rows;
    uint32_t next_step = step0;
    for (uint32_t row = 0u; row < rows; ++row) {
        const uint32_t step = step0 + row;
        if (rows > 1u && row > 0u && ids[step] != j_tokens[row]) {
            break;
        }
        float b1 = -3.402823466e38f, b2 = -3.402823466e38f;
        uint32_t i1 = 0xffffffffu, i2 = 0xffffffffu;
        for (uint32_t r = 0u; r < world; ++r) {
            const uint32_t *s = gather + stride * r + 5u * row;
            const float v1 = __uint_as_float(s[0]);
            const uint32_t k1 = s[1] + r * vocab;
            const float v2 = __uint_as_float(s[2]);
            const uint32_t k2 = s[3] + r * vocab;
            auto push = [&](float v, uint32_t idx) {
                if (v <= -3.0e38f) return;
                if (i1 == 0xffffffffu || v > b1 || (v == b1 && idx < i1)) {
                    if (i1 != 0xffffffffu) { b2 = b1; i2 = i1; }
                    b1 = v; i1 = idx;
                } else if (i2 == 0xffffffffu || v > b2 || (v == b2 && idx < i2)) {
                    b2 = v; i2 = idx;
                }
            };
            push(v1, k1);
            push(v2, k2);
        }
        float mass = 0.0f;
        for (uint32_t r = 0u; r < world; ++r) {
            const uint32_t *s = gather + stride * r + 5u * row;
            mass += __uint_as_float(s[4]) * __expf(__uint_as_float(s[0]) - b1);
        }
        const uint32_t out1 = (i1 == 0xffffffffu) ? 0u : i1;
        const uint32_t out2 = (i2 == 0xffffffffu) ? out1 : i2;
        const float p1 = 1.0f / mass;
        const float p2 = (i2 == 0xffffffffu) ? 0.0f : (__expf(b2 - b1) / mass);
        ids[step + 1u] = out1;
        probs[step + 1u] = p1;
        top2_ids[2u * step] = out1;
        top2_ids[2u * step + 1u] = out2;
        top2_probs[2u * step] = p1;
        top2_probs[2u * step + 1u] = p2;
        next_step = step + 1u;
    }
    status_out[0] = next_step;
}
#endif
