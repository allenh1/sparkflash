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
// The arithmetic follows Tencent Hunyuan's AngelSpec (commit 9f11dd0, Apache License 2.0):
// angelspec/models/draft/dsv41_mla.py, dsv41_attentive_correction.py, glm53_mla.py,
// attentive_correction.py and models/dflash.py, read for the DFly2 drafters' operations; no
// AngelSpec source is copied (NOTICE).

// kernels/dfly2_sm121.cu
//
// The DFly2 drafter's own kernels (crates/sparkflash-deepseek-forward/src/tp4_forward/dfly2.rs,
// docs/models/ds41-dfly2-b6.md). A drafter only proposes: the target verifies every token, so
// these follow the reference's operations without the verify kernels' rounding contract.
//
//   dfly2_attn       a draft layer's read (grid heads x block rows): the paired target layer's
//                    window and selected keys at the anchor's previous row plus the block's own
//                    keys, in one softmax with the sink (dsv41_mla.py); or, with `rel_bias`, the
//                    correction's read: the window and selected keys with the sink, plus the
//                    gated causal read of the block keys (dsv41_attentive_correction.py).
//   dfly2_scan       one chunk of each head row's slice: the greatest (Gumbel-noised when
//                    sampling) value, its index and the chunk's softmax mass, for
//                    opt_draft_fold_seqs (grid chunks x rows).
//   dfly2_cat_norm   [norm_a(a) ; norm_b(b)] rows, each half an RMSNorm of BF16 rows or of
//                    embedding rows by id (DFlashRMSNorm: f32 norm, BF16, then the weight).
//   dfly2_fuse_slot0 the fusion delta (gate * f) into every stream copy of the block's first row.
//   dfly2_add_bf16   a + b over BF16 values.
//   dfly2_widen_row  one embedding row widened to f32 (the mask row of the block).
//   dfly2_copy_u32   an on-stream copy of 32-bit words.
//
// The GLM-5.3-Flash drafter's (crates/sparkflash-deepseek-forward/src/tp4_forward/stated_dfly2.rs,
// docs/models/glm53-dfly2-b6.md), whose attention runs on the base's absorbed MLA bodies:
//
//   dfly2_glm_select      each block row's picks: the paired layer's picks of the anchor's
//                         previous row, then (with `append`) the block's positions up to its own.
//   dfly2_glm_block_in    the block's input rows (the anchor's embedding plus the gated fusion,
//                         then the mask's) as the first layer's input and every stream copy.
//   dfly2_glm_collapse    a sublayer's input: the streams folded by a mix's pre coefficients
//                         (copy 0 without them), rounded to BF16, then the BF16 RMSNorm.
//   dfly2_glm_cat_norm    [norm_a(a) ; norm_b(b)] rows of f32 rows or embedding rows by id.
//   dfly2_glm_block_read  the correction's gated causal read of the block keys, added to the
//                         context read's mixed latents before the value projection.
//   dfly2_glm_add         out = bf16(bf16(a) + b), a f32 and b the BF16 wire.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "m4_common_sm121.cuh"
#include "opt_common_sm121.cuh"
#include "opt_sample_sm121.cuh"

#define DF_LATENT 512u
#define DF_THREADS 256u
#define DF_WARPS 8u
#define DF_WINDOW 128u
#define DF_WSCALES 16u
#define DF_KSCALES 32u
#define DF_MAX_SELECTED 512u
#define DF_MAX_BLOCK 16u
#define DF_MAX_KEYS (DF_WINDOW + DF_MAX_SELECTED + DF_MAX_BLOCK)
#define DF_UNROLL 4u
#define DF_NEG_MAX -3.402823466e38f

// Eight E2M1 values (low nibble first) as four f16 pairs (exact).
__device__ __forceinline__ void df_e2m1x8(uint32_t word, uint32_t halves[4]) {
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\ncvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(halves[0]), "=r"(halves[1]), "=r"(halves[2]), "=r"(halves[3])
        : "r"(word));
}

// A context slot's sixteen channels [16 * lane, 16 * lane + 16): the window ring's E4M3 codes and
// ue8m0 scale, or the compressed store's E2M1 codes and E4M3 scale (opt_rows_attn's layout).
__device__ __forceinline__ void df_load16(uint32_t slot, uint32_t window_rows, uint32_t lane,
                                          const uint8_t *__restrict__ window_codes,
                                          const uint8_t *__restrict__ window_scales,
                                          const uint8_t *__restrict__ kv_fp4,
                                          const uint8_t *__restrict__ kv_scales,
                                          const uint32_t *s_candidates, uint4 &raw, uint32_t &scale) {
    if (slot < window_rows) {
        raw = __ldg(reinterpret_cast<const uint4 *>(window_codes + (uint64_t)slot * DF_LATENT) + lane);
        scale = window_scales[(uint64_t)slot * DF_WSCALES + (lane >> 1)];
    } else {
        const uint32_t candidate = s_candidates[slot - window_rows];
        const uint2 packed =
            __ldg(reinterpret_cast<const uint2 *>(kv_fp4 + (uint64_t)candidate * (DF_LATENT / 2u)) + lane);
        raw = make_uint4(packed.x, packed.y, 0u, 0u);
        scale = kv_scales[(uint64_t)candidate * DF_KSCALES + lane];
    }
}

__device__ __forceinline__ void df_decode16(bool window, const uint4 raw, uint32_t scale_byte, float k[16]) {
    if (window) {
        const float scale = spark_ue8m0_decode((uint8_t)scale_byte);
        opt_e4m3x4(raw.x, k);
        opt_e4m3x4(raw.y, k + 4);
        opt_e4m3x4(raw.z, k + 8);
        opt_e4m3x4(raw.w, k + 12);
#pragma unroll
        for (int i = 0; i < 16; ++i) k[i] = __bfloat162float(__float2bfloat16_rn(k[i] * scale));
    } else {
        const float scale = spark_fp8_e4m3_decode((uint8_t)scale_byte);
        uint32_t halves[8];
        df_e2m1x8(raw.x, halves);
        df_e2m1x8(raw.y, halves + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 pair = __half22float2(*reinterpret_cast<const __half2 *>(&halves[i]));
            k[2 * i] = pair.x * scale;
            k[2 * i + 1] = pair.y * scale;
        }
    }
}

// A block key's sixteen channels of this lane, BF16 as kept.
__device__ __forceinline__ void df_block16(const __nv_bfloat16 *__restrict__ keys, uint32_t b, uint32_t lane,
                                           float k[16]) {
    const uint4 *p = reinterpret_cast<const uint4 *>(keys + (uint64_t)b * DF_LATENT) + 2u * lane;
    const uint4 lo = __ldg(p);
    const uint4 hi = __ldg(p + 1);
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        k[2 * i] = opt_bf16lo(w[i]);
        k[2 * i + 1] = opt_bf16hi(w[i]);
    }
}

// Query row y (block slot y, at position anchor + y) of head blockIdx.x. The context is the
// anchor's previous row's: window_rows = min(ctx_pos + 1, 128) ending at ctx_pos in the paired
// layer's linear ring, and min(topk, (ctx_pos + 1) / ratio) of `selected` (that row's list of the
// paired layer, into the owner's compressed store); a selected entry past ctx_pos is dead. With
// has_ctx = 0 there is no context.
//
// rel_bias == nullptr: the draft layer's read. The block's block_rows keys join the context in
// one softmax with sink[head] as an extra logit of value 0 (bidirectional inside the block).
//
// rel_bias != nullptr: the correction's read. The context alone with the sink (0 without
// context), rounded to BF16, plus gate * read, where read is the softmax of
// q.k * scale + rel_bias[head][y - b] over the block keys b <= y with block_sink[head] as an extra
// logit, and gate = tanh(gate_lin[y][head] + gate_bias[head][y]).
extern "C" __global__ void __launch_bounds__(DF_THREADS) dfly2_attn(
    const __nv_bfloat16 *__restrict__ q_all,  // [rows][heads][512]
    const uint8_t *__restrict__ kv_fp4,
    const uint8_t *__restrict__ kv_scales,
    const uint8_t *__restrict__ ring_codes,
    const uint8_t *__restrict__ ring_scales,
    const uint32_t *__restrict__ selected,    // [>= topk]
    const float *__restrict__ sink,           // [heads]
    const __nv_bfloat16 *__restrict__ block_keys,  // [block_rows][512]
    __nv_bfloat16 *__restrict__ out_all,      // [rows][heads][512]
    const uint32_t ctx_pos,
    const uint32_t has_ctx,
    const uint32_t ratio,
    const uint32_t topk,
    const uint32_t ring_rows,
    const uint32_t block_rows,
    const float *__restrict__ rel_bias,       // [heads][16] or null
    const float *__restrict__ block_sink,     // [heads]
    const float *__restrict__ gate_lin,       // [rows][gate_stride]
    const uint32_t gate_stride,
    const float *__restrict__ gate_bias) {    // [heads][16]
    const uint32_t head = blockIdx.x;
    const uint32_t heads = gridDim.x;
    const uint32_t y = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const bool gated = rel_bias != nullptr;
    uint32_t window_rows = 0u, selected_count = 0u;
    if (has_ctx != 0u) {
        window_rows = ctx_pos + 1u < DF_WINDOW ? ctx_pos + 1u : DF_WINDOW;
        if (ratio > 0u) {
            const uint32_t n_pos = (ctx_pos + 1u) / ratio;
            selected_count = n_pos < topk ? n_pos : topk;
        }
    }
    const uint32_t ctx_count = window_rows + selected_count;
    const uint32_t mixed = gated ? 0u : block_rows;
    const uint32_t union_total = ctx_count + mixed;
    __nv_bfloat16 *out = out_all + ((uint64_t)y * heads + head) * DF_LATENT;
    if (selected_count > DF_MAX_SELECTED || block_rows > DF_MAX_BLOCK || y >= DF_MAX_BLOCK) {
        for (uint32_t i = t; i < DF_LATENT; i += DF_THREADS) out[i] = __float2bfloat16_rn(__uint_as_float(0x7FC00000u));
        return;
    }
    const uint8_t *window_codes = ring_codes;
    const uint8_t *window_scales = ring_scales;
    if (window_rows > 0u) {
        const uint32_t window_slot = (ctx_pos + 1u - window_rows) % ring_rows;
        window_codes += (uint64_t)window_slot * DF_LATENT;
        window_scales += (uint64_t)window_slot * DF_WSCALES;
    }
    __shared__ float s_scores[DF_MAX_KEYS];
    __shared__ __align__(16) float s_q[DF_LATENT];
    __shared__ uint32_t s_candidates[DF_MAX_SELECTED];
    __shared__ __align__(16) float s_red[DF_WARPS][DF_LATENT];
    __shared__ float s_wmax[DF_WARPS];
    __shared__ float s_wsum[DF_WARPS];
    __shared__ float s_block[DF_MAX_BLOCK];

    const __nv_bfloat16 *q_head = q_all + ((uint64_t)y * heads + head) * DF_LATENT;
    s_q[t] = __bfloat162float(q_head[t]);
    s_q[t + DF_THREADS] = __bfloat162float(q_head[t + DF_THREADS]);
    for (uint32_t i = t; i < selected_count; i += DF_THREADS) s_candidates[i] = selected[i];
    __syncthreads();

    float qv[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v = reinterpret_cast<const float4 *>(s_q)[4u * lane + j];
        qv[4 * j] = v.x; qv[4 * j + 1] = v.y; qv[4 * j + 2] = v.z; qv[4 * j + 3] = v.w;
    }

    const auto live = [&](uint32_t slot) {
        return slot < ctx_count && !(slot >= window_rows && s_candidates[slot - window_rows] > ctx_pos);
    };
    float wmax = DF_NEG_MAX;
    for (uint32_t base = warp; base < ctx_count; base += DF_WARPS * DF_UNROLL) {
        uint4 raw[DF_UNROLL];
        uint32_t scale[DF_UNROLL];
#pragma unroll
        for (uint32_t u = 0; u < DF_UNROLL; ++u) {
            const uint32_t slot = base + u * DF_WARPS;
            if (live(slot))
                df_load16(slot, window_rows, lane, window_codes, window_scales, kv_fp4, kv_scales, s_candidates,
                          raw[u], scale[u]);
        }
#pragma unroll
        for (uint32_t u = 0; u < DF_UNROLL; ++u) {
            const uint32_t slot = base + u * DF_WARPS;
            if (slot >= ctx_count) break;
            float score;
            if (!live(slot)) {
                score = DF_NEG_MAX;
            } else {
                float k[16];
                df_decode16(slot < window_rows, raw[u], scale[u], k);
                float partial = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) partial = fmaf(qv[i], k[i], partial);
                score = opt_warp_sum(partial) * SPARK_M4_MLA_SCORE_SCALE;
            }
            if (lane == 0u) s_scores[slot] = score;
            wmax = score > wmax ? score : wmax;
        }
    }
    for (uint32_t b = warp; b < block_rows; b += DF_WARPS) {
        float k[16];
        df_block16(block_keys, b, lane, k);
        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) partial = fmaf(qv[i], k[i], partial);
        float score = opt_warp_sum(partial) * SPARK_M4_MLA_SCORE_SCALE;
        if (gated) {
            score = b <= y ? score + rel_bias[head * DF_MAX_BLOCK + (y - b)] : DF_NEG_MAX;
            if (lane == 0u) s_block[b] = score;
        } else {
            if (lane == 0u) s_scores[ctx_count + b] = score;
            wmax = score > wmax ? score : wmax;
        }
    }
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();
    float smax = s_wmax[0];
#pragma unroll
    for (uint32_t w = 1; w < DF_WARPS; ++w) smax = s_wmax[w] > smax ? s_wmax[w] : smax;

    float lsum = 0.0f;
    for (uint32_t slot = t; slot < union_total; slot += DF_THREADS) {
        const float probability = spark_exp(s_scores[slot] - smax);
        s_scores[slot] = __bfloat162float(__float2bfloat16_rn(probability));
        lsum += probability;
    }
    lsum = opt_warp_sum(lsum);
    if (lane == 0u) s_wsum[warp] = lsum;
    __syncthreads();
    float ssum = union_total > 0u ? spark_exp(sink[head] - smax) : 1.0f;
#pragma unroll
    for (uint32_t w = 0; w < DF_WARPS; ++w) ssum += s_wsum[w];
    ssum = ssum > 0.0f ? ssum : 1.0f;

    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (uint32_t base = warp; base < ctx_count; base += DF_WARPS * DF_UNROLL) {
        uint4 raw[DF_UNROLL];
        uint32_t scale[DF_UNROLL];
#pragma unroll
        for (uint32_t u = 0; u < DF_UNROLL; ++u) {
            const uint32_t slot = base + u * DF_WARPS;
            if (live(slot))
                df_load16(slot, window_rows, lane, window_codes, window_scales, kv_fp4, kv_scales, s_candidates,
                          raw[u], scale[u]);
        }
#pragma unroll
        for (uint32_t u = 0; u < DF_UNROLL; ++u) {
            const uint32_t slot = base + u * DF_WARPS;
            if (!live(slot)) continue;
            const float prob = s_scores[slot];
            float v[16];
            df_decode16(slot < window_rows, raw[u], scale[u], v);
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = fmaf(prob, v[i], acc[i]);
        }
    }
    for (uint32_t b = warp; b < mixed; b += DF_WARPS) {
        const float prob = s_scores[ctx_count + b];
        float v[16];
        df_block16(block_keys, b, lane, v);
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = fmaf(prob, v[i], acc[i]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        reinterpret_cast<float4 *>(s_red[warp])[4u * lane + j] =
            make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    __syncthreads();
    // The gated block read's softmax over keys 0..y with the block sink: every thread folds the
    // at most sixteen logits itself.
    float bmax = 0.0f, bden = 1.0f, gate = 0.0f;
    if (gated) {
        bmax = block_sink[head];
        for (uint32_t b = 0; b <= y && b < block_rows; ++b) bmax = s_block[b] > bmax ? s_block[b] : bmax;
        bden = spark_exp(block_sink[head] - bmax);
        for (uint32_t b = 0; b <= y && b < block_rows; ++b) bden += spark_exp(s_block[b] - bmax);
        gate = tanhf(gate_lin[(uint64_t)y * gate_stride + head] + gate_bias[head * DF_MAX_BLOCK + y]);
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t i = t + r * DF_THREADS;
        float total = s_red[0][i];
#pragma unroll
        for (uint32_t w = 1; w < DF_WARPS; ++w) total += s_red[w][i];
        float value = union_total > 0u ? total / ssum : 0.0f;
        if (gated) {
            value = __bfloat162float(__float2bfloat16_rn(value));
            float read = 0.0f;
            for (uint32_t b = 0; b <= y && b < block_rows; ++b)
                read = fmaf(spark_exp(s_block[b] - bmax) / bden,
                            __bfloat162float(block_keys[(uint64_t)b * DF_LATENT + i]), read);
            value += gate * read;
        }
        out[i] = __float2bfloat16_rn(value);
    }
}

// Row r's chunk blockIdx.x of the rank's head slice (`vocab` entries, logits_stride floats a
// row, `width` entries a chunk): the greatest value (logit, or logit * inv_t + Gumbel(seed, pos0 +
// r, id_base + entry) when sampling), the first index holding it, and the chunk's mass sum
// exp(value - greatest), at [r][chunk] of the three outputs. params = [inv_t bits, seed low, seed
// high, pos0]. The fold reads at most a warp of chunks a row, so a wider slice takes wider chunks
// (DeepSeek's 1024, GLM's 2048).
#define DS_THREADS 512u
#define DS_WARPS (DS_THREADS / 32u)

__device__ __forceinline__ void ds_fold(float &best, uint32_t &best_i, float &sum, float o_best, uint32_t o_i,
                                        float o_sum) {
    if (o_i == 0xffffffffu) return;
    if (best_i == 0xffffffffu) {
        best = o_best; best_i = o_i; sum = o_sum;
    } else if (o_best > best || (o_best == best && o_i < best_i)) {
        sum = sum * __expf(best - o_best) + o_sum; best = o_best; best_i = o_i;
    } else {
        sum += o_sum * __expf(o_best - best);
    }
}

extern "C" __global__ void __launch_bounds__(DS_THREADS) dfly2_scan(
    const float *__restrict__ logits,
    const uint32_t logits_stride,
    const uint32_t vocab,
    float *__restrict__ block_max,
    uint32_t *__restrict__ block_arg,
    float *__restrict__ block_sum,
    const uint32_t *__restrict__ params,
    const uint32_t id_base,
    const uint32_t width) {
    __shared__ float s_best[DS_WARPS];
    __shared__ float s_sum[DS_WARPS];
    __shared__ uint32_t s_best_i[DS_WARPS];
    const uint32_t chunk = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const float inv_t = __uint_as_float(params[0]);
    const uint64_t seed = (uint64_t)params[1] | ((uint64_t)params[2] << 32);
    const uint32_t pos = params[3] + r;
    const float *row = logits + (uint64_t)r * logits_stride;
    float best = DF_NEG_MAX, sum = 0.0f;
    uint32_t best_i = 0xffffffffu;
    const uint32_t end = (chunk + 1u) * width < vocab ? (chunk + 1u) * width : vocab;
    for (uint32_t entry = chunk * width + t; entry < end; entry += DS_THREADS) {
        const float logit = row[entry];
        const float value =
            inv_t == 0.0f ? logit : fmaf(logit, inv_t, opt_sample_gumbel(seed, pos, id_base + entry));
        if (best_i == 0xffffffffu) {
            best = value; best_i = entry; sum = 1.0f;
        } else if (value > best) {
            sum = sum * __expf(best - value) + 1.0f; best = value; best_i = entry;
        } else {
            sum += __expf(value - best);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float o_best = __shfl_xor_sync(0xffffffffu, best, o);
        const uint32_t o_i = __shfl_xor_sync(0xffffffffu, best_i, o);
        const float o_sum = __shfl_xor_sync(0xffffffffu, sum, o);
        ds_fold(best, best_i, sum, o_best, o_i, o_sum);
    }
    if (lane == 0u) {
        s_best[warp] = best; s_sum[warp] = sum; s_best_i[warp] = best_i;
    }
    __syncthreads();
    if (t == 0u) {
        float v = DF_NEG_MAX, mass = 0.0f;
        uint32_t idx = 0xffffffffu;
        for (uint32_t w = 0; w < DS_WARPS; ++w) ds_fold(v, idx, mass, s_best[w], s_best_i[w], s_sum[w]);
        const uint32_t out = r * gridDim.x + chunk;
        block_max[out] = v;
        block_arg[out] = idx == 0xffffffffu ? 0u : idx;
        block_sum[out] = mass;
    }
}

// out[r] = [norm(a_r) * w_a ; norm(b_r) * w_b] (grid rows x 2, 256 threads): half h is written
// when bit h of `mask` is set. A half's row is src + r * stride (BF16), or, with `ids` set, the
// embedding row src + ids[r] * dim. RMSNorm in f32, rounded to BF16, then times the BF16 weight
// rounded to BF16 (DFlashRMSNorm).
#define DC_THREADS 256u
extern "C" __global__ void __launch_bounds__(DC_THREADS) dfly2_cat_norm(
    __nv_bfloat16 *__restrict__ out,
    const uint32_t out_stride,
    const uint32_t dim,
    const uint32_t eps_bits,
    const uint32_t mask,
    const __nv_bfloat16 *__restrict__ src_a,
    const uint32_t stride_a,
    const uint32_t *__restrict__ ids_a,
    const __nv_bfloat16 *__restrict__ w_a,
    const __nv_bfloat16 *__restrict__ src_b,
    const uint32_t stride_b,
    const uint32_t *__restrict__ ids_b,
    const __nv_bfloat16 *__restrict__ w_b) {
    __shared__ float s_part[DC_THREADS / 32u];
    const uint32_t r = blockIdx.x;
    const uint32_t half = blockIdx.y;
    if (((mask >> half) & 1u) == 0u) return;
    const __nv_bfloat16 *src = half == 0u ? src_a : src_b;
    const uint32_t stride = half == 0u ? stride_a : stride_b;
    const uint32_t *ids = half == 0u ? ids_a : ids_b;
    const __nv_bfloat16 *weight = half == 0u ? w_a : w_b;
    const __nv_bfloat16 *row = ids != nullptr ? src + (uint64_t)ids[r] * dim : src + (uint64_t)r * stride;
    __nv_bfloat16 *dst = out + (uint64_t)r * out_stride + (uint64_t)half * dim;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += DC_THREADS) {
        const float v = __bfloat162float(row[i]);
        ss = fmaf(v, v, ss);
    }
    ss = opt_warp_sum(ss);
    if ((threadIdx.x & 31u) == 0u) s_part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < DC_THREADS / 32u; ++w) total += s_part[w];
    const float inv = rsqrtf(total / (float)dim + __uint_as_float(eps_bits));
    for (uint32_t i = threadIdx.x; i < dim; i += DC_THREADS) {
        const float normed = __bfloat162float(__float2bfloat16_rn(__bfloat162float(row[i]) * inv));
        dst[i] = __float2bfloat16_rn(normed * __bfloat162float(weight[i]));
    }
}

// stream[0][c][i] = bf16(stream[0][c][i] + bf16(gate[i] * f[i])) for every stream copy c: the
// fusion delta on the block's first row (its input embedding, held as f32 copies).
extern "C" __global__ void dfly2_fuse_slot0(
    float *__restrict__ stream,
    const uint32_t copies,
    const uint32_t dim,
    const __nv_bfloat16 *__restrict__ gate,
    const __nv_bfloat16 *__restrict__ f) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) {
        const float fb = __bfloat162float(f[i]);
        const float delta = __bfloat162float(__float2bfloat16_rn(__bfloat162float(gate[i]) * fb));
        for (uint32_t c = 0; c < copies; ++c) {
            float *x = stream + (uint64_t)c * dim + i;
            *x = __bfloat162float(__float2bfloat16_rn(*x + delta));
        }
    }
}

// out[i] = bf16(a[i] + b[i]) over `count` values (a and b may be the output).
extern "C" __global__ void dfly2_add_bf16(
    const __nv_bfloat16 *a,
    const __nv_bfloat16 *b,
    __nv_bfloat16 *out,
    const uint32_t count) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

// out[i] = f32(table[id][i]) over one `dim`-wide row.
extern "C" __global__ void dfly2_widen_row(
    const __nv_bfloat16 *__restrict__ table,
    const uint32_t id,
    const uint32_t dim,
    float *__restrict__ out) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x)
        out[i] = __bfloat162float(table[(uint64_t)id * dim + i]);
}

// dst[i] = src[i] over `count` words.
extern "C" __global__ void dfly2_copy_u32(
    const uint32_t *__restrict__ src,
    uint32_t *__restrict__ dst,
    const uint32_t count) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

// ---- GLM-5.3-Flash (glm53_mla.py, attentive_correction.py, dflash.py) ----

#define DG_THREADS 256u
#define DG_MAX_BLOCK 16u
#define DG_MAX_HC 8u

__device__ __forceinline__ float dg_bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float dg_block_sum(float v, float *s_part) {
    v = opt_warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) s_part[threadIdx.x >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t w = 0; w < blockDim.x / 32u; ++w) total += s_part[w];
    __syncthreads();
    return total;
}

// Block row r = blockIdx.x (grid block rows, 256 threads): dst row r holds the first
// min(count, stride - extra) picks of the one source row, then, with `append`, the block's
// positions first_pos ..= first_pos + r (extra = r + 1, else 0); dst_count[r] their number. The
// source row is the paired layer's picks of the anchor's previous row, at or before it, so the
// block's own positions never repeat one.
extern "C" __global__ void __launch_bounds__(DG_THREADS) dfly2_glm_select(
    const int *__restrict__ src_sel,
    const int *__restrict__ src_count,
    int *__restrict__ dst_sel,
    int *__restrict__ dst_count,
    const uint32_t stride,
    const uint32_t first_pos,
    const uint32_t append) {
    const uint32_t r = blockIdx.x;
    const uint32_t extra = append != 0u ? r + 1u : 0u;
    int counted = src_count[0];
    uint32_t count = counted > 0 ? (uint32_t)counted : 0u;
    count = count < stride - extra ? count : stride - extra;
    int *dst = dst_sel + (uint64_t)r * stride;
    for (uint32_t i = threadIdx.x; i < count; i += DG_THREADS) dst[i] = src_sel[i];
    for (uint32_t i = threadIdx.x; i < extra; i += DG_THREADS) dst[count + i] = (int)(first_pos + i);
    if (threadIdx.x == 0u) dst_count[r] = (int)(count + extra);
}

// The block's input (dflash.py: the noise embedding, the fusion added to slot 0): row 0 is
// bf16(E(anchor) + bf16(gate * bf16(f))), rows 1.. are E(mask); each row lands in `collapsed`
// (the first layer's attention input) and in every one of the `hc` stream copies, f32. The anchor
// is params[4]; chain[0] and chain[1] take it (the previous token of the block's first two slots).
// grid (ceil(dim / 256), rows), 256 threads.
extern "C" __global__ void __launch_bounds__(DG_THREADS) dfly2_glm_block_in(
    const uint32_t *__restrict__ params,
    const uint32_t mask_id,
    const __nv_bfloat16 *__restrict__ table,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ fused,
    float *__restrict__ collapsed,
    float *__restrict__ streams,
    uint32_t *__restrict__ chain,
    const uint32_t hc,
    const uint32_t dim) {
    const uint32_t r = blockIdx.y;
    const uint32_t i = blockIdx.x * DG_THREADS + threadIdx.x;
    const uint32_t anchor = params[4];
    if (r == 0u && i == 0u) {
        chain[0] = anchor;
        chain[1] = anchor;
    }
    if (i >= dim) return;
    const uint32_t id = r == 0u ? anchor : mask_id;
    float v = __bfloat162float(table[(uint64_t)id * dim + i]);
    if (r == 0u) {
        const float delta = dg_bf16r(__bfloat162float(gate[i]) * dg_bf16r(fused[i]));
        v = dg_bf16r(v + delta);
    }
    collapsed[(uint64_t)r * dim + i] = v;
    for (uint32_t c = 0; c < hc; ++c) streams[((uint64_t)r * hc + c) * dim + i] = v;
}

// A sublayer's input (dflash.py's mHC layer): row r's `hc` stream copies [hc][dim] folded by
// coeffs[r][0..hc) (the pre coefficients of a mix, [rows][mixes]) in copy order from zero, or
// copy 0 alone when `coeffs` is null (the first layer, whose copies are equal), rounded to BF16
// (hc_pre); then the RMSNorm in f32 over that row, rounded, times the BF16 weight, rounded
// (the producer's types, as token_mhc_in's stated collapse). grid rows, 256 threads; `out` f32
// [rows][dim] holds the BF16 values.
extern "C" __global__ void __launch_bounds__(DG_THREADS) dfly2_glm_collapse(
    const float *__restrict__ streams,
    const float *__restrict__ coeffs,
    const uint32_t mixes,
    const __nv_bfloat16 *__restrict__ weight,
    float *__restrict__ out,
    const uint32_t dim,
    const uint32_t hc,
    const uint32_t eps_bits) {
    __shared__ float s_part[DG_THREADS / 32u];
    const uint32_t r = blockIdx.x;
    float pre[DG_MAX_HC];
#pragma unroll
    for (uint32_t c = 0; c < DG_MAX_HC; ++c)
        pre[c] = c < hc ? (coeffs != nullptr ? coeffs[(uint64_t)r * mixes + c] : (c == 0u ? 1.0f : 0.0f)) : 0.0f;
    const float *x = streams + (uint64_t)r * hc * dim;
    float *y = out + (uint64_t)r * dim;
    float squares = 0.0f;
    for (uint32_t j = threadIdx.x; j < dim; j += DG_THREADS) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < DG_MAX_HC; ++c)
            if (c < hc) acc = __fadd_rn(acc, __fmul_rn(pre[c], x[(uint64_t)c * dim + j]));
        const float mixed = dg_bf16r(acc);
        y[j] = mixed;
        squares = __fadd_rn(squares, __fmul_rn(mixed, mixed));
    }
    const float total = dg_block_sum(squares, s_part);
    const float inv = rsqrtf(total / (float)dim + __uint_as_float(eps_bits));
    for (uint32_t j = threadIdx.x; j < dim; j += DG_THREADS) {
        const float gain = __bfloat162float(weight[j]);
        y[j] = dg_bf16r(__fmul_rn(gain, dg_bf16r(__fmul_rn(y[j], inv))));
    }
}

// out[r] = [norm(a_r) * w_a ; norm(b_r) * w_b], f32 [rows][2 dim] of BF16 values (grid rows x 2,
// 256 threads): half h is written when bit h of `mask` is set. A half's row is src + r * dim
// (f32 holding BF16 values) when src is set, else the embedding row table + ids[r] * dim.
// DFlashRMSNorm: RMSNorm in f32, rounded to BF16, then times the BF16 weight, rounded.
extern "C" __global__ void __launch_bounds__(DG_THREADS) dfly2_glm_cat_norm(
    float *__restrict__ out,
    const uint32_t dim,
    const uint32_t eps_bits,
    const uint32_t mask,
    const __nv_bfloat16 *__restrict__ table,
    const float *__restrict__ src_a,
    const uint32_t *__restrict__ ids_a,
    const __nv_bfloat16 *__restrict__ w_a,
    const float *__restrict__ src_b,
    const uint32_t *__restrict__ ids_b,
    const __nv_bfloat16 *__restrict__ w_b) {
    __shared__ float s_part[DG_THREADS / 32u];
    const uint32_t r = blockIdx.x;
    const uint32_t half = blockIdx.y;
    if (((mask >> half) & 1u) == 0u) return;
    const float *src = half == 0u ? src_a : src_b;
    const uint32_t *ids = half == 0u ? ids_a : ids_b;
    const __nv_bfloat16 *weight = half == 0u ? w_a : w_b;
    const float *row_f = src != nullptr ? src + (uint64_t)r * dim : nullptr;
    const __nv_bfloat16 *row_e = src != nullptr ? nullptr : table + (uint64_t)ids[r] * dim;
    float *dst = out + (uint64_t)r * 2u * dim + (uint64_t)half * dim;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += DG_THREADS) {
        const float v = row_f != nullptr ? row_f[i] : __bfloat162float(row_e[i]);
        ss = fmaf(v, v, ss);
    }
    const float total = dg_block_sum(ss, s_part);
    const float inv = rsqrtf(total / (float)dim + __uint_as_float(eps_bits));
    for (uint32_t i = threadIdx.x; i < dim; i += DG_THREADS) {
        const float v = row_f != nullptr ? row_f[i] : __bfloat162float(row_e[i]);
        dst[i] = dg_bf16r(dg_bf16r(v * inv) * __bfloat162float(weight[i]));
    }
}

// The correction's gated block read (attentive_correction.py _attend_block_gated), added into
// the context read's mixed latents in place before the value projection: row y = first +
// blockIdx.y (block slot s = y % block, its block's first row y - s), head blockIdx.x of this
// rank's `heads`. logits_i = (absorbed . key_i) / score_div + rel_bias[head][s - i] over the
// block keys i <= s; total = logaddexp(logsumexp(logits), sink[head]); read = sum_i
// exp(logits_i - total) key_i; mixed += tanh(gate_lin[y][head] + gate_bias[head][s]) * read.
// absorbed and mixed are [rows][heads][latent], keys [rows][latent] (the normed kv_in latents),
// gate_lin [rows][heads]; rel_bias and gate_bias [heads][16]. grid (heads, rows), 256 threads.
extern "C" __global__ void __launch_bounds__(DG_THREADS) dfly2_glm_block_read(
    const float *__restrict__ absorbed,
    const float *__restrict__ keys,
    const float *__restrict__ gate_lin,
    const float *__restrict__ gate_bias,
    const float *__restrict__ rel_bias,
    const float *__restrict__ sink,
    float *__restrict__ mixed,
    const uint32_t first,
    const uint32_t block,
    const uint32_t latent,
    const uint32_t score_div_bits) {
    __shared__ float s_logit[DG_MAX_BLOCK];
    const uint32_t head = blockIdx.x;
    const uint32_t heads = gridDim.x;
    const uint32_t y = first + blockIdx.y;
    const uint32_t s = y % block;
    const uint32_t base = y - s;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (block > DG_MAX_BLOCK) return;
    const float *q = absorbed + ((uint64_t)y * heads + head) * latent;
    const float score_div = __uint_as_float(score_div_bits);
    for (uint32_t i = warp; i <= s; i += DG_THREADS / 32u) {
        const float *k = keys + (uint64_t)(base + i) * latent;
        float dot = 0.0f;
        for (uint32_t c = lane; c < latent; c += 32u) dot = fmaf(q[c], k[c], dot);
        dot = opt_warp_sum(dot);
        if (lane == 0u) s_logit[i] = dot / score_div + rel_bias[head * DG_MAX_BLOCK + (s - i)];
    }
    __syncthreads();
    const float sk = sink[head];
    float top = sk;
    for (uint32_t i = 0; i <= s; ++i) top = s_logit[i] > top ? s_logit[i] : top;
    float den = __expf(sk - top);
    for (uint32_t i = 0; i <= s; ++i) den += __expf(s_logit[i] - top);
    const float gate = tanhf(gate_lin[(uint64_t)y * heads + head] + gate_bias[head * DG_MAX_BLOCK + s]);
    float *m = mixed + ((uint64_t)y * heads + head) * latent;
    for (uint32_t c = threadIdx.x; c < latent; c += DG_THREADS) {
        float read = 0.0f;
        for (uint32_t i = 0; i <= s; ++i)
            read = fmaf(__expf(s_logit[i] - top) / den, keys[(uint64_t)(base + i) * latent + c], read);
        m[c] += gate * read;
    }
}

// out[i] = bf16(bf16(a[i]) + b[i]) over `count` values: a and out f32, b the BF16 wire (the
// correction's delta summed over the ranks). out may be a.
extern "C" __global__ void dfly2_glm_add(
    const float *a,
    const __nv_bfloat16 *__restrict__ b,
    float *out,
    const uint32_t count) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        out[i] = dg_bf16r(dg_bf16r(a[i]) + __bfloat162float(b[i]));
}
