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

// GLM-5.3-Flash's bulk routed-expert (MoE) kernels.
//
// The decode arm reads every weight once per eight rows. A prefill chunk of 128-1024 rows can
// read each weight once instead, which is what makes GLM's 288-expert MoE affordable: at 512 rows
// every expert is routed to and its 4.2 MiB rank slice is read once for the whole chunk.
//
// These kernels were split out of block_prefill_sm121.cu into their own part image, so the routed
// experts build and load independently of the dense GEMM. The routed experts and the dense
// projection share one tile body, so this translation unit carries its own copy of block_mma_body
// and block_q8_body and the geometry they read; it is self-contained.
//
// The routed experts run in items: one expert's up-to-128 sorted slots, one 128-row tile. The
// projection reads each item row straight from its token's row (the plan's sorted array names the
// slot), SwiGLU
// writes the padded [items][128][width] activations, and the down projection writes each kept
// row, times its routing weight, straight to its slot row. Rows past an item's count load as zero
// and are never written, and a warp whose rows are all past the count skips its MMAs.
//
// block_quantise_rows, the dynamic activation quantiser the q8 GEMMs read, stays in the dense
// prefill image because the dense q8 GEMM uses it too; the MoE path loads it from there.
//
// The chunk's dense GEMM and skinny projections live in kernels/block_prefill_sm121.cu, and its
// sparse MLA attention and per-head projections in kernels/sparse_mla_sm121.cu.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "opt_mma_common_sm121.cuh"
#include "opt_mma_bf16_sm121.cuh"
#include "block_tile_sm121.cuh"
#include "shared_swiglu_sm121.cuh"


// The routed experts: table is the [weight, scales] pointer pairs, items the item list the
// shared plan (kernels/moe_plan_sm121.cu) writes, and sorted its rank-ordered slot list, which
// each item reads from its first rank. Grid (cols / 128, 1, items). Without route (gate/up), a
// row is its slot's token row of a ([tokens][inner]) and the output the padded [items][128][cols];
// with route (down), a is the padded [items][128][inner] and each row lands on its slot row of
// out ([slots][cols]) times route[slot].
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_experts_fp8b128_mma(
    const unsigned long long *__restrict__ table, const int4 *__restrict__ items,
    const float *__restrict__ a, float *__restrict__ out, uint32_t cols, uint32_t inner,
    const int *__restrict__ sorted, uint32_t topk, const float *__restrict__ route) {
    block_mma_body<true, true, true>(a, nullptr, nullptr, table, items, out, cols, inner,
                                   BLOCK_MOE_ROWS, inner, cols, BLOCK_MOE_ROWS * (uint64_t)inner,
                                   route ? 0ull : BLOCK_MOE_ROWS * (uint64_t)cols, 0, 0, sorted,
                                   topk, route);
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_experts_fp8b128_mma_bf16a(
    const unsigned long long *__restrict__ table, const int4 *__restrict__ items,
    const float *__restrict__ a, float *__restrict__ out, uint32_t cols, uint32_t inner,
    const int *__restrict__ sorted, uint32_t topk, const float *__restrict__ route) {
    block_mma_body<true, true, false>(a, nullptr, nullptr, table, items, out, cols, inner,
                                    BLOCK_MOE_ROWS, inner, cols, BLOCK_MOE_ROWS * (uint64_t)inner,
                                    route ? 0ull : BLOCK_MOE_ROWS * (uint64_t)cols, 0, 0, sorted,
                                    topk, route);
}


// SwiGLU the gate and up halves of every padded item row into its intermediate row.
extern "C" __global__ void block_experts_swiglu(const float *__restrict__ gate_up, int width,
                                                int rows, float limit, float *__restrict__ out) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * width;
         index += blockDim.x * gridDim.x) {
        const int row = index / width;
        const int column = index - row * width;
        out[index] = shared_swiglu_value<true, false>(
            gate_up[row * 2 * width + column], gate_up[row * 2 * width + width + column], limit);
    }
}

// ---- FP8 x FP8: the checkpoint's own dynamic activation scheme ----
//
// GLM's FP8 release quantises each activation row per 128 columns (scale = amax * (1/448), codes
// e4m3(x / scale)), as the decode GEMV's token_tg_fp8_activation does. The prefill's FP8 projections
// take those codes straight into an E4M3 MMA (om_mma_e4m3 at unit ue8m0 scales), and every
// 128-column block's sum is folded into the f32 total times its activation and weight scales.

// block_experts_swiglu with its output quantised as the down projection's activation: codes q
// ([rows][width]) and scales s ([rows][width / 128]). One warp a 128-column block, width a multiple
// of 128.
extern "C" __global__ void block_experts_swiglu_q8(const float *__restrict__ gate_up, int width,
                                             int rows, float limit, uint8_t *__restrict__ q,
                                             float *__restrict__ s) {
    const int unit = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int per_row = width >> 7;
    if (unit >= rows * per_row) return;
    const int row = unit / per_row;
    const int column = (unit - row * per_row) * 128 + lane * 4;
    const float *src = gate_up + (uint64_t)row * 2u * width + column;
    const float4 g4 = *reinterpret_cast<const float4 *>(src);
    const float4 u4 = *reinterpret_cast<const float4 *>(src + width);
    const float4 v = make_float4(
        shared_swiglu_value<true, false>(g4.x, u4.x, limit),
        shared_swiglu_value<true, false>(g4.y, u4.y, limit),
        shared_swiglu_value<true, false>(g4.z, u4.z, limit),
        shared_swiglu_value<true, false>(g4.w, u4.w, limit));
    float scale;
    const uint32_t codes = block_q8_codes(v, scale);
    *reinterpret_cast<uint32_t *>(q + (uint64_t)row * width + column) = codes;
    if (lane == 0) s[unit] = scale;
}


// The routed experts over quantised activations: grid (cols / 128, 1, items), the arguments of
// block_experts_fp8b128_mma with the activation's codes and scales.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_experts_q8_mma(
    const unsigned long long *__restrict__ table, const int4 *__restrict__ items,
    const uint8_t *__restrict__ a, const float *__restrict__ as, float *__restrict__ out,
    uint32_t cols, uint32_t inner, const int *__restrict__ sorted, uint32_t topk,
    const float *__restrict__ route) {
    block_q8_body<true>(a, as, nullptr, nullptr, table, items, out, cols, inner, BLOCK_MOE_ROWS,
                      sorted, topk, route);
}

// block_experts_q8_mma's down projection (route given) with each slot row stored as BF16 words,
// out ([slots][cols] of them): the value token_combine_held_bf16y reads is the one
// token_combine_held holds on its read of the f32 row, in half the bytes written and read.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_experts_q8_mma_bf16o(
    const unsigned long long *__restrict__ table, const int4 *__restrict__ items,
    const uint8_t *__restrict__ a, const float *__restrict__ as, float *__restrict__ out,
    uint32_t cols, uint32_t inner, const int *__restrict__ sorted, uint32_t topk,
    const float *__restrict__ route) {
    block_q8_body<true, float, false, true>(a, as, nullptr, nullptr, table, items, out, cols,
                                            inner, BLOCK_MOE_ROWS, sorted, topk, route);
}


// ---- gate and up in one launch, the activation quantised in its store ----
//
// block_experts_q8_mma over the gate table, again over the up table, token_swiglu_held over both
// outputs and block_quantise_rows over the result, in one pass: the down projection's E4M3 codes
// and scales are written straight from the accumulators, and the gate, up and activation rows
// never reach the DRAM. Every value is computed as those four compute it: each output element's
// MMA chain and block-scale folds are the q8 body's (the same fragments, the same order), the
// activation is token_swiglu_held's expression over the held gate and up, and the codes are
// block_q8_codes' (amax over the row's 128-column block, times 1/448, each value over the scale).
//
// A block is 64 item rows x 128 output columns of both gate and up: a stage's weight tile is the
// gate's 128 rows over the up's 128, and a warp holds 32 rows x 32 columns of each, so a thread
// holds a value's gate and up in the same registers and the 128-column quantisation block is the
// block's own. Grid (cols / 128 * 2, 1, items), the low bit of x the item's row half (a half past
// the item's rows exits). Codes q ([items][128][cols]) and scales s ([items][128][cols / 128]) are
// written for the item's rows alone, as the down projection reads no others.
#define SWQ_BM 64u
#define SWQ_BW 256u
#define SWQ_STAGE_BYTES (SWQ_BM * 64u + SWQ_BW * 64u + SWQ_BM * 4u)

__device__ __forceinline__ float swq_held(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_experts_q8_swiglu_mma(
    const unsigned long long *__restrict__ gate_table,
    const unsigned long long *__restrict__ up_table, const int4 *__restrict__ items,
    const uint8_t *__restrict__ a, const float *__restrict__ as, uint8_t *__restrict__ q_out,
    float *__restrict__ s_out, uint32_t cols, uint32_t inner, const int *__restrict__ sorted,
    uint32_t topk, float limit) {
    extern __shared__ __align__(128) uint8_t swq_shared[];
    auto s_a = [&](uint32_t buf) { return swq_shared + buf * SWQ_STAGE_BYTES; };
    auto s_w = [&](uint32_t buf) { return s_a(buf) + SWQ_BM * 64u; };
    auto s_as = [&](uint32_t buf) {
        return reinterpret_cast<float *>(s_w(buf) + SWQ_BW * 64u);
    };
    int *s_row = reinterpret_cast<int *>(swq_shared + BLOCK_Q8_STAGES * SWQ_STAGE_BYTES);
    float *s_ws = reinterpret_cast<float *>(s_row + SWQ_BM);  // [gate, up][BLOCK_Q8_BLOCKS]
    float *s_amax = s_ws + 2u * BLOCK_Q8_BLOCKS;               // [column quarter][SWQ_BM]

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n0 = (blockIdx.x >> 1) * BLOCK_BN;
    const uint32_t m0 = (blockIdx.x & 1u) * SWQ_BM;
    const uint32_t group = blockIdx.z;
    const uint32_t stages = inner >> 6;
    const uint32_t blocks = inner >> 7;
    if (blocks > BLOCK_Q8_BLOCKS) return;
    const int4 item = items[group];
    if (item.z <= 0) return;
    const uint32_t tokens = min((uint32_t)item.z, BLOCK_MOE_ROWS);
    if (m0 >= tokens) return;
    const uint8_t *wg = reinterpret_cast<const uint8_t *>(gate_table[(uint64_t)item.x * 2u]);
    const uint8_t *wu = reinterpret_cast<const uint8_t *>(up_table[(uint64_t)item.x * 2u]);
    const float *wgs = reinterpret_cast<const float *>(gate_table[(uint64_t)item.x * 2u + 1u]);
    const float *wus = reinterpret_cast<const float *>(up_table[(uint64_t)item.x * 2u + 1u]);
    const int *item_slots = sorted + item.y;
    if (tid < blocks) s_ws[tid] = spm_scale<float>(__ldg(&wgs[(uint64_t)(n0 >> 7) * blocks + tid]));
    if (tid >= 128u && tid - 128u < blocks)
        s_ws[BLOCK_Q8_BLOCKS + tid - 128u] =
            spm_scale<float>(__ldg(&wus[(uint64_t)(n0 >> 7) * blocks + tid - 128u]));
    if (tid < SWQ_BM) {
        const uint32_t token = m0 + tid;
        int row = -1;
        if (token < tokens) {
            const int slot = item_slots[token];
            row = slot >= 0 ? slot / (int)topk : -1;
        }
        s_row[tid] = row;
    }
    __syncthreads();

    auto issue = [&](uint32_t stage, uint32_t buf) {
        const uint32_t k0 = stage * 64u;
        {
            const uint32_t row = tid >> 2;
            const uint32_t chunk = tid & 3u;
            const int r = s_row[row];
            const uint8_t *src = r >= 0 ? a + (uint64_t)r * inner + k0 + chunk * 16u : a;
            om_cp16(om_smem(s_a(buf) + block_q8_off(row, chunk)), src, r >= 0);
        }
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t idx = tid + i * OM_THREADS;
            const uint32_t row = idx >> 2;
            const uint32_t chunk = idx & 3u;
            const uint8_t *w = row < BLOCK_BN ? wg + (uint64_t)(n0 + row) * inner
                                              : wu + (uint64_t)(n0 + row - BLOCK_BN) * inner;
            om_cp16(om_smem(s_w(buf) + block_q8_off(row, chunk)), w + k0 + chunk * 16u, true);
        }
        if (tid < SWQ_BM) {
            const int r = s_row[tid];
            om_cp4(om_smem(s_as(buf) + tid), r >= 0 ? as + (uint64_t)r * blocks + (stage >> 1) : as,
                   r >= 0);
        }
    };

    const uint32_t wm = warp & 1u;
    const uint32_t wn = warp >> 1;
    const bool active = m0 + wm * 32u < tokens;
    const uint32_t mt_live = active ? min(2u, (tokens - m0 - wm * 32u + 15u) >> 4) : 0u;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;

    // [mt][nt]: nt 0-3 the gate's four 8-column tiles, nt 4-7 the up's same columns.
    float acc[2][8][4];
    float part[2][8][4];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j)
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) acc[i][j][e] = part[i][j][e] = 0.0f;

#pragma unroll
    for (uint32_t stage = 0; stage + 1u < BLOCK_Q8_STAGES; ++stage) {
        if (stage < stages) issue(stage, stage);
        om_commit();
    }
    for (uint32_t stage = 0; stage < stages; ++stage) {
        om_wait<BLOCK_Q8_STAGES - 2u>();
        __syncthreads();
        const uint32_t next = stage + BLOCK_Q8_STAGES - 1u;
        if (next < stages) issue(next, next % BLOCK_Q8_STAGES);
        om_commit();
        const uint32_t buf = stage % BLOCK_Q8_STAGES;
        if (active) {
#pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                uint32_t b[8][2];
                const uint32_t n = wn * 32u + 8u * (lane >> 4) + (lane & 7u);
                const uint32_t chunk = 2u * j + ((lane >> 3) & 1u);
                om_ldsm4(om_smem(s_w(buf) + block_q8_off(n, chunk)), b[0][0], b[0][1], b[1][0],
                         b[1][1]);
                om_ldsm4(om_smem(s_w(buf) + block_q8_off(n + 16u, chunk)), b[2][0], b[2][1],
                         b[3][0], b[3][1]);
                om_ldsm4(om_smem(s_w(buf) + block_q8_off(n + BLOCK_BN, chunk)), b[4][0], b[4][1],
                         b[5][0], b[5][1]);
                om_ldsm4(om_smem(s_w(buf) + block_q8_off(n + BLOCK_BN + 16u, chunk)), b[6][0],
                         b[6][1], b[7][0], b[7][1]);
#pragma unroll
                for (uint32_t mt = 0; mt < 2u; ++mt) {
                    if (mt >= mt_live) break;
                    const uint32_t r = wm * 32u + mt * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
                    uint32_t af[4];
                    om_ldsm4(om_smem(s_a(buf) + block_q8_off(r, 2u * j + (lane >> 4))), af[0],
                             af[1], af[2], af[3]);
#pragma unroll
                    for (uint32_t nt = 0; nt < 8u; ++nt)
                        om_mma_e4m3(part[mt][nt], af, b[nt][0], b[nt][1], 127u, 127u);
                }
            }
            if (stage & 1u) {
                const float gsc = s_ws[stage >> 1];
                const float usc = s_ws[BLOCK_Q8_BLOCKS + (stage >> 1)];
                const float *scales = s_as(buf);
#pragma unroll
                for (uint32_t mt = 0; mt < 2u; ++mt)
#pragma unroll
                    for (uint32_t h = 0; h < 2u; ++h) {
                        const float row_scale = scales[wm * 32u + mt * 16u + g + 8u * h];
                        const float gate_scale = row_scale * gsc;
                        const float up_scale = row_scale * usc;
#pragma unroll
                        for (uint32_t nt = 0; nt < 8u; ++nt)
#pragma unroll
                            for (uint32_t e = 0; e < 2u; ++e) {
                                acc[mt][nt][2u * h + e] +=
                                    part[mt][nt][2u * h + e] * (nt < 4u ? gate_scale : up_scale);
                                part[mt][nt][2u * h + e] = 0.0f;
                            }
                    }
            }
        }
    }

    // token_swiglu_held over the held gate and up, into the gate's registers, and each row's
    // largest magnitude over this warp's 32 columns, then over the block's four quarters.
#pragma unroll
    for (uint32_t mt = 0; mt < 2u; ++mt)
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            float largest = 0.0f;
#pragma unroll
            for (uint32_t nt = 0; nt < 4u; ++nt)
#pragma unroll
                for (uint32_t e = 0; e < 2u; ++e) {
                    float gv = swq_held(acc[mt][nt][2u * h + e]);
                    float uv = swq_held(acc[mt][nt + 4u][2u * h + e]);
                    if (limit > 0.0f) {
                        gv = fminf(gv, limit);
                        uv = fminf(fmaxf(uv, -limit), limit);
                    }
                    const float activated = swq_held(__fmul_rn(gv, token_sigmoid_ref(gv)));
                    const float value = swq_held(__fmul_rn(activated, uv));
                    acc[mt][nt][2u * h + e] = value;
                    largest = nt == 0u && e == 0u ? fabsf(value) : fmaxf(largest, fabsf(value));
                }
            largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, 1));
            largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, 2));
            if (q == 0u) s_amax[wn * SWQ_BM + wm * 32u + mt * 16u + g + 8u * h] = largest;
        }
    __syncthreads();
    if (!active) return;
    const uint32_t per_row = cols >> 7;
#pragma unroll
    for (uint32_t mt = 0; mt < 2u; ++mt)
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t local = wm * 32u + mt * 16u + g + 8u * h;
            const uint32_t token = m0 + local;
            if (token >= tokens) continue;
            const float largest =
                fmaxf(fmaxf(s_amax[local], s_amax[SWQ_BM + local]),
                      fmaxf(s_amax[2u * SWQ_BM + local], s_amax[3u * SWQ_BM + local]));
            const float scale = spark_e4m3_tile_scale(largest);
            const uint64_t row = (uint64_t)group * BLOCK_MOE_ROWS + token;
            uint8_t *codes = q_out + row * cols + n0 + wn * 32u + 2u * q;
#pragma unroll
            for (uint32_t nt = 0; nt < 4u; ++nt) {
                uint16_t pair = 0;
                if (scale != 0.0f)
                    pair = (uint16_t)((uint32_t)__nv_cvt_float_to_fp8(acc[mt][nt][2u * h] / scale,
                                                                      __NV_SATFINITE, __NV_E4M3) |
                                      (uint32_t)__nv_cvt_float_to_fp8(
                                          acc[mt][nt][2u * h + 1u] / scale, __NV_SATFINITE,
                                          __NV_E4M3)
                                          << 8);
                *reinterpret_cast<uint16_t *>(codes + nt * 8u) = pair;
            }
            if (wn == 0u && q == 0u) s_out[row * per_row + (n0 >> 7)] = scale;
        }
}
