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

// Qwen3.8-Flash-Next (Qwen4-Exp) token & batched-prefill kernels, TP=1.
//
// The Qwen attention family (grouped-query attention, the indexer's pool/score/pick kernels and
// the KV-cache append) lives in its own translation unit, kernels/token_attention_sm121.cu, and its
// own cubin. The decode/token routed-expert family (router, permutation, NVFP4 and FP8 expert
// passes and the combine) lives in kernels/token_experts_sm121.cu, and its own cubin. The
// GLM-5.3-Flash decode/token family (hyper-connection mixers, clamped SwiGLU, noaux router,
// LayerNorm, indexer pool/score/pick and the absorbed MLA) and the tiled decode GEMV wrappers
// GLM loads (the fused-parts BF16 one, the block-scaled FP8 one, the routed-expert one and the L2
// prefetch) live in kernels/decode_sm121.cu, and its own cubin.
//
// Attribution:
//   - Model architecture (Qwen4ExpForConditionalGeneration: hybrid 3:1 Gated DeltaNet linear
//     attention + Qwen Sparse Attention with 4-token block-compressed indexer, 4-stream gated
//     hyper-connections, 512-expert top-10 MoE + sigmoid-gated shared expert, and Layer-2 16-head
//     bigram/trigram Per-Layer Embedding with dilated depthwise conv) originates from
//     Qwen/Qwen3.8-Flash-Next by the Qwen team at Alibaba Cloud and the vLLM reference
//     implementation (https://github.com/vllm-project/vllm, Apache-2.0).
//   - NVFP4 W4A4 block-scaled quantization layout (packed E2M1 nibbles, per-16-column FP8 E4M3
//     block scales, FP32 weight_scale_2, and 128-shard FP8 E4M3 PLE table) originates from
//     nvidia/Qwen3.8-Flash-Next-NVFP4 (NVIDIA TensorRT ModelOpt 0.46).
//   - Kimi Delta Attention's per-channel decay (token_kda_decay and token_gdn_recur's channel form)
//     is the method of Kimi Team et al., "Kimi Linear: An Expressive, Efficient Attention
//     Architecture" (arXiv:2510.26692), as Z.ai's GLM-5.3-Flash release (MIT License) uses it.
//   - The block-scaled FP8 form of the tiled GEMV (E4M3 weights with one f32 weight_scale_inv a
//     128 x 128 block, activations quantised per 128 columns) reads the format of Z.ai's
//     GLM-5.3-Flash release (MIT License), the one Hugging Face Transformers' fine-grained FP8
//     integration reads (Apache-2.0); no source is copied. Its wrappers (the fused-parts BF16,
//     block-scaled FP8 and routed-expert entries) and the decode/token kernels (mHC mixers, the
//     indexer and the absorbed MLA) are in
//     kernels/decode_sm121.cu, which carries its own inline copy of the tiled body; this file
//     keeps the copy Qwen instantiates for token_gemv_tiled_bf16 and token_gemv_tiled_e4m3. The
//     mixers are mHC (Xie et al., arXiv:2512.24880) and the indexer is DeepSeek Sparse
//     Attention's (DeepSeek-V3.2, arXiv:2512.02556) with GLM-5.3-Flash's k-pool.
//   - SM120/SM121 (DGX Spark GB10) kernel design and local-inference execution patterns draw on
//     prior art from b12x (https://github.com/local-inference-lab/b12x,
//     flashinfer/experimental/b12x, Apache-2.0; Luke Alonso @lukealonso, @original-el8, and
//     contributors) and NVIDIA Flare (https://github.com/NVIDIA/flare-local-inference, Apache-2.0).
//     See the root NOTICE file for full provenance details.
//
// The arithmetic mirrors src/forward.rs, which is the host reference oracle. Each kernel is named
// token_* and is loaded by name from the cubin, so a missing symbol is a load error rather than a
// silent wrong launch.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

// The E4M3 / E2M1 decoders, from the workspace's shared header (see
// kernels/quant_decode_sm121.cuh).
#include "prefetch_sm121.cuh"
#include "quant_decode_sm121.cuh"
// Every token kernel opens with OPT_PDL_ENTRY: the host launches them with programmatic stream
// serialization, so the next kernel's launch overlaps this one's run and stream order holds.
#include "opt_pdl_sm121.cuh"
#include "token_common_sm121.cuh"
#include "shared_swiglu_sm121.cuh"
#include "token_gemv_sm121.cuh"

#define TOKEN_BLOCK 256

// Static shared-memory and register-tiling bounds.
//
// The driver launch path in sparkflash-kernels passes a dynamic shared-memory size of zero, so
// every shared buffer is a fixed array sized for the largest geometry this pack can serve, with a
// guard that makes an oversized request a no-op rather than a corruption. The host side checks the
// same bounds and refuses first.
#define TOKEN_MAX_LOWRANK 1024
// The widest linear-attention head output token_gdn_recur holds (linear_value_head_dim). It is
// not the MoE intermediate: the routed experts staged their width dynamically and carry no cap
// here. The served value head is 128, so 1024 is a superset of every geometry the scan takes;
// a wider head would be a scan geometry, not a router/expert bound.
#define TOKEN_MAX_INTERMEDIATE 1024
#define TOKEN_MAX_SELECTED 2304
#define TOKEN_MAX_TOPK 64

// The decoders are the shared header's; these aliases keep the kernel bodies readable.
#define token_e4m3 spark_fp8_e4m3_decode
#define token_e2m1 spark_fp4_e2m1_decode


// token_dot_pair, token_dot_word and token_dot_chunk are the shared header's (token_gemv_sm121.cuh), so
// the packed walks there repeat them word for word.

// One warp's partial dot product of a BF16 row against an f32 vector; reduce with token_warp_sum.
__device__ __forceinline__ float token_row_dot_bf16(const __nv_bfloat16* __restrict__ row,
                                                  const float* __restrict__ x, int columns,
                                                  int lane) {
    float total = 0.0f;
    if ((columns & 7) == 0 && ((reinterpret_cast<unsigned long long>(row) & 15u) == 0) &&
        ((reinterpret_cast<unsigned long long>(x) & 15u) == 0)) {
        const int chunks = columns >> 3;
        int chunk = lane;
        for (; chunk + 96 < chunks; chunk += 128) {
            const uint4 a = token_ldg(reinterpret_cast<const uint4*>(row + chunk * 8));
            const uint4 b = token_ldg(reinterpret_cast<const uint4*>(row + (chunk + 32) * 8));
            const uint4 c = token_ldg(reinterpret_cast<const uint4*>(row + (chunk + 64) * 8));
            const uint4 d = token_ldg(reinterpret_cast<const uint4*>(row + (chunk + 96) * 8));
            total += token_dot_chunk(a, x, chunk * 8) + token_dot_chunk(b, x, (chunk + 32) * 8) +
                     token_dot_chunk(c, x, (chunk + 64) * 8) +
                     token_dot_chunk(d, x, (chunk + 96) * 8);
        }
        if (chunk + 32 < chunks) {
            const uint4 a = token_ldg(reinterpret_cast<const uint4*>(row + chunk * 8));
            const uint4 b = token_ldg(reinterpret_cast<const uint4*>(row + (chunk + 32) * 8));
            total += token_dot_chunk(a, x, chunk * 8);
            total += token_dot_chunk(b, x, (chunk + 32) * 8);
            chunk += 64;
        }
        for (; chunk < chunks; chunk += 32) {
            const uint4 value = token_ldg(reinterpret_cast<const uint4*>(row + chunk * 8));
            total += token_dot_chunk(value, x, chunk * 8);
        }
        return total;
    }
#pragma unroll 1
    for (int column = lane; column < columns; column += 32) {
        total += __bfloat162float(row[column]) * x[column];
    }
    return total;
}

// Batched BF16 row dot over R weight rows of one warp: reads each weight chunk once and each
// activation chunk once for all R rows, accumulating across batch token rows in registers
// (batch <= TOKEN_MAX_BATCH).
//
// Each (row, token) sum is grouped exactly as token_row_dot_bf16 groups it - four chunks added
// together before they meet the total, then a pair, then one at a time - so a row of a batch is
// bit-identical to the same row alone, and to the same row in a warp of any other R. A
// speculative verify has to compute as the one-token steps it stands in for, and a different
// association moved its logits by ~1e-6, enough to flip a near-tie and make greedy output depend
// on whether a drafter ran. A row the 16-byte walk cannot read takes the one-row column walk, as
// it would alone.
template <int R>
__device__ __forceinline__ void token_rows_dot_bf16_batch(const __nv_bfloat16* const* rows,
                                                        const float* __restrict__ x,
                                                        int columns, int lane, int batch,
                                                        float (*totals)[TOKEN_MAX_BATCH]) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
            totals[r][t] = 0.0f;
        }
    }
    bool vector = (columns & 7) == 0 && ((reinterpret_cast<unsigned long long>(x) & 15u) == 0);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        vector = vector && ((reinterpret_cast<unsigned long long>(rows[r]) & 15u) == 0);
    }
    if (vector) {
        const int chunks = columns >> 3;
        int chunk = lane;
        for (; chunk + 96 < chunks; chunk += 128) {
            uint4 a[R], b[R], c[R], d[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                a[r] = token_ldg(reinterpret_cast<const uint4*>(rows[r] + chunk * 8));
                b[r] = token_ldg(reinterpret_cast<const uint4*>(rows[r] + (chunk + 32) * 8));
                c[r] = token_ldg(reinterpret_cast<const uint4*>(rows[r] + (chunk + 64) * 8));
                d[r] = token_ldg(reinterpret_cast<const uint4*>(rows[r] + (chunk + 96) * 8));
            }
#pragma unroll
            for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
                if (t < batch) {
                    const float* xt = x + (unsigned long long)t * columns;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        totals[r][t] += token_dot_chunk(a[r], xt, chunk * 8) +
                                        token_dot_chunk(b[r], xt, (chunk + 32) * 8) +
                                        token_dot_chunk(c[r], xt, (chunk + 64) * 8) +
                                        token_dot_chunk(d[r], xt, (chunk + 96) * 8);
                    }
                }
            }
        }
        if (chunk + 32 < chunks) {
            uint4 a[R], b[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                a[r] = token_ldg(reinterpret_cast<const uint4*>(rows[r] + chunk * 8));
                b[r] = token_ldg(reinterpret_cast<const uint4*>(rows[r] + (chunk + 32) * 8));
            }
#pragma unroll
            for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
                if (t < batch) {
                    const float* xt = x + (unsigned long long)t * columns;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        totals[r][t] += token_dot_chunk(a[r], xt, chunk * 8);
                        totals[r][t] += token_dot_chunk(b[r], xt, (chunk + 32) * 8);
                    }
                }
            }
            chunk += 64;
        }
        for (; chunk < chunks; chunk += 32) {
            uint4 value[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                value[r] = token_ldg(reinterpret_cast<const uint4*>(rows[r] + chunk * 8));
            }
#pragma unroll
            for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
                if (t < batch) {
                    const float* xt = x + (unsigned long long)t * columns;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        totals[r][t] += token_dot_chunk(value[r], xt, chunk * 8);
                    }
                }
            }
        }
        return;
    }
    if constexpr (R > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            token_rows_dot_bf16_batch<1>(rows + r, x, columns, lane, batch, totals + r);
        }
    } else {
#pragma unroll 1
        for (int column = lane; column < columns; column += 32) {
            const float w = __bfloat162float(rows[0][column]);
#pragma unroll
            for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
                if (t < batch) {
                    totals[0][t] += w * x[(unsigned long long)t * columns + column];
                }
            }
        }
    }
}

// token_rows_dot_bf16_batch over one row.
__device__ __forceinline__ void token_row_dot_bf16_batch(
    const __nv_bfloat16* __restrict__ row, const float* __restrict__ x, int columns, int lane,
    int batch, float totals[TOKEN_MAX_BATCH]) {
    const __nv_bfloat16* rows[1] = {row};
    token_rows_dot_bf16_batch<1>(rows, x, columns, lane, batch,
                               reinterpret_cast<float (*)[TOKEN_MAX_BATCH]>(totals));
}

// Paired BF16 row dot (gate and up sharing the same input vector x).
__device__ __forceinline__ void token_row_dot_bf16_pair(
    const __nv_bfloat16* __restrict__ g_row, const __nv_bfloat16* __restrict__ u_row,
    const float* __restrict__ x, int columns, int lane, float* g_out, float* u_out) {
    float g_total = 0.0f;
    float u_total = 0.0f;
    if ((columns & 7) == 0 && ((reinterpret_cast<unsigned long long>(g_row) & 15u) == 0) &&
        ((reinterpret_cast<unsigned long long>(u_row) & 15u) == 0) &&
        ((reinterpret_cast<unsigned long long>(x) & 15u) == 0)) {
        const int chunks = columns >> 3;
        int chunk = lane;
        for (; chunk + 96 < chunks; chunk += 128) {
            const uint4 ga = token_ldg(reinterpret_cast<const uint4*>(g_row + chunk * 8));
            const uint4 gb = token_ldg(reinterpret_cast<const uint4*>(g_row + (chunk + 32) * 8));
            const uint4 gc = token_ldg(reinterpret_cast<const uint4*>(g_row + (chunk + 64) * 8));
            const uint4 gd = token_ldg(reinterpret_cast<const uint4*>(g_row + (chunk + 96) * 8));
            const uint4 ua = token_ldg(reinterpret_cast<const uint4*>(u_row + chunk * 8));
            const uint4 ub = token_ldg(reinterpret_cast<const uint4*>(u_row + (chunk + 32) * 8));
            const uint4 uc = token_ldg(reinterpret_cast<const uint4*>(u_row + (chunk + 64) * 8));
            const uint4 ud = token_ldg(reinterpret_cast<const uint4*>(u_row + (chunk + 96) * 8));
            g_total += token_dot_chunk(ga, x, chunk * 8) + token_dot_chunk(gb, x, (chunk + 32) * 8) +
                       token_dot_chunk(gc, x, (chunk + 64) * 8) +
                       token_dot_chunk(gd, x, (chunk + 96) * 8);
            u_total += token_dot_chunk(ua, x, chunk * 8) + token_dot_chunk(ub, x, (chunk + 32) * 8) +
                       token_dot_chunk(uc, x, (chunk + 64) * 8) +
                       token_dot_chunk(ud, x, (chunk + 96) * 8);
        }
        if (chunk + 32 < chunks) {
            const uint4 ga = token_ldg(reinterpret_cast<const uint4*>(g_row + chunk * 8));
            const uint4 gb = token_ldg(reinterpret_cast<const uint4*>(g_row + (chunk + 32) * 8));
            const uint4 ua = token_ldg(reinterpret_cast<const uint4*>(u_row + chunk * 8));
            const uint4 ub = token_ldg(reinterpret_cast<const uint4*>(u_row + (chunk + 32) * 8));
            g_total += token_dot_chunk(ga, x, chunk * 8);
            g_total += token_dot_chunk(gb, x, (chunk + 32) * 8);
            u_total += token_dot_chunk(ua, x, chunk * 8);
            u_total += token_dot_chunk(ub, x, (chunk + 32) * 8);
            chunk += 64;
        }
        for (; chunk < chunks; chunk += 32) {
            const uint4 gv = token_ldg(reinterpret_cast<const uint4*>(g_row + chunk * 8));
            const uint4 uv = token_ldg(reinterpret_cast<const uint4*>(u_row + chunk * 8));
            g_total += token_dot_chunk(gv, x, chunk * 8);
            u_total += token_dot_chunk(uv, x, chunk * 8);
        }
        *g_out = g_total;
        *u_out = u_total;
        return;
    }
    *g_out = token_row_dot_bf16(g_row, x, columns, lane);
    *u_out = token_row_dot_bf16(u_row, x, columns, lane);
}

// Block argmax over (value, index) pairs, with the same tie-break as the host sort.


// Widen one token's BF16 embedding row and replicate it across width = hc * hidden. With a token
// array, grid row y widens tokens[y] into out + y * width instead, so a token the device picked
// is embedded without the host reading it.
extern "C" __global__ void token_embed(const __nv_bfloat16* __restrict__ table,
                                     float* __restrict__ out, int token, int hidden, int width,
                                     const int* __restrict__ tokens) {
    OPT_PDL_ENTRY();
    if (tokens != nullptr) {
        token = tokens[blockIdx.y];
        out += (unsigned long long)blockIdx.y * width;
    }
    const __nv_bfloat16* row = table + (unsigned long long)token * hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        out[index] = __bfloat162float(row[index % hidden]);
    }
}

// Row blockIdx.x's greatest logit's index into tokens[blockIdx.x], over logits a tensor-parallel
// gather leaves as [world][rows][local] (index rank * local + j). It is the host argmax's answer:
// the lower index on a tie, a NaN never greater, and index 0 when the row's first logit is a NaN.
extern "C" __global__ void token_argmax_slices(const float* __restrict__ logits,
                                             int* __restrict__ tokens, int world, int rows,
                                             int local) {
    OPT_PDL_ENTRY();
    __shared__ float shared_value[32];
    __shared__ int shared_index[32];
    const int row = blockIdx.x;
    float value = -INFINITY;
    int index = 0x7FFFFFFF;
    for (int rank = 0; rank < world; ++rank) {
        const float* slice = logits + ((unsigned long long)rank * rows + row) * local;
#pragma unroll 4
        for (int j = threadIdx.x; j < local; j += blockDim.x) {
            token_take_better(slice[j], rank * local + j, &value, &index);
        }
    }
    token_block_best(&value, &index, shared_value, shared_index);
    if (threadIdx.x == 0) {
        tokens[row] = isnan(logits[(unsigned long long)row * local]) ? 0 : index;
    }
}

// token_argmax_slices, and the pick's softmax probability into probs[blockIdx.x]: 1 / sum_j
// e^(logit_j - best), NaN logits left out. The token is the one token_argmax_slices writes, so a
// draft that reports how sure it is drafts the same tokens. A row whose best is not finite (all
// NaN, or an infinity) reports 0, which a depth policy reads as no confidence.
extern "C" __global__ void token_argmax_prob_slices(const float* __restrict__ logits,
                                                  int* __restrict__ tokens,
                                                  float* __restrict__ probs, int world, int rows,
                                                  int local) {
    OPT_PDL_ENTRY();
    __shared__ float shared_value[32];
    __shared__ int shared_index[32];
    __shared__ float scratch[1024];
    const int row = blockIdx.x;
    float value = -INFINITY;
    int index = 0x7FFFFFFF;
    for (int rank = 0; rank < world; ++rank) {
        const float* slice = logits + ((unsigned long long)rank * rows + row) * local;
#pragma unroll 4
        for (int j = threadIdx.x; j < local; j += blockDim.x) {
            token_take_better(slice[j], rank * local + j, &value, &index);
        }
    }
    token_block_best(&value, &index, shared_value, shared_index);
    float total = 0.0f;
    if (isfinite(value)) {
        for (int rank = 0; rank < world; ++rank) {
            const float* slice = logits + ((unsigned long long)rank * rows + row) * local;
#pragma unroll 4
            for (int j = threadIdx.x; j < local; j += blockDim.x) {
                const float logit = slice[j];
                total += isnan(logit) ? 0.0f : __expf(logit - value);
            }
        }
    }
    total = token_block_sum(total, scratch);
    if (threadIdx.x == 0) {
        tokens[row] = isnan(logits[(unsigned long long)row * local]) ? 0 : index;
        probs[row] = (isfinite(value) && total > 0.0f) ? 1.0f / total : 0.0f;
    }
}

// y = W x, with W in BF16 [rows, columns] and x/y in f32 ([batch, columns] -> [batch, rows]).
//
// The grid's y dimension carries independent groups of `batch` tokens: group blockIdx.y reads
// the activations at token blockIdx.y * batch and writes the outputs there, and nothing else
// about the walk changes, so every (row, token) sum is the one a launch of that group alone
// computes. A one-group launch (gridDim.y = 1, every caller before this) is unchanged. It is how
// a chunk of thousands of tokens runs a projection too narrow for the tensor-core tile (a dozen
// output rows) as one launch instead of a launch per eight tokens on one or two blocks.
extern "C" __global__ void token_gemv_bf16(const __nv_bfloat16* __restrict__ w,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int rows, int columns, int batch) {
    OPT_PDL_ENTRY();
    const unsigned long long group = (unsigned long long)blockIdx.y * (batch > 1 ? batch : 1);
    x += group * columns;
    y += group * rows;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int stride = gridDim.x * warps;
    if (batch <= 1) {
        for (int row = blockIdx.x * warps + warp; row < rows; row += stride) {
            float total =
                token_row_dot_bf16(w + (unsigned long long)row * columns, x, columns, lane);
            total = token_warp_sum(total);
            if (lane == 0) {
                y[row] = total;
            }
        }
        return;
    }
    if (batch > TOKEN_MAX_BATCH) {
        return;
    }
    // Two rows a warp: each activation load feeds both rows, which halves the L1 reads a weight
    // byte costs once several tokens share the pass (eight tokens' activations are sixteen times
    // the weight bytes). A block covers sixteen rows, so the grid's upper half has none.
    for (int row = (blockIdx.x * warps + warp) * 2; row < rows; row += stride * 2) {
        const bool second = row + 1 < rows;
        const __nv_bfloat16* pair[2] = {
            w + (unsigned long long)row * columns,
            w + (unsigned long long)(second ? row + 1 : row) * columns};
        float totals[2][TOKEN_MAX_BATCH];
        token_rows_dot_bf16_batch<2>(pair, x, columns, lane, batch, totals);
#pragma unroll
        for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
            if (t < batch) {
                const float first_sum = token_warp_sum(totals[0][t]);
                const float second_sum = token_warp_sum(totals[1][t]);
                if (lane == 0) {
                    y[(unsigned long long)t * rows + row] = first_sum;
                    if (second) {
                        y[(unsigned long long)t * rows + row + 1] = second_sum;
                    }
                }
            }
        }
    }
}

// Where token_gemv4_bf16's row `global_row` of the four matrices stacked lands: its weight row,
// its output, its row there and that output's row count.
__device__ __forceinline__ void token_gemv4_locate(
    int global_row, const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2, const __nv_bfloat16* __restrict__ w3, float* y0,
    float* y1, float* y2, float* y3, int r0, int r1, int r2, int r3, int columns,
    const __nv_bfloat16** w_row, float** out, int* local_row, int* out_rows) {
    const int r01 = r0 + r1;
    const int r012 = r01 + r2;
    if (global_row < r0) {
        *local_row = global_row;
        *out_rows = r0;
        *w_row = w0 + (unsigned long long)*local_row * columns;
        *out = y0;
    } else if (global_row < r01) {
        *local_row = global_row - r0;
        *out_rows = r1;
        *w_row = w1 + (unsigned long long)*local_row * columns;
        *out = y1;
    } else if (global_row < r012) {
        *local_row = global_row - r01;
        *out_rows = r2;
        *w_row = w2 + (unsigned long long)*local_row * columns;
        *out = y2;
    } else {
        *local_row = global_row - r012;
        *out_rows = r3;
        *w_row = w3 + (unsigned long long)*local_row * columns;
        *out = y3;
    }
}

// Fused four-output BF16 projection sharing the same input x ([batch, columns]):
//   - Linear layers: (in_qkv, in_z, in_b, in_a)
//   - Sparse layers: (q_proj, k_proj, v_proj, index_qk)
// A batch takes two rows a warp, as token_gemv_bf16 does; the two may sit in different matrices.
extern "C" __global__ void token_gemv4_bf16(
    const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2, const __nv_bfloat16* __restrict__ w3,
    const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3, int r0, int r1, int r2, int r3, int columns,
    int batch) {
    OPT_PDL_ENTRY();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int stride = gridDim.x * warps;
    const int total_rows = r0 + r1 + r2 + r3;
    if (batch <= 1) {
        for (int global_row = blockIdx.x * warps + warp; global_row < total_rows;
             global_row += stride) {
            const __nv_bfloat16* w_row;
            float* out;
            int local_row;
            int out_rows;
            token_gemv4_locate(global_row, w0, w1, w2, w3, y0, y1, y2, y3, r0, r1, r2, r3, columns,
                             &w_row, &out, &local_row, &out_rows);
            float total = token_row_dot_bf16(w_row, x, columns, lane);
            total = token_warp_sum(total);
            if (lane == 0) {
                out[local_row] = total;
            }
        }
        return;
    }
    if (batch > TOKEN_MAX_BATCH) {
        return;
    }
    for (int global_row = (blockIdx.x * warps + warp) * 2; global_row < total_rows;
         global_row += stride * 2) {
        const bool second = global_row + 1 < total_rows;
        const __nv_bfloat16* pair[2];
        float* out[2];
        int local_row[2];
        int out_rows[2];
        token_gemv4_locate(global_row, w0, w1, w2, w3, y0, y1, y2, y3, r0, r1, r2, r3, columns,
                         &pair[0], &out[0], &local_row[0], &out_rows[0]);
        token_gemv4_locate(second ? global_row + 1 : global_row, w0, w1, w2, w3, y0, y1, y2, y3, r0,
                         r1, r2, r3, columns, &pair[1], &out[1], &local_row[1], &out_rows[1]);
        float totals[2][TOKEN_MAX_BATCH];
        token_rows_dot_bf16_batch<2>(pair, x, columns, lane, batch, totals);
#pragma unroll
        for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
            if (t < batch) {
                const float first_sum = token_warp_sum(totals[0][t]);
                const float second_sum = token_warp_sum(totals[1][t]);
                if (lane == 0) {
                    out[0][(unsigned long long)t * out_rows[0] + local_row[0]] = first_sum;
                    if (second) {
                        out[1][(unsigned long long)t * out_rows[1] + local_row[1]] = second_sum;
                    }
                }
            }
        }
    }
}

// The packed BF16 form (kernels/bf16_packed_sm121.cuh): its walks repeat token_dot_chunk's sums
// above, so it is included after them.
#include "bf16_packed_sm121.cuh"
// The direct-RDMA exchange's stage and collect kernels, which every TP group's doorbell leg
// (sparkflash_ops::doorbell) loads from this image.
#include "opt_exchange_sm121.cuh"

// One half of a batch's tokens: the first ceil(batch / 2), or the rest. A batched packed walk
// takes a pair of rows against one half, so it holds TOKEN_HALF_BATCH sums a row.
#define TOKEN_HALF_BATCH ((TOKEN_MAX_BATCH + 1) / 2)
struct TokenBatchHalf {
    int first;
    int count;
};
__device__ __forceinline__ TokenBatchHalf token_batch_half(int batch, int which) {
    const int lower = (batch + 1) / 2;
    return which == 0 ? TokenBatchHalf{0, lower} : TokenBatchHalf{lower, batch - lower};
}

// token_gemv_bf16 over a packed matrix: the same rows a warp, the same groups along the grid's y,
// the same sums over the same words, from the packed bytes. Columns are a multiple of 256 and x
// is 16-byte aligned (the host refuses anything else: there is no column walk to fall back on).
extern "C" __global__ void token_gemv_packed(const unsigned char* __restrict__ w,
                                           const unsigned int* __restrict__ offsets,
                                           const unsigned int* __restrict__ entries,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int rows, int columns, int batch,
                                           unsigned long long row_bytes) {
    OPT_PDL_ENTRY();
    const unsigned long long group = (unsigned long long)blockIdx.y * (batch > 1 ? batch : 1);
    x += group * columns;
    y += group * rows;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int stride = gridDim.x * warps;
    if (batch <= 1) {
        for (int row = blockIdx.x * warps + warp; row < rows; row += stride) {
            const TokenPackedRow packed = token_packed_row(w, offsets, entries, row, columns, row_bytes);
            float total = token_packed_row_dot(packed, x, columns, lane);
            total = token_warp_sum(total);
            if (lane == 0) {
                y[row] = total;
            }
        }
        return;
    }
    if (batch > TOKEN_MAX_BATCH) {
        return;
    }
    // A work item is a pair of rows and one half of the tokens, so the grid's one warp a row
    // all work, each with half the sums in flight. The weights' second read is the first's
    // block's, from L1; a (row, token) sum is the same walk either way.
    for (int item = blockIdx.x * warps + warp; item < ((rows + 1) / 2) * 2; item += stride) {
        const int row = (item >> 1) * 2;
        const TokenBatchHalf half = token_batch_half(batch, item & 1);
        const bool second = row + 1 < rows;
        const TokenPackedRow pair[2] = {
            token_packed_row(w, offsets, entries, row, columns, row_bytes),
            token_packed_row(w, offsets, entries, second ? row + 1 : row, columns, row_bytes)};
        float totals[2][TOKEN_HALF_BATCH];
        const float* __restrict__ xh = x + (unsigned long long)half.first * columns;
        token_packed_rows_dot_batch<2, TOKEN_HALF_BATCH>(pair, xh, columns, lane, half.count, totals);
#pragma unroll
        for (int t = 0; t < TOKEN_HALF_BATCH; ++t) {
            if (t < half.count) {
                const float first_sum = token_warp_sum(totals[0][t]);
                const float second_sum = token_warp_sum(totals[1][t]);
                const unsigned long long token = (unsigned long long)(half.first + t);
                if (lane == 0) {
                    y[token * rows + row] = first_sum;
                    if (second) {
                        y[token * rows + row + 1] = second_sum;
                    }
                }
            }
        }
    }
}

// Where token_gemv4_packed's row `global_row` of the four matrices stacked lands, as
// token_gemv4_locate places it: its packed row, its output, its row there and that output's rows.
__device__ __forceinline__ void token_gemv4_packed_locate(
    int global_row, const unsigned char* const (&w)[4], const unsigned int* const (&offsets)[4],
    const unsigned int* const (&entries)[4], float* const (&y)[4], const int (&r)[4], int columns,
    unsigned long long row_bytes, TokenPackedRow* row, float** out, int* local_row,
    int* out_rows) {
    // Constant indices in every branch, so the four-pointer arrays stay in registers.
    const int r01 = r[0] + r[1];
    const int r012 = r01 + r[2];
    if (global_row < r[0]) {
        *local_row = global_row;
        *out_rows = r[0];
        *out = y[0];
        *row = token_packed_row(w[0], offsets[0], entries[0], *local_row, columns, row_bytes);
    } else if (global_row < r01) {
        *local_row = global_row - r[0];
        *out_rows = r[1];
        *out = y[1];
        *row = token_packed_row(w[1], offsets[1], entries[1], *local_row, columns, row_bytes);
    } else if (global_row < r012) {
        *local_row = global_row - r01;
        *out_rows = r[2];
        *out = y[2];
        *row = token_packed_row(w[2], offsets[2], entries[2], *local_row, columns, row_bytes);
    } else {
        *local_row = global_row - r012;
        *out_rows = r[3];
        *out = y[3];
        *row = token_packed_row(w[3], offsets[3], entries[3], *local_row, columns, row_bytes);
    }
}

// token_gemv4_bf16 over four packed matrices that read the same x: each row's sum is the one
// token_gemv_packed (and so token_gemv_bf16) gives it.
extern "C" __global__ void token_gemv4_packed(
    const unsigned char* __restrict__ w0, const unsigned char* __restrict__ w1,
    const unsigned char* __restrict__ w2, const unsigned char* __restrict__ w3,
    const unsigned int* __restrict__ o0, const unsigned int* __restrict__ o1,
    const unsigned int* __restrict__ o2, const unsigned int* __restrict__ o3,
    const unsigned int* __restrict__ e0, const unsigned int* __restrict__ e1,
    const unsigned int* __restrict__ e2, const unsigned int* __restrict__ e3,
    const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3, int r0, int r1, int r2, int r3, int columns,
    int batch, unsigned long long row_bytes) {
    OPT_PDL_ENTRY();
    const unsigned char* const w[4] = {w0, w1, w2, w3};
    const unsigned int* const offsets[4] = {o0, o1, o2, o3};
    const unsigned int* const entries[4] = {e0, e1, e2, e3};
    float* const y[4] = {y0, y1, y2, y3};
    const int r[4] = {r0, r1, r2, r3};
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int stride = gridDim.x * warps;
    const int total_rows = r0 + r1 + r2 + r3;
    if (batch <= 1) {
        for (int global_row = blockIdx.x * warps + warp; global_row < total_rows;
             global_row += stride) {
            TokenPackedRow row;
            float* out;
            int local_row;
            int out_rows;
            token_gemv4_packed_locate(global_row, w, offsets, entries, y, r, columns, row_bytes,
                                    &row, &out, &local_row, &out_rows);
            float total = token_packed_row_dot(row, x, columns, lane);
            total = token_warp_sum(total);
            if (lane == 0) {
                out[local_row] = total;
            }
        }
        return;
    }
    if (batch > TOKEN_MAX_BATCH) {
        return;
    }
    // Work items as in token_gemv_packed: a pair of rows and one half of the tokens.
    for (int item = blockIdx.x * warps + warp; item < ((total_rows + 1) / 2) * 2;
         item += stride) {
        const int global_row = (item >> 1) * 2;
        const TokenBatchHalf half = token_batch_half(batch, item & 1);
        const bool second = global_row + 1 < total_rows;
        TokenPackedRow pair[2];
        float* out[2];
        int local_row[2];
        int out_rows[2];
        token_gemv4_packed_locate(global_row, w, offsets, entries, y, r, columns, row_bytes,
                                &pair[0], &out[0], &local_row[0], &out_rows[0]);
        token_gemv4_packed_locate(second ? global_row + 1 : global_row, w, offsets, entries, y, r,
                                columns, row_bytes, &pair[1], &out[1], &local_row[1],
                                &out_rows[1]);
        float totals[2][TOKEN_HALF_BATCH];
        const float* __restrict__ xh = x + (unsigned long long)half.first * columns;
        token_packed_rows_dot_batch<2, TOKEN_HALF_BATCH>(pair, xh, columns, lane, half.count, totals);
#pragma unroll
        for (int t = 0; t < TOKEN_HALF_BATCH; ++t) {
            if (t < half.count) {
                const float first_sum = token_warp_sum(totals[0][t]);
                const float second_sum = token_warp_sum(totals[1][t]);
                const unsigned long long token = (unsigned long long)(half.first + t);
                if (lane == 0) {
                    out[0][token * out_rows[0] + local_row[0]] = first_sum;
                    if (second) {
                        out[1][token * out_rows[1] + local_row[1]] = second_sum;
                    }
                }
            }
        }
    }
}

// Packs `rows` BF16 rows (columns a multiple of 256) a warp a row. With `packed` null it only
// counts: counts[row] = the row's escapes. Otherwise it writes the packed rows `row_bytes` apart
// and each row's escapes from entries[offsets[row]] on, in walk order. Offsets and counts are the
// caller's for these rows (it offsets the pointers to a group's first row). `tiled` nonzero
// writes the tiled layout (bf16_packed_sm121.cuh), else the row walk's.
extern "C" __global__ void token_pack_bf16(const unsigned short* __restrict__ source,
                                         unsigned char* __restrict__ packed,
                                         const unsigned int* __restrict__ offsets,
                                         unsigned int* __restrict__ entries,
                                         unsigned int* __restrict__ counts, int rows, int columns,
                                         unsigned long long row_bytes, int tiled) {
    OPT_PDL_ENTRY();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int chunks = columns >> 3;
    for (int row = blockIdx.x * warps + warp; row < rows; row += gridDim.x * warps) {
        const unsigned short* src = source + (unsigned long long)row * columns;
        unsigned char* a = packed != nullptr ? packed + (unsigned long long)row * row_bytes : nullptr;
        unsigned char* b = a != nullptr ? a + columns : nullptr;
        unsigned char* c = b != nullptr ? b + columns / 2 : nullptr;
        unsigned int written = packed != nullptr ? offsets[row] : 0u;
        unsigned int escapes = 0;
        int chunk = lane;
        int step = 0;
        unsigned long long a_off = 0;
        while (chunk < chunks) {
            const int n = chunk + 96 < chunks ? 4 : (chunk + 32 < chunks ? 2 : 1);
            unsigned short words[32];
            unsigned int top = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < n) {
                    const uint4 value =
                        *reinterpret_cast<const uint4*>(src + (chunk + 32 * j) * 8);
                    const unsigned int parts[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const unsigned short word =
                            (unsigned short)((k & 1) ? parts[k >> 1] >> 16 : parts[k >> 1] & 0xFFFFu);
                        words[j * 8 + k] = word;
                        top = max(top, (unsigned int)(word >> 7) & 0xFFu);
                    }
                }
            }
            unsigned int mine = 0;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                if (i < n * 8 && top - ((words[i] >> 7) & 0xFFu) >= TOKEN_PACKED_ESCAPE) {
                    ++mine;
                }
            }
            // Each lane's escapes go after the lower lanes' at this step, so the list is in walk
            // order whatever the warp's timing.
            unsigned int before = mine;
#pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                const unsigned int up = __shfl_up_sync(0xFFFFFFFFu, before, delta);
                if (lane >= delta) {
                    before += up;
                }
            }
            const unsigned int step_total = __shfl_sync(0xFFFFFFFFu, before, 31);
            before -= mine;
            if (a != nullptr) {
                unsigned int at = written + before;
                // Chunk j of the lane's: at 8 j + its lane's 8 n in the row walk's layout, at
                // 256 j + 8 lane in the tiled one (plane B at half of each).
                unsigned char* a_lane = a + a_off + (unsigned long long)lane * (tiled ? 8 : n * 8);
                unsigned char* b_lane =
                    b + a_off / 2 + (unsigned long long)lane * (tiled ? 4 : n * 4);
                const int a_step = tiled ? 256 : 8;
                const int b_step = tiled ? 128 : 4;
                for (int j = 0; j < n; ++j) {
                    unsigned int nib = 0;
                    for (int k = 0; k < 8; ++k) {
                        const unsigned short word = words[j * 8 + k];
                        unsigned int off = top - ((word >> 7) & 0xFFu);
                        if (off >= TOKEN_PACKED_ESCAPE) {
                            off = TOKEN_PACKED_ESCAPE;
                            const unsigned int column = (unsigned int)((chunk + 32 * j) * 8 + k);
                            entries[at++] = (column << 16) | word;
                        }
                        a_lane[j * a_step + k] =
                            (unsigned char)(((word >> 8) & 0x80u) | (word & 0x7Fu));
                        nib |= off << ((k & 3) * 8 + (k >> 2) * 4);
                    }
                    *reinterpret_cast<unsigned int*>(b_lane + j * b_step) = nib;
                }
                c[step * 32 + lane] = (unsigned char)top;
            }
            written += step_total;
            escapes += step_total;
            a_off += 32ull * n * 8;
            chunk += 32 * n;
            ++step;
        }
        if (a != nullptr) {
            const int used = columns + columns / 2 + 32 * step;
            for (int p = used + lane; p < (int)row_bytes; p += 32) {
                a[p] = 0;
            }
        } else if (lane == 0) {
            counts[row] = escapes;
        }
    }
}

// Rebuilds `rows` packed rows a warp a row: into `out` as BF16 when it is not null, and against
// `expected` when that is not null, adding the differing words to *differ. Offsets are the
// caller's for these rows; `tiled` names the layout, as token_pack_bf16's does.
extern "C" __global__ void token_unpack_bf16(const unsigned char* __restrict__ packed,
                                           const unsigned int* __restrict__ offsets,
                                           const unsigned int* __restrict__ entries,
                                           unsigned short* __restrict__ out,
                                           const unsigned short* __restrict__ expected,
                                           unsigned int* __restrict__ differ, int rows,
                                           int columns, unsigned long long row_bytes, int tiled) {
    OPT_PDL_ENTRY();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + warp; row < rows; row += gridDim.x * warps) {
        const TokenPackedRow rows_of[1] = {
            token_packed_row(packed, offsets, entries, row, columns, row_bytes)};
        TokenPackedWords words{
            out != nullptr
                ? reinterpret_cast<uint4*>(out + (unsigned long long)row * columns)
                : nullptr,
            expected != nullptr
                ? reinterpret_cast<const uint4*>(expected + (unsigned long long)row * columns)
                : nullptr,
            0u};
        if (tiled) {
            token_packed_walk<1, TokenPackedWords, true>(rows_of, columns, lane, words);
        } else {
            token_packed_walk<1>(rows_of, columns, lane, words);
        }
        if (words.differ != 0) {
            atomicAdd(differ, words.differ);
        }
    }
}

// `scales`, when there are any, holds one factor a row for the finished sum.
struct TokenTgStore {
    float* y;
    const float* scales;
    int rows;
    int batch;
    __device__ void operator()(int tile, int warp, int r, int t, float sum) const {
        const int row = tile * TOKEN_TG_TILE + warp * TOKEN_TG_ROWS + r;
        if (t < batch && row < rows) {
            y[(unsigned long long)t * rows + row] = scales != nullptr ? sum * scales[row] : sum;
        }
    }
};

// y = W x through the tiled body: grid (ceil(rows / 32), splits), TOKEN_TG_THREADS threads.
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_gemv_tiled_bf16(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
                        float* __restrict__ y, int rows, int columns, int batch,
                        float* __restrict__ partials, unsigned int* __restrict__ counters) {
    OPT_PDL_LAUNCH();
    if (batch > TOKEN_MAX_BATCH) {
        OPT_PDL_WAIT();
        return;
    }
    token_tiled_gemv<TokenTgBf16>(TokenTgRows<__nv_bfloat16>{w, rows, columns},
                              TokenTgStore{y, nullptr, rows, batch}, x, columns, batch, partials,
                              counters);
}

// y = (W x) * scales[row] for an E4M3 W with one f32 scale a row (the drafter's matrices, which
// token_quantize_e4m3_rows writes): grid (ceil(rows / 32), splits), TOKEN_TG_THREADS threads, and
// columns a multiple of 16.
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_gemv_tiled_e4m3(const unsigned char* __restrict__ w, const float* __restrict__ scales,
                        const float* __restrict__ x, float* __restrict__ y, int rows, int columns,
                        int batch, float* __restrict__ partials,
                        unsigned int* __restrict__ counters) {
    OPT_PDL_LAUNCH();
    if (batch > TOKEN_MAX_BATCH) {
        OPT_PDL_WAIT();
        return;
    }
    token_tiled_gemv<TokenTgE4m3>(TokenTgRows<unsigned char>{w, rows, columns},
                              TokenTgStore{y, scales, rows, batch}, x, columns, batch, partials,
                              counters);
}

// y = W x for the Qwen3.5/3.6 FP8 release's dense projections: W is E4M3 with one BF16 inverse
// scale a 128 x 128 tile (weight_scale_inv, [ceil(rows / 128)][columns / 128]), and x stays f32 -
// the W8A16 product of the dequantised weight, as the host oracle and the FP8 experts' token
// kernels compute it, not the checkpoint's dynamic activation scheme. Grid (ceil(rows / 32),
// splits), TOKEN_TG_THREADS threads, columns a multiple of 128 and the operands 16-byte aligned.
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_gemv_tiled_e4m3_tile(const unsigned char* __restrict__ w,
                             const __nv_bfloat16* __restrict__ scales,
                             const float* __restrict__ x, float* __restrict__ y, int rows,
                             int columns, int batch, float* __restrict__ partials,
                             unsigned int* __restrict__ counters) {
    OPT_PDL_LAUNCH();
    if (batch > TOKEN_MAX_BATCH || columns % TOKEN_FP8_BLOCK != 0) {
        OPT_PDL_WAIT();
        return;
    }
    token_tiled_gemv<TokenTgE4m3Block>(
        TokenTgBlockRowsOf<__nv_bfloat16>{{w, rows, columns}, scales, 0},
        TokenTgStore{y, nullptr, rows, batch}, x, columns, batch, partials, counters);
}

// A BF16 [rows, columns] matrix as E4M3 with one f32 scale a row, a warp a row: the scale maps the
// row's largest magnitude to 448, E4M3's largest finite value, and each weight over it rounds to
// the nearest code. A row of zeros takes the scale 1.
extern "C" __global__ void token_quantize_e4m3_rows(const __nv_bfloat16* __restrict__ w,
                                                  unsigned char* __restrict__ out,
                                                  float* __restrict__ scales, int rows,
                                                  int columns) {
    OPT_PDL_ENTRY();
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* source = w + (unsigned long long)row * columns;
    float largest = 0.0f;
    for (int column = lane; column < columns; column += 32) {
        largest = fmaxf(largest, fabsf(__bfloat162float(source[column])));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
    }
    const float scale = largest > 0.0f ? largest / 448.0f : 1.0f;
    if (lane == 0) {
        scales[row] = scale;
    }
    unsigned char* target = out + (unsigned long long)row * columns;
    for (int column = lane; column < columns; column += 32) {
        target[column] =
            __nv_cvt_float_to_fp8(__bfloat162float(source[column]) / scale, __NV_SATFINITE,
                                  __NV_E4M3);
    }
}

// The low-rank rows, then the injection rows when there are any.
struct TokenTgHyperDownRows {
    const __nv_bfloat16* down;
    const __nv_bfloat16* inject;
    int lowrank;
    int rows;
    int width;
    __device__ const __nv_bfloat16* operator()(int tile, int warp, int r) const {
        const int row = tile * TOKEN_TG_TILE + warp * TOKEN_TG_ROWS + r;
        if (row >= rows) {
            return nullptr;
        }
        return row < lowrank ? down + (unsigned long long)row * width
                             : inject + (unsigned long long)(row - lowrank) * width;
    }
};

struct TokenTgHyperDownFinish {
    float* low;
    float* injection;
    int hc;
    int lowrank;
    int rows;
    int batch;
    __device__ void operator()(int tile, int warp, int r, int t, float sum) const {
        const int row = tile * TOKEN_TG_TILE + warp * TOKEN_TG_ROWS + r;
        if (t >= batch) {
            return;
        }
        if (row < lowrank) {
            low[(unsigned long long)t * lowrank + row] = token_silu(sum / (float)hc);
        } else if (row < rows) {
            injection[(unsigned long long)t * hc + (row - lowrank)] =
                2.0f / (1.0f + __expf(-sum / (float)hc));
        }
    }
};

// token_hyper_down through the tiled body: grid (ceil((lowrank [+ hc]) / 32), splits).
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_hyper_down_tiled(const float* __restrict__ normed, const __nv_bfloat16* __restrict__ down,
                         const __nv_bfloat16* __restrict__ inject, float* __restrict__ low,
                         float* __restrict__ injection, int hc, int width, int lowrank, int batch,
                         float* __restrict__ partials, unsigned int* __restrict__ counters) {
    OPT_PDL_LAUNCH();
    if (batch > TOKEN_MAX_BATCH) {
        OPT_PDL_WAIT();
        return;
    }
    const int rows = inject != nullptr ? lowrank + hc : lowrank;
    token_tiled_gemv<TokenTgBf16>(TokenTgHyperDownRows{down, inject, lowrank, rows, width},
                              TokenTgHyperDownFinish{low, injection, hc, lowrank, rows, batch},
                              normed, width, batch, partials, counters);
}

// Warp w of tile c mixes hidden column 8c + w, its four rows the column's four streams.
struct TokenTgHyperUpRows {
    const __nv_bfloat16* up;
    int hidden;
    int lowrank;
    int hc;
    __device__ const __nv_bfloat16* operator()(int tile, int warp, int r) const {
        const int column = tile * TOKEN_TG_WARPS + warp;
        if (column >= hidden || r >= hc) {
            return nullptr;
        }
        return up + (unsigned long long)(r * hidden + column) * lowrank;
    }
};

struct TokenTgHyperUpFinish {
    const float* normed;
    float* mixed;
    int hidden;
    int batch;
    int hc;
    __device__ void operator()(int tile, int warp, int r, int t, float sum) const {
        const int column = tile * TOKEN_TG_WARPS + warp;
        const bool owner = r == 0 && t < batch && column < hidden;
        // Summed from zero a stream at a time, as token_hyper_mix sums the prefill's streams.
        float accumulator = 0.0f;
        for (int stream = 0; stream < hc; ++stream) {
            const float mix = __shfl_sync(0xFFFFFFFFu, sum, stream * 8 + t);
            if (owner) {
                accumulator += (1.0f / (1.0f + __expf(-mix))) *
                               normed[(unsigned long long)t * hc * hidden +
                                      (unsigned long long)stream * hidden + column];
            }
        }
        if (owner) {
            mixed[(unsigned long long)t * hidden + column] = accumulator / (float)hc;
        }
    }
};

// token_hyper_up through the tiled body for four streams: grid (ceil(hidden / 8), 1). The inner
// dimension is the low rank, short enough that it is never split.
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_hyper_up_tiled(const float* __restrict__ normed, const __nv_bfloat16* __restrict__ up,
                       const float* __restrict__ low, float* __restrict__ mixed, int hc,
                       int hidden, int lowrank, int batch) {
    OPT_PDL_LAUNCH();
    if (batch > TOKEN_MAX_BATCH || hc <= 0 || hc > TOKEN_TG_ROWS || gridDim.y != 1) {
        OPT_PDL_WAIT();
        return;
    }
    token_tiled_gemv<TokenTgBf16>(TokenTgHyperUpRows{up, hidden, lowrank, hc},
                              TokenTgHyperUpFinish{normed, mixed, hidden, batch, hc}, low, lowrank,
                              batch, nullptr, nullptr);
}

// y[token][row] = sum over columns of w[row][column] * x[token][column].
//
// The decode GEMV keeps one register accumulator per token, which caps it at TOKEN_MAX_BATCH (8)
// tokens per weight read; a prefill chunk of a hundred tokens would therefore stream the whole
// dense stack a dozen times. This kernel stages the chunk's activations and a 64-row weight tile
// in shared memory and walks the inner dimension once, so a weight byte is read once per chunk
// however many tokens it serves. Each thread owns an 8 x 8 (row, token) tile of the output, which
// is the tile size that balances shared-memory loads against fused multiply-adds.
//
// The K stages are double buffered through cp.async: the copy of the next 32 columns is issued
// into the other shared buffer before the arithmetic on the current 32 begins, so the global read
// latency of a stage overlaps the stage before it. A short or out-of-range 16-byte slot is
// zero-filled by the copy itself (src-size), which is what the synchronous path wrote by hand.
//
// The arithmetic is the GEMV's: bf16 widens to f32 exactly, one f32 product per weight, summed in
// ascending inner-dimension order - which is the host reference's order.
#define QG_THREADS 128
#define QG_ROWS 64
#define QG_KB 32
#define QG_TOKENS 128
// The activation tile is padded by four floats a row. A row stride of exactly 32 words puts every
// row in the same bank, so the sixteen token groups reading column `k` at once serialise into a
// sixteen-way conflict and the tile costs more than the arithmetic it feeds. The padding is four
// words rather than one so a row stays sixteen-byte aligned for cp.async: the bank of row t is
// then 4t mod 32, which splits the sixteen groups over eight banks.
#define QG_XSTRIDE (QG_KB + 4)

__device__ __forceinline__ uint32_t token_smem_addr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

// 16 bytes of global memory into shared, zero-filling the tail when `bytes` is short. `bytes == 0`
// does not read the source at all, which covers rows past the end of the matrix.
__device__ __forceinline__ void token_cp16_stream(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void token_cp16_cached(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void token_cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void token_cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

// Issue the cp.async copy of one K stage into `s_w` / `s_x`.
__device__ __forceinline__ void token_gemm_stage_async(__nv_bfloat16 (*s_w)[QG_KB],
                                                     float (*s_x)[QG_XSTRIDE],
                                                     const __nv_bfloat16* __restrict__ w,
                                                     const float* __restrict__ x, int rows,
                                                     int columns, int batch, int row0, int k0,
                                                     int tx) {
    // The weight tile is (blockDim.x / 2) rows of 32 bf16 = 4 slots of eight per row; the row
    // tile shrinks with the block, so a matrix with few rows can be cut into more blocks.
    for (int index = tx; index < (blockDim.x >> 1) * (QG_KB / 8); index += blockDim.x) {
        const int row = index / (QG_KB / 8);
        const int slot = (index - row * (QG_KB / 8)) * 8;
        const int column = k0 + slot;
        const int global_row = row0 + row;
        const int bytes =
            (global_row < rows) ? 2 * min(8, max(0, columns - column)) : 0;
        const __nv_bfloat16* src = w + (unsigned long long)global_row * columns + column;
        token_cp16_stream(token_smem_addr(&s_w[row][slot]), src, bytes);
    }
    // The activation tile is QG_TOKENS rows of 32 floats = 8 slots of four per row.
    for (int index = tx; index < QG_TOKENS * (QG_KB / 4); index += blockDim.x) {
        const int token = index / (QG_KB / 4);
        const int slot = (index - token * (QG_KB / 4)) * 4;
        const int column = k0 + slot;
        const int bytes = (token < batch) ? 4 * min(4, max(0, columns - column)) : 0;
        const float* src = x + (unsigned long long)token * columns + column;
        token_cp16_cached(token_smem_addr(&s_x[token][slot]), src, bytes);
    }
}

__device__ __forceinline__ void token_gemm_compute(const __nv_bfloat16 (*s_w)[QG_KB],
                                                  const float (*s_x)[QG_XSTRIDE],
                                                  float accumulators[8][8], int row_in_block,
                                                  int token_group) {
    // The thread's eight tokens are strided by one group, not contiguous: sixteen lane groups
    // reading a column at once then land on eight banks instead of one.
    const int token_base = token_group;
    const int token_step = QG_TOKENS / 8;
#pragma unroll
    for (int k = 0; k < QG_KB; ++k) {
        float weight[8];
        float activation[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            weight[i] = __bfloat162float(s_w[row_in_block + i][k]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            activation[j] = s_x[token_base + j * token_step][k];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                accumulators[i][j] += weight[i] * activation[j];
            }
        }
    }
}

// `epilogue` is applied as the tile is written: 1 = silu(v / scale), 2 = sigmoid of v / scale
// scaled to two - the hyper-connection's two nonlinearities - and 0 leaves the dot product.
//
// `segments` splits the inner dimension across blockIdx.y, each block summing its own contiguous
// slice into `partials[segment]`; `token_gemm_reduce` then adds the slices in order and applies the
// epilogue. A narrow matrix leaves only (rows / 8) * (batch / 8) threads of work - 640 for the
// hyper-connection's 320-row down projection, a fortieth of the GPU - and no tile shape fixes
// that without splitting K. With one segment the block writes `y` itself, as before.
//
// blockIdx.z picks one of gridDim.z runs of `batch` tokens laid end to end (a prefill chunk's
// 128-token tiles): its tokens, outputs and partials sit z runs on. A token's sum depends only
// on `columns` and `segments`, so it has the bits its own launch would give it.
extern "C" __global__ void token_gemm_bf16(const __nv_bfloat16* __restrict__ w,
                                          const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int columns, int batch, int epilogue,
                                          float scale, int segments, float* __restrict__ partials) {
    OPT_PDL_ENTRY();
    __shared__ __nv_bfloat16 s_w[2][QG_ROWS][QG_KB];
    __shared__ float s_x[2][QG_TOKENS][QG_XSTRIDE];
    if (columns <= 0 || batch <= 0 || batch > QG_TOKENS) {
        return;
    }
    {
        const unsigned long long run = blockIdx.z;
        x += run * batch * columns;
        y += run * batch * rows;
        if (segments > 1) {
            partials += run * segments * batch * rows;
        }
    }
    const int tx = threadIdx.x;
    const int row_in_block = (tx >> 4) * 8;
    const int token_group = tx & 15;
    const int token_step = QG_TOKENS / 8;
    const int row0 = blockIdx.x * (blockDim.x >> 1);
    // The slice of the inner dimension this block owns, rounded up to a whole K stage.
    const int segment = (segments > 1) ? (int)blockIdx.y : 0;
    int k_begin = 0;
    int k_end = columns;
    if (segments > 1) {
        const int per = ((columns + segments - 1) / segments + QG_KB - 1) / QG_KB * QG_KB;
        k_begin = min(columns, segment * per);
        k_end = min(columns, k_begin + per);
    }
    float accumulators[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            accumulators[i][j] = 0.0f;
        }
    }
    if ((columns & 7) == 0) {
        // A 16-byte slot is aligned in both matrices only when the row stride is: eight bf16 for
        // the weights, four floats for the activations.
        token_gemm_stage_async(s_w[0], s_x[0], w, x, rows, columns, batch, row0, k_begin, tx);
        token_cp_commit();
        int buffer = 0;
        for (int k0 = k_begin; k0 < k_end; k0 += QG_KB) {
            if (k0 + QG_KB < k_end) {
                token_gemm_stage_async(s_w[buffer ^ 1], s_x[buffer ^ 1], w, x, rows, columns, batch,
                                      row0, k0 + QG_KB, tx);
            }
            // Committed even when the prefetch was skipped: the empty group keeps one wait_group
            // depth right for every iteration.
            token_cp_commit();
            // At most the prefetch may still be in flight; the buffer about to be read has landed.
            token_cp_wait<1>();
            __syncthreads();
            token_gemm_compute(s_w[buffer], s_x[buffer], accumulators, row_in_block, token_group);
            // No thread may still be reading this buffer when the next stage copies into it.
            __syncthreads();
            buffer ^= 1;
        }
    } else {
        for (int k0 = k_begin; k0 < k_end; k0 += QG_KB) {
            for (int index = tx; index < (blockDim.x >> 1) * QG_KB; index += blockDim.x) {
                const int row = index / QG_KB;
                const int slot = index - row * QG_KB;
                const int column = k0 + slot;
                const int global_row = row0 + row;
                s_w[0][row][slot] = (global_row < rows && column < columns)
                                        ? w[(unsigned long long)global_row * columns + column]
                                        : __float2bfloat16(0.0f);
            }
            for (int index = tx; index < QG_TOKENS * QG_KB; index += blockDim.x) {
                const int token = index / QG_KB;
                const int slot = index - token * QG_KB;
                const int column = k0 + slot;
                s_x[0][token][slot] = (token < batch && column < columns)
                                          ? x[(unsigned long long)token * columns + column]
                                          : 0.0f;
            }
            __syncthreads();
            token_gemm_compute(s_w[0], s_x[0], accumulators, row_in_block, token_group);
            __syncthreads();
        }
    }
    // A split block writes its raw slice sum; the epilogue belongs to the reduction, which sees
    // the whole inner dimension.
    float* out = (segments > 1)
                     ? partials + (unsigned long long)segment * batch * rows
                     : y;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int global_row = row0 + row_in_block + i;
        if (global_row >= rows) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int token = token_group + j * token_step;
            if (token < batch) {
                float value = accumulators[i][j];
                if (segments == 1) {
                    if (epilogue == 1) {
                        value = token_silu(value / scale);
                    } else if (epilogue == 2) {
                        value = 2.0f / (1.0f + __expf(-value / scale));
                    }
                }
                out[(unsigned long long)token * rows + global_row] = value;
            }
        }
    }
}

// Add a split GEMM's segment sums in order and write the epilogue once. blockIdx.y picks one of
// gridDim.y runs of `count` outputs, each with its own `segments` slices, as token_gemm_bf16's
// blockIdx.z lays them out.
extern "C" __global__ void token_gemm_reduce(const float* __restrict__ partials,
                                            float* __restrict__ y, int count, int segments,
                                            int epilogue, float scale) {
    OPT_PDL_ENTRY();
    partials += (unsigned long long)blockIdx.y * segments * count;
    y += (unsigned long long)blockIdx.y * count;
    for (int index = (int)(blockIdx.x * blockDim.x + threadIdx.x); index < count;
         index += (int)(gridDim.x * blockDim.x)) {
        float value = partials[index];
        for (int segment = 1; segment < segments; ++segment) {
            value += partials[(unsigned long long)segment * count + index];
        }
        if (epilogue == 1) {
            value = token_silu(value / scale);
        } else if (epilogue == 2) {
            value = 2.0f / (1.0f + __expf(-value / scale));
        }
        y[index] = value;
    }
}

// Fused shared-expert gate_proj + up_proj + SwiGLU + shared_expert_gate scalar projection.
extern "C" __global__ void token_shared_gate_up(
    const __nv_bfloat16* __restrict__ gate_w, const __nv_bfloat16* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ shared_gate_w, const float* __restrict__ x,
    float* __restrict__ out_swiglu, float* __restrict__ out_gate, int intermediate, int hidden,
    int batch) {
    OPT_PDL_ENTRY();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + warp;
    if (row > intermediate || batch > TOKEN_MAX_BATCH) {
        return;
    }
    if (row == intermediate) {
        if (batch <= 1) {
            float g = token_row_dot_bf16(shared_gate_w, x, hidden, lane);
            g = token_warp_sum(g);
            if (lane == 0) {
                out_gate[0] = g;
            }
            return;
        }
        float totals[TOKEN_MAX_BATCH];
        token_row_dot_bf16_batch(shared_gate_w, x, hidden, lane, batch, totals);
#pragma unroll
        for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
            if (t < batch) {
                float sum = token_warp_sum(totals[t]);
                if (lane == 0) {
                    out_gate[t] = sum;
                }
            }
        }
        return;
    }
    const __nv_bfloat16* g_row = gate_w + (unsigned long long)row * hidden;
    const __nv_bfloat16* u_row = up_w + (unsigned long long)row * hidden;
    if (batch <= 1) {
        float g, u;
        token_row_dot_bf16_pair(g_row, u_row, x, hidden, lane, &g, &u);
        g = token_warp_sum(g);
        u = token_warp_sum(u);
        if (lane == 0) {
            out_swiglu[row] = token_silu(g) * u;
        }
        return;
    }
    float g_totals[TOKEN_MAX_BATCH];
    float u_totals[TOKEN_MAX_BATCH];
    token_row_dot_bf16_batch(g_row, x, hidden, lane, batch, g_totals);
    token_row_dot_bf16_batch(u_row, x, hidden, lane, batch, u_totals);
#pragma unroll
    for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
        if (t < batch) {
            float g = token_warp_sum(g_totals[t]);
            float u = token_warp_sum(u_totals[t]);
            if (lane == 0) {
                out_swiglu[(unsigned long long)t * intermediate + row] = token_silu(g) * u;
            }
        }
    }
}

// The values one thread of token_rmsnorm holds between its two passes: offsets t, t + blockDim.x,
// ... of its group. A group wider than this many a thread takes the unheld walk.
#define TOKEN_NORM_HELD 32
// The narrowest group token_rmsnorm_rows holds. Below it the held walk's fixed TOKEN_NORM_HELD steps
// cost more than the dependent loads they save (a 128-wide head's norm measured 4 us unheld, 10
// held), so per-head and indexer-width groups keep the unheld walk; hidden-width rows (Inkling's
// 4608, Qwen's 5120, GLM's 7168) measured as fast or faster held. Both walks give the same bits.
#define TOKEN_NORM_ROWS_HELD_MIN 2048
// token_rmsnorm_group's zero_centred bit that rounds each normed value to BF16.
#define TOKEN_NORM_ROUNDED 2
// token_rmsnorm_group's zero_centred bit that rounds the normalised row to BF16 before the gain
// multiplies it (with TOKEN_NORM_ROUNDED, the product rounded again).
#define TOKEN_NORM_TYPED_INPUT 4

// token_bf16_round (token_gemv_sm121.cuh) is a producer's BF16 value in f32.

// One group's RMSNorm: dst[i] = src[i] * rsqrt(mean(src^2) + eps) * (zero_centred ? 1 + w : w)
// for i < group, the gain w = weight[weight_per_group ? i : (weight_start + i) % width].
// zero_centred is a mask: bit 0 takes the zero-centred gain, bit 1 (TOKEN_NORM_ROUNDED) rounds each
// product to BF16 once, as a producer whose norm returns its input's BF16 type casts it, and bit 2
// (TOKEN_NORM_TYPED_INPUT) rounds the normalised value to BF16 before the gain multiplies it, as a
// producer whose gain multiplies the input-typed row (`weight * hidden.to(input_dtype)`). The
// caller has run OPT_PDL_LAUNCH; this waits on the previous grid once it has what it can read
// before it.
//
// A thread loads its gains (constant weights) before the previous grid has finished, then holds
// its values from the sum to the scaling, so a decode norm pays one cold weight load overlapped
// with the kernel before it instead of a dependent one an element. The arithmetic is the unheld
// walk's: the same sum in the same order, the same block tree, the same products. `hold` false,
// or a group wider than TOKEN_NORM_HELD a thread, takes the unheld walk. src and dst may be the same
// row. kBf16Out stores each (rounded) value as a BF16 word at dst read as BF16 words.
template <bool kBf16Out = false>
__device__ __forceinline__ void token_rmsnorm_group(const float* src,
                                                  const __nv_bfloat16* __restrict__ weight,
                                                  float* dst, int weight_start, int width,
                                                  int group, float eps, int zero_centred,
                                                  int weight_per_group, bool hold, float* scratch) {
    if (!hold || group > TOKEN_NORM_HELD * (int)blockDim.x) {
        OPT_PDL_WAIT();
        float sum = 0.0f;
        for (int offset = threadIdx.x; offset < group; offset += blockDim.x) {
            float value = src[offset];
            sum += value * value;
        }
        float mean = token_block_sum(sum, scratch) / group;
        float scale = rsqrtf(mean + eps);
        for (int offset = threadIdx.x; offset < group; offset += blockDim.x) {
            float gain =
                __bfloat162float(weight[weight_per_group ? offset : ((weight_start + offset) % width)]);
            const float normed = src[offset] * scale;
            const float value =
                ((zero_centred & TOKEN_NORM_TYPED_INPUT) ? token_bf16_round(normed) : normed) *
                ((zero_centred & 1) ? (1.0f + gain) : gain);
            const float stored = (zero_centred & TOKEN_NORM_ROUNDED) ? token_bf16_round(value) : value;
            if constexpr (kBf16Out) {
                reinterpret_cast<__nv_bfloat16*>(dst)[offset] = __float2bfloat16_rn(stored);
            } else {
                dst[offset] = stored;
            }
        }
        return;
    }
    float gains[TOKEN_NORM_HELD];
#pragma unroll
    for (int k = 0; k < TOKEN_NORM_HELD; ++k) {
        const int offset = threadIdx.x + k * blockDim.x;
        if (offset < group) {
            const float gain =
                __bfloat162float(weight[weight_per_group ? offset : ((weight_start + offset) % width)]);
            gains[k] = (zero_centred & 1) ? (1.0f + gain) : gain;
        }
    }
    OPT_PDL_WAIT();
    float held[TOKEN_NORM_HELD];
#pragma unroll
    for (int k = 0; k < TOKEN_NORM_HELD; ++k) {
        const int offset = threadIdx.x + k * blockDim.x;
        if (offset < group) {
            held[k] = src[offset];
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < TOKEN_NORM_HELD; ++k) {
        const int offset = threadIdx.x + k * blockDim.x;
        if (offset < group) {
            sum += held[k] * held[k];
        }
    }
    float mean = token_block_sum(sum, scratch) / group;
    float scale = rsqrtf(mean + eps);
#pragma unroll
    for (int k = 0; k < TOKEN_NORM_HELD; ++k) {
        const int offset = threadIdx.x + k * blockDim.x;
        if (offset < group) {
            const float normed = held[k] * scale;
            const float value =
                ((zero_centred & TOKEN_NORM_TYPED_INPUT) ? token_bf16_round(normed) : normed) * gains[k];
            const float stored = (zero_centred & TOKEN_NORM_ROUNDED) ? token_bf16_round(value) : value;
            if constexpr (kBf16Out) {
                reinterpret_cast<__nv_bfloat16*>(dst)[offset] = __float2bfloat16_rn(stored);
            } else {
                dst[offset] = stored;
            }
        }
    }
}

// out = x * rsqrt(mean(x^2) per group + eps) * (zero_centred ? 1 + w : w).
// weight_per_group == 0 reads a width-element weight per token; otherwise the weight repeats every
// group. See token_rmsnorm_group.
extern "C" __global__ void token_rmsnorm(const float* x, const __nv_bfloat16* __restrict__ weight,
                                       float* out, int width, int group, float eps,
                                       int zero_centred, int weight_per_group) {
    // The row it normalises was written by the previous grid: wait for it before the loads.
    OPT_PDL_ENTRY();
    const int start = blockIdx.x * group;
    __shared__ float scratch[TOKEN_BLOCK];
    token_rmsnorm_group(x + start, weight, out + start, start, width, group, eps, zero_centred,
                      weight_per_group, true, scratch);
}

// token_rmsnorm with its output stored as BF16 words (out [rows][width] of them): a typed norm's
// rounded values (TOKEN_NORM_ROUNDED), the same bits in half the bytes, for a reader that takes
// BF16 rows (the low-rank mix's bulk projections).
extern "C" __global__ void token_rmsnorm_bf16o(const float* x, const __nv_bfloat16* __restrict__ weight,
                                             __nv_bfloat16* out, int width, int group, float eps,
                                             int zero_centred, int weight_per_group) {
    OPT_PDL_ENTRY();
    const int start = blockIdx.x * group;
    __shared__ float scratch[TOKEN_BLOCK];
    token_rmsnorm_group<true>(x + start, weight, reinterpret_cast<float*>(out + start), start,
                              width, group, eps, zero_centred, weight_per_group, true, scratch);
}

// RMSNorm over a row-strided buffer: blockIdx.x is the group inside the row, blockIdx.y the row.
// The dense token_rmsnorm numbers its groups consecutively over one flat buffer; this one keeps a
// source and a destination stride, which is what the indexer needs (its query occupies the first
// index_heads * index_dim floats of a wider per-token row). A row's group is token_rmsnorm's walk
// and bits for that group (token_rmsnorm_group), its gains read from the group's place in the row.
extern "C" __global__ void token_rmsnorm_rows(const float* x, const __nv_bfloat16* __restrict__ weight,
                                            float* out, int width, int group, float eps,
                                            int zero_centred, int weight_per_group,
                                            int src_stride, int dst_stride) {
    // The rows it normalises were written by the previous grid: wait for them before the loads.
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    const int group_start = blockIdx.x * group;
    __shared__ float scratch[TOKEN_BLOCK];
    token_rmsnorm_group(x + row * src_stride + group_start, weight,
                      out + row * dst_stride + group_start, group_start, width, group, eps,
                      zero_centred, weight_per_group, group >= TOKEN_NORM_ROWS_HELD_MIN, scratch);
}


// destination[i] += source[i].
extern "C" __global__ void token_zero(float* __restrict__ destination, int width) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        destination[index] = 0.0f;
    }
}

extern "C" __global__ void token_add(float* __restrict__ destination,
                                   const float* __restrict__ source, int width) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        destination[index] += source[index];
    }
}

// destination = bf16(destination + source), widened back: a BF16 producer's sum of two BF16
// tensors (a typed branch's sum and its add into the stream, sparkflash_weights::ple's
// ple_branch_rounded).
extern "C" __global__ void token_add_held(float* __restrict__ destination,
                                        const float* __restrict__ source, int width) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        destination[index] = token_bf16_round(destination[index] + source[index]);
    }
}

// Hyper-connection read pass one: bottleneck projection low = silu((down * normed) / hc) plus
// optional fused injection gate injection = 2 * sigmoid((inject * normed) / hc) when inject is
// non-null.
extern "C" __global__ void token_hyper_down(const float* __restrict__ normed,
                                          const __nv_bfloat16* __restrict__ down,
                                          const __nv_bfloat16* __restrict__ inject,
                                          float* __restrict__ low,
                                          float* __restrict__ injection, int hc, int width,
                                          int lowrank, int batch) {
    OPT_PDL_ENTRY();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int row = blockIdx.x * warps + warp;
    int total_rows = inject != nullptr ? (lowrank + hc) : lowrank;
    if (row >= total_rows || batch > TOKEN_MAX_BATCH) {
        return;
    }
    const bool is_inject = row >= lowrank;
    const int local_row = is_inject ? (row - lowrank) : row;
    const __nv_bfloat16* w_row =
        (is_inject ? inject : down) + (unsigned long long)local_row * width;
    if (batch <= 1) {
        float accumulator = token_row_dot_bf16(w_row, normed, width, lane);
        accumulator = token_warp_sum(accumulator);
        if (lane == 0) {
            if (is_inject) {
                injection[local_row] = 2.0f / (1.0f + __expf(-accumulator / (float)hc));
            } else {
                low[local_row] = token_silu(accumulator / (float)hc);
            }
        }
        return;
    }
    float totals[TOKEN_MAX_BATCH];
    token_row_dot_bf16_batch(w_row, normed, width, lane, batch, totals);
#pragma unroll
    for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
        if (t < batch) {
            float sum = token_warp_sum(totals[t]);
            if (lane == 0) {
                if (is_inject) {
                    injection[(unsigned long long)t * hc + local_row] =
                        2.0f / (1.0f + __expf(-sum / (float)hc));
                } else {
                    low[(unsigned long long)t * lowrank + local_row] =
                        token_silu(sum / (float)hc);
                }
            }
        }
    }
}

// Hyper-connection read pass two: one warp per hidden column mixes the hc streams.
extern "C" __global__ void token_hyper_up(const float* __restrict__ normed,
                                        const __nv_bfloat16* __restrict__ up,
                                        const float* __restrict__ low,
                                        float* __restrict__ mixed, int hc, int hidden, int lowrank,
                                        int batch) {
    OPT_PDL_ENTRY();
    if (lowrank > TOKEN_MAX_LOWRANK || batch > TOKEN_MAX_BATCH) {
        return;
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int column = blockIdx.x * warps + warp;
    if (column >= hidden) {
        return;
    }
    int width = hc * hidden;
    if (batch <= 1) {
        if (hc == 4 && (lowrank & 7) == 0 &&
            ((reinterpret_cast<unsigned long long>(up) & 15u) == 0)) {
            const __nv_bfloat16* s0 = up + (unsigned long long)(0 * hidden + column) * lowrank;
            const __nv_bfloat16* s1 = up + (unsigned long long)(1 * hidden + column) * lowrank;
            const __nv_bfloat16* s2 = up + (unsigned long long)(2 * hidden + column) * lowrank;
            const __nv_bfloat16* s3 = up + (unsigned long long)(3 * hidden + column) * lowrank;
            float m0 = token_row_dot_bf16(s0, low, lowrank, lane);
            float m1 = token_row_dot_bf16(s1, low, lowrank, lane);
            float m2 = token_row_dot_bf16(s2, low, lowrank, lane);
            float m3 = token_row_dot_bf16(s3, low, lowrank, lane);
            m0 = token_warp_sum(m0);
            m1 = token_warp_sum(m1);
            m2 = token_warp_sum(m2);
            m3 = token_warp_sum(m3);
            // Summed from zero a stream at a time, as the batched pass below and token_hyper_mix sum
            // it. One expression of four products contracted into a different pair of FMAs, so a
            // verify row's mix differed from the one-token step's in the last bit.
            if (lane == 0) {
                float acc = 0.0f;
                acc += (1.0f / (1.0f + __expf(-m0))) * normed[0 * hidden + column];
                acc += (1.0f / (1.0f + __expf(-m1))) * normed[1 * hidden + column];
                acc += (1.0f / (1.0f + __expf(-m2))) * normed[2 * hidden + column];
                acc += (1.0f / (1.0f + __expf(-m3))) * normed[3 * hidden + column];
                mixed[column] = acc / (float)hc;
            }
            return;
        }
        float accumulator = 0.0f;
        for (int stream = 0; stream < hc; ++stream) {
            const __nv_bfloat16* source =
                up + (unsigned long long)(stream * hidden + column) * lowrank;
            float mix = token_row_dot_bf16(source, low, lowrank, lane);
            mix = token_warp_sum(mix);
            if (lane == 0) {
                accumulator +=
                    (1.0f / (1.0f + __expf(-mix))) * normed[stream * hidden + column];
            }
        }
        if (lane == 0) {
            mixed[column] = accumulator / (float)hc;
        }
        return;
    }
    if (column >= hidden) {
        return;
    }
    float acc[TOKEN_MAX_BATCH];
#pragma unroll
    for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
        acc[t] = 0.0f;
    }
    for (int stream = 0; stream < hc; ++stream) {
        const __nv_bfloat16* source =
            up + (unsigned long long)(stream * hidden + column) * lowrank;
        float totals[TOKEN_MAX_BATCH];
        token_row_dot_bf16_batch(source, low, lowrank, lane, batch, totals);
#pragma unroll
        for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
            if (t < batch) {
                float mix = token_warp_sum(totals[t]);
                if (lane == 0) {
                    acc[t] += (1.0f / (1.0f + __expf(-mix))) *
                              normed[(unsigned long long)t * width + stream * hidden + column];
                }
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TOKEN_MAX_BATCH; ++t) {
            if (t < batch) {
                mixed[(unsigned long long)t * hidden + column] = acc[t] / (float)hc;
            }
        }
    }
}

// The mixing half of hyper_up, after the GEMM has produced every stream's raw dot product:
// mixed[t][column] = mean over streams of sigmoid(raw[t][s][column]) * normed[t][s][column].
//
// typed takes the producer's BF16 module outputs (modeling_qwen4_exp.py 1017-1048): the raw
// projection, its sigmoid and each gated stream rounded to BF16, the mean summed in f32 from zero
// in stream order and rounded once (sparkflash_weights::lowrank_hyper::mix_rounded).
extern "C" __global__ void token_hyper_mix(const float* __restrict__ raw,
                                          const float* __restrict__ normed,
                                          float* __restrict__ mixed, int hidden, int hc, int batch,
                                          int typed) {
    OPT_PDL_ENTRY();
    const int total = batch * hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += blockDim.x * gridDim.x) {
        const int t = index / hidden;
        const int column = index - t * hidden;
        const unsigned long long base = (unsigned long long)t * hc * hidden + column;
        float accumulator = 0.0f;
        for (int stream = 0; stream < hc; ++stream) {
            const unsigned long long at = base + (unsigned long long)stream * hidden;
            if (typed) {
                const float gate = token_bf16_round(1.0f / (1.0f + __expf(-token_bf16_round(raw[at]))));
                accumulator += token_bf16_round(gate * normed[at]);
            } else {
                accumulator += (1.0f / (1.0f + __expf(-raw[at]))) * normed[at];
            }
        }
        const float mean = accumulator / (float)hc;
        mixed[index] = typed ? token_bf16_round(mean) : mean;
    }
}

// The bottleneck's gates after a projection that wrote their raw sums, in place: each of the
// low_count floats at low becomes silu(raw / hc), and each of the injection_count floats at
// injection becomes 2 * sigmoid(raw / hc) - token_hyper_down's expressions, for a host whose
// projection takes no epilogue.
//
// typed rounds each value the producer returns in BF16 (modeling_qwen4_exp.py 1017-1048): the
// projection, its scale, and the SiLU or the sigmoid (whose doubling is exact).
extern "C" __global__ void token_hyper_gates(float* __restrict__ low, int low_count,
                                           float* __restrict__ injection, int injection_count,
                                           int hc, int typed) {
    OPT_PDL_ENTRY();
    const int total = low_count + injection_count;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += blockDim.x * gridDim.x) {
        if (typed) {
            float* at = index < low_count ? low + index : injection + (index - low_count);
            const float scaled = token_bf16_round(token_bf16_round(*at) / (float)hc);
            *at = index < low_count
                      ? token_bf16_round(token_silu(scaled))
                      : 2.0f * token_bf16_round(1.0f / (1.0f + __expf(-scaled)));
        } else if (index < low_count) {
            low[index] = token_silu(low[index] / (float)hc);
        } else {
            float* at = injection + (index - low_count);
            *at = 2.0f / (1.0f + __expf(-*at / (float)hc));
        }
    }
}

// Standalone hyper-connection injection gate, kept for ABI completeness.
extern "C" __global__ void token_hyper_inject(const float* __restrict__ normed,
                                            const __nv_bfloat16* __restrict__ inject,
                                            float* __restrict__ out, int hc, int width) {
    OPT_PDL_ENTRY();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    for (int stream = warp; stream < hc; stream += warps) {
        float accumulator =
            token_row_dot_bf16(inject + (unsigned long long)stream * width, normed, width, lane);
        accumulator = token_warp_sum(accumulator);
        if (lane == 0) {
            out[stream] = 2.0f / (1.0f + __expf(-accumulator / (float)hc));
        }
    }
}

// Inject a branch output back into the widened residual streams (gridDim.y = batch, a thread a
// column for every stream).
//
// With world > 1 the branch is this rank's partial of a tensor-parallel sum, folded here as
// the mHC post mixer folds it: in ascending rank order from 0.0, this rank's own from branch and every
// peer's from its slot of slots ([world][batch][hidden], this rank's slot unread), so every rank
// injects the same bits.
//
// branch_bf16 reads the branch as BF16 words (a sum the group already took on its BF16 wire, at
// world 1 here), widened exactly. A null injection is the plain residual's weight of one.
//
// typed holds a BF16 stream (modeling_qwen4_exp.py 1314-1315): each scaled branch and each
// stream's sum rounded to BF16 (sparkflash_weights::lowrank_hyper::inject_rounded).
extern "C" __global__ void token_inject(float* __restrict__ hyper, const float* __restrict__ branch,
                                      const float* __restrict__ injection, int hc, int hidden,
                                      const float* __restrict__ slots, int rank, int world,
                                      int branch_bf16, int typed) {
    OPT_PDL_ENTRY();
    const int b = blockIdx.y;
    float* hyper_b = hyper + (unsigned long long)b * hc * hidden;
    const float* injection_b = injection + (unsigned long long)b * hc;
    const unsigned long long slot = (unsigned long long)gridDim.y * hidden;
    for (int column = blockIdx.x * blockDim.x + threadIdx.x; column < hidden;
         column += blockDim.x * gridDim.x) {
        const unsigned long long at = (unsigned long long)b * hidden + column;
        float y = branch_bf16
                      ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(branch)[at])
                      : branch[at];
        if (world > 1) {
            float sum = 0.0f;
            for (int r = 0; r < world; ++r) {
                sum = __fadd_rn(sum, r == rank ? y : slots[r * slot + at]);
            }
            y = sum;
        }
        for (int stream = 0; stream < hc; ++stream) {
            float* at = hyper_b + (unsigned long long)stream * hidden + column;
            const float added = injection != nullptr ? y * injection_b[stream] : y;
            *at = typed ? token_bf16_round(*at + token_bf16_round(added)) : *at + added;
        }
    }
}

// out[i] = silu(gate[i]) * up[i].
extern "C" __global__ void token_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                                      float* __restrict__ out, int width) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        out[index] = shared_swiglu_value<false, false>(gate[index], up[index], 0.0f);
    }
}

// out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit, limit): token_swiglu under a release's
// swiglu_limit (GLM's clamp, the token image's division spelling of the silu).
extern "C" __global__ void token_swiglu_clamped(const float* __restrict__ gate,
                                              const float* __restrict__ up,
                                              float* __restrict__ out, int width, float limit) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        out[index] = shared_swiglu_value<true, false>(gate[index], up[index], limit);
    }
}


// E4M3 codes widened to f32 times one scale, unrounded: a PLE table row's decode (the host's
// f8e4m3_to_f32(code) * scale), and at scale 1 the test seam over all 256 codes. `typed` rounds
// each to BF16: the table's rows as a BF16 producer's module weights (doc 09 N3).
extern "C" __global__ void token_decode_f8e4m3(const unsigned char* codes, float* out, int count,
                                               float scale, int typed) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        const float value = token_e4m3(codes[index]) * scale;
        out[index] = typed ? token_bf16_round(value) : value;
    }
}


// The MTP head's fold of the widened residual: the mean of the normed streams, one row a token.
extern "C" __global__ void token_fold_streams(const float* __restrict__ normed,
                                             float* __restrict__ folded, int hidden, int hc,
                                             int batch, float scale) {
    OPT_PDL_ENTRY();
    const int total = batch * hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += blockDim.x * gridDim.x) {
        const int t = index / hidden;
        const int column = index - t * hidden;
        const unsigned long long base = (unsigned long long)t * hc * hidden + column;
        float accumulator = 0.0f;
        for (int stream = 0; stream < hc; ++stream) {
            accumulator += normed[base + (unsigned long long)stream * hidden];
        }
        folded[index] = accumulator * scale;
    }
}

// Widen one collapsed row back onto the model's stream count, one block group a token's row.
extern "C" __global__ void token_widen_streams(const float* __restrict__ collapsed,
                                              float* __restrict__ widened, int hidden, int hc) {
    OPT_PDL_ENTRY();
    const int b = blockIdx.y;
    const float* source = collapsed + (unsigned long long)b * hidden;
    float* destination = widened + (unsigned long long)b * hc * hidden;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < hc * hidden;
         index += blockDim.x * gridDim.x) {
        destination[index] = source[index % hidden];
    }
}


// Causal depthwise conv1d of width taps with SiLU activation, updating the history state in
// place across batch token steps.
extern "C" __global__ void token_gdn_conv(const float* __restrict__ raw, float* __restrict__ state,
                                        const __nv_bfloat16* __restrict__ weight,
                                        float* __restrict__ out, int width, int taps, int batch,
                                        float* __restrict__ snapshot, int snapshot_rows,
                                        long long region_stride) {
    OPT_PDL_ENTRY();
    int history = taps - 1;
    for (int column = blockIdx.x * blockDim.x + threadIdx.x; column < width;
         column += blockDim.x * gridDim.x) {
        for (int t = 0; t < batch; ++t) {
            float src = raw[(unsigned long long)t * width + column];
            float accumulator = 0.0f;
            for (int tap = 0; tap < taps; ++tap) {
                int back = history - tap;
                float source = (back == 0) ? src : state[(history - back) * width + column];
                accumulator += __bfloat162float(weight[column * taps + tap]) * source;
            }
            out[(unsigned long long)t * width + column] = token_silu(accumulator);
            for (int row = 0; row < history - 1; ++row) {
                state[row * width + column] = state[(row + 1) * width + column];
            }
            if (history > 0) {
                state[(history - 1) * width + column] = src;
            }
            // A speculative verify has to give back the rows past the ones the model agreed with,
            // so the state after each of its first rows is copied out while it is still live.
            if (snapshot != nullptr && t < snapshot_rows) {
                float* into = snapshot + (unsigned long long)t * region_stride;
                for (int row = 0; row < history; ++row) {
                    into[row * width + column] = state[row * width + column];
                }
            }
        }
    }
}

// Copies a head's `cells` floats of recurrent state with the whole block, sixteen bytes a thread
// and eight loads in flight. The scalar loop this replaces kept one four-byte load outstanding
// per thread, and with one block per head the copy in and out was most of a one-token step.
__device__ __forceinline__ void token_copy_state(float* __restrict__ to,
                                               const float* __restrict__ from, int cells) {
    int start = 0;
    if (((reinterpret_cast<unsigned long long>(to) | reinterpret_cast<unsigned long long>(from)) &
         15u) == 0) {
        const int vectors = cells >> 2;
        float4* to4 = reinterpret_cast<float4*>(to);
        const float4* from4 = reinterpret_cast<const float4*>(from);
        const int stride = blockDim.x;
        int index = threadIdx.x;
        for (; index + 7 * stride < vectors; index += 8 * stride) {
            float4 held[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                held[u] = from4[index + u * stride];
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                to4[index + u * stride] = held[u];
            }
        }
        for (; index < vectors; index += stride) {
            to4[index] = from4[index];
        }
        start = vectors << 2;
    }
    for (int index = start + threadIdx.x; index < cells; index += blockDim.x) {
        to[index] = from[index];
    }
}

// token_copy_state for a slice of `width` value columns of a head's `rows` key rows: row r's floats
// go from `from + r * from_pitch` to `to + r * to_pitch`, sixteen bytes a thread and eight loads in
// flight. A slice as wide as both pitches is the whole state, which token_copy_state copies. Both
// slices are 16-byte aligned and width is a multiple of 4.
__device__ __forceinline__ void token_copy_columns(float* __restrict__ to, int to_pitch,
                                                 const float* __restrict__ from, int from_pitch,
                                                 int rows, int width) {
    if (to_pitch == width && from_pitch == width) {
        token_copy_state(to, from, rows * width);
        return;
    }
    const int quads = width >> 2;
    const int vectors = rows * quads;
    const int stride = blockDim.x;
    const auto source = [&](int vector) {
        return reinterpret_cast<const float4*>(from + (vector / quads) * from_pitch) +
               vector % quads;
    };
    const auto target = [&](int vector) {
        return reinterpret_cast<float4*>(to + (vector / quads) * to_pitch) + vector % quads;
    };
    int index = threadIdx.x;
    for (; index + 7 * stride < vectors; index += 8 * stride) {
        float4 held[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            held[u] = *source(index + u * stride);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            *target(index + u * stride) = held[u];
        }
    }
    for (; index < vectors; index += stride) {
        *target(index) = *source(index);
    }
}

// One token's delta-rule step for this thread's value columns of a head: decay the state, recall
// what k reads from it, write beta * (v - recall) along k, and read the result with q into
// head_out. With kChannel the decay is one factor a key channel (`channel`, Kimi Delta Attention);
// without it, one factor for the head (Gated DeltaNet), in exactly the arithmetic it had before
// the channel form existed. The block holds `width` of the head's value columns, key row k's at
// `local + k * pitch`; `v` and `head_out` start at the first of them. Each column is its own
// chain, so a slice of the columns computes exactly what the whole head computes for them.
template <bool kChannel>
__device__ __forceinline__ void token_gdn_step(float* local, int pitch, const float* sq,
                                             const float* sk, const float* channel,
                                             float head_factor, float q_scale, float k_scale,
                                             const float* __restrict__ v, float beta,
                                             float* head_out, int key_dim, int width) {
    for (int value_index = threadIdx.x; value_index < width; value_index += blockDim.x) {
        float memory = 0.0f;
#pragma unroll 4
        for (int key_index = 0; key_index < key_dim; ++key_index) {
            float c = local[key_index * pitch + value_index] *
                      (kChannel ? channel[key_index] : head_factor);
            memory += c * sk[key_index] * k_scale;
        }
        float delta = (v[value_index] - memory) * beta;
        float output = 0.0f;
#pragma unroll 4
        for (int key_index = 0; key_index < key_dim; ++key_index) {
            float* cell = &local[key_index * pitch + value_index];
            float c = (*cell) * (kChannel ? channel[key_index] : head_factor);
            c += sk[key_index] * k_scale * delta;
            *cell = c;
            output += c * sq[key_index] * q_scale;
        }
        head_out[value_index] = output;
    }
}

// Kimi Delta Attention's decay factors, one a key channel:
// exp(lower_bound * sigmoid(exp(a_log[head]) * (forget + dt_bias))), as
// linear_attention::kda_channel_decay computes them with linalg's sigmoid. `forget` and `decay`
// are [tokens][heads * key_dim]; `a_log` is one f32 a head and `dt_bias` one a channel, as
// GLM-5.3-Flash stores them. The factors are token_gdn_recur's `channel_decay`.
extern "C" __global__ void token_kda_decay(const float* __restrict__ forget,
                                         const float* __restrict__ a_log,
                                         const float* __restrict__ dt_bias,
                                         float* __restrict__ decay, int heads, int key_dim,
                                         float lower_bound, int tokens) {
    OPT_PDL_ENTRY();
    const int width = heads * key_dim;
    const unsigned long long total = (unsigned long long)tokens * width;
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < total; index += (unsigned long long)blockDim.x * gridDim.x) {
        const int channel = (int)(index % width);
        const float x = expf(a_log[channel / key_dim]) * (forget[index] + dt_bias[channel]);
        decay[index] = expf(lower_bound * token_sigmoid_ref(x));
    }
}

// Gated DeltaNet recurrence, one block per value head, stepping across batch tokens.
//
// The head's state is 128x128 floats, and every token reads it once to form the delta, then
// reads it again (after the decay) to update it and project the output: three 64 KiB trips
// through a 1 MiB-per-layer state for every token. With `stage_bytes` set the block copies its
// head's slice into dynamic shared memory once, runs the whole chunk against it, and writes it
// back once - the traffic is per chunk instead of per token. The host sizes the reservation and
// passes 0 when the state does not fit.
//
// The block reads its head's state from `state` and leaves the state after the chunk's last row
// in `state_out`: the same buffer for a decode step or a prefill, the other buffer of a pair for a
// speculative verify, which leaves the state it read in place for a step that keeps only some of
// its rows. Those rows are always a prefix, and replaying the prefix through this same code from
// the same state is bit for bit the state they left behind; the replay needs no output, so it
// passes `out` as nullptr. Where a snapshot after every row was 3 MiB a layer a row of writes, a
// verify whose rows are all kept writes the state once, and one that keeps fewer replays them.
// Without the staged reservation the block works in `state_out` itself.
//
// With `channel_decay` set ([batch][heads][key_dim] factors, token_kda_decay's) the state decays one
// factor a key channel, Kimi Delta Attention's form, and `a`, `a_log` and `dt_bias` are not read;
// nullptr keeps Gated DeltaNet's one factor a head from them.
//
// A launch stages its rows' q, k and decay a chunk at a time, and one warp a row takes the row's
// scales with token_block_sum's tree (token_warp_square_sum), so no row waits on a block reduction or
// a global load of its own: each value column's chain runs through the chunk's rows back to back.
// With `out` the rows' raw outputs go to `out` and are gated there, a warp a row, after the last.
//
// token_gdn_recur_columns splits each head's value columns over `parts` blocks (grid (heads,
// parts)): every column's chain reads only its own column of the state, so a block that holds a
// slice computes those columns exactly as the whole head does, and a head's state moves through
// `parts` SMs instead of one. The gate needs all of a head's columns, so the head's last block to
// finish (its `counters` entry, zero between launches) gates every row, with the same tree, and
// `out` is bit for bit token_gdn_recur's.
#define TOKEN_RECUR_CHUNK 8

// token_block_sum's total over a block of blockDim.x threads (a power of two from 32 to TOKEN_BLOCK),
// taken by one warp: lane l holds the partials of threads l, l + 32, ... in `partial`, `per_lane`
// of them. The levels above a warp add them pairwise as the block's strides do and token_warp_sum
// adds the last five as its threads do, so every lane returns the block's bits.
__device__ __forceinline__ float token_warp_block_sum(float (&partial)[TOKEN_BLOCK / 32],
                                                    int per_lane) {
#pragma unroll
    for (int half = TOKEN_BLOCK / 64; half > 0; half >>= 1) {
        if (half < per_lane) {
#pragma unroll
            for (int j = 0; j < half; ++j) {
                partial[j] += partial[j + half];
            }
        }
    }
    return __shfl_sync(0xFFFFFFFFu, token_warp_sum(partial[0]), 0);
}

// The bits token_block_sum gives for the sum of squares of `count` values, thread t of the block
// adding values t, t + blockDim.x, ... in order, taken by one warp; `load(i)` reads value i.
template <typename Load>
__device__ __forceinline__ float token_warp_square_sum(Load load, int count) {
    float partial[TOKEN_BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int per_lane = blockDim.x >> 5;
#pragma unroll
    for (int j = 0; j < TOKEN_BLOCK / 32; ++j) {
        float sum = 0.0f;
        if (j < per_lane) {
            for (int index = lane + 32 * j; index < count; index += blockDim.x) {
                float value = load(index);
                sum += value * value;
            }
        }
        partial[j] = sum;
    }
    return token_warp_block_sum(partial, per_lane);
}

// One row's gated RMSNorm of a head's outputs, by one warp, in place: `out_t` holds the raw
// outputs, written by this block or, behind a fence, another, and takes the gated ones.
__device__ __forceinline__ void token_gdn_gate_row(float* out_t, const float* __restrict__ z_t,
                                                 const __nv_bfloat16* __restrict__ norm,
                                                 int value_dim, float eps, int sigmoid_gate) {
    const float sum = token_warp_square_sum([&](int index) { return __ldcg(out_t + index); },
                                          value_dim);
    float out_scale = rsqrtf(sum / (float)value_dim + eps);
    for (int value_index = threadIdx.x & 31; value_index < value_dim; value_index += 32) {
        float normed = __ldcg(out_t + value_index) * out_scale * __bfloat162float(norm[value_index]);
        float gated = z_t[value_index];
        float activated = sigmoid_gate ? (1.0f / (1.0f + __expf(-gated))) : token_silu(gated);
        out_t[value_index] = normed * activated;
    }
}

__device__ __forceinline__ void token_gdn_recur_body(
    const float* __restrict__ mixed, const float* __restrict__ z, const float* __restrict__ b,
    const float* __restrict__ a, const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm,
    const float* state, float* state_out, float* __restrict__ out, int key_width, int heads,
    int key_dim, int value_dim, int groups, float eps, int sigmoid_gate, int batch,
    int stage_bytes, const float* __restrict__ channel_decay, int parts, int part,
    unsigned int* __restrict__ counters) {
    __shared__ float head_out[TOKEN_MAX_INTERMEDIATE];
    __shared__ float sq[TOKEN_RECUR_CHUNK * 256];
    __shared__ float sk[TOKEN_RECUR_CHUNK * 256];
    __shared__ float sd[TOKEN_RECUR_CHUNK * 256];
    __shared__ float q_scales[TOKEN_RECUR_CHUNK];
    __shared__ float k_scales[TOKEN_RECUR_CHUNK];
    __shared__ float betas[TOKEN_RECUR_CHUNK];
    __shared__ float factors[TOKEN_RECUR_CHUNK];
    __shared__ int last;
    extern __shared__ float dynamic[];
    const int threads = blockDim.x;
    if (value_dim <= 0 || value_dim > TOKEN_MAX_INTERMEDIATE || key_dim <= 0 || key_dim > 256 ||
        groups <= 0 || threads < 32 || threads > TOKEN_BLOCK || (threads & (threads - 1)) != 0 ||
        parts <= 0 || value_dim % parts != 0 ||
        (parts > 1 && ((value_dim / parts) % 4 != 0 || (out != nullptr && counters == nullptr)))) {
        return;
    }
    int head = blockIdx.x;
    int key_head = head / groups;
    int conv_width = key_width * 2 + heads * value_dim;
    int val_width = heads * value_dim;
    const int width = value_dim / parts;
    const int first = part * width;
    const unsigned long long slice = (unsigned long long)head * key_dim * value_dim + first;
    const float* recurrent = state + slice;
    float* recurrent_out = state_out + slice;
    const int staged = stage_bytes >= key_dim * width * (int)sizeof(float);
    float* local = staged ? dynamic : recurrent_out;
    const int pitch = staged ? width : value_dim;
    // The state's copy and the first chunk's loads are in flight together; the chunk's barrier
    // is the copy's.
    if (staged) {
        token_copy_columns(dynamic, width, recurrent, value_dim, key_dim, width);
    } else if (recurrent_out != recurrent) {
        token_copy_columns(recurrent_out, value_dim, recurrent, value_dim, key_dim, width);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = threads >> 5;

    for (int t0 = 0; t0 < batch; t0 += TOKEN_RECUR_CHUNK) {
        const int rows = min(TOKEN_RECUR_CHUNK, batch - t0);
        if (t0 > 0) {
            // The last chunk's steps have read its rows.
            __syncthreads();
        }
        for (int index = threadIdx.x; index < rows * key_dim; index += threads) {
            const int t = index / key_dim;
            const int key = index - t * key_dim;
            const float* mixed_t = mixed + (unsigned long long)(t0 + t) * conv_width;
            sq[index] = mixed_t[key_head * key_dim + key];
            sk[index] = mixed_t[key_width + key_head * key_dim + key];
            if (channel_decay != nullptr) {
                sd[index] =
                    channel_decay[((unsigned long long)(t0 + t) * heads + head) * key_dim + key];
            }
        }
        __syncthreads();
        for (int t = warp; t < rows; t += warps) {
            const unsigned long long token = t0 + t;
            const float q_sum =
                token_warp_square_sum([&](int key) { return sq[t * key_dim + key]; }, key_dim);
            const float k_sum =
                token_warp_square_sum([&](int key) { return sk[t * key_dim + key]; }, key_dim);
            if (lane == 0) {
                q_scales[t] = rsqrtf(q_sum + 1e-6f) * rsqrtf((float)key_dim);
                k_scales[t] = rsqrtf(k_sum + 1e-6f);
                betas[t] = 1.0f / (1.0f + __expf(-b[token * heads + head]));
                if (channel_decay == nullptr) {
                    float decay = -__expf(__bfloat162float(a_log[head])) *
                                  logf(1.0f + __expf(a[token * heads + head] +
                                                     __bfloat162float(dt_bias[head])));
                    factors[t] = __expf(decay);
                }
            }
        }
        __syncthreads();
        for (int t = 0; t < rows; ++t) {
            const unsigned long long token = t0 + t;
            const float* v = mixed + token * conv_width + key_width * 2 + head * value_dim + first;
            float* into =
                out == nullptr ? head_out : out + token * val_width + head * value_dim + first;
            if (channel_decay != nullptr) {
                token_gdn_step<true>(local, pitch, sq + t * key_dim, sk + t * key_dim,
                                   sd + t * key_dim, 0.0f, q_scales[t], k_scales[t], v, betas[t],
                                   into, key_dim, width);
            } else {
                token_gdn_step<false>(local, pitch, sq + t * key_dim, sk + t * key_dim, nullptr,
                                    factors[t], q_scales[t], k_scales[t], v, betas[t], into,
                                    key_dim, width);
            }
        }
    }
    __syncthreads();
    if (staged) {
        token_copy_columns(recurrent_out, value_dim, dynamic, width, key_dim, width);
    }
    if (out == nullptr) {
        return;
    }
    if (parts > 1) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            last = atomicAdd(&counters[head], 1u) == (unsigned int)(parts - 1);
        }
        __syncthreads();
        if (!last) {
            return;
        }
        __threadfence();
    }
    for (int t = warp; t < batch; t += warps) {
        const unsigned long long row = (unsigned long long)t * val_width + head * value_dim;
        token_gdn_gate_row(out + row, z + row, norm, value_dim, eps, sigmoid_gate);
    }
    if (parts > 1 && threadIdx.x == 0) {
        counters[head] = 0u;
    }
}

extern "C" __global__ void token_gdn_recur(
    const float* __restrict__ mixed, const float* __restrict__ z, const float* __restrict__ b,
    const float* __restrict__ a, const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm,
    // `state` and `state_out` are the same buffer for a decode step, so neither is restrict.
    const float* state, float* state_out, float* __restrict__ out, int key_width, int heads,
    int key_dim, int value_dim, int groups, float eps, int sigmoid_gate, int batch,
    int stage_bytes, const float* __restrict__ channel_decay) {
    OPT_PDL_ENTRY();
    token_gdn_recur_body(mixed, z, b, a, a_log, dt_bias, norm, state, state_out, out, key_width,
                       heads, key_dim, value_dim, groups, eps, sigmoid_gate, batch, stage_bytes,
                       channel_decay, 1, 0, nullptr);
}

// token_gdn_recur over grid (heads, parts), `stage_bytes` sized for one block's key_dim x
// value_dim / parts slice; value_dim / parts is a multiple of 4.
extern "C" __global__ void token_gdn_recur_columns(
    const float* __restrict__ mixed, const float* __restrict__ z, const float* __restrict__ b,
    const float* __restrict__ a, const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm,
    const float* state, float* state_out, float* __restrict__ out, int key_width, int heads,
    int key_dim, int value_dim, int groups, float eps, int sigmoid_gate, int batch,
    int stage_bytes, const float* __restrict__ channel_decay, unsigned int* __restrict__ counters) {
    OPT_PDL_ENTRY();
    token_gdn_recur_body(mixed, z, b, a, a_log, dt_bias, norm, state, state_out, out, key_width,
                       heads, key_dim, value_dim, groups, eps, sigmoid_gate, batch, stage_bytes,
                       channel_decay, gridDim.y, blockIdx.y, counters);
}

// Rotary embedding over a whole chunk: blockIdx.x is the head inside a row, blockIdx.y is the
// token. A row is token_stride floats apart, so the same kernel rotates a [tokens][heads][dim]
// projection, a [tokens][kv_heads][dim] KV staging row, or a [tokens][kv_width] slice of the KV
// cache itself (where successive tokens are exactly one kv_width apart). The absolute position of
// token t is position + t. `typed` turns in a BF16 producer's types (token_rope_pair_rounded).
extern "C" __global__ void token_rope(float* rows, int head_dim, int rotary, int position, float theta,
                                    int token_stride, int tokens, int typed) {
    OPT_PDL_ENTRY();
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (token >= tokens) {
        return;
    }
    float* base = rows + (unsigned long long)token * token_stride + head * head_dim;
    const float position_f = (float)(position + token);
    // A rotary wider than the head is the indexer's case in some fixtures: clamp the pair width
    // to the head so the upper half never names the next head's first element.
    const int half = (rotary < head_dim ? rotary : head_dim) / 2;
    for (int index = threadIdx.x; index < half; index += blockDim.x) {
        if (typed) {
            token_rope_pair_rounded(base, base, index, half, rotary, position_f, theta);
        } else {
            token_rope_pair(base, base, index, half, rotary, position_f, theta);
        }
    }
}

// token_rope at a table of each pair's frequency (`frequencies`, `pairs` f32: YaRN's, which
// sparkflash_weights::gqa::yarn_frequencies computes on the host) with the cosine and sine times
// `factor`, YaRN's attention factor (doc 12 G4). The first 2 `pairs` floats of a head turn.
extern "C" __global__ void token_rope_table(float* rows, int head_dim, const float* frequencies,
                                            int pairs, float factor, int position,
                                            int token_stride, int tokens, int typed) {
    OPT_PDL_ENTRY();
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (token >= tokens) {
        return;
    }
    float* base = rows + (unsigned long long)token * token_stride + head * head_dim;
    const float position_f = (float)(position + token);
    const int half = 2 * pairs < head_dim ? pairs : head_dim / 2;
    for (int index = threadIdx.x; index < half; index += blockDim.x) {
        const float angle = position_f * frequencies[index];
        if (typed) {
            token_rope_pair_turned(base, base, index, half, angle, factor);
        } else {
            const float cosine = cosf(angle) * factor;
            const float sine = sinf(angle) * factor;
            const float a = base[index];
            const float b = base[index + half];
            base[index] = a * cosine - b * sine;
            base[index + half] = a * sine + b * cosine;
        }
    }
}

// token_rope for a lane whose prompt holds images: each frequency turns at its axis's position of
// the row's slot (token_mrope_position, token_mrope_axis) through the same pair bodies. A lane
// with no image runs token_rope itself.
extern "C" __global__ void token_rope_mrope(float* rows, int head_dim, int rotary, int position,
                                            float theta, int token_stride, int tokens, int typed,
                                            const unsigned* spans, int images, int h_pairs,
                                            int w_pairs) {
    OPT_PDL_ENTRY();
    int head = blockIdx.x;
    int token = blockIdx.y;
    if (token >= tokens) {
        return;
    }
    float* base = rows + (unsigned long long)token * token_stride + head * head_dim;
    int t, h, w;
    token_mrope_position(position + token, spans, images, t, h, w);
    const int half = (rotary < head_dim ? rotary : head_dim) / 2;
    for (int index = threadIdx.x; index < half; index += blockDim.x) {
        const float turn = (float)token_mrope_axis(index, t, h, w, h_pairs, w_pairs);
        if (typed) {
            token_rope_pair_rounded(base, base, index, half, rotary, turn, theta);
        } else {
            token_rope_pair(base, base, index, half, rotary, turn, theta);
        }
    }
}

// The PLE gate and its post-gate norm (blockIdx.y = batch token). `typed` runs a BF16
// producer's types (sparkflash_weights::ple::ple_branch_rounded): each key-query product
// rounded and summed in f32, the sum, quotient, floor, root and (accurate) sigmoid each rounded,
// the gated value and the normed one rounded.
extern "C" __global__ void token_ple_gate(const float* __restrict__ key,
                                        const float* __restrict__ value,
                                        const float* __restrict__ query,
                                        const __nv_bfloat16* __restrict__ conv_weight,
                                        float* __restrict__ gated, float* __restrict__ normed,
                                        int hc, int hidden, float eps, int typed) {
    OPT_PDL_ENTRY();
    int width = hc * hidden;
    int b = blockIdx.y;
    const float* key_b = key + (unsigned long long)b * width;
    const float* value_b = value + (unsigned long long)b * hidden;
    const float* query_b = query + (unsigned long long)b * width;
    float* gated_b = gated + (unsigned long long)b * width;
    float* normed_b = normed + (unsigned long long)b * width;
    __shared__ float scratch[TOKEN_BLOCK];
    for (int group = blockIdx.x; group < hc; group += gridDim.x) {
        int base = group * hidden;
        const auto held = [typed](float x) { return typed ? token_bf16_round(x) : x; };
        float dot = 0.0f;
        for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
            dot += held(key_b[base + column] * query_b[base + column]);
        }
        float gate = held(held(token_block_sum(dot, scratch)) / sqrtf((float)hidden));
        float magnitude = held(sqrtf(held(fmaxf(fabsf(gate), 1e-6f))));
        float gain = copysignf(magnitude, gate);
        float g = typed ? token_bf16_round(1.0f / (1.0f + expf(-gain)))
                        : 1.0f / (1.0f + __expf(-gain));
        float sum = 0.0f;
        for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
            float v = held(g * value_b[column]);
            gated_b[base + column] = v;
            sum += v * v;
        }
        float scale = rsqrtf(token_block_sum(sum, scratch) / (float)hidden + eps);
        for (int column = threadIdx.x; column < hidden; column += blockDim.x) {
            int index = base + column;
            normed_b[index] =
                held(gated_b[index] * scale * (1.0f + __bfloat162float(conv_weight[index])));
        }
    }
}

// Dilated depthwise convolution with SiLU, the PLE short convolution, across batch token steps.
// `typed` rounds the f32 sum and its SiLU to BF16; the history holds the normed rows as written.
extern "C" __global__ void token_ple_conv(const float* __restrict__ normed, float* __restrict__ state,
                                        const __nv_bfloat16* __restrict__ weight,
                                        float* __restrict__ out, int width, int taps, int dilation,
                                        int batch, float* __restrict__ snapshot,
                                        int snapshot_rows, long long region_stride, int typed) {
    OPT_PDL_ENTRY();
    int state_len = (taps - 1) * dilation;
    int last = state_len - 1;
    for (int column = blockIdx.x * blockDim.x + threadIdx.x; column < width;
         column += blockDim.x * gridDim.x) {
        for (int t = 0; t < batch; ++t) {
            float src = normed[(unsigned long long)t * width + column];
            float accumulator = 0.0f;
            for (int tap = 0; tap < taps; ++tap) {
                int back = (taps - 1 - tap) * dilation;
                float source = (back == 0) ? src : state[(state_len - back) * width + column];
                accumulator += __bfloat162float(weight[column * taps + tap]) * source;
            }
            // Typed: the f32 sum rounded, its (accurate) SiLU rounded.
            if (typed) {
                const float x = token_bf16_round(accumulator);
                out[(unsigned long long)t * width + column] =
                    token_bf16_round(x / (1.0f + expf(-x)));
            } else {
                out[(unsigned long long)t * width + column] = token_silu(accumulator);
            }
            for (int row = 0; row < last; ++row) {
                state[row * width + column] = state[(row + 1) * width + column];
            }
            if (state_len > 0) {
                state[last * width + column] = src;
            }
            if (snapshot != nullptr && t < snapshot_rows) {
                float* into = snapshot + (unsigned long long)t * region_stride;
                for (int row = 0; row < state_len; ++row) {
                    into[row * width + column] = state[row * width + column];
                }
            }
        }
    }
}

// Split the interleaved [token][head][query | gate] projection into two contiguous buffers, one
// blockIdx.y per token.
extern "C" __global__ void token_deinterleave(const float* __restrict__ interleaved,
                                            float* __restrict__ query, float* __restrict__ gate,
                                            int heads, int head_dim) {
    OPT_PDL_ENTRY();
    const int width = heads * head_dim;
    const int token = blockIdx.y;
    const float* src = interleaved + (unsigned long long)token * 2 * width;
    float* q = query + (unsigned long long)token * width;
    float* g = gate + (unsigned long long)token * width;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        int head = index / head_dim;
        int dim = index % head_dim;
        q[index] = src[head * 2 * head_dim + dim];
        g[index] = src[head * 2 * head_dim + head_dim + dim];
    }
}

// dst[i] = src[i] for count floats: the KV append of one chunk's staging rows into the cache,
// which is contiguous on both sides because the cache is row-major in token order.
extern "C" __global__ void token_copy_flat(float* __restrict__ dst, const float* __restrict__ src,
                                          int count) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        dst[index] = src[index];
    }
}

// dst[i] = bf16(src[i]) for count floats, round to nearest even: a module's f32 output narrowed
// to the BF16 words a reader of the producer's BF16 output takes (the base's reduce wire).
extern "C" __global__ void token_narrow_bf16(__nv_bfloat16* __restrict__ dst,
                                            const float* __restrict__ src, int count) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        dst[index] = __float2bfloat16_rn(src[index]);
    }
}

// One f32 value rounded to BF16 and widened back, round to nearest even: a module output in the
// producer's BF16 type, held in an f32 row.
__device__ __forceinline__ float token_held(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// rows x width floats from src (rows src_stride apart) into dst (rows dst_stride apart): a
// projection written packed, placed into a wider row it shares with others. grid (ceil(width /
// 256), rows), 256 threads.
extern "C" __global__ void token_copy_rows(float* __restrict__ dst, const float* __restrict__ src,
                                         int rows, int width, int dst_stride, int src_stride) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || column >= width) {
        return;
    }
    dst[(unsigned long long)row * dst_stride + column] =
        src[(unsigned long long)row * src_stride + column];
}

// The gated activation in the producer's BF16 types (`modeling_glm5_next.py`'s MLP and the
// release's FP8 experts): out = bf16(bf16(silu(min(gate, limit))) * clamp(up, -limit, limit)),
// the clamps only when limit > 0, gate and up the BF16 module outputs, rounded here on the read so
// a projection need not round them in a pass of its own (a value already held reads as itself).
// The host twin is sparkflash-engine forward/moe.rs stated_expert_body. count values,
// a thread each.
__device__ __forceinline__ float token_swiglu_held_value(float gate, float up, float limit) {
    float g = token_held(gate);
    float u = token_held(up);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float activated = token_held(__fmul_rn(g, token_sigmoid_ref(g)));
    return token_held(__fmul_rn(activated, u));
}

extern "C" __global__ void token_swiglu_held(const float* __restrict__ gate,
                                           const float* __restrict__ up, float* __restrict__ out,
                                           int count, float limit) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        out[index] = token_swiglu_held_value(gate[index], up[index], limit);
    }
}

// token_swiglu_held over sums a K-sliced projection left in `parts` planes of gate and up,
// `plane` floats apart (bulk_moe_gate_up_bf16): each value's planes added in plane order from
// the first, in f32, then held as token_swiglu_held holds its one plane.
extern "C" __global__ void token_swiglu_held_parts(const float* __restrict__ gate,
                                                 const float* __restrict__ up,
                                                 float* __restrict__ out, int count, float limit,
                                                 int parts, unsigned long long plane) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        float g = gate[index];
        float u = up[index];
        for (int part = 1; part < parts; ++part) {
            g = __fadd_rn(g, gate[index + part * plane]);
            u = __fadd_rn(u, up[index + part * plane]);
        }
        out[index] = token_swiglu_held_value(g, u, limit);
    }
}

// A choice's output as the combine takes it: an f32 row held here on the read, a BF16 row (the
// same value, rounded where it was written) widened.
__device__ __forceinline__ float token_combine_choice(float value) { return token_held(value); }
__device__ __forceinline__ float token_combine_choice(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// A token's routed choices and its shared expert in the producer's BF16 types: each choice's
// output held (rounded here on the read, as token_swiglu_held rounds its gate and up) times its
// BF16 weight, rounded (bf16(bf16(y) bf16(w))), summed in f32 in ascending expert order (the
// host's order: GLM's router writes a token's slots in that order, so a null `indices` takes the
// slots as they stand; a softmax router writes them by score, and `indices` [rows][topk] orders
// them), the sum rounded once and the shared expert's held output added in BF16. A non-null
// `shared_gate` ([rows] f32 logits) first scales the shared row by the BF16 sigmoid of the BF16
// logit, in BF16 (bf16(shared * bf16(1 / (1 + e^-bf16(logit)))), Qwen's gated shared expert).
// y is [rows][topk][dim], weights [rows][weight_stride] (the first topk read), shared
// [rows][dim]; out [rows][dim] BF16 words. The host twin is forward/moe.rs stated_ffn_forward.
// grid (ceil(dim / 256), rows), 256 threads.
// WIDE takes the weight as the plain BF16 grouped-mm body does (`moe.py` 523-535): each held
// choice times its f32 weight in f32, unrounded, before the same f32 sum (the host's rule when
// the release neither quantises the experts' inputs nor types its router's weights).
// `rounded` rounds the sum after every add (`index_add_` into a BF16 row, `moe.combine =
// bfloat16`, Laguna's); a `scale` other than one multiplies the rounded routed sum in BF16 before
// the shared row is added (`moe.route_scale = routed_sum`: bf16(bf16(sum) scale)).
template <typename Y, bool WIDE = false>
__device__ __forceinline__ void token_combine_held_body(const Y* __restrict__ y,
                                                      const float* __restrict__ weights,
                                                      const float* __restrict__ shared,
                                                      const float* __restrict__ shared_gate,
                                                      const int* __restrict__ indices,
                                                      __nv_bfloat16* __restrict__ out, int dim,
                                                      int topk, int weight_stride,
                                                      bool rounded = false, float scale = 1.0f) {
    const int row = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= dim) {
        return;
    }
    const int* picks = indices != nullptr ? indices + (unsigned long long)row * topk : nullptr;
    float sum = 0.0f;
    // The (expert, slot) pair last summed; each step takes the smallest pair past it.
    long long last = -1;
    for (int step = 0; step < topk; ++step) {
        int slot = step;
        if (picks != nullptr) {
            long long best = -1;
            for (int candidate = 0; candidate < topk; ++candidate) {
                const long long key =
                    ((long long)(picks[candidate] + 1) << 32) | (long long)candidate;
                if (key > last && (best < 0 || key < best)) {
                    best = key;
                }
            }
            last = best;
            slot = (int)(best & 0xFFFFFFFFll);
        }
        const unsigned long long pair = (unsigned long long)row * topk + slot;
        const float weight = weights[(unsigned long long)row * weight_stride + slot];
        const float choice = token_combine_choice(y[pair * dim + column]);
        if constexpr (WIDE) {
            sum = __fadd_rn(sum, __fmul_rn(choice, weight));
        } else {
            sum = __fadd_rn(sum, token_held(__fmul_rn(choice, token_held(weight))));
            if (rounded) {
                sum = token_held(sum);
            }
        }
    }
    float routed = token_held(sum);
    if (scale != 1.0f) {
        routed = token_held(__fmul_rn(routed, scale));
    }
    const unsigned long long at = (unsigned long long)row * dim + column;
    float added = shared[at];
    if (shared_gate != nullptr) {
        const float logit = token_held(shared_gate[row]);
        const float scale = token_held(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-logit))));
        added = token_held(__fmul_rn(added, scale));
    }
    out[at] = __float2bfloat16_rn(__fadd_rn(routed, added));
}

extern "C" __global__ void token_combine_held(const float* __restrict__ y,
                                            const float* __restrict__ weights,
                                            const float* __restrict__ shared,
                                            const float* __restrict__ shared_gate,
                                            const int* __restrict__ indices,
                                            __nv_bfloat16* __restrict__ out, int dim, int topk,
                                            int weight_stride) {
    OPT_PDL_ENTRY();
    token_combine_held_body(y, weights, shared, shared_gate, indices, out, dim, topk,
                            weight_stride);
}

// token_combine_held with each choice weighed in f32 (WIDE): the same arguments.
extern "C" __global__ void token_combine_held_wide(const float* __restrict__ y,
                                                 const float* __restrict__ weights,
                                                 const float* __restrict__ shared,
                                                 const float* __restrict__ shared_gate,
                                                 const int* __restrict__ indices,
                                                 __nv_bfloat16* __restrict__ out, int dim,
                                                 int topk, int weight_stride) {
    OPT_PDL_ENTRY();
    token_combine_held_body<float, true>(y, weights, shared, shared_gate, indices, out, dim,
                                         topk, weight_stride);
}

// token_combine_held with the routed sum rounded after every add (`rounded` nonzero) and scaled
// by `scale` in BF16 before the shared row is added (doc 12 L3, Laguna's MoE): the same
// arguments, then those two.
extern "C" __global__ void token_combine_held_summed(const float* __restrict__ y,
                                                   const float* __restrict__ weights,
                                                   const float* __restrict__ shared,
                                                   const float* __restrict__ shared_gate,
                                                   const int* __restrict__ indices,
                                                   __nv_bfloat16* __restrict__ out, int dim,
                                                   int topk, int weight_stride, int rounded,
                                                   float scale) {
    OPT_PDL_ENTRY();
    token_combine_held_body(y, weights, shared, shared_gate, indices, out, dim, topk,
                            weight_stride, rounded != 0, scale);
}

// token_combine_held over choices stored as BF16 words (block_experts_q8_mma_bf16o's rows): the
// same sums, reading half the bytes.
extern "C" __global__ void token_combine_held_bf16y(const __nv_bfloat16* __restrict__ y,
                                                  const float* __restrict__ weights,
                                                  const float* __restrict__ shared,
                                                  const float* __restrict__ shared_gate,
                                                  const int* __restrict__ indices,
                                                  __nv_bfloat16* __restrict__ out, int dim,
                                                  int topk, int weight_stride) {
    OPT_PDL_ENTRY();
    token_combine_held_body(y, weights, shared, shared_gate, indices, out, dim, topk,
                            weight_stride);
}

// ---------------------------------------------------------------------------------------------
// The tensor-parallel exchange's fold, which the Qwen, Inkling and shared dense groups load from
// this image.
//
// This section once held the GLM-5.3-Flash kernels of a device arm deleted on 2026-11-26. They are
// kernels/decode_sm121.cu's now, run on DeepSeek-V4.1-Flash's base forward, and their host twin is
// the base's stated forward (crates/sparkflash-engine/src/forward/) with
// sparkflash_weights' mhc, linalg and topk. Where a comment says a kernel mirrors the host, it
// takes the host's operations in the host's order, each rounded on its own (__fmul_rn /
// __fadd_rn, so nvcc does not fuse them), and the accurate expf.
// ---------------------------------------------------------------------------------------------

// The two-shot exchange's sum: this rank's chunk of the TP all-reduce in place, the mHC post's
// Wire::F32 fold in ascending rank order from 0.0, this rank's own partial from `own` and every
// peer's from its slot of `slots` ([world][count], this rank's slot unread). The chunks are then
// shared, so every element is the one-shot exchange's sum. count is a multiple of 4. grid
// (ceil(count / 4 / TOKEN_BLOCK)).
extern "C" __global__ void token_sum_slots(float* __restrict__ own, const float* __restrict__ slots,
                                         long long count, int rank, int world) {
    OPT_PDL_ENTRY();
    const long long at = 4 * ((long long)blockIdx.x * blockDim.x + threadIdx.x);
    if (at >= count) {
        return;
    }
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int r = 0; r < world; ++r) {
        const float4 term = *reinterpret_cast<const float4*>(r == rank ? own + at
                                                                        : slots + r * count + at);
        sum = make_float4(__fadd_rn(sum.x, term.x), __fadd_rn(sum.y, term.y),
                          __fadd_rn(sum.z, term.z), __fadd_rn(sum.w, term.w));
    }
    *reinterpret_cast<float4*>(own + at) = sum;
}
