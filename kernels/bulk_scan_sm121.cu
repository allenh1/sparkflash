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

// Qwen3.8-Flash-Next (Qwen4-Exp) linear-attention scan kernels, TP=1.
//
// The Gated DeltaNet and Kimi Delta Attention recurrences, split out of
// kernels/bulk_prefill_sm121.cu into their own image so a model arm that only needs the scan
// loads only the scan:
//
//   - bulk_gdn_conv / bulk_gdn_conv_state: the causal depthwise conv, parallel over the chunk's
//     tokens instead of stepping through them; bulk_residual_conv and bulk_residual_conv_dynamic
//     are the same body with the residual convolution's tap sources and epilogue.
//   - bulk_gdn_prep / bulk_gdn_scan / bulk_gdn_gate: the Gated DeltaNet recurrence with the state in
//     registers, so a token step is two short FMA chains and two shuffle reductions instead of
//     three block-wide reductions.
//   - bulk_kda_prep / bulk_kda_scan: the same recurrence with Kimi Delta Attention's decay, one
//     factor a key channel (GLM-5.3-Flash), from the token cubin's token_kda_decay.
//
// This translation unit compiles on its own: it copies bulk_silu from the prefill image and
// includes the shared cp.async helpers and OPT_PDL_ENTRY instead of including qwen4_prefill.
//
// Attribution:
//   - Model architecture (Qwen4ExpForConditionalGeneration: Gated DeltaNet linear attention)
//     originates from Qwen/Qwen3.8-Flash-Next by the Qwen team at Alibaba Cloud and the vLLM
//     reference implementation (https://github.com/vllm-project/vllm, Apache-2.0). The Gated
//     DeltaNet recurrence is that of Yang, Kautz and Hatamizadeh, "Gated Delta Networks:
//     Improving Mamba2 with Delta Rule" (ICLR 2025), computed here as a sequential scan in the
//     same order as this crate's host oracle (src/forward.rs).
//   - Kimi Delta Attention's per-channel decay (bulk_kda_*) is the method of Kimi Team et al.,
//     "Kimi Linear: An Expressive, Efficient Attention Architecture" (arXiv:2510.26692), as Z.ai's
//     GLM-5.3-Flash release (MIT License) uses it; it is checked against the shared host delta
//     rule in crates/sparkflash-weights/src/linear_attention.rs.
//   - SM120/SM121 (DGX Spark GB10) cp.async tiling patterns draw on prior art from b12x
//     (https://github.com/local-inference-lab/b12x, flashinfer/experimental/b12x, Apache-2.0;
//     Luke Alonso @lukealonso, @original-el8, and contributors) and NVIDIA Flare
//     (https://github.com/NVIDIA/flare-local-inference, Apache-2.0), through the shared
//     kernels/opt_mma_*_sm121.cuh headers. See the root NOTICE file for full provenance details.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

// om_smem, om_cp16, om_commit and om_wait: the cp.async stage copy the scan pipelines with.
#include "opt_mma_common_sm121.cuh"
// Every bulk kernel opens with OPT_PDL_ENTRY: the host launches them with programmatic stream
// serialization, as it does the token cubin's.
#include "opt_pdl_sm121.cuh"
#include "token_common_sm121.cuh"

// The shared header's gate, under the name this image used.
#define bulk_silu token_silu

// A value as the producer's BF16 type holds it, round to nearest even: the `_held` entries store
// through it where a separate rounding pass (the tiled projection's `draft_round`) would follow.
__device__ __forceinline__ float bulk_held(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}


// ---------------------------------------------------------------------------------------------
// Gated DeltaNet.
// ---------------------------------------------------------------------------------------------

// The scan's geometry is a template parameter: (K_DIM, V_DIM) of (64, 64), (128, 128) and
// (128, 256) are instantiated, so a head geometry is no longer a source edit. The released
// Qwen configuration is (128, 128). A compile-time stride keeps the state cells a lane owns at
// immediate offsets from one base pointer, where a runtime stride had ptxas hold hoisted 64-bit
// addresses and spill.
#define BULK_GDN_TILE 8

// Four padding floats after every 32 keys, so the key quarters a warp reads at one offset sit on
// different banks. The staged row is q then k, each padded.
__device__ __forceinline__ int bulk_gdn_pad(int key) {
    return key + (key >> 5) * 4;
}

template <int K_DIM>
__device__ __forceinline__ constexpr int bulk_gdn_half() {
    return K_DIM + (K_DIM >> 3);
}

// The causal depthwise conv history a chunk carries (taps - 1 rows); the released configuration
// has four taps.
#define BULK_CONV_HISTORY 8

// The conv's raw input row j of the chunk, or for j < 0 the carried history row history + j.
__device__ __forceinline__ float bulk_conv_input(const float* __restrict__ raw,
                                                const float* __restrict__ state, int j,
                                                int history, int width, int column) {
    return j >= 0 ? raw[(unsigned long long)j * width + column]
                  : state[(unsigned long long)(history + j) * width + column];
}

// The causal depthwise conv1d over a whole chunk, one thread per (column, token): row t reads raw
// rows t - history .. t, and rows before the chunk from the carried history. The token kernel
// token_gdn_conv walks the chunk one token at a time per column and shifts the history through
// global memory at every step; this one has no step, and computes each output with the same
// products in the same order. Grid (width / 256, tokens), 256 threads; bulk_gdn_conv_state
// advances the history afterwards, whatever the form.
//
// The form is the tap source and the epilogue, a template argument:
//   - BULK_CONV_SILU (bulk_gdn_conv): the taps `weight[column][tap]`, oldest first, and SiLU of the
//     sum. The linear-attention mixers' (Gated DeltaNet, KDA) convolution, its expression as it
//     always was.
//   - BULK_CONV_RESIDUAL (bulk_residual_conv): the same taps, and the residual convolution's
//     epilogue `(sum + x) / sqrt(taps + 1)`, every product and sum rounded on its own, as the host
//     body `sparkflash_weights::short_conv::static_conv` takes them.
//   - BULK_CONV_RESIDUAL_DYNAMIC (bulk_residual_conv_dynamic): a tap a lag back is the static
//     `weight[lag][column]` (lag 0 the current row) plus the row's own projected
//     `dynamic[t][column / head_dim][lag]`, summed newest first and the current row last, with the
//     epilogue `(sum + x) / sqrt(2 taps + 1)`, as `short_conv::dynamic_conv` takes them.
#define BULK_CONV_SILU 0
#define BULK_CONV_RESIDUAL 1
#define BULK_CONV_RESIDUAL_DYNAMIC 2

// kHold: 0 stores the f32 value; BULK_HOLD_OUT rounds the stored value to BF16 (KDA's activated
// value; the static residual convolution's output on a BF16 stream); BULK_HOLD_TYPED (SiLU only)
// also rounds the sum before the SiLU, as a producer
// whose BF16 conv returns its sum and whose SiLU returns BF16 takes it (Gated DeltaNet's,
// modeling_qwen4_exp.py 598).
#define BULK_HOLD_OUT 1
#define BULK_HOLD_TYPED 2

template <int FORM, int kHold = 0>
__device__ __forceinline__ void bulk_depthwise_conv(const float* __restrict__ raw,
                                                    const float* __restrict__ state,
                                                    const __nv_bfloat16* __restrict__ weight,
                                                    const float* __restrict__ dynamic,
                                                    float* __restrict__ out, int width, int taps,
                                                    int head_dim) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (column >= width) {
        return;
    }
    const int history = taps - 1;
    float accumulator = 0.0f;
    if constexpr (FORM == BULK_CONV_SILU) {
        for (int tap = 0; tap < taps; ++tap) {
            const float source =
                bulk_conv_input(raw, state, t - (history - tap), history, width, column);
            accumulator += __bfloat162float(weight[column * taps + tap]) * source;
        }
        const float activated =
            bulk_silu(kHold == BULK_HOLD_TYPED ? bulk_held(accumulator) : accumulator);
        out[(unsigned long long)t * width + column] = kHold ? bulk_held(activated) : activated;
    } else if constexpr (FORM == BULK_CONV_RESIDUAL) {
        for (int tap = 0; tap < taps; ++tap) {
            const float source =
                bulk_conv_input(raw, state, t - (history - tap), history, width, column);
            accumulator = __fadd_rn(
                accumulator,
                __fmul_rn(__bfloat162float(weight[(unsigned long long)column * taps + tap]),
                          source));
        }
        const float current = raw[(unsigned long long)t * width + column];
        const float scale = 1.0f / sqrtf((float)(taps + 1));
        const float value = __fmul_rn(__fadd_rn(accumulator, current), scale);
        out[(unsigned long long)t * width + column] = kHold ? bulk_held(value) : value;
    } else {
        const int heads = width / head_dim;
        const int head = column / head_dim;
        if (head >= heads) {
            return;
        }
        const float* row_taps = dynamic + ((unsigned long long)t * heads + head) * taps;
        for (int lag = 1; lag < taps; ++lag) {
            const float tap = __fadd_rn(
                __bfloat162float(weight[(unsigned long long)lag * width + column]), row_taps[lag]);
            accumulator = __fadd_rn(
                accumulator,
                __fmul_rn(tap, bulk_conv_input(raw, state, t - lag, history, width, column)));
        }
        const float current = raw[(unsigned long long)t * width + column];
        const float tap = __fadd_rn(__bfloat162float(weight[column]), row_taps[0]);
        accumulator = __fadd_rn(accumulator, __fmul_rn(tap, current));
        const float scale = 1.0f / sqrtf((float)(2 * taps + 1));
        out[(unsigned long long)t * width + column] =
            __fmul_rn(__fadd_rn(accumulator, current), scale);
    }
}

extern "C" __global__ void bulk_gdn_conv(const float* __restrict__ raw,
                                        const float* __restrict__ state,
                                        const __nv_bfloat16* __restrict__ weight,
                                        float* __restrict__ out, int width, int taps) {
    OPT_PDL_ENTRY();
    bulk_depthwise_conv<BULK_CONV_SILU>(raw, state, weight, nullptr, out, width, taps, 1);
}

// bulk_gdn_conv with each convolved value held to BF16 on its store (KDA's conv output, which the
// producer returns in BF16).
extern "C" __global__ void bulk_gdn_conv_held(const float* __restrict__ raw,
                                             const float* __restrict__ state,
                                             const __nv_bfloat16* __restrict__ weight,
                                             float* __restrict__ out, int width, int taps) {
    OPT_PDL_ENTRY();
    bulk_depthwise_conv<BULK_CONV_SILU, BULK_HOLD_OUT>(raw, state, weight, nullptr, out, width,
                                                      taps, 1);
}

// bulk_gdn_conv in the producer's types (BULK_HOLD_TYPED): the sum and the SiLU each rounded to
// BF16 (sparkflash_weights::linear_attention's typed conv on a BF16 stream).
extern "C" __global__ void bulk_gdn_conv_typed(const float* __restrict__ raw,
                                              const float* __restrict__ state,
                                              const __nv_bfloat16* __restrict__ weight,
                                              float* __restrict__ out, int width, int taps) {
    OPT_PDL_ENTRY();
    bulk_depthwise_conv<BULK_CONV_SILU, BULK_HOLD_TYPED>(raw, state, weight, nullptr, out, width,
                                                        taps, 1);
}

extern "C" __global__ void bulk_residual_conv(const float* __restrict__ raw,
                                             const float* __restrict__ state,
                                             const __nv_bfloat16* __restrict__ weight,
                                             float* __restrict__ out, int width, int taps) {
    OPT_PDL_ENTRY();
    bulk_depthwise_conv<BULK_CONV_RESIDUAL>(raw, state, weight, nullptr, out, width, taps, 1);
}

// bulk_residual_conv with each output held to BF16 on its store: on a BF16 stream the sublayer's
// output convolution returns the stream's type, which a separate rounding pass gave before, bit
// for bit.
extern "C" __global__ void bulk_residual_conv_held(const float* __restrict__ raw,
                                                  const float* __restrict__ state,
                                                  const __nv_bfloat16* __restrict__ weight,
                                                  float* __restrict__ out, int width, int taps) {
    OPT_PDL_ENTRY();
    bulk_depthwise_conv<BULK_CONV_RESIDUAL, BULK_HOLD_OUT>(raw, state, weight, nullptr, out, width,
                                                          taps, 1);
}

// The static residual convolution straight into the stream it leaves into: the raw rows are the
// sublayer's reduced output as the BF16 wire carries it (bulk_residual_conv reads their f32
// widening, which is exact), and the value goes into `stream` the way the leave takes the
// separate output: with BULK_STREAM_ADD it is added (epilogue_residual_add's
// `__fadd_rn(stream, value)`), else it restarts the stream (a block start, whose push the caller
// has made). BULK_STREAM_HOLD holds the value to BF16 first (bulk_residual_conv_held's store),
// BULK_STREAM_HOLD_SUM the sum after (epilogue_residual_add_held's). Every product, sum and
// rounding is the separate kernels', in their order, so the stream takes the same bits; the
// widened copy, the separate output and the add's pass over both are gone. Grid (width / 256,
// rows), 256 threads; bulk_residual_conv_state_bf16 advances the history from the same rows.
#define BULK_STREAM_HOLD 1
#define BULK_STREAM_ADD 2
#define BULK_STREAM_HOLD_SUM 4

__device__ __forceinline__ float bulk_wire(const __nv_bfloat16* __restrict__ rows,
                                          unsigned long long at) {
    return __bfloat162float(rows[at]);
}

extern "C" __global__ void bulk_residual_conv_stream(const __nv_bfloat16* __restrict__ raw,
                                                    const float* __restrict__ state,
                                                    const __nv_bfloat16* __restrict__ weight,
                                                    float* __restrict__ stream, int width,
                                                    int taps, int mode) {
    OPT_PDL_ENTRY();
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (column >= width) {
        return;
    }
    const int history = taps - 1;
    float accumulator = 0.0f;
    for (int tap = 0; tap < taps; ++tap) {
        const int j = t - (history - tap);
        const float source = j >= 0 ? bulk_wire(raw, (unsigned long long)j * width + column)
                                    : state[(unsigned long long)(history + j) * width + column];
        accumulator = __fadd_rn(
            accumulator,
            __fmul_rn(__bfloat162float(weight[(unsigned long long)column * taps + tap]), source));
    }
    const unsigned long long at = (unsigned long long)t * width + column;
    const float current = bulk_wire(raw, at);
    const float scale = 1.0f / sqrtf((float)(taps + 1));
    float value = __fmul_rn(__fadd_rn(accumulator, current), scale);
    if (mode & BULK_STREAM_HOLD) {
        value = bulk_held(value);
    }
    if (mode & BULK_STREAM_ADD) {
        value = __fadd_rn(stream[at], value);
    }
    if (mode & BULK_STREAM_HOLD_SUM) {
        value = bulk_held(value);
    }
    stream[at] = value;
}

extern "C" __global__ void bulk_residual_conv_dynamic(const float* __restrict__ raw,
                                                     const float* __restrict__ state,
                                                     const __nv_bfloat16* __restrict__ weight,
                                                     const float* __restrict__ dynamic,
                                                     float* __restrict__ out, int width,
                                                     int taps, int head_dim) {
    OPT_PDL_ENTRY();
    if (head_dim <= 0) {
        return;
    }
    bulk_depthwise_conv<BULK_CONV_RESIDUAL_DYNAMIC>(raw, state, weight, dynamic, out, width, taps,
                                                    head_dim);
}

// Advance the conv history past a chunk of `batch` rows: row r becomes input row
// batch - history + r. When snapshot is non-null, region t of it (region_stride floats apart)
// receives the history as it stood after row t, for t < snapshot_rows, as token_gdn_conv writes it. Grid
// (width / 256), 256 threads; taps - 1 is at most BULK_CONV_HISTORY (the host checks).
template <typename Raw>
__device__ __forceinline__ void bulk_conv_state_body(const Raw* __restrict__ raw,
                                                     float* __restrict__ state, int width,
                                                     int taps, int batch,
                                                     float* __restrict__ snapshot,
                                                     int snapshot_rows,
                                                     long long region_stride) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int history = taps - 1;
    if (column >= width || history <= 0 || history > BULK_CONV_HISTORY) {
        return;
    }
    float carried[BULK_CONV_HISTORY];
#pragma unroll
    for (int r = 0; r < BULK_CONV_HISTORY; ++r) {
        if (r < history) {
            carried[r] = state[(unsigned long long)r * width + column];
        }
    }
    // Input row j, where the carried rows are j = -history .. -1.
    auto input = [&](int j) {
        float value = 0.0f;
#pragma unroll
        for (int r = 0; r < BULK_CONV_HISTORY; ++r) {
            if (r < history && j == r - history) {
                value = carried[r];
            }
        }
        if constexpr (sizeof(Raw) == 2) {
            return j >= 0 ? __bfloat162float(raw[(unsigned long long)j * width + column]) : value;
        } else {
            return j >= 0 ? raw[(unsigned long long)j * width + column] : value;
        }
    };
    if (snapshot != nullptr) {
        for (int at = 0; at < snapshot_rows && at < batch; ++at) {
            float* into = snapshot + (unsigned long long)at * region_stride;
            for (int r = 0; r < history; ++r) {
                into[(unsigned long long)r * width + column] = input(at - history + 1 + r);
            }
        }
    }
    for (int r = 0; r < history; ++r) {
        state[(unsigned long long)r * width + column] = input(batch - history + r);
    }
}

extern "C" __global__ void bulk_gdn_conv_state(const float* __restrict__ raw,
                                              float* __restrict__ state, int width, int taps,
                                              int batch, float* __restrict__ snapshot,
                                              int snapshot_rows, long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_conv_state_body(raw, state, width, taps, batch, snapshot, snapshot_rows, region_stride);
}

// bulk_gdn_conv_state over BF16 raw rows (bulk_residual_conv_stream's), each widened exactly.
extern "C" __global__ void bulk_residual_conv_state_bf16(const __nv_bfloat16* __restrict__ raw,
                                                        float* __restrict__ state, int width,
                                                        int taps, int batch,
                                                        float* __restrict__ snapshot,
                                                        int snapshot_rows,
                                                        long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_conv_state_body(raw, state, width, taps, batch, snapshot, snapshot_rows, region_stride);
}

// Per (token, key head): the L2-normalised query (also scaled by 1/sqrt(key_dim)) and key, laid
// out as the scan stages them; per (token, value head of the group): the decay factor and beta.
// With kChannel (Kimi Delta Attention) the decay is one factor a key channel, which the scan
// reads from token_kda_decay's buffer, so the head's factor is written as 1 and a, a_log and
// dt_bias are not read.
template <int K_DIM, bool kChannel, bool kHeld = false>
__device__ __forceinline__ void bulk_gdn_prep_body(
    const float* __restrict__ mixed, const float* __restrict__ a, const float* __restrict__ b,
    const __nv_bfloat16* __restrict__ a_log, const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ qk, float2* __restrict__ decay_beta, int key_width, int key_heads,
    int heads, int value_dim, int groups) {
    __shared__ float reduce[2][K_DIM / 32];
    const int kh = blockIdx.x;
    const int token = blockIdx.y;
    const int key = threadIdx.x;
    const int conv_width = key_width * 2 + heads * value_dim;
    const float* row = mixed + (unsigned long long)token * conv_width;
    const float q = row[kh * K_DIM + key];
    const float k = row[key_width + kh * K_DIM + key];
    float q_sum = q * q;
    float k_sum = k * k;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, offset);
        k_sum += __shfl_xor_sync(0xffffffffu, k_sum, offset);
    }
    if ((key & 31) == 0) {
        reduce[0][key >> 5] = q_sum;
        reduce[1][key >> 5] = k_sum;
    }
    __syncthreads();
    if constexpr (K_DIM == 128) {
        // The released geometry's pairwise order, preserved bit for bit.
        q_sum = (reduce[0][0] + reduce[0][1]) + (reduce[0][2] + reduce[0][3]);
        k_sum = (reduce[1][0] + reduce[1][1]) + (reduce[1][2] + reduce[1][3]);
    } else {
        q_sum = reduce[0][0] + reduce[0][1];
        k_sum = reduce[1][0] + reduce[1][1];
    }
    const float q_norm = rsqrtf(q_sum + 1e-6f);
    const float k_norm = rsqrtf(k_sum + 1e-6f);
    constexpr int kHalf = bulk_gdn_half<K_DIM>();
    constexpr int kRow = 2 * kHalf;
    float* out = qk + ((unsigned long long)token * key_heads + kh) * kRow;
    out[bulk_gdn_pad(key)] = q * q_norm * rsqrtf((float)K_DIM);
    out[kHalf + bulk_gdn_pad(key)] = k * k_norm;
    // Four pad floats after every 32 keys; zero them so the staged rows are fully defined. A
    // K of 128 has four groups (the released geometry), a K of 64 two.
    if (key < (K_DIM / 32) * 4) {
        const int group = key >> 2;
        const int within = key & 3;
        out[group * 36 + 32 + within] = 0.0f;
        out[kHalf + group * 36 + 32 + within] = 0.0f;
    }
    if (key < groups) {
        const int head = kh * groups + key;
        float factor = 1.0f;
        if constexpr (!kChannel) {
            const float decay =
                -__expf(__bfloat162float(a_log[head])) *
                logf(1.0f + __expf(a[(unsigned long long)token * heads + head] +
                                   __bfloat162float(dt_bias[head])));
            factor = __expf(decay);
        }
        const float beta = 1.0f / (1.0f + __expf(-b[(unsigned long long)token * heads + head]));
        decay_beta[(unsigned long long)token * heads + head] =
            make_float2(factor, kHeld ? bulk_held(beta) : beta);
    }
}

// Gated DeltaNet's prep: grid (key_heads, tokens), 128 threads (one per key).
extern "C" __global__ __launch_bounds__(128) void bulk_gdn_prep(
    const float* __restrict__ mixed, const float* __restrict__ a, const float* __restrict__ b,
    const __nv_bfloat16* __restrict__ a_log, const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ qk, float2* __restrict__ decay_beta, int key_width, int key_heads,
    int heads, int value_dim, int groups) {
    OPT_PDL_ENTRY();
    // key_width is the rank's whole key width; the scan's geometry is one head's, K_DIM.
    const int key_dim = key_heads > 0 ? key_width / key_heads : key_width;
    if (key_dim == 128) {
        bulk_gdn_prep_body<128, false>(mixed, a, b, a_log, dt_bias, qk, decay_beta, key_width,
                                      key_heads, heads, value_dim, groups);
    } else if (key_dim == 64) {
        bulk_gdn_prep_body<64, false>(mixed, a, b, a_log, dt_bias, qk, decay_beta, key_width,
                                     key_heads, heads, value_dim, groups);
    }
}

// bulk_gdn_prep with beta held to BF16 on its store (the producer's sigmoid of a BF16 logit,
// modeling_qwen4_exp.py 408); the decay factor stays f32.
extern "C" __global__ __launch_bounds__(128) void bulk_gdn_prep_held(
    const float* __restrict__ mixed, const float* __restrict__ a, const float* __restrict__ b,
    const __nv_bfloat16* __restrict__ a_log, const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ qk, float2* __restrict__ decay_beta, int key_width, int key_heads,
    int heads, int value_dim, int groups) {
    OPT_PDL_ENTRY();
    const int key_dim = key_heads > 0 ? key_width / key_heads : key_width;
    if (key_dim == 128) {
        bulk_gdn_prep_body<128, false, true>(mixed, a, b, a_log, dt_bias, qk, decay_beta,
                                            key_width, key_heads, heads, value_dim, groups);
    } else if (key_dim == 64) {
        bulk_gdn_prep_body<64, false, true>(mixed, a, b, a_log, dt_bias, qk, decay_beta,
                                           key_width, key_heads, heads, value_dim, groups);
    }
}

// Kimi Delta Attention's prep, for bulk_kda_scan: the same grid, beta only beside the q and k.
extern "C" __global__ __launch_bounds__(128) void bulk_kda_prep(
    const float* __restrict__ mixed, const float* __restrict__ b, float* __restrict__ qk,
    float2* __restrict__ decay_beta, int key_width, int key_heads, int heads, int value_dim,
    int groups) {
    OPT_PDL_ENTRY();
    const int key_dim = key_heads > 0 ? key_width / key_heads : key_width;
    if (key_dim == 128) {
        bulk_gdn_prep_body<128, true>(mixed, nullptr, b, nullptr, nullptr, qk, decay_beta,
                                     key_width, key_heads, heads, value_dim, groups);
    } else if (key_dim == 64) {
        bulk_gdn_prep_body<64, true>(mixed, nullptr, b, nullptr, nullptr, qk, decay_beta,
                                    key_width, key_heads, heads, value_dim, groups);
    }
}

// bulk_kda_prep with beta held to BF16 on its store (the producer's sigmoid of a BF16 logit). The
// factor beside it is 1, exact in BF16.
extern "C" __global__ __launch_bounds__(128) void bulk_kda_prep_held(
    const float* __restrict__ mixed, const float* __restrict__ b, float* __restrict__ qk,
    float2* __restrict__ decay_beta, int key_width, int key_heads, int heads, int value_dim,
    int groups) {
    OPT_PDL_ENTRY();
    const int key_dim = key_heads > 0 ? key_width / key_heads : key_width;
    if (key_dim == 128) {
        bulk_gdn_prep_body<128, true, true>(mixed, nullptr, b, nullptr, nullptr, qk, decay_beta,
                                           key_width, key_heads, heads, value_dim, groups);
    } else if (key_dim == 64) {
        bulk_gdn_prep_body<64, true, true>(mixed, nullptr, b, nullptr, nullptr, qk, decay_beta,
                                          key_width, key_heads, heads, value_dim, groups);
    }
}

// The recurrence, state in registers. Grid (heads, splits), 4 * V_DIM / splits threads (a
// multiple of 32): blockIdx.y owns 1 / splits of the head's value columns, warp w of it columns
// 8w..8w+7 of those, and the four lanes of a column split the 128 keys into quarters of 32, so a
// column's dot products are 32-term chains plus two shuffles. A value column's recurrence reads no
// other column, so the split changes no bit; it gives the SMs work when a rank holds few heads.
// The state is read once from `state` and written once per chunk to `state_out`, which may be
// `state` itself; a speculative verify leaves the state it read as it found it and its last row's
// in another buffer. `out` gets the raw (pre-norm) head output [token][heads * value_dim].
//
// The arithmetic is the host oracle's per element: S *= decay; memory = S . k; delta =
// (v - memory) * beta; S += k * delta; out = S . q. When snapshot is non-null, region t of it
// (region_stride floats apart) receives the state after row t, for t < snapshot_rows, as
// token_gdn_recur writes it.
//
// With kChannel (Kimi Delta Attention) S decays by one factor a key channel instead: `channel`
// is [batch][heads][K_DIM], token_kda_decay's factors, staged with the keys' padding so a
// lane's quarter reads them as it reads k.
template <int K_DIM, int V_DIM, bool kChannel>
__device__ __forceinline__ void bulk_gdn_scan_body(
    const float* __restrict__ qk, const float2* __restrict__ decay_beta,
    const float* __restrict__ channel, const float* __restrict__ mixed, const float* state,
    float* state_out, float* __restrict__ out, int key_width, int key_heads, int heads,
    int value_dim, int groups, int batch, float* __restrict__ snapshot, int snapshot_rows,
    long long region_stride) {
    constexpr int kHalf = bulk_gdn_half<K_DIM>();
    constexpr int kRow = 2 * kHalf;
    __shared__ __align__(16) float s_qk[2][BULK_GDN_TILE * kRow];
    __shared__ __align__(16) float s_v[2][BULK_GDN_TILE * V_DIM];
    __shared__ __align__(16) float2 s_db[2][BULK_GDN_TILE];
    __shared__ __align__(16) float s_cd[2][kChannel ? BULK_GDN_TILE * kHalf : 4];
    if (value_dim != V_DIM || (int)(blockDim.x * gridDim.y) != 4 * V_DIM ||
        (blockDim.x & 31u) != 0u) {
        return;
    }
    const int head = blockIdx.x;
    const int kh = head / groups;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    // This block's value columns start here; there are blockDim.x / 4 of them.
    const int first_column = blockIdx.y * (blockDim.x >> 2);
    const int column = first_column + (tid >> 5) * 8 + (lane >> 2);
    const int quarter = lane & 3;
    const int conv_width = key_width * 2 + heads * V_DIM;
    const int val_width = heads * V_DIM;
    const unsigned long long cells = (unsigned long long)K_DIM * V_DIM;
    // This lane's K_DIM / 4 cells: keys quarter*32 + i of `column`, V_DIM floats apart.
    constexpr int kCells = K_DIM / 4;
    const int quarter_key = quarter * kCells;
    const unsigned long long lane_cell = (unsigned long long)quarter_key * V_DIM + column;
    const float* recurrent = state + (unsigned long long)head * cells + lane_cell;

    float s[kCells];
#pragma unroll
    for (int i = 0; i < kCells; ++i) {
        s[i] = recurrent[i * V_DIM];
    }

    // This block's value columns in 16-byte chunks.
    const int v_chunks = blockDim.x >> 4;
    auto stage = [&](int buffer, int t0) {
        const int rows = min(BULK_GDN_TILE, batch - t0);
        // q / k: kRow floats a token, in 16-byte chunks.
        for (int c = tid; c < rows * (kRow / 4); c += blockDim.x) {
            const int r = c / (kRow / 4);
            const int within = c - r * (kRow / 4);
            const float* src =
                qk + ((unsigned long long)(t0 + r) * key_heads + kh) * kRow + within * 4;
            om_cp16(om_smem(&s_qk[buffer][r * kRow + within * 4]), src, true);
        }
        for (int c = tid; c < rows * v_chunks; c += blockDim.x) {
            const int r = c / v_chunks;
            const int within = c - r * v_chunks;
            const float* src = mixed + (unsigned long long)(t0 + r) * conv_width + key_width * 2 +
                               head * V_DIM + first_column + within * 4;
            om_cp16(om_smem(&s_v[buffer][r * V_DIM + first_column + within * 4]), src, true);
        }
        if (tid < rows) {
            s_db[buffer][tid] = decay_beta[(unsigned long long)(t0 + tid) * heads + head];
        }
        if constexpr (kChannel) {
            for (int c = tid; c < rows * (K_DIM / 4); c += blockDim.x) {
                const int r = c / (K_DIM / 4);
                const int within = c - r * (K_DIM / 4);
                const float* src = channel +
                                   ((unsigned long long)(t0 + r) * heads + head) * K_DIM +
                                   within * 4;
                om_cp16(om_smem(&s_cd[buffer][r * kHalf + bulk_gdn_pad(within * 4)]), src, true);
            }
        }
    };

    stage(0, 0);
    om_commit();
    int buffer = 0;
    for (int t0 = 0; t0 < batch; t0 += BULK_GDN_TILE) {
        if (t0 + BULK_GDN_TILE < batch) {
            stage(buffer ^ 1, t0 + BULK_GDN_TILE);
        }
        om_commit();
        om_wait<1>();
        __syncthreads();
        const int rows = min(BULK_GDN_TILE, batch - t0);
        for (int r = 0; r < rows; ++r) {
            const float* q = &s_qk[buffer][r * kRow + bulk_gdn_pad(quarter_key)];
            const float* k = q + kHalf;
            const float2 db = s_db[buffer][r];
            const float v = s_v[buffer][r * V_DIM + column];
            float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int i = 0; i < kCells; i += 4) {
                const float4 kk = *reinterpret_cast<const float4*>(&k[i]);
                if constexpr (kChannel) {
                    const float4 dd = *reinterpret_cast<const float4*>(
                        &s_cd[buffer][r * kHalf + bulk_gdn_pad(quarter_key) + i]);
                    s[i] *= dd.x;
                    s[i + 1] *= dd.y;
                    s[i + 2] *= dd.z;
                    s[i + 3] *= dd.w;
                } else {
                    s[i] *= db.x;
                    s[i + 1] *= db.x;
                    s[i + 2] *= db.x;
                    s[i + 3] *= db.x;
                }
                m[0] += s[i] * kk.x;
                m[1] += s[i + 1] * kk.y;
                m[2] += s[i + 2] * kk.z;
                m[3] += s[i + 3] * kk.w;
            }
            float memory = (m[0] + m[1]) + (m[2] + m[3]);
            memory += __shfl_xor_sync(0xffffffffu, memory, 1);
            memory += __shfl_xor_sync(0xffffffffu, memory, 2);
            const float delta = (v - memory) * db.y;
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int i = 0; i < kCells; i += 4) {
                const float4 kk = *reinterpret_cast<const float4*>(&k[i]);
                const float4 qq = *reinterpret_cast<const float4*>(&q[i]);
                s[i] += kk.x * delta;
                s[i + 1] += kk.y * delta;
                s[i + 2] += kk.z * delta;
                s[i + 3] += kk.w * delta;
                o[0] += s[i] * qq.x;
                o[1] += s[i + 1] * qq.y;
                o[2] += s[i + 2] * qq.z;
                o[3] += s[i + 3] * qq.w;
            }
            float output = (o[0] + o[1]) + (o[2] + o[3]);
            output += __shfl_xor_sync(0xffffffffu, output, 1);
            output += __shfl_xor_sync(0xffffffffu, output, 2);
            const int token = t0 + r;
            if (quarter == 0) {
                out[(unsigned long long)token * val_width + head * V_DIM + column] = output;
            }
            if (snapshot != nullptr && token < snapshot_rows) {
                float* destination = snapshot + (unsigned long long)token * region_stride +
                                     (unsigned long long)head * cells + lane_cell;
#pragma unroll
                for (int i = 0; i < kCells; ++i) {
                    destination[i * V_DIM] = s[i];
                }
            }
        }
        // No thread may still be reading this buffer when the stage after next lands in it.
        __syncthreads();
        buffer ^= 1;
    }
    float* recurrent_out = state_out + (unsigned long long)head * cells + lane_cell;
#pragma unroll
    for (int i = 0; i < kCells; ++i) {
        recurrent_out[i * V_DIM] = s[i];
    }
}

// Gated DeltaNet's scan: one factor a head, from bulk_gdn_prep's decay_beta, from the state in
// `state` to the state in `state_out`.
extern "C" __global__ __launch_bounds__(512) void bulk_gdn_scan(
    const float* __restrict__ qk, const float2* __restrict__ decay_beta,
    const float* __restrict__ mixed, const float* state, float* state_out,
    float* __restrict__ out, int key_width, int key_heads, int heads, int value_dim, int groups,
    int batch, float* __restrict__ snapshot, int snapshot_rows, long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_gdn_scan_body<128, 128, false>(qk, decay_beta, nullptr, mixed, state, state_out, out,
                                       key_width, key_heads, heads, value_dim, groups, batch,
                                       snapshot, snapshot_rows, region_stride);
}

// The (64, 64) and (128, 256) geometries, each its own entry so its launch bound sizes the
// register file for the block it actually runs: 256 and 1024 threads at one split.
extern "C" __global__ __launch_bounds__(256) void bulk_gdn_scan_64_64(
    const float* __restrict__ qk, const float2* __restrict__ decay_beta,
    const float* __restrict__ mixed, const float* state, float* state_out,
    float* __restrict__ out, int key_width, int key_heads, int heads, int value_dim, int groups,
    int batch, float* __restrict__ snapshot, int snapshot_rows, long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_gdn_scan_body<64, 64, false>(qk, decay_beta, nullptr, mixed, state, state_out, out,
                                     key_width, key_heads, heads, value_dim, groups, batch,
                                     snapshot, snapshot_rows, region_stride);
}

extern "C" __global__ __launch_bounds__(512) void bulk_gdn_scan_128_256(
    const float* __restrict__ qk, const float2* __restrict__ decay_beta,
    const float* __restrict__ mixed, const float* state, float* state_out,
    float* __restrict__ out, int key_width, int key_heads, int heads, int value_dim, int groups,
    int batch, float* __restrict__ snapshot, int snapshot_rows, long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_gdn_scan_body<128, 256, false>(qk, decay_beta, nullptr, mixed, state, state_out, out,
                                       key_width, key_heads, heads, value_dim, groups, batch,
                                       snapshot, snapshot_rows, region_stride);
}

// Kimi Delta Attention's scan: one factor a key channel from `channel_decay`, beta from
// bulk_kda_prep's decay_beta. The same grid and threads as bulk_gdn_scan.
extern "C" __global__ __launch_bounds__(512) void bulk_kda_scan(
    const float* __restrict__ qk, const float2* __restrict__ decay_beta,
    const float* __restrict__ channel_decay, const float* __restrict__ mixed,
    float* __restrict__ state, float* __restrict__ out, int key_width, int key_heads, int heads,
    int value_dim, int groups, int batch, float* __restrict__ snapshot, int snapshot_rows,
    long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_gdn_scan_body<128, 128, true>(qk, decay_beta, channel_decay, mixed, state, state, out,
                                      key_width, key_heads, heads, value_dim, groups, batch,
                                      snapshot, snapshot_rows, region_stride);
}

extern "C" __global__ __launch_bounds__(256) void bulk_kda_scan_64_64(
    const float* __restrict__ qk, const float2* __restrict__ decay_beta,
    const float* __restrict__ channel_decay, const float* __restrict__ mixed,
    float* __restrict__ state, float* __restrict__ out, int key_width, int key_heads, int heads,
    int value_dim, int groups, int batch, float* __restrict__ snapshot, int snapshot_rows,
    long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_gdn_scan_body<64, 64, true>(qk, decay_beta, channel_decay, mixed, state, state, out,
                                    key_width, key_heads, heads, value_dim, groups, batch,
                                    snapshot, snapshot_rows, region_stride);
}

extern "C" __global__ __launch_bounds__(512) void bulk_kda_scan_128_256(
    const float* __restrict__ qk, const float2* __restrict__ decay_beta,
    const float* __restrict__ channel_decay, const float* __restrict__ mixed,
    float* __restrict__ state, float* __restrict__ out, int key_width, int key_heads, int heads,
    int value_dim, int groups, int batch, float* __restrict__ snapshot, int snapshot_rows,
    long long region_stride) {
    OPT_PDL_ENTRY();
    bulk_gdn_scan_body<128, 256, true>(qk, decay_beta, channel_decay, mixed, state, state, out,
                                      key_width, key_heads, heads, value_dim, groups, batch,
                                      snapshot, snapshot_rows, region_stride);
}

// The gated RMSNorm on the scan's raw head outputs, as token_gdn_recur's tail computes it.
// Grid (heads, tokens), value_dim threads (a multiple of 32, at most 1024).
//
// kHold: 0 is f32 throughout; BULK_HOLD_OUT reads the scan's output and stores the norm's in BF16
// (KDA's); BULK_HOLD_TYPED also rounds the normed value and its product with the gain, as the
// producer's gated RMSNorm returns each (modeling_qwen4_exp.py 195-204,
// sparkflash_weights::linear_attention::rms_norm_gated_rounded).
template <int kHold>
__device__ __forceinline__ void bulk_gated_norm(const float* __restrict__ raw,
                                                const float* __restrict__ z,
                                                const __nv_bfloat16* __restrict__ norm,
                                                float* __restrict__ out, int heads, int value_dim,
                                                float eps, int sigmoid_gate) {
    __shared__ float reduce[32];
    const int head = blockIdx.x;
    const int token = blockIdx.y;
    const int c = threadIdx.x;
    const unsigned long long at = ((unsigned long long)token * heads + head) * value_dim + c;
    // Held, the scan's raw output is read as the producer returns it, in BF16.
    const float value = kHold ? bulk_held(raw[at]) : raw[at];
    float sum = value * value;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if ((c & 31) == 0) {
        reduce[c >> 5] = sum;
    }
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < (value_dim >> 5); ++w) {
        total += reduce[w];
    }
    const float out_scale = rsqrtf(total / (float)value_dim + eps);
    const float normed =
        kHold == BULK_HOLD_TYPED
            ? bulk_held(bulk_held(value * out_scale) * __bfloat162float(norm[c]))
            : value * out_scale * __bfloat162float(norm[c]);
    const float gated = z[at];
    const float activated = sigmoid_gate ? (1.0f / (1.0f + __expf(-gated))) : bulk_silu(gated);
    const float gated_out = normed * activated;
    out[at] = kHold ? bulk_held(gated_out) : gated_out;
}

extern "C" __global__ void bulk_gdn_gate(const float* __restrict__ raw,
                                        const float* __restrict__ z,
                                        const __nv_bfloat16* __restrict__ norm,
                                        float* __restrict__ out, int heads, int value_dim,
                                        float eps, int sigmoid_gate) {
    OPT_PDL_ENTRY();
    bulk_gated_norm<0>(raw, z, norm, out, heads, value_dim, eps, sigmoid_gate);
}

// bulk_gdn_gate with the scan's output read as BF16 and the gated norm's output stored as BF16
// (KDA's, `modeling_glm5_next.py` 357-391): the two holds a held layer's chunk takes around it.
extern "C" __global__ void bulk_gdn_gate_held(const float* __restrict__ raw,
                                             const float* __restrict__ z,
                                             const __nv_bfloat16* __restrict__ norm,
                                             float* __restrict__ out, int heads, int value_dim,
                                             float eps, int sigmoid_gate) {
    OPT_PDL_ENTRY();
    bulk_gated_norm<BULK_HOLD_OUT>(raw, z, norm, out, heads, value_dim, eps, sigmoid_gate);
}

// bulk_gdn_gate in the producer's types (BULK_HOLD_TYPED): Gated DeltaNet's on a BF16 stream.
extern "C" __global__ void bulk_gdn_gate_typed(const float* __restrict__ raw,
                                              const float* __restrict__ z,
                                              const __nv_bfloat16* __restrict__ norm,
                                              float* __restrict__ out, int heads, int value_dim,
                                              float eps, int sigmoid_gate) {
    OPT_PDL_ENTRY();
    bulk_gated_norm<BULK_HOLD_TYPED>(raw, z, norm, out, heads, value_dim, eps, sigmoid_gate);
}
