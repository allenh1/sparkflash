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

// GLM-5.3-Flash (Z.ai) decode/token kernels, TP=1.
//
// These kernels used to sit at the end of kernels/token_sm121.cu, which the GLM arm loaded
// with the Qwen token image. They now have their own translation unit and cubin so the Qwen token
// image carries no GLM decode kernel: the hyper-connection mixers (token_mhc_*), the clamped SwiGLU,
// the noaux_tc router, LayerNorm, the indexer's pool/score/pick, the absorbed MLA over the
// compressed latent, and the tiled decode GEMV wrappers GLM loads (token_gemv_tiled_bf16_parts,
// token_gemv_tiled_e4m3_block, token_expert_gemv_e4m3_block and token_prefetch_l2). The shared token
// kernels (embedding, argmax, BF16/FP8 GEMV, norm, scan, combine) stay in the Qwen image, which
// also keeps the tiled GEMV body Qwen instantiates; this file carries an inline copy of that body
// for its wrappers, so no external symbol is defined twice.
//
// Attribution:
//   - These kernels compute Z.ai's GLM-5.3-Flash release (MIT License) as its reference
//     implementation in Hugging Face Transformers (Apache-2.0) does, read for the arithmetic; no
//     source is copied. The hyper-connection mixers are mHC (Xie et al., arXiv:2512.24880) and
//     the indexer is DeepSeek Sparse Attention's (DeepSeek-V3.2, arXiv:2512.02556) with
//     GLM-5.3-Flash's k-pool. The absorbed MLA is DeepSeek-V2's MLA (arXiv:2405.04434), of which
//     GLM-5.3-Flash releases the NoPE form.
//   - SM120/SM121 (DGX Spark GB10) kernel design and local-inference execution patterns draw on
//     prior art from b12x (https://github.com/local-inference-lab/b12x,
//     flashinfer/experimental/b12x, Apache-2.0; Luke Alonso @lukealonso, @original-el8, and
//     contributors) and NVIDIA Flare (https://github.com/NVIDIA/flare-local-inference, Apache-2.0).
//     See the root NOTICE file for full provenance details.
//
// The arithmetic mirrors the base's stated host forward
// (crates/sparkflash-model-deepseek-v41/src/forward/; the GLM arm's forward.rs until its crate was
// deleted on 2026-11-26), which is the host reference oracle. Each kernel
// is named token_* and is loaded by name from the cubin, so a missing symbol is a load error rather
// than a silent wrong launch.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "prefetch_sm121.cuh"
#include "quant_decode_sm121.cuh"
#include "opt_pdl_sm121.cuh"
#include "token_common_sm121.cuh"
#include "shared_swiglu_sm121.cuh"
#include "token_gemv_sm121.cuh"
// The shared bulk-prefill tile body: its few-row (token) form is the FP8 dense projection's
// decode body below.
#include "shared_prefill_mma_sm121.cuh"
#include "bf16_packed_sm121.cuh"

// A value narrowed to BF16 round-to-nearest-even and widened back: the producer's BF16 module
// output, held in an f32 register (quant::bf16_round).
__device__ __forceinline__ float token_bf16r(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

#define TOKEN_BLOCK 256
#define TOKEN_MAX_SELECTED 2304
#define TOKEN_MAX_EXPERTS 512
#define TOKEN_MAX_TOPK 64

#define token_e4m3 spark_fp8_e4m3_decode

// The FP8 tile body's few-row form (a decode step, a speculative verify, a short chunk), on the
// shared tile's MMA chain: one CTA 32 output columns by up to SPM_ROWS_MAX token rows, a row
// the FP8 tile's bits - the same E4M3 -> bf16 words, the same head-then-remainder chain over
// K, and GLM's f32 128 x 128 block scale folded in ascending block order. The grid is
// (cols / 32, 1, 1) rounded up, 128 threads; cols must be a multiple of 8 and inner of 128.
extern "C" __global__ __launch_bounds__(128) void decode_fp8b128_rows(
    const uint8_t* __restrict__ w, const float* __restrict__ ws, const float* __restrict__ a,
    float* __restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    OPT_PDL_ENTRY();
    SpmRowsFp8<float> stage{w, ws, inner};
    shared_prefill_mma_rows_body<true>(stage, a, out, cols, inner, tokens);
}

// The budget selection for GLM-5.3-Flash's indexer (topk::top_pools with the tail always kept);
// token_qsa_pick's variant stays in the attention image.
extern "C" __global__ void token_sparse_pick(const float* scores, int* selected, int* count,
                                        int position, int ratio, int budget, int score_stride,
                                        int select_stride) {
    OPT_PDL_ENTRY();
    token_pick_pools(scores, selected, count, position, ratio, budget, score_stride, select_stride,
                   true);
}

// ---------------------------------------------------------------------------------------------
// GLM-5.3-Flash's MLA over the compressed latent, instead of over the expanded per-head keys and
// values token_attn read.
//
// The expanded form ran kv_b on the normed latent and cached heads * (nope + value) floats a
// position: 8,192 at the release's geometry on one rank of four, against the 512 the latent it
// expands already holds. Caching the latent instead, and folding kv_b into the two matmuls
// attention already makes, is MLA absorption (DeepSeek-V2's MLA, arXiv:2405.04434, of which
// GLM-5.3-Flash releases the NoPE form):
//
//   k[h][j] = sum_c kv_b[h * (nope + value) + j][c] * c_kv[c]           j < nope
//   v[h][j] = sum_c kv_b[h * (nope + value) + nope + j][c] * c_kv[c]    j < value
//
// so a score is
//
//   sum_j q[h][j] k[h][j] = (sum_j q[h][j] kv_b[h * (nope + value) + j][c]) . c_kv
//
// the query projected into the latent space once a row, and a value is
//
//   sum_slot p[slot] v[h][slot] = kv_b[h * (nope + value) + nope + j] . (sum_slot p[slot] c_kv[slot])
//
// the weighted latent sum projected once a row. Both absorbed operands are this rank's own kv_b
// rows, dequantised once at load, so no kernel here reads the checkpoint's FP8 codes.
//
// The cache is the release's own E4M3 activation: 512 codes and one f32 scale a 128-column block a
// position a layer, 528 bytes, against the expanded form's 2,048. The quantisation is the one the
// FP8 GEMV applied to the latent, so the products are exactly the expansion's - the codes and
// scales are the values it would have multiplied. A configuration without dynamic activation
// quantisation (a BF16 release) caches the latent as f32 instead, and the attention reads either.
#define TOKEN_SPARSE_MAX_LATENT 512

// One row's normed latent into an f32 cache, for a configuration whose FP8 projections do not
// quantise their activations (a BF16 release). grid (rows).
extern "C" __global__ void token_sparse_mla_cache(const float* __restrict__ latent,
                                             float* __restrict__ cache, int base, int rows,
                                             int width) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || width > TOKEN_SPARSE_MAX_LATENT) {
        return;
    }
    const float* src = latent + (unsigned long long)row * width;
    float* dst = cache + (unsigned long long)(base + row) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// One row's normed latent into the E4M3 cache: per 128-column block the release's quantisation,
// the largest magnitude times 1/448 as the scale (spark_e4m3_tile_scale), each value over it rounded to the nearest code, and
// the scale kept beside the codes. grid (rows), TOKEN_FP8_BLOCK threads: a warp a block, four values
// a lane.
extern "C" __global__ void token_sparse_mla_cache_fp8(const float* __restrict__ latent,
                                                 unsigned char* __restrict__ codes,
                                                 float* __restrict__ scales, int base, int rows,
                                                 int width) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || width > TOKEN_SPARSE_MAX_LATENT || width % TOKEN_FP8_BLOCK != 0) {
        return;
    }
    const float* src = latent + (unsigned long long)row * width;
    unsigned char* dst = codes + (unsigned long long)(base + row) * width;
    float* scl = scales + (unsigned long long)(base + row) * (width / TOKEN_FP8_BLOCK);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int start = warp * TOKEN_FP8_BLOCK; start < width; start += warps * TOKEN_FP8_BLOCK) {
        const float4 value = *reinterpret_cast<const float4*>(src + start + lane * 4);
        float largest = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                              fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
        }
        const float scale = spark_e4m3_tile_scale(largest);
        if (lane == 0) {
            scl[start / TOKEN_FP8_BLOCK] = scale;
        }
        unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        if (scale != 0.0f) {
            c0 = __nv_cvt_float_to_fp8(value.x / scale, __NV_SATFINITE, __NV_E4M3);
            c1 = __nv_cvt_float_to_fp8(value.y / scale, __NV_SATFINITE, __NV_E4M3);
            c2 = __nv_cvt_float_to_fp8(value.z / scale, __NV_SATFINITE, __NV_E4M3);
            c3 = __nv_cvt_float_to_fp8(value.w / scale, __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uchar4*>(dst + start + lane * 4) =
            make_uchar4((unsigned char)c0, (unsigned char)c1, (unsigned char)c2,
                        (unsigned char)c3);
    }
}

// One cached latent, decoded as the release's activation: the E4M3 code times its 128-column
// block's scale, or the f32 cache when the configuration does not quantise.
__device__ __forceinline__ float token_sparse_mla_at(const float* __restrict__ latent,
                                                const unsigned char* __restrict__ codes,
                                                const float* __restrict__ scales, int width,
                                                int row, int column, int quantise) {
    if (quantise) {
        return token_e4m3(codes[(unsigned long long)row * width + column]) *
               scales[(unsigned long long)row * (width / TOKEN_FP8_BLOCK) +
                      column / TOKEN_FP8_BLOCK];
    }
    return latent[(unsigned long long)row * width + column];
}

// The operands the absorbed MLA's serial sums load at once before they fold them in, in order:
// the sums are the same, and a thread has that many loads in flight instead of one.
#define TOKEN_SPARSE_MLA_AHEAD 8

// The query half of the absorption: q_abs[row][head][c] = sum_j q[row][head][j] * kv_b[h][j][c],
// kv_b's key rows, [nope][latent] a head. grid (heads, rows, latent / blockDim.x rounded up):
// thread threadIdx.x of z-block z owns latent column z * blockDim.x + threadIdx.x, so a warp's
// reads of the weight are consecutive words and its reads of the query one broadcast. With
// `stated` the query is read as the producer's BF16 q_b output.
extern "C" __global__ void token_sparse_mla_absorb(const float* __restrict__ q,
                                              const float* __restrict__ kv_b,
                                              float* __restrict__ q_abs, int base, int nope,
                                              int value, int latent, int stated) {
    OPT_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row = base + blockIdx.y;
    const int c = blockIdx.z * blockDim.x + threadIdx.x;
    if (latent > TOKEN_SPARSE_MAX_LATENT || c >= latent) {
        return;
    }
    const float* qh = q + ((unsigned long long)row * gridDim.x + head) * nope;
    const float* wc = kv_b + (unsigned long long)head * (nope + value) * latent + c;
    float acc = 0.0f;
    int j = 0;
    for (; j + TOKEN_SPARSE_MLA_AHEAD <= nope; j += TOKEN_SPARSE_MLA_AHEAD) {
        float w[TOKEN_SPARSE_MLA_AHEAD];
#pragma unroll
        for (int k = 0; k < TOKEN_SPARSE_MLA_AHEAD; ++k) {
            w[k] = wc[(unsigned long long)(j + k) * latent];
        }
#pragma unroll
        for (int k = 0; k < TOKEN_SPARSE_MLA_AHEAD; ++k) {
            acc = fmaf(w[k], stated ? token_bf16r(qh[j + k]) : qh[j + k], acc);
        }
    }
    for (; j < nope; ++j) {
        acc = fmaf(wc[(unsigned long long)j * latent], stated ? token_bf16r(qh[j]) : qh[j], acc);
    }
    q_abs[((unsigned long long)row * gridDim.x + head) * latent + c] = acc;
}

// The attention and the value half together: a f32 softmax over the selected latents, then the
// weighted latent sum projected by kv_b's value rows, which a head keeps transposed after its key
// rows ([latent][value]) so a warp's reads of them are consecutive words. grid (heads, rows),
// TOKEN_BLOCK threads. The score and softmax phases are token_attn's, over the latent instead of an
// expanded key. The decode step runs it split four ways (token_sparse_mla_scores below); this kernel
// is the bits the split is held to (tests/glm_kernels.rs).
extern "C" __global__ void token_sparse_mla_attend(const float* __restrict__ q_abs,
                                              const float* __restrict__ latent_cache,
                                              const unsigned char* __restrict__ codes,
                                              const float* __restrict__ scales,
                                              const float* __restrict__ kv_b,
                                              const int* __restrict__ selected,
                                              const int* __restrict__ selected_count,
                                              float* __restrict__ out, int base, int nope,
                                              int value, int latent, int select_stride,
                                              int quantise) {
    OPT_PDL_ENTRY();
    __shared__ float logits[TOKEN_MAX_SELECTED];
    __shared__ float reduce[TOKEN_BLOCK];
    __shared__ float mixed[TOKEN_SPARSE_MAX_LATENT];
    const int head = blockIdx.x;
    const int row = base + blockIdx.y;
    const int* sel = selected + (unsigned long long)row * select_stride;
    const int nsel = selected_count[row];
    if (latent > TOKEN_SPARSE_MAX_LATENT) {
        return;
    }
    const float* qh = q_abs + ((unsigned long long)row * gridDim.x + head) * latent;
    const float* wv = kv_b + (unsigned long long)head * (nope + value) * latent +
                      (unsigned long long)nope * latent;
    float* oh = out + ((unsigned long long)row * gridDim.x + head) * value;
    if (nsel <= 0) {
        // Before the indexer has a full block there is nothing to attend over, and the reference
        // keeps the row at zero rather than leaving the buffer untouched.
        for (int j = threadIdx.x; j < value; j += blockDim.x) {
            oh[j] = 0.0f;
        }
        return;
    }
    if (nsel > TOKEN_MAX_SELECTED) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const float scale = sqrtf((float)nope);

    for (int slot = warp; slot < nsel; slot += warps) {
        const int at = sel[slot];
        float dot = 0.0f;
        for (int c = lane; c < latent; c += 32) {
            dot += qh[c] * token_sparse_mla_at(latent_cache, codes, scales, latent, at, c, quantise);
        }
        dot = token_warp_sum(dot);
        if (lane == 0) {
            logits[slot] = dot / scale;
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
        local_max = fmaxf(local_max, logits[slot]);
    }
    const float maximum = token_block_max(local_max, reduce);
    float local_sum = 0.0f;
    for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
        const float weight = __expf(logits[slot] - maximum);
        logits[slot] = weight;
        local_sum += weight;
    }
    const float total = token_block_sum(local_sum, reduce);

    for (int c = threadIdx.x; c < latent; c += blockDim.x) {
        float accumulator = 0.0f;
        int slot = 0;
        for (; slot + TOKEN_SPARSE_MLA_AHEAD <= nsel; slot += TOKEN_SPARSE_MLA_AHEAD) {
            float x[TOKEN_SPARSE_MLA_AHEAD];
#pragma unroll
            for (int k = 0; k < TOKEN_SPARSE_MLA_AHEAD; ++k) {
                x[k] = token_sparse_mla_at(latent_cache, codes, scales, latent, sel[slot + k], c,
                                      quantise);
            }
#pragma unroll
            for (int k = 0; k < TOKEN_SPARSE_MLA_AHEAD; ++k) {
                accumulator = fmaf(logits[slot + k], x[k], accumulator);
            }
        }
        for (; slot < nsel; ++slot) {
            accumulator =
                fmaf(logits[slot],
                     token_sparse_mla_at(latent_cache, codes, scales, latent, sel[slot], c, quantise),
                     accumulator);
        }
        mixed[c] = accumulator / total;
    }
    __syncthreads();

    for (int j = threadIdx.x; j < value; j += blockDim.x) {
        const float* wj = wv + j;
        float accumulator = 0.0f;
        int c = 0;
        for (; c + TOKEN_SPARSE_MLA_AHEAD <= latent; c += TOKEN_SPARSE_MLA_AHEAD) {
            float w[TOKEN_SPARSE_MLA_AHEAD];
#pragma unroll
            for (int k = 0; k < TOKEN_SPARSE_MLA_AHEAD; ++k) {
                w[k] = wj[(unsigned long long)(c + k) * value];
            }
#pragma unroll
            for (int k = 0; k < TOKEN_SPARSE_MLA_AHEAD; ++k) {
                accumulator = fmaf(w[k], mixed[c + k], accumulator);
            }
        }
        for (; c < latent; ++c) {
            accumulator = fmaf(wj[(unsigned long long)c * value], mixed[c], accumulator);
        }
        oh[j] = accumulator;
    }
}

// token_sparse_mla_attend's attention in four launches, so a full selection spreads over the GPU. The
// one kernel runs a block a head and a row: 16 of 48 SMs at a one-row step, each gathering its
// 2,048 selected latents one after another, twice, 1.3-1.8 ms a launch past 2k positions. Every sum
// here keeps the order it has there and every reduction its tree, so the outputs are its bits:
//
//   token_sparse_mla_scores   a warp a selected position: its latent is read once for every head;
//   token_sparse_mla_softmax  the attend kernel's softmax, the weights over the logits in place;
//   token_sparse_mla_mix      the weighted latent sum, a lane a latent column and a warp a head;
//   token_sparse_mla_project  the value projection, every row of a run over one read of kv_b.
//
// The logits are [row][head][TOKEN_MAX_SELECTED], the mixed latents [row][head][latent], and the
// softmax sums [row][head].
// Heads one blockIdx.z tile stages. A tile size, not a rank cap: the host launches
// heads.div_ceil(TOKEN_SPARSE_MLA_HEADS) of them and the body masks the last partial tile.
#define TOKEN_SPARSE_MLA_HEADS 16

// token_sparse_mla_at in two halves, so a thread's gathers are all in flight before the first is
// decoded: the load of a cached latent's word (its E4M3 code, or the f32 cache's bits) and block
// scale, then the decode, the same product. The position and column are clamped in range by the
// caller, so every load is unconditional.
__device__ __forceinline__ void token_sparse_mla_load(const float* __restrict__ latent_cache,
                                                 const unsigned char* __restrict__ codes,
                                                 const float* __restrict__ scales, int width,
                                                 int row, int column, int quantise,
                                                 unsigned int& word, float& scale) {
    if (quantise) {
        word = codes[(unsigned long long)row * width + column];
        scale = scales[(unsigned long long)row * (width / TOKEN_FP8_BLOCK) +
                       column / TOKEN_FP8_BLOCK];
    } else {
        word = __float_as_uint(latent_cache[(unsigned long long)row * width + column]);
        scale = 1.0f;
    }
}

__device__ __forceinline__ float token_sparse_mla_decode(unsigned int word, float scale,
                                                    int quantise) {
    return quantise ? token_e4m3((unsigned char)word) * scale : __uint_as_float(word);
}
#define TOKEN_SPARSE_MLA_SCORE_SLOTS 64
#define TOKEN_SPARSE_MLA_MIX_TILE 128
#define TOKEN_SPARSE_MLA_MIX_HEADS 8
#define TOKEN_SPARSE_MLA_PROJECT_ROWS 8
#define TOKEN_SPARSE_MLA_PROJECT_AHEAD 32

// The logits: grid (TOKEN_MAX_SELECTED / TOKEN_SPARSE_MLA_SCORE_SLOTS, rows, ceil(heads /
// TOKEN_SPARSE_MLA_HEADS)), TOKEN_BLOCK threads. blockIdx.z is one TOKEN_SPARSE_MLA_HEADS-head tile, so a
// rank's head count is not capped at 16. A lane sums its columns lane, lane + 32, ... and the warp
// folds them as the attend kernel's warp does.
extern "C" __global__ void token_sparse_mla_scores(const float* __restrict__ q_abs,
                                              const float* __restrict__ latent_cache,
                                              const unsigned char* __restrict__ codes,
                                              const float* __restrict__ scales,
                                              const int* __restrict__ selected,
                                              const int* __restrict__ selected_count,
                                              float* __restrict__ logits, int base, int heads,
                                              int nope, int latent, int select_stride,
                                              int quantise) {
    OPT_PDL_ENTRY();
    __shared__ float query[TOKEN_SPARSE_MLA_HEADS * TOKEN_SPARSE_MAX_LATENT];
    const int row = base + blockIdx.y;
    const int nsel = selected_count[row];
    const int first = blockIdx.x * TOKEN_SPARSE_MLA_SCORE_SLOTS;
    const int head_base = (int)blockIdx.z * TOKEN_SPARSE_MLA_HEADS;
    const int local_heads =
        heads > head_base ? min(TOKEN_SPARSE_MLA_HEADS, heads - head_base) : 0;
    if (local_heads <= 0 || latent > TOKEN_SPARSE_MAX_LATENT || nsel > TOKEN_MAX_SELECTED ||
        first >= nsel) {
        return;
    }
    // Every load of the staging in flight at once, and each warp's positions in one load.
    const float4* q = reinterpret_cast<const float4*>(
        q_abs + (unsigned long long)row * heads * latent +
        (unsigned long long)head_base * latent);
    float4* staged = reinterpret_cast<float4*>(query);
#pragma unroll 8
    for (int i = threadIdx.x; i < local_heads * latent / 4; i += blockDim.x) {
        staged[i] = q[i];
    }
    const int* sel = selected + (unsigned long long)row * select_stride;
    float* out = logits + (unsigned long long)row * heads * TOKEN_MAX_SELECTED;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const float scale = sqrtf((float)nope);
    const int last = min(first + TOKEN_SPARSE_MLA_SCORE_SLOTS, nsel);
    const int mine = first + warp + warps * lane;
    const int positions = mine < last ? sel[mine] : 0;
    __syncthreads();
    // A warp scores GROUP positions at once, so each staged query word it reads serves all of
    // them; each (head, position) sum is still a lane's columns in order, then the warp's fold.
    constexpr int SPAN = TOKEN_SPARSE_MAX_LATENT / 32;
    constexpr int GROUP = 4;
    for (int group = 0; first + warp + warps * group < last; group += GROUP) {
        float x[GROUP][SPAN];
#pragma unroll
        for (int g = 0; g < GROUP; ++g) {
            const int at = __shfl_sync(0xFFFFFFFFu, positions, group + g);
            unsigned int word[SPAN];
            float block[SPAN];
#pragma unroll
            for (int k = 0; k < SPAN; ++k) {
                token_sparse_mla_load(latent_cache, codes, scales, latent, at,
                                 min(lane + 32 * k, latent - 1), quantise, word[k], block[k]);
            }
#pragma unroll
            for (int k = 0; k < SPAN; ++k) {
                x[g][k] = lane + 32 * k < latent
                              ? token_sparse_mla_decode(word[k], block[k], quantise)
                              : 0.0f;
            }
        }
        for (int head = 0; head < local_heads; ++head) {
            const float* qh = query + head * latent;
            float dot[GROUP];
#pragma unroll
            for (int g = 0; g < GROUP; ++g) {
                dot[g] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < SPAN; ++k) {
                const int c = lane + 32 * k;
                if (c < latent) {
                    const float qc = qh[c];
#pragma unroll
                    for (int g = 0; g < GROUP; ++g) {
                        dot[g] = fmaf(qc, x[g][k], dot[g]);
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GROUP; ++g) {
                dot[g] = token_warp_sum(dot[g]);
                const int slot = first + warp + warps * (group + g);
                if (lane == 0 && slot < last) {
                    out[(head_base + head) * TOKEN_MAX_SELECTED + slot] = dot[g] / scale;
                }
            }
        }
    }
}

// The softmax: grid (heads, rows), TOKEN_BLOCK threads, the attend kernel's block max and sum. Each
// logit becomes its unnormalised weight, and the sum goes to total.
extern "C" __global__ void token_sparse_mla_softmax(float* __restrict__ logits,
                                               const int* __restrict__ selected_count,
                                               float* __restrict__ total, int base) {
    OPT_PDL_ENTRY();
    __shared__ float reduce[TOKEN_BLOCK];
    const int head = blockIdx.x;
    const int heads = gridDim.x;
    const int row = base + blockIdx.y;
    const int nsel = selected_count[row];
    if (nsel <= 0 || nsel > TOKEN_MAX_SELECTED) {
        return;
    }
    float* weights = logits + ((unsigned long long)row * heads + head) * TOKEN_MAX_SELECTED;
    float local_max = -INFINITY;
    for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
        local_max = fmaxf(local_max, weights[slot]);
    }
    const float maximum = token_block_max(local_max, reduce);
    float local_sum = 0.0f;
    for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
        const float weight = __expf(weights[slot] - maximum);
        weights[slot] = weight;
        local_sum += weight;
    }
    const float sum = token_block_sum(local_sum, reduce);
    if (threadIdx.x == 0) {
        total[(unsigned long long)row * heads + head] = sum;
    }
}

// The weighted latent sum over the selection, in its order, over the softmax's sum: grid
// (latent / 32, heads / TOKEN_SPARSE_MLA_MIX_HEADS, rows), 32 * TOKEN_SPARSE_MLA_MIX_HEADS threads. A
// tile
// of positions' 32 columns and its weights load into registers while the block folds the tile
// before it, so a warp is never waiting on one position's gather. With `stated` each weight is
// the producer's BF16 probability, its share of the total rounded before it multiplies, and the
// sum is not divided again.
extern "C" __global__ void token_sparse_mla_mix(const float* __restrict__ latent_cache,
                                           const unsigned char* __restrict__ codes,
                                           const float* __restrict__ scales,
                                           const int* __restrict__ selected,
                                           const int* __restrict__ selected_count,
                                           const float* __restrict__ weights,
                                           const float* __restrict__ total,
                                           float* __restrict__ mixed, int base, int heads,
                                           int latent, int select_stride, int quantise,
                                           int stated) {
    OPT_PDL_ENTRY();
    constexpr int TILE = TOKEN_SPARSE_MLA_MIX_TILE;
    constexpr int WARPS = TOKEN_SPARSE_MLA_MIX_HEADS;
    __shared__ int at[TOKEN_MAX_SELECTED];
    __shared__ float xs[TILE][32];
    __shared__ float ws[WARPS][TILE];
    const int row = base + blockIdx.z;
    const int nsel = selected_count[row];
    if (nsel <= 0 || nsel > TOKEN_MAX_SELECTED || latent > TOKEN_SPARSE_MAX_LATENT ||
        blockDim.x != 32 * WARPS) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int column = blockIdx.x * 32 + lane;
    const int head = blockIdx.y * WARPS + warp;
    const int* sel = selected + (unsigned long long)row * select_stride;
#pragma unroll
    for (int i = 0; i < (TOKEN_MAX_SELECTED + 32 * WARPS - 1) / (32 * WARPS); ++i) {
        const int slot = threadIdx.x + 32 * WARPS * i;
        if (slot < nsel) {
            at[slot] = sel[slot];
        }
    }
    __syncthreads();
    const float* wh = weights + ((unsigned long long)row * heads + head) * TOKEN_MAX_SELECTED;
    const float share = head < heads ? total[(unsigned long long)row * heads + head] : 1.0f;
    unsigned int word[TILE / WARPS];
    float block[TILE / WARPS];
    float w[TILE / 32];
    const int read = min(column, latent - 1);
    auto fetch = [&](int first) {
#pragma unroll
        for (int i = 0; i < TILE / WARPS; ++i) {
            token_sparse_mla_load(latent_cache, codes, scales, latent,
                             at[min(first + warp + WARPS * i, nsel - 1)], read, quantise,
                             word[i], block[i]);
        }
#pragma unroll
        for (int i = 0; i < TILE / 32; ++i) {
            const float weight = head < heads ? wh[min(first + lane + 32 * i, nsel - 1)] : 0.0f;
            w[i] = stated ? token_bf16r(__fdiv_rn(weight, share)) : weight;
        }
    };
    fetch(0);
    float accumulator = 0.0f;
    for (int first = 0; first < nsel; first += TILE) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < TILE / WARPS; ++i) {
            xs[warp + WARPS * i][lane] = token_sparse_mla_decode(word[i], block[i], quantise);
        }
#pragma unroll
        for (int i = 0; i < TILE / 32; ++i) {
            ws[warp][lane + 32 * i] = w[i];
        }
        __syncthreads();
        if (first + TILE < nsel) {
            fetch(first + TILE);
        }
        const int count = min(TILE, nsel - first);
        if (count == TILE) {
#pragma unroll 16
            for (int slot = 0; slot < TILE; ++slot) {
                accumulator = fmaf(ws[warp][slot], xs[slot][lane], accumulator);
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                accumulator = fmaf(ws[warp][slot], xs[slot][lane], accumulator);
            }
        }
    }
    if (column < latent && head < heads) {
        mixed[((unsigned long long)row * heads + head) * latent + column] =
            stated ? accumulator : accumulator / share;
    }
}

// The value projection, kv_b's value rows ([latent][value] a head, after its key rows) over the
// mixed latent: grid (heads, value / blockDim.x rounded up), rows base .. base + rows at once, so
// the weights are read once a run. A row with nothing selected is zero, as the attend kernel
// leaves it. With `stated` a head's output is the producer's BF16 value.
extern "C" __global__ void token_sparse_mla_project(const float* __restrict__ mixed,
                                               const float* __restrict__ kv_b,
                                               const int* __restrict__ selected_count,
                                               float* __restrict__ out, int base, int rows,
                                               int nope, int value, int latent, int stated) {
    OPT_PDL_ENTRY();
    constexpr int ROWS = TOKEN_SPARSE_MLA_PROJECT_ROWS;
    constexpr int AHEAD = TOKEN_SPARSE_MLA_PROJECT_AHEAD;
    __shared__ float ms[ROWS][TOKEN_SPARSE_MAX_LATENT];
    const int head = blockIdx.x;
    const int heads = gridDim.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (latent > TOKEN_SPARSE_MAX_LATENT) {
        return;
    }
    const float* wj = kv_b + (unsigned long long)head * (nope + value) * latent +
                      (unsigned long long)nope * latent + j;
    for (int first = 0; first < rows; first += ROWS) {
        const int count = min(ROWS, rows - first);
        __syncthreads();
        for (int r = 0; r < count; ++r) {
            const float* m =
                mixed + ((unsigned long long)(base + first + r) * heads + head) * latent;
#pragma unroll 8
            for (int c = threadIdx.x; c < latent; c += blockDim.x) {
                ms[r][c] = m[c];
            }
        }
        __syncthreads();
        if (j >= value) {
            continue;
        }
        float accumulator[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            accumulator[r] = 0.0f;
        }
        int c = 0;
        for (; c + AHEAD <= latent; c += AHEAD) {
            float w[AHEAD];
#pragma unroll
            for (int k = 0; k < AHEAD; ++k) {
                w[k] = wj[(unsigned long long)(c + k) * value];
            }
#pragma unroll
            for (int k = 0; k < AHEAD; ++k) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    accumulator[r] = fmaf(w[k], ms[r][c + k], accumulator[r]);
                }
            }
        }
        for (; c < latent; ++c) {
            const float wc = wj[(unsigned long long)c * value];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                accumulator[r] = fmaf(wc, ms[r][c], accumulator[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int at = base + first + r;
            if (r < count) {
                const int nsel = selected_count[at];
                if (nsel <= TOKEN_MAX_SELECTED) {
                    const float held = stated ? token_bf16r(accumulator[r]) : accumulator[r];
                    out[((unsigned long long)at * heads + head) * value + j] =
                        nsel > 0 ? held : 0.0f;
                }
            }
        }
    }
}


// The most mHC copies the coefficient kernel holds: one comb cell a lane of one warp.
#define TOKEN_MHC_MAX_HC 5
// The most columns of every copy a thread of token_mhc_in holds: the hidden width is a multiple of
// the block, at most this many of them (the host refuses others).
#define TOKEN_MHC_COLUMNS 16

// a / d by the sequence nvcc emits for `/` when FCHK finds the operands in range: an approximate
// reciprocal, a Newton step on it, and an fma correction of the quotient. Where token_div_in_range
// holds, that is the path `/` takes, so the quotient rounds as `/`'s does (7.6e11 sampled pairs,
// none apart from __fdiv_rn). It leaves out `/`'s branch to its slow path, which in a dependent
// chain of divisions costs some 250 cycles each.
__device__ __forceinline__ float token_div_fast(float a, float d) {
    float reciprocal;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(d));
    const float error = __fmaf_rn(-d, reciprocal, 1.0f);
    const float refined = __fmaf_rn(reciprocal, error, reciprocal);
    const float quotient = __fmaf_rn(a, refined, 0.0f);
    return __fmaf_rn(refined, __fmaf_rn(-d, quotient, a), quotient);
}

// Whether token_div_fast(a, d) is a / d: both operands normal, of magnitude in [2^-60, 2^61), so no
// step of the quotient leaves the normal range.
__device__ __forceinline__ bool token_div_in_range(float a, float d) {
    const unsigned a_exponent = (__float_as_uint(a) >> 23) & 0xFFu;
    const unsigned d_exponent = (__float_as_uint(d) >> 23) & 0xFFu;
    return a_exponent - 67u <= 120u && d_exponent - 67u <= 120u;
}

// sqrtf(x) by the path nvcc emits for it where token_sqrt_in_range holds (its own test): an
// approximate reciprocal root, then one correction. It leaves out sqrtf's branch to its slow path.
__device__ __forceinline__ float token_sqrt_fast(float x) {
    float reciprocal;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(x));
    const float root = __fmul_rn(x, reciprocal);
    return __fmaf_rn(__fmaf_rn(-root, root, x), __fmul_rn(reciprocal, 0.5f), root);
}

__device__ __forceinline__ bool token_sqrt_in_range(float x) {
    return __float_as_uint(x) - 0x0D000000u <= 0x727FFFFFu;
}

// a / d and sqrtf(x): `/` and sqrtf themselves, or with FAST their fast paths, clearing `exact`
// where those may not round as they do.
template <bool FAST>
__device__ __forceinline__ float token_mhc_div(float a, float d, bool& exact) {
    if constexpr (FAST) {
        exact = exact && token_div_in_range(a, d);
        return token_div_fast(a, d);
    }
    return a / d;
}

template <bool FAST>
__device__ __forceinline__ float token_mhc_sqrt(float x, bool& exact) {
    if constexpr (FAST) {
        exact = exact && token_sqrt_in_range(x);
        return token_sqrt_fast(x);
    }
    return sqrtf(x);
}

// 1 / sqrt(sum / count + eps): the RMS scale of mhc::hc_mixes_from_projection and linalg::rms_norm.
template <bool FAST>
__device__ __forceinline__ float token_mhc_rms_scale(float sum, float count, float eps,
                                                   bool& exact) {
    const float mean = token_mhc_div<FAST>(sum, count, exact);
    return token_mhc_div<FAST>(1.0f, token_mhc_sqrt<FAST>(__fadd_rn(mean, eps), exact), exact);
}

// What lane l of token_mhc_in's warp 0 reads of a token's fn projection and the mixer's
// parameters: gate l's (l < 2 hc) and comb cell l's (l < hc * hc), zero past them.
struct TokenMhcLane {
    float gate_raw, gate_scale, gate_base;
    float cell_raw, cell_scale, cell_base;
};

// The parameters of the lane's gate (l < gates) and, with comb, its comb cell: before the wait on
// the launch before, which never writes them.
__device__ __forceinline__ TokenMhcLane token_mhc_lane(const float* __restrict__ scale,
                                                   const float* __restrict__ base, int hc,
                                                   int gates, bool comb) {
    const int lane = threadIdx.x;
    TokenMhcLane in = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < gates) {
        in.gate_scale = scale[lane < hc ? 0 : 1];
        in.gate_base = base[lane];
    }
    if (comb && lane < hc * hc) {
        in.cell_scale = scale[2];
        in.cell_base = base[2 * hc + lane];
    }
    return in;
}

// Output i of token t's fn projection: raw_t[i], its row of the tiled GEMV's output, or with
// parts_t the [splits][mixes] partials token_mhc_post worked out in the GEMV's place, added from 0.0
// in split order as the GEMV's last block adds its own.
__device__ __forceinline__ float token_mhc_raw(const float* __restrict__ raw_t,
                                             const float* __restrict__ parts_t, int splits,
                                             int mixes, int i) {
    if (parts_t == nullptr) {
        return raw_t[i];
    }
    float sum = 0.0f;
#pragma unroll 16
    for (int split = 0; split < splits; ++split) {
        sum += parts_t[(unsigned long long)split * mixes + i];
    }
    return sum;
}

// The lane's share of token t's fn projection ([batch][(2 + hc) hc]), after the wait.
__device__ __forceinline__ void token_mhc_lane_raw(TokenMhcLane& in, const float* __restrict__ raw_t,
                                                 const float* __restrict__ parts_t, int splits,
                                                 int hc, int gates, bool comb) {
    const int lane = threadIdx.x;
    const int mixes = (2 + hc) * hc;
    if (lane < gates) {
        in.gate_raw = token_mhc_raw(raw_t, parts_t, splits, mixes, lane);
    }
    if (comb && lane < hc * hc) {
        in.cell_raw = token_mhc_raw(raw_t, parts_t, splits, mixes, 2 * hc + lane);
    }
}

// A token's streams [copy][hidden] at x: a thread loads its columns j = threadIdx.x + k blockDim.x
// of every copy at once into held[copy][k] and adds their squares in the streams' index order
// (copy, then column), and token_block_sum reduces the block's. `scratch` holds TOKEN_BLOCK floats.
__device__ __forceinline__ float token_mhc_hold(const float* __restrict__ x, int hidden, int hc,
                                              int columns,
                                              float (&held)[TOKEN_MHC_MAX_HC][TOKEN_MHC_COLUMNS],
                                              float* scratch) {
#pragma unroll
    for (int copy = 0; copy < TOKEN_MHC_MAX_HC; ++copy) {
#pragma unroll
        for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
            held[copy][k] = copy < hc && k < columns
                                ? x[(unsigned long long)copy * hidden + threadIdx.x +
                                    k * blockDim.x]
                                : 0.0f;
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int copy = 0; copy < TOKEN_MHC_MAX_HC; ++copy) {
#pragma unroll
        for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
            if (copy < hc && k < columns) {
                sum = __fadd_rn(sum, __fmul_rn(held[copy][k], held[copy][k]));
            }
        }
    }
    return token_block_sum(sum, scratch);
}

// Warp 0's mHC coefficients of a token, as mhc::hc_mixes_from_projection and split_sinkhorn: lane
// l < gates (hc for pre alone, 2 hc for pre and post) gets its gate, and with `comb` lane row * hc +
// col < hc * hc gets comb[row][col]. Every row or column sum reads its hc cells through shuffles in
// the host's order, so the 2 * iters normalisations round as the host's do. With FAST every
// division and square root takes its fast path, and `exact` clears where one the lane returns
// depends on may not have rounded as `/` and sqrtf do.
template <bool FAST>
__device__ __forceinline__ void token_mhc_mixes(const TokenMhcLane& in, float sum_squares, int hc,
                                              int width, int gates, bool comb, int iters,
                                              float hc_eps, float norm_eps, float& gate,
                                              float& cell, bool& exact) {
    const int lane = threadIdx.x & 31;
    const float rsqrt = token_mhc_rms_scale<FAST>(sum_squares, (float)width, norm_eps, exact);
    // linalg::sigmoid: 1 / (1 + e^-x) at x >= 0 and e^x / (1 + e^x) below.
    const float x =
        __fadd_rn(__fmul_rn(__fmul_rn(in.gate_raw, rsqrt), in.gate_scale), in.gate_base);
    const bool positive = x >= 0.0f;
    const float power = expf(positive ? -x : x);
    bool gate_exact = true;
    const float sigmoid = token_mhc_div<FAST>(positive ? 1.0f : power, 1.0f + power, gate_exact);
    gate = lane < hc ? __fadd_rn(sigmoid, hc_eps) : __fmul_rn(2.0f, sigmoid);
    exact = exact && (gate_exact || lane >= gates);
    if (!comb) {
        return;
    }
    const bool live = lane < hc * hc;
    const int row = live ? lane / hc : 0;
    const int col = live ? lane - row * hc : 0;
    float value =
        live ? __fadd_rn(__fmul_rn(__fmul_rn(in.cell_raw, rsqrt), in.cell_scale), in.cell_base)
             : 0.0f;
    // The row softmax (linalg::softmax), then hc_eps.
    float maximum = -INFINITY;
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_MAX_HC; ++k) {
        const float other = __shfl_sync(0xFFFFFFFFu, value, row * hc + k);
        if (k < hc) {
            maximum = fmaxf(maximum, other);
        }
    }
    const float e = expf(value - maximum);
    float total = 0.0f;
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_MAX_HC; ++k) {
        const float other = __shfl_sync(0xFFFFFFFFu, e, row * hc + k);
        if (k < hc) {
            total = __fadd_rn(total, other);
        }
    }
    bool cell_exact = true;
    const float share = token_mhc_div<FAST>(e, total, cell_exact);
    cell_exact = cell_exact || !(isfinite(maximum) && total > 0.0f);
    value = isfinite(maximum) ? (total > 0.0f ? share : e) : 0.0f;
    value = __fadd_rn(value, hc_eps);
    for (int pass = 0; pass < iters; ++pass) {
        if (pass > 0) {
            float row_sum = 0.0f;
#pragma unroll
            for (int k = 0; k < TOKEN_MHC_MAX_HC; ++k) {
                const float other = __shfl_sync(0xFFFFFFFFu, value, row * hc + k);
                if (k < hc) {
                    row_sum = __fadd_rn(row_sum, other);
                }
            }
            value = token_mhc_div<FAST>(value, __fadd_rn(row_sum, hc_eps), cell_exact);
        }
        float column_sum = 0.0f;
#pragma unroll
        for (int k = 0; k < TOKEN_MHC_MAX_HC; ++k) {
            const float other = __shfl_sync(0xFFFFFFFFu, value, k * hc + col);
            if (k < hc) {
                column_sum = __fadd_rn(column_sum, other);
            }
        }
        value = token_mhc_div<FAST>(value, __fadd_rn(column_sum, hc_eps), cell_exact);
    }
    cell = value;
    exact = exact && (cell_exact || !live);
}

// token_mhc_mixes on the fast paths, and again through `/` and sqrtf when one of the warp's may not
// have rounded as they do.
__device__ __forceinline__ void token_mhc_warp_mixes(const TokenMhcLane& in, float sum_squares, int hc,
                                                   int width, int gates, bool comb, int iters,
                                                   float hc_eps, float norm_eps, float& gate,
                                                   float& cell) {
    bool exact = true;
    token_mhc_mixes<true>(in, sum_squares, hc, width, gates, comb, iters, hc_eps, norm_eps, gate,
                        cell, exact);
    if (__any_sync(0xFFFFFFFFu, !exact)) {
        token_mhc_mixes<false>(in, sum_squares, hc, width, gates, comb, iters, hc_eps, norm_eps,
                             gate, cell, exact);
    }
}

// A sublayer's mixer: grid (2, batch), TOKEN_BLOCK threads, two blocks a token that run side by
// side. Block (1, t) writes token t's coefficients [batch][pre (hc) | post (hc) | comb (hc x hc)]
// from its fn projection and its streams' sum of squares. Block (0, t) works out only the pre
// coefficients, and from them the normed sublayer input `out`: sum_c pre[c] x[c][j] from zero in
// copy order (mhc::hc_pre), then RMSNorm with the sublayer's BF16 weight (linalg::rms_norm). So
// the input never waits on the comb's 2 * iters normalisations. Only the sums of squares are
// reassociated (block trees). A token's two blocks are adjacent in launch order, so the second
// to read its streams finds them in the L2: a 4,096-row prefill chunk took 2.51 ms with the token
// on x (every token's first block, then every second) and takes 1.45 ms.
//
// A thread keeps the stream values it squares (token_mhc_hold): they are the very columns its pre
// sums read. The mixer's parameters and the norm weight it reads before waiting on the launch
// before. Warp 0 takes the divisions' and square roots' fast paths (token_mhc_warp_mixes), as does
// the input's RMS scale, each falling back to `/` and sqrtf where those may round otherwise.
//
// The fn projection is `raw`, or with `partials` the split partials the token_mhc_post before it
// left there ([batch][hc hidden / TOKEN_BLOCK][(2 + hc) hc]); `raw` is then unread.
//
// With `stated` the values take the producer's BF16 types (modeling_glm5_next.py 295 and 74-79):
// the collapse is narrowed to BF16, and the norm rounds the normalised row to BF16 before the
// weight and the product again.
extern "C" __global__ void token_mhc_in(const float* __restrict__ raw,
                                      const float* __restrict__ streams,
                                      const float* __restrict__ scale,
                                      const float* __restrict__ base, float* __restrict__ coeffs,
                                      const __nv_bfloat16* __restrict__ weight,
                                      float* __restrict__ out, int hidden, int hc, int iters,
                                      float hc_eps, float norm_eps, float eps,
                                      const float* __restrict__ partials, int stated) {
    OPT_PDL_LAUNCH();
    __shared__ float scratch[TOKEN_BLOCK];
    __shared__ float pre[TOKEN_MHC_MAX_HC];
    const int columns = hidden / (int)blockDim.x;
    if (hc <= 0 || hc > TOKEN_MHC_MAX_HC || columns * (int)blockDim.x != hidden ||
        columns > TOKEN_MHC_COLUMNS) {
        return;
    }
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int mixes = (2 + hc) * hc;
    const float* raw_t = raw + (unsigned long long)t * mixes;
    const int splits = hc * hidden / TOKEN_BLOCK;
    const float* parts_t =
        partials != nullptr ? partials + (unsigned long long)t * splits * mixes : nullptr;
    const float* x = streams + (unsigned long long)t * hc * hidden;
    float held[TOKEN_MHC_MAX_HC][TOKEN_MHC_COLUMNS];
    float gate = 0.0f;
    float cell = 0.0f;
    if (blockIdx.x != 0) {
        TokenMhcLane in = token_mhc_lane(scale, base, hc, 2 * hc, true);
        OPT_PDL_WAIT();
        token_mhc_lane_raw(in, raw_t, parts_t, splits, hc, 2 * hc, true);
        const float sum_squares = token_mhc_hold(x, hidden, hc, columns, held, scratch);
        if (threadIdx.x >= 32) {
            return;
        }
        token_mhc_warp_mixes(in, sum_squares, hc, hc * hidden, 2 * hc, true, iters, hc_eps,
                           norm_eps, gate, cell);
        float* o = coeffs + (unsigned long long)t * mixes;
        if (lane < 2 * hc) {
            o[lane] = gate;
        }
        if (lane < hc * hc) {
            o[2 * hc + lane] = cell;
        }
        return;
    }
    TokenMhcLane in = token_mhc_lane(scale, base, hc, hc, false);
    __nv_bfloat16 norm[TOKEN_MHC_COLUMNS];
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
        norm[k] = k < columns ? weight[threadIdx.x + k * blockDim.x] : __float2bfloat16(0.0f);
    }
    OPT_PDL_WAIT();
    token_mhc_lane_raw(in, raw_t, parts_t, splits, hc, hc, false);
    const float sum_squares = token_mhc_hold(x, hidden, hc, columns, held, scratch);
    if (threadIdx.x < 32) {
        token_mhc_warp_mixes(in, sum_squares, hc, hc * hidden, hc, false, iters, hc_eps, norm_eps,
                           gate, cell);
        if (lane < hc) {
            pre[lane] = gate;
        }
    }
    __syncthreads();
    float p[TOKEN_MHC_MAX_HC];
#pragma unroll
    for (int copy = 0; copy < TOKEN_MHC_MAX_HC; ++copy) {
        p[copy] = copy < hc ? pre[copy] : 0.0f;
    }
    float mixed[TOKEN_MHC_COLUMNS];
    float squares = 0.0f;
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
        float accumulated = 0.0f;
#pragma unroll
        for (int copy = 0; copy < TOKEN_MHC_MAX_HC; ++copy) {
            if (copy < hc) {
                accumulated = __fadd_rn(accumulated, __fmul_rn(p[copy], held[copy][k]));
            }
        }
        mixed[k] = stated ? token_bf16r(accumulated) : accumulated;
        if (k < columns) {
            squares = __fadd_rn(squares, __fmul_rn(mixed[k], mixed[k]));
        }
    }
    const float total = token_block_sum(squares, scratch);
    bool exact = true;
    float inverse = token_mhc_rms_scale<true>(total, (float)hidden, eps, exact);
    if (__any_sync(0xFFFFFFFFu, !exact)) {
        inverse = token_mhc_rms_scale<false>(total, (float)hidden, eps, exact);
    }
    float* y = out + (unsigned long long)t * hidden;
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
        if (k < columns) {
            const float gain = __bfloat162float(norm[k]);
            y[threadIdx.x + k * blockDim.x] =
                stated ? token_bf16r(__fmul_rn(gain, token_bf16r(__fmul_rn(mixed[k], inverse))))
                       : __fmul_rn(__fmul_rn(mixed[k], inverse), gain);
        }
    }
}

// The streams after a sublayer, in place: copy k becomes post[k] y + sum_s comb[s][k] x[s], in
// mhc::hc_post's order. A thread owns one column of every copy, so reading the old streams and
// writing the new ones never crosses threads. grid (ceil(hidden / TOKEN_BLOCK), batch).
//
// With world > 1, y is the TP all-reduce of the ranks' partials, Wire::F32's sum in ascending
// rank order from 0.0: this rank's own from branch, every peer's from its slot of slots
// ([world][batch][hidden], this rank's slot unread).
//
// With next_fn, the next mixer's [mixes][hc hidden] BF16 fn projection, a hidden of whole blocks
// and every split of that projection's tiled GEMV one 256-column round (the host's
// tiled_gemv_splits says when), the block also works out the GEMV's partials of the splits it
// holds. Split s = copy (hidden / TOKEN_BLOCK) + blockIdx.x is the block's columns of `copy`: lane l
// takes its columns 8l..8l+8 through token_tg_fma8 from 0.0 and token_tg_fold folds the lanes, as the
// GEMV's round does. They land in next_partials ([batch][splits][mixes]) for token_mhc_in to add in
// split order from 0.0, as the GEMV's last block adds its own, so the projection is the GEMV's to
// the bit and the GEMV does not run. A warp takes the (copy, row) pairs warp + 8 i, whose weights
// it loads before the wait.
//
// With `stated` the update is the producer's BF16 expression (modeling_glm5_next.py 1317-1328):
// the branch's sum narrowed to BF16 as its module returns it, post and comb cast to BF16, the post
// term one BF16 product, the comb term summed in f32 over the source copies and rounded once, and
// their sum rounded (stated::hc_post). `stated` is a set of flags: bit 0 the producer's types, bit
// 1 a branch of BF16 words (the base's sum on its BF16 wire), widened exactly as it is read.
#define TOKEN_MHC_PAIRS 12
static_assert(TOKEN_BLOCK == TOKEN_TG_THREADS && TOKEN_BLOCK == 32 * 8,
              "a mixer block's columns of a copy are one round of the tiled BF16 GEMV");
extern "C" __global__ void token_mhc_post(float* __restrict__ streams,
                                        const float* __restrict__ branch,
                                        const float* __restrict__ coeffs, int hidden, int hc,
                                        const float* __restrict__ slots, int rank, int world,
                                        const __nv_bfloat16* __restrict__ next_fn,
                                        float* __restrict__ next_partials, int mixes,
                                        int stated) {
    OPT_PDL_LAUNCH();
    __shared__ __align__(16) float staged[TOKEN_MHC_MAX_HC][TOKEN_BLOCK];
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const bool fused = next_fn != nullptr;
    const int pairs = hc * mixes;
    if (hc <= 0 || hc > TOKEN_MHC_MAX_HC ||
        (fused && (blockDim.x != TOKEN_BLOCK || hidden % TOKEN_BLOCK != 0 ||
                   pairs > TOKEN_TG_WARPS * TOKEN_MHC_PAIRS))) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    uint4 word[TOKEN_MHC_PAIRS];
#pragma unroll
    for (int i = 0; i < TOKEN_MHC_PAIRS; ++i) {
        const int p = warp + TOKEN_TG_WARPS * i;
        word[i] = make_uint4(0u, 0u, 0u, 0u);
        if (fused && p < pairs) {
            const int copy = p / mixes;
            const int row = p - copy * mixes;
            word[i] = token_ldg(reinterpret_cast<const uint4*>(
                next_fn + ((unsigned long long)row * hc + copy) * hidden + blockIdx.x * TOKEN_BLOCK +
                8 * lane));
        }
    }
    OPT_PDL_WAIT();
    if (j >= hidden) {
        return;
    }
    float* x = streams + (unsigned long long)t * hc * hidden;
    const float* post = coeffs + (unsigned long long)t * (2 + hc) * hc + hc;
    const float* comb = post + hc;
    const unsigned long long at = (unsigned long long)t * hidden + j;
    float y = (stated & 2) ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(branch)[at])
                           : branch[at];
    if (world > 1) {
        const unsigned long long slot = (unsigned long long)gridDim.y * hidden;
        float sum = 0.0f;
        for (int r = 0; r < world; ++r) {
            sum = __fadd_rn(sum, r == rank ? y : slots[r * slot + at]);
        }
        y = sum;
    }
    if (stated & 1) {
        y = token_bf16r(y);
    }
    float residual[TOKEN_MHC_MAX_HC];
#pragma unroll
    for (int source = 0; source < TOKEN_MHC_MAX_HC; ++source) {
        residual[source] = source < hc ? x[(unsigned long long)source * hidden + j] : 0.0f;
    }
#pragma unroll
    for (int copy = 0; copy < TOKEN_MHC_MAX_HC; ++copy) {
        if (copy < hc) {
            float accumulated;
            if (stated & 1) {
                float mixed = 0.0f;
#pragma unroll
                for (int source = 0; source < TOKEN_MHC_MAX_HC; ++source) {
                    if (source < hc) {
                        mixed = __fadd_rn(
                            mixed, __fmul_rn(token_bf16r(comb[source * hc + copy]), residual[source]));
                    }
                }
                accumulated = token_bf16r(__fadd_rn(token_bf16r(__fmul_rn(token_bf16r(post[copy]), y)),
                                                  token_bf16r(mixed)));
            } else {
                accumulated = __fmul_rn(post[copy], y);
#pragma unroll
                for (int source = 0; source < TOKEN_MHC_MAX_HC; ++source) {
                    if (source < hc) {
                        accumulated = __fadd_rn(accumulated,
                                                __fmul_rn(comb[source * hc + copy], residual[source]));
                    }
                }
            }
            x[(unsigned long long)copy * hidden + j] = accumulated;
            staged[copy][threadIdx.x] = accumulated;
        }
    }
    if (!fused) {
        return;
    }
    __syncthreads();
    const int splits = hc * hidden / TOKEN_BLOCK;
    float* out = next_partials + (unsigned long long)t * splits * mixes;
#pragma unroll
    for (int i = 0; i < TOKEN_MHC_PAIRS; ++i) {
        const int p = warp + TOKEN_TG_WARPS * i;
        if (p < pairs) {
            const int copy = p / mixes;
            const int row = p - copy * mixes;
            const float4* held = reinterpret_cast<const float4*>(&staged[copy][8 * lane]);
            const float sum = token_tg_fold(token_tg_fma8(word[i], held[0], held[1], 0.0f));
            if (lane == 0) {
                out[(unsigned long long)(copy * (hidden / TOKEN_BLOCK) + blockIdx.x) * mixes + row] =
                    sum;
            }
        }
    }
}

// The head's fold of the streams and the final norm, one block a token: the mean of the hc copies
// summed in f32 in copy order (modeling_glm5_next.py 332-336), then RMSNorm with the BF16 weight.
// With `stated` the fold is narrowed to BF16 and the norm takes the producer's two rounds, as
// token_mhc_in's input does. grid (batch), TOKEN_BLOCK threads.
extern "C" __global__ void token_mhc_head(const float* __restrict__ streams,
                                        const __nv_bfloat16* __restrict__ weight,
                                        float* __restrict__ out, int hidden, int hc, float eps,
                                        int stated) {
    OPT_PDL_LAUNCH();
    __shared__ float scratch[TOKEN_BLOCK];
    const int columns = hidden / (int)blockDim.x;
    if (hc <= 0 || hc > TOKEN_MHC_MAX_HC || columns * (int)blockDim.x != hidden ||
        columns > TOKEN_MHC_COLUMNS) {
        return;
    }
    __nv_bfloat16 norm[TOKEN_MHC_COLUMNS];
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
        norm[k] = k < columns ? weight[threadIdx.x + k * blockDim.x] : __float2bfloat16(0.0f);
    }
    OPT_PDL_WAIT();
    const float* x = streams + (unsigned long long)blockIdx.x * hc * hidden;
    float folded[TOKEN_MHC_COLUMNS];
    float squares = 0.0f;
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
        folded[k] = 0.0f;
        if (k < columns) {
            const int column = threadIdx.x + k * blockDim.x;
            float sum = 0.0f;
            for (int copy = 0; copy < hc; ++copy) {
                sum = __fadd_rn(sum, x[(unsigned long long)copy * hidden + column]);
            }
            const float mean = __fdiv_rn(sum, (float)hc);
            folded[k] = stated ? token_bf16r(mean) : mean;
            squares = __fadd_rn(squares, __fmul_rn(folded[k], folded[k]));
        }
    }
    const float total = token_block_sum(squares, scratch);
    bool exact = true;
    float inverse = token_mhc_rms_scale<true>(total, (float)hidden, eps, exact);
    if (__any_sync(0xFFFFFFFFu, !exact)) {
        inverse = token_mhc_rms_scale<false>(total, (float)hidden, eps, exact);
    }
    float* y = out + (unsigned long long)blockIdx.x * hidden;
#pragma unroll
    for (int k = 0; k < TOKEN_MHC_COLUMNS; ++k) {
        if (k < columns) {
            const float gain = __bfloat162float(norm[k]);
            y[threadIdx.x + k * blockDim.x] =
                stated ? token_bf16r(__fmul_rn(gain, token_bf16r(__fmul_rn(folded[k], inverse))))
                       : __fmul_rn(__fmul_rn(folded[k], inverse), gain);
        }
    }
}

// GLM's clamped SwiGLU over rows of [gate (width) | up (width)]: silu(min(gate, limit)) *
// clamp(up, -limit, limit), with linalg's silu. grid (ceil(width / TOKEN_BLOCK), rows).
extern "C" __global__ void token_swiglu_limited(const float* __restrict__ gate_up,
                                              float* __restrict__ out, int width, float limit) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width) {
        return;
    }
    const float* source = gate_up + (unsigned long long)row * 2 * width;
    out[(unsigned long long)row * width + index] =
        shared_swiglu_value<true, true>(source[index], source[width + index], limit);
}

// GLM's sigmoid noaux_tc routing over the router's logits ([batch][experts]): each score is
// sigmoid(logit); the top-k is taken on score + bias, the lower expert on a tie; the weights are
// the plain scores, renormalised by their sum (in pick order) plus 1e-20 when `renormalise` and
// topk > 1, then times `scaling` (topk::noaux_top_k). The slots are written in ascending expert
// order, the order the host combines them in. grid (batch), one warp: lane l holds experts
// l, l + 32, ..., and each pick is a butterfly over the lanes' best untaken experts, so it costs
// no block barrier.
extern "C" __global__ void token_noaux_router(const float* __restrict__ logits,
                                            const float* __restrict__ bias,
                                            int* __restrict__ indices, float* __restrict__ weights,
                                            int experts, int topk, int renormalise,
                                            float scaling) {
    OPT_PDL_ENTRY();
    shared_moe_router_body<TOKEN_ROUTER_SIGMOID, true, true, false, TOKEN_MAX_EXPERTS,
                           TOKEN_MAX_TOPK, TOKEN_BLOCK>(logits, bias, nullptr, indices, weights,
                                                    experts, topk, renormalise, scaling);
}

// LayerNorm with a BF16 weight and bias over rows of `columns` (linalg::layer_norm: the biased
// variance, eps under the root): row r of `x` into row r of `out`. grid (rows), TOKEN_BLOCK threads.
extern "C" __global__ void token_layer_norm(const float* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ weight,
                                          const __nv_bfloat16* __restrict__ bias,
                                          float* __restrict__ out, int columns, float eps,
                                          int stated) {
    OPT_PDL_ENTRY();
    __shared__ float scratch[TOKEN_BLOCK];
    const float* source = x + (unsigned long long)blockIdx.x * columns;
    float* destination = out + (unsigned long long)blockIdx.x * columns;
    // With `stated` the input is the producer's BF16 module output and the norm's output is held
    // the same way: read rounded, written rounded.
    const auto read = [&](int index) { return stated ? token_bf16r(source[index]) : source[index]; };
    float sum = 0.0f;
    for (int index = threadIdx.x; index < columns; index += blockDim.x) {
        sum = __fadd_rn(sum, read(index));
    }
    const float mean = token_block_sum(sum, scratch) / (float)columns;
    float squares = 0.0f;
    for (int index = threadIdx.x; index < columns; index += blockDim.x) {
        const float delta = __fadd_rn(read(index), -mean);
        squares = __fadd_rn(squares, __fmul_rn(delta, delta));
    }
    const float variance = token_block_sum(squares, scratch) / (float)columns;
    const float scale = 1.0f / sqrtf(__fadd_rn(variance, eps));
    for (int index = threadIdx.x; index < columns; index += blockDim.x) {
        const float delta = __fadd_rn(read(index), -mean);
        const float normed = __fadd_rn(
            __fmul_rn(__fmul_rn(delta, scale), __bfloat162float(weight[index])),
            __bfloat162float(bias[index]));
        destination[index] = stated ? token_bf16r(normed) : normed;
    }
}

// The longest pool GLM's indexer softmaxes over in registers.
#define TOKEN_SPARSE_MAX_POOL 16

// GLM's k-pool: when the token at `position` completes a pool of `pool` tokens, channel c of the
// pooled key is the softmax over the pool's tokens of gate + ape (BF16 [pool][dim]) weighting
// their keys, summed in token order (forward.rs's Indexer::select). `keys` and `gates` are the
// layer's per-position caches ([positions][dim]); the pooled key lands at row
// (position + 1) / pool - 1 of `pooled`. A token that completes no pool is a no-op, so a step
// launches this whatever its position. grid (positions): block b pools for `position` + b, threads
// over the channels; a pool reads only cached keys and gates, so a run's pools are one launch.
// With `stated` the pool takes the producer's BF16 types (token_indexer_pool_body).
extern "C" __global__ void token_sparse_pool(const float* __restrict__ keys,
                                        const float* __restrict__ gates,
                                        const __nv_bfloat16* __restrict__ ape,
                                        float* __restrict__ pooled, int dim, int pool,
                                        int position, int stated) {
    OPT_PDL_ENTRY();
    position += blockIdx.x;
    if (pool <= 0 || pool > TOKEN_SPARSE_MAX_POOL || (position + 1) % pool != 0) {
        return;
    }
    const int first = position + 1 - pool;
    float* destination = pooled + (unsigned long long)((position + 1) / pool - 1) * dim;
    token_indexer_pool_body<float, true>(keys + (unsigned long long)first * dim,
                                       gates + (unsigned long long)first * dim, ape, nullptr,
                                       destination, dim, pool, 0, 0.0f, 0.0f, first,
                                       stated != 0);
}


#define TOKEN_SPARSE_MAX_INDEX_HEADS 32
#define TOKEN_SPARSE_MAX_INDEX_DIM 128

// GLM's indexer score of every complete pool for the query at `position`:
// sum_h w_h max(q_h . k_pool * score_scale, 0) with w_h = head_weights[h] * head_scale, summed in
// head order (forward.rs's Indexer::select). The query heads are staged in shared memory and a
// warp scores a pool, TOKEN_QSA_TILE pools a block, the layout token_sparse_pick reads.
#define TOKEN_QSA_TILE 64
// grid (ceil(pools / TOKEN_QSA_TILE) of the last row, rows), TOKEN_BLOCK threads: blockIdx.y is the
// row at `position` + y, its query heads and head weights the y-th of the run's and its scores
// `score_stride` floats on from the previous row's. With `stated` the query heads and the head
// weights are read as the BF16 values their projections return.
extern "C" __global__ void token_sparse_index_scores(const float* __restrict__ query,
                                                const float* __restrict__ head_weights,
                                                const float* __restrict__ pooled,
                                                float* __restrict__ scores, int position,
                                                int heads, int dim, int pool, float score_scale,
                                                float head_scale, int score_stride, int stated) {
    OPT_PDL_ENTRY();
    __shared__ float staged[TOKEN_SPARSE_MAX_INDEX_HEADS * TOKEN_SPARSE_MAX_INDEX_DIM];
    __shared__ float weight[TOKEN_SPARSE_MAX_INDEX_HEADS];
    const int row = blockIdx.y;
    position += row;
    query += (unsigned long long)row * heads * dim;
    head_weights += (unsigned long long)row * heads;
    scores += (unsigned long long)row * score_stride;
    const int pools = (position + 1) / pool;
    const int first = blockIdx.x * TOKEN_QSA_TILE;
    if (first >= pools || heads > TOKEN_SPARSE_MAX_INDEX_HEADS || dim > TOKEN_SPARSE_MAX_INDEX_DIM) {
        return;
    }
    for (int index = threadIdx.x; index < heads * dim; index += blockDim.x) {
        staged[index] = stated ? token_bf16r(query[index]) : query[index];
    }
    for (int head = threadIdx.x; head < heads; head += blockDim.x) {
        const float raw = stated ? token_bf16r(head_weights[head]) : head_weights[head];
        weight[head] = __fmul_rn(raw, head_scale);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int last = min(first + TOKEN_QSA_TILE, pools);
    for (int block = first + (threadIdx.x >> 5); block < last; block += warps) {
        const float score = token_indexer_score_body<float, true>(
            staged, weight, pooled + (unsigned long long)block * dim, heads, dim, score_scale,
            1.0f, lane);
        if (lane == 0) {
            scores[block] = score;
        }
    }
}


// ---------------------------------------------------------------------------------------------
// GLM-5.3-Flash: the tiled decode GEMV wrappers this arm loads from its own image.
//
// token_tiled_gemv, its formats (the block-scaled one included) and TokenTgRows are the shared
// header's; what follows is this arm's grouped launch and the epilogues that read it. The Qwen token
// image instantiates the same body for token_gemv_tiled_bf16 and token_gemv_tiled_e4m3, so a
// retile reaches both without a second copy here.
// ---------------------------------------------------------------------------------------------

// The block-scaled E4M3 format and its rows (TokenTgE4m3Block, TokenTgBlockRows) are the shared
// header's: Qwen's FP8 release reads the same tile with BF16 scales.

// TokenTgStore for a matrix of up to four parts stacked by rows, which start at 0, second, third and
// fourth (0 <= second <= third <= fourth <= rows): part p's outputs land as one [batch][its rows]
// block after the blocks of the parts before it, so each part of a fused projection is the next
// kernel's contiguous input at any batch. One token's outputs are the plain row order, and every
// boundary at `rows` is the plain row order at any batch. A grouped launch (token_tg_group) stores its
// group's `count` tokens from `first` on into the layout of all `batch`.
struct TokenTgPartStore {
    float* y;
    int rows;
    int batch;
    int second;
    int third;
    int fourth;
    int first;
    int count;
    __device__ void operator()(int tile, int warp, int r, int t, float sum) const {
        const int row = tile * TOKEN_TG_TILE + warp * TOKEN_TG_ROWS + r;
        if (t < count && row < rows) {
            const int start = row < second ? 0 : row < third ? second : row < fourth ? third : fourth;
            const int end = row < second ? second : row < third ? third : row < fourth ? fourth : rows;
            y[(unsigned long long)batch * start +
              (unsigned long long)(first + t) * (end - start) + row - start] = sum;
        }
    }
};

// A grouped tiled launch: blockIdx.z is a group of TOKEN_MAX_BATCH tokens, each group the body of a
// launch of its own over its tokens with its own split partials and tile counters (`partials` and
// `counters` hold gridDim.z of a launch's each), so a token's sum is the chain of an ungrouped
// launch - a prefill chunk runs the decode GEMV's arithmetic in one launch instead of one an
// eight rows. Moves x, partials and counters to the group's, and returns its first token and count
// (zero or less past the batch).
__device__ __forceinline__ int2 token_tg_group(const float* __restrict__& x,
                                             float* __restrict__& partials,
                                             unsigned int* __restrict__& counters, int columns,
                                             int batch) {
    const int group = blockIdx.z;
    const int first = group * TOKEN_MAX_BATCH;
    x += (unsigned long long)first * columns;
    partials += (unsigned long long)group * gridDim.y * TOKEN_MAX_BATCH * gridDim.x * TOKEN_TG_TILE;
    counters += (unsigned long long)group * gridDim.x;
    return make_int2(first, min(TOKEN_MAX_BATCH, batch - first));
}

// token_gemv_tiled_bf16 with its outputs in TokenTgPartStore's layout: GLM-5.3-Flash's fused BF16
// projections (KDA's q, k, v, f_a, g_a and b; the indexer's wk, compress gate and weights_proj).
// Grid (ceil(rows / 32), splits, ceil(batch / TOKEN_MAX_BATCH)): token_tg_group.
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_gemv_tiled_bf16_parts(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
                              float* __restrict__ y, int rows, int columns, int batch,
                              float* __restrict__ partials, unsigned int* __restrict__ counters,
                              int second, int third, int fourth) {
    OPT_PDL_LAUNCH();
    const int2 group = token_tg_group(x, partials, counters, columns, batch);
    if (batch > TOKEN_MAX_BATCH * (int)gridDim.z || group.y <= 0) {
        OPT_PDL_WAIT();
        return;
    }
    token_tiled_gemv<TokenTgBf16>(
        TokenTgRows<__nv_bfloat16>{w, rows, columns},
        TokenTgPartStore{y, rows, batch, second, third, fourth, group.x, group.y}, x, columns,
        group.y, partials, counters);
}

// token_gemv_tiled_bf16_parts over the packed form (bf16_packed_sm121.cuh): the same grid, splits,
// stores and sums, each chunk's words rebuilt from the packed planes, so a row's outputs are the
// BF16 kernel's bits from three quarters of the bytes.
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 2)
    token_gemv_tiled_packed_parts(const unsigned char* __restrict__ w,
                                const unsigned int* __restrict__ offsets,
                                const unsigned int* __restrict__ entries,
                                const float* __restrict__ x, float* __restrict__ y, int rows,
                                int columns, int batch, float* __restrict__ partials,
                                unsigned int* __restrict__ counters, int second, int third,
                                int fourth, unsigned long long row_bytes) {
    OPT_PDL_LAUNCH();
    const int2 group = token_tg_group(x, partials, counters, columns, batch);
    if (batch > TOKEN_MAX_BATCH * (int)gridDim.z || group.y <= 0 || columns % 256 != 0) {
        OPT_PDL_WAIT();
        return;
    }
    token_tiled_gemv<TokenTgPacked>(
        TokenTgPackedRows{w, offsets, entries, rows, columns, row_bytes},
        TokenTgPartStore{y, rows, batch, second, third, fourth, group.x, group.y}, x, columns,
        group.y, partials, counters);
}

// ---------------------------------------------------------------------------------------------
// token_gemv_tiled_bf16_mma_n{1,2,4}: token_gemv_tiled_bf16_parts on the tensor cores.
// ---------------------------------------------------------------------------------------------
//
// The same operands, splits (one split a run of 256-column rounds, the host's tiled_gemv_splits),
// scratch and TokenTgPartStore layout as the FMA kernel, and its argument list with `hold` after
// it (nonzero: each output rounded to BF16 on its store, as a held projection keeps it, in place
// of the rounding pass that would follow), with each 32-column
// step's products on mma.sync m16n8k16 (BF16 x BF16, f32 sums): the weight's rows are the MMA's
// A rows, the tokens its B columns. Grid (ceil(rows / 32), splits, ceil(batch / 32)), 256 threads:
// blockIdx.z is a group of 32 tokens with its own partials (`splits * tiles * 32 * 32` floats) and
// tile counters (`tiles`), so up to 512 tokens a launch fit the FMA kernel's scratch. N n8 tiles
// cover a group's first 8 N tokens; the host takes N = 4 past 16 tokens.
//
// The activation is f32: each value goes in as a BF16 head and the BF16 of its remainder, two MMA
// chains into the one accumulator, so a product keeps 16 significant bits of the activation (the
// FMA kernel keeps 24) and every bit of the weight.
//
// A row's bits do not depend on how many tokens share the launch: an output is one warp's chain of
// MMAs over its 32-column steps (steps w, w + 8, ... of the split's range) in ascending order from
// zero, then the eight warp partials summed in warp order, then the splits' partials summed in
// split order; an MMA's output element depends only on its A row, its B column and its own
// accumulator. So neither the batch, N, nor the token's slot in its group enters it, and tokens
// past the batch (zero operands) change nothing. The steps' K order: lane (g = lane / 4,
// t = lane % 4) holds columns 8t..8t+7 of a step in one 16-byte word, the first four in the
// first k16 MMA's slots 2t, 2t+1, 2t+8, 2t+9, the last four in the second's; A and B use the same
// map, so the products are the step's 32. How the words reach the lanes (staged through shared
// memory, below) is not part of a row's bits.
#define TGM_WARPS 8
#define TGM_TILE 32
#define TGM_GROUP 32
// A staged weight row: a round's 512 bytes and 64 of padding, so the eight rows a quarter-warp
// reads together fall in different banks.
#define TGM_ROW_BYTES 576

__device__ __forceinline__ void tgm_mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},"
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two f32 as a BF16 pair (low half the first), and their remainders' pair.
__device__ __forceinline__ void tgm_split2(const float x0, const float x1, uint32_t& head,
                                           uint32_t& rest) {
    const __nv_bfloat16 h0 = __float2bfloat16_rn(x0);
    const __nv_bfloat16 h1 = __float2bfloat16_rn(x1);
    const __nv_bfloat16 r0 = __float2bfloat16_rn(x0 - __bfloat162float(h0));
    const __nv_bfloat16 r1 = __float2bfloat16_rn(x1 - __bfloat162float(h1));
    head = (uint32_t)__bfloat16_as_ushort(h0) | ((uint32_t)__bfloat16_as_ushort(h1) << 16);
    rest = (uint32_t)__bfloat16_as_ushort(r0) | ((uint32_t)__bfloat16_as_ushort(r1) << 16);
}

// TokenTgPartStore's index of output `row` of token `token` (of the launch's `batch`).
__device__ __forceinline__ unsigned long long tgm_part_index(int row, int token, int rows,
                                                             int batch, int second, int third,
                                                             int fourth) {
    const int start = row < second ? 0 : row < third ? second : row < fourth ? third : fourth;
    const int end = row < second ? second : row < third ? third : row < fourth ? fourth : rows;
    return (unsigned long long)batch * start + (unsigned long long)token * (end - start) + row -
           start;
}

// A held output: the sum rounded to BF16, the bits the separate rounding pass (draft_round)
// leaves on it.
__device__ __forceinline__ float tgm_held(const float value) {
    return __bfloat162float(__float2bfloat16(value));
}

// Two E4M3 codes (bits 0-7 and 8-15 of `pair`) as two BF16 of the same values, the first in the low
// half: BF16 holds every code exactly. A normal code s eeee mmm is 2^(e - 7) (1 + m / 8), BF16's
// exponent e + 120 and mantissa m << 4; a code with e = 0 is m 2^-9. Both NaN codes (0x7F, 0xFF)
// come out as +-480: a matrix quantised to the finite codes has none.
__device__ __forceinline__ uint32_t tgm_e4m3x2(const uint32_t pair) {
    const uint32_t v = (pair & 0xFFu) | ((pair & 0xFF00u) << 8);
    const uint32_t mag = v & 0x007F007Fu;
    uint32_t bits = (mag << 4) + 0x3C003C00u;
    // Bit 7 of each half: its exponent is not zero.
    const uint32_t normal = ((mag & 0x00780078u) + 0x00780078u) & 0x00800080u;
    if (normal != 0x00800080u) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if ((normal >> (16 * h)) & 0x80u) continue;
            const uint32_t m = (mag >> (16 * h)) & 7u;
            // m 2^-9: the BF16 of (float)m with its exponent nine lower.
            const uint32_t small = m ? (__float_as_uint((float)m) >> 16) - 0x0480u : 0u;
            bits = (bits & ~(0xFFFFu << (16 * h))) | (small << (16 * h));
        }
    }
    return bits | ((v & 0x00800080u) << 8);
}

// Eight E4M3 codes, the low byte of `low` first, as the 16 bytes of their eight BF16.
__device__ __forceinline__ uint4 tgm_e4m3x8(const uint32_t low, const uint32_t high) {
    return make_uint4(tgm_e4m3x2(low), tgm_e4m3x2(low >> 16), tgm_e4m3x2(high),
                      tgm_e4m3x2(high >> 16));
}

// kCodes: `w` is E4M3 codes, a byte a value, with one f32 scale a 128 x 128 block at `scales`
// ([ceil(rows / 128)][columns / 128], the block-scaled format's); else BF16 and `scales` unread.
// kPacked: `w` is a BF16 matrix's packed rows in the tiled layout (bf16_packed_sm121.cuh), a row
// `row_bytes` after the last, with its escape list at `entries` and each row's run of it at
// `offsets`; `columns` is a multiple of 256. A lane loads its chunk's plane bytes where the BF16
// kernel loads the chunk's words and rebuilds the words when the round is staged, so everything
// from the stage on - and each output's bits - is the BF16 kernel's, from 77% of its bytes. A
// row's escapes are put back on the stage by the warp that staged the row, one entry a lane (a
// lane that scanned its row's whole list for its own chunk every round spent more on the list
// than on the chunk).
template <int N, bool kCodes, bool kPacked = false>
__device__ __forceinline__ void token_tiled_gemv_mma(
    const unsigned char* __restrict__ w, const float* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y,
    const int rows, const int columns, const int batch, float* __restrict__ partials,
    unsigned int* __restrict__ counters, const int second, const int third, const int fourth,
    const int hold, const unsigned int* __restrict__ offsets = nullptr,
    const unsigned int* __restrict__ entries = nullptr, const unsigned long long row_bytes = 0) {
    static_assert(TOKEN_TG_TILE == TGM_TILE && TOKEN_TG_ROWS * TGM_WARPS == TGM_TILE,
                  "the packed rows are the FMA tile's: four a warp, 32 a tile");
    // The round's weights (32 rows of TGM_ROW_BYTES), then the warp partials,
    // [warp][accumulator][lane]: 2 m16 tiles x N n8 tiles x 4.
    constexpr int kStage = TGM_TILE * TGM_ROW_BYTES;
    constexpr int kRed = TGM_WARPS * 2 * N * 4 * 32 * (int)sizeof(float);
    __shared__ __align__(16) unsigned char staged[kStage > kRed ? kStage : kRed];
    __shared__ unsigned int last;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int tiles = gridDim.x;
    const int split = blockIdx.y;
    const int splits = gridDim.y;
    const int first = blockIdx.z * TGM_GROUP;
    const int live = min(TGM_GROUP, batch - first);
    x += (unsigned long long)first * columns;
    partials += (unsigned long long)blockIdx.z * splits * tiles * TGM_TILE * TGM_GROUP;
    counters += (unsigned long long)blockIdx.z * tiles;

    const int rounds = (columns + 255) / 256;
    const int share = (rounds + splits - 1) / splits;
    const int k0 = min(columns, split * share * 256);
    const int k1 = min(columns, (split + 1) * share * 256);
    const int steps = (k1 - k0 + 31) / 32;

    // The lane's token rows (g of each n8 tile).
    const float* xrow[N];
    bool xok[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int token = j * 8 + g;
        xok[j] = token < live;
        xrow[j] = x + (unsigned long long)(xok[j] ? token : 0) * columns + t * 8;
    }

    float acc[2][N][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < N; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][j][c] = 0.0f;

    // A round is 256 columns, one 32-column step a warp. Its weights come in as the FMA kernel
    // reads them - warp w loads rows 4w..4w+3, 512 contiguous bytes an instruction, which streams
    // at the memory's rate where a load that touched the MMA's eight rows at once did not - and
    // cross to the lanes that multiply them through shared memory: lane (g, t) of warp w reads
    // rows g, g + 8 of each m16 tile at the round's 16-byte chunk 4w + t. The next round's loads
    // are in flight while this one multiplies.
    const int here = (steps + TGM_WARPS - 1) / TGM_WARPS;
    uint4 wv[4];
    float4 xc[N][2];
    float4 xn[N][2];
    // The warp's four packed rows: their plane bytes and their runs of the escape list.
    const TokenTgPackedRows packed_of{w, offsets, entries, kPacked ? rows : 0, columns, row_bytes};
    TokenTgPackedRow packed_row[4];
    // Each row's run of the escape list, a lane an entry: the lane's entry and its column from
    // the split's first (negative when it has none, or it lies under the split). A run of more
    // than 32 leaves the rest to the list (`escape_tail`, the same in every lane).
    unsigned int escape[4];
    int escape_at[4];
    bool escape_tail = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        packed_row[i] = packed_of(tile, warp, i);
        escape[i] = 0u;
        escape_at[i] = -1;
        if (kPacked) {
            const unsigned int e = packed_row[i].begin + lane;
            if (e < packed_row[i].end) {
                escape[i] = __ldg(entries + e);
                escape_at[i] = (int)(escape[i] >> 16) - k0;
            }
            escape_tail = escape_tail || packed_row[i].end - packed_row[i].begin > 32u;
        }
    }
    // The packed rows' tops, held while the rounds stay in one step of the form (four rounds of
    // a row's 1024-column steps): a round takes them again only when its step is another.
    unsigned int top[4] = {0u, 0u, 0u, 0u};
    int top_step = -1;
    auto fetch_w = [&](const int round) {
        const int k = k0 + round * 256 + lane * 8;
        TokenPackedAt at{0, 0, 0, 0};
        bool stepped = false;
        if (kPacked && round < here) {
            // The round's 32 chunks are one step's, so `stepped` is the block's.
            at = token_packed_at(k >> 3, columns >> 3);
            stepped = at.step != top_step;
            top_step = at.step;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = tile * TGM_TILE + warp * 4 + i;
            const bool ok = round < here && r < rows && k + 8 <= k1;
            if (kPacked) {
                // The chunk's plane-A bytes and plane-B word, 256 and 128 contiguous bytes an
                // instruction, and the step's top, 32. Zeros rebuild to zero words.
                if (stepped && r < rows)
                    top[i] = TokenTgPacked::load_top(packed_of, packed_row[i], at, lane);
                wv[i] = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    wv[i] = TokenTgPacked::load_planes(packed_of, packed_row[i], at, lane);
                    wv[i].w = top[i];
                }
                continue;
            }
            const unsigned char* const p =
                w + ((unsigned long long)r * columns + k) * (kCodes ? 1 : 2);
            if (kCodes) {
                // A lane's eight codes, 256 contiguous bytes an instruction; widened when staged.
                const unsigned long long codes =
                    ok ? token_ldg(reinterpret_cast<const unsigned long long*>(p)) : 0ull;
                wv[i] = make_uint4((uint32_t)codes, (uint32_t)(codes >> 32), 0u, 0u);
            } else {
                wv[i] = ok ? token_ldg(reinterpret_cast<const uint4*>(p))
                           : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    // The scale of the warp's step of a round: a step's 32 columns lie in one 128-column block
    // (a split starts on a round's 256), and a tile's 32 rows in one band of blocks.
    const float* const band =
        kCodes ? scales + (unsigned long long)(tile * TGM_TILE / TOKEN_FP8_BLOCK) *
                              (columns / TOKEN_FP8_BLOCK)
               : nullptr;
    auto fetch_s = [&](const int round) {
        const int step = round * TGM_WARPS + warp;
        return kCodes && step < steps ? __ldg(band + (k0 + step * 32) / TOKEN_FP8_BLOCK) : 0.0f;
    };
    auto fetch_x = [&](float4 (&xq)[N][2], const int round) {
        const int step = round * TGM_WARPS + warp;
        const int k = k0 + step * 32 + t * 8;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float4* p = reinterpret_cast<const float4*>(xrow[j] + k0 + step * 32);
            const bool ok = step < steps && k + 8 <= k1 && xok[j];
            xq[j][0] = ok ? __ldg(p) : make_float4(0.f, 0.f, 0.f, 0.f);
            xq[j][1] = ok ? __ldg(p + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    // The weights do not depend on the previous kernel: the first round's load before the wait.
    fetch_w(0);
    float sc = fetch_s(0);
    OPT_PDL_WAIT();
    fetch_x(xc, 0);
    for (int round = 0; round < here; ++round) {
        // Every warp has read the last round's fragments.
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i)
            *reinterpret_cast<uint4*>(staged + (warp * 4 + i) * TGM_ROW_BYTES + lane * 16) =
                kPacked ? token_packed_chunk(make_uint2(wv[i].x, wv[i].y), wv[i].z,
                                             wv[i].w * 0x01010101u)
                        : kCodes ? tgm_e4m3x8(wv[i].x, wv[i].y) : wv[i];
        if (kPacked) {
            // The round's escapes, over the words the rebuild left in their place: the warp's
            // own stores above are behind it, and no two entries name one word.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned int at = (unsigned int)(escape_at[i] - round * 256);
                if (at < 256u)
                    *reinterpret_cast<unsigned short*>(
                        staged + (warp * 4 + i) * TGM_ROW_BYTES + at * 2) =
                        (unsigned short)escape[i];
            }
            if (escape_tail) {
                const int base = k0 + round * 256;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    for (unsigned int e = packed_row[i].begin + 32u + lane;
                         e < packed_row[i].end; e += 32) {
                        const unsigned int entry = __ldg(entries + e);
                        const unsigned int at = (unsigned int)((int)(entry >> 16) - base);
                        if (at < 256u)
                            *reinterpret_cast<unsigned short*>(
                                staged + (warp * 4 + i) * TGM_ROW_BYTES + at * 2) =
                                (unsigned short)entry;
                    }
                }
            }
        }
        __syncthreads();
        uint4 wq[2][2];
        const unsigned char* const mine_w = staged + (warp * 4 + t) * 16;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                wq[mt][h] = *reinterpret_cast<const uint4*>(
                    mine_w + (mt * 16 + g + 8 * h) * TGM_ROW_BYTES);
        fetch_w(round + 1);
        const float sn = fetch_s(round + 1);
        if (round + 1 < here) fetch_x(xn, round + 1);
        if (round * TGM_WARPS + warp < steps) {
            uint32_t head[N][4];
            uint32_t rest[N][4];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                tgm_split2(xc[j][0].x, xc[j][0].y, head[j][0], rest[j][0]);
                tgm_split2(xc[j][0].z, xc[j][0].w, head[j][1], rest[j][1]);
                tgm_split2(xc[j][1].x, xc[j][1].y, head[j][2], rest[j][2]);
                tgm_split2(xc[j][1].z, xc[j][1].w, head[j][3], rest[j][3]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint4 lo = wq[mt][0];
                const uint4 hi = wq[mt][1];
                const uint32_t a0[4] = {lo.x, hi.x, lo.y, hi.y};
                const uint32_t a1[4] = {lo.z, hi.z, lo.w, hi.w};
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    if (kCodes) {
                        // A step of codes sums on its own and joins the chain times its block's
                        // scale: the codes' products are the step's, exact in the weight.
                        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        tgm_mma(part, a0, head[j][0], head[j][1]);
                        tgm_mma(part, a0, rest[j][0], rest[j][1]);
                        tgm_mma(part, a1, head[j][2], head[j][3]);
                        tgm_mma(part, a1, rest[j][2], rest[j][3]);
#pragma unroll
                        for (int c = 0; c < 4; ++c)
                            acc[mt][j][c] = fmaf(sc, part[c], acc[mt][j][c]);
                    } else {
                        tgm_mma(acc[mt][j], a0, head[j][0], head[j][1]);
                        tgm_mma(acc[mt][j], a0, rest[j][0], rest[j][1]);
                        tgm_mma(acc[mt][j], a1, head[j][2], head[j][3]);
                        tgm_mma(acc[mt][j], a1, rest[j][2], rest[j][3]);
                    }
                }
            }
        }
        sc = sn;
        if (round + 1 < here) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                xc[j][0] = xn[j][0];
                xc[j][1] = xn[j][1];
            }
        }
    }
    OPT_PDL_LAUNCH();
    __syncthreads();
    float(*const red)[2 * N * 4][32] = reinterpret_cast<float(*)[2 * N * 4][32]>(staged);

    // Accumulator c of (mt, j) holds weight row mt * 16 + g + 8 (c / 2), token 8j + 2t + c % 2.
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < N; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[warp][(mt * N + j) * 4 + c][lane] = acc[mt][j][c];
    __syncthreads();
    const int elements = 2 * N * 4 * 32;
    float* const mine = partials + (unsigned long long)(split * tiles + tile) * TGM_TILE * TGM_GROUP;
    for (int idx = threadIdx.x; idx < elements; idx += blockDim.x) {
        const int e = idx >> 5;
        const int l = idx & 31;
        const int mt = e / (4 * N);
        const int j = (e >> 2) % N;
        const int c = e & 3;
        const int row = mt * 16 + (l >> 2) + 8 * (c >> 1);
        const int token = j * 8 + 2 * (l & 3) + (c & 1);
        if (token >= live || tile * TGM_TILE + row >= rows) continue;
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < TGM_WARPS; ++q) s += red[q][e][l];
        if (splits == 1) {
            y[tgm_part_index(tile * TGM_TILE + row, first + token, rows, batch, second, third,
                             fourth)] = hold ? tgm_held(s) : s;
        } else {
            mine[token * TGM_TILE + row] = s;
        }
    }
    if (splits == 1) return;
    // The last split of the tile to finish sums every split's partials in split order.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counters + tile, 1u) == (unsigned int)splits - 1u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int idx = threadIdx.x; idx < TGM_TILE * TGM_GROUP; idx += blockDim.x) {
        const int token = idx / TGM_TILE;
        const int row = idx % TGM_TILE;
        if (token >= live || tile * TGM_TILE + row >= rows) continue;
        const float* p = partials + (unsigned long long)tile * TGM_TILE * TGM_GROUP + idx;
        float s = __ldcg(p);
        for (int q = 1; q < splits; ++q)
            s += __ldcg(p + (unsigned long long)q * tiles * TGM_TILE * TGM_GROUP);
        y[tgm_part_index(tile * TGM_TILE + row, first + token, rows, batch, second, third,
                         fourth)] = hold ? tgm_held(s) : s;
    }
    if (threadIdx.x == 0) counters[tile] = 0u;
}

#define TOKEN_GEMV_TILED_BF16_MMA(name, N)                                                        \
    extern "C" __global__ void __launch_bounds__(TGM_WARPS * 32) name(                             \
        const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,  \
        int rows, int columns, int batch, float* __restrict__ partials,                           \
        unsigned int* __restrict__ counters, int second, int third, int fourth, int hold) {       \
        if (columns % 8 != 0 || first_group_past(batch)) {                                        \
            OPT_PDL_ENTRY();                                                                       \
            return;                                                                                \
        }                                                                                          \
        token_tiled_gemv_mma<N, false>(reinterpret_cast<const unsigned char*>(w), nullptr, x, y,  \
                                       rows, columns, batch, partials, counters, second, third,   \
                                       fourth, hold);                                              \
    }

// token_gemv_tiled_e4m3_block_mma_n{1,2,4}: the same kernel over E4M3 codes with one f32 scale a
// 128 x 128 block (token_gemv_tiled_e4m3_block's matrix, with x unquantised), the scales after the
// codes in the argument list. A lane reads eight codes a row where the BF16 kernel reads eight
// values, and stages them as the BF16 of the same values (tgm_e4m3x8), so the multiply is the BF16
// kernel's; each 32-column step's products sum on their own and join the warp's chain times the
// block's scale. A row's bits do not depend on the batch, as there. `columns` is a multiple of
// 128 and `w` 8-byte aligned.
#define TOKEN_GEMV_TILED_E4M3_BLOCK_MMA(name, N)                                                  \
    extern "C" __global__ void __launch_bounds__(TGM_WARPS * 32) name(                             \
        const unsigned char* __restrict__ w, const float* __restrict__ scales,                    \
        const float* __restrict__ x, float* __restrict__ y, int rows, int columns, int batch,     \
        float* __restrict__ partials, unsigned int* __restrict__ counters, int second, int third, \
        int fourth, int hold) {                                                                    \
        if (columns % TOKEN_FP8_BLOCK != 0 || first_group_past(batch)) {                          \
            OPT_PDL_ENTRY();                                                                       \
            return;                                                                                \
        }                                                                                          \
        token_tiled_gemv_mma<N, true>(w, scales, x, y, rows, columns, batch, partials, counters,  \
                                      second, third, fourth, hold);                                \
    }

// token_gemv_tiled_packed_mma_n{1,2,4}: token_gemv_tiled_bf16_mma_n{1,2,4} over the packed form's
// tiled layout (token_gemv_tiled_packed_parts's matrix): the packed rows, the row offsets into the
// escapes and the escapes in place of the BF16 rows, and the row stride after `hold`. The words a
// round stages are the BF16 matrix's, so a row's outputs are the BF16 tensor-core kernel's bits,
// at any batch, from three quarters of the bytes. `columns` is a multiple of 256.
#define TOKEN_GEMV_TILED_PACKED_MMA(name, N)                                                      \
    extern "C" __global__ void __launch_bounds__(TGM_WARPS * 32) name(                             \
        const unsigned char* __restrict__ w, const unsigned int* __restrict__ offsets,            \
        const unsigned int* __restrict__ entries, const float* __restrict__ x,                    \
        float* __restrict__ y, int rows, int columns, int batch, float* __restrict__ partials,    \
        unsigned int* __restrict__ counters, int second, int third, int fourth, int hold,         \
        unsigned long long row_bytes) {                                                            \
        if (columns % 256 != 0 || first_group_past(batch)) {                                      \
            OPT_PDL_ENTRY();                                                                       \
            return;                                                                                \
        }                                                                                          \
        token_tiled_gemv_mma<N, false, true>(w, nullptr, x, y, rows, columns, batch, partials,    \
                                             counters, second, third, fourth, hold, offsets,      \
                                             entries, row_bytes);                                  \
    }

__device__ __forceinline__ bool first_group_past(const int batch) {
    return (int)blockIdx.z * TGM_GROUP >= batch;
}

TOKEN_GEMV_TILED_BF16_MMA(token_gemv_tiled_bf16_mma_n1, 1)
TOKEN_GEMV_TILED_BF16_MMA(token_gemv_tiled_bf16_mma_n2, 2)
TOKEN_GEMV_TILED_BF16_MMA(token_gemv_tiled_bf16_mma_n4, 4)

TOKEN_GEMV_TILED_E4M3_BLOCK_MMA(token_gemv_tiled_e4m3_block_mma_n1, 1)
TOKEN_GEMV_TILED_E4M3_BLOCK_MMA(token_gemv_tiled_e4m3_block_mma_n2, 2)
TOKEN_GEMV_TILED_E4M3_BLOCK_MMA(token_gemv_tiled_e4m3_block_mma_n4, 4)

TOKEN_GEMV_TILED_PACKED_MMA(token_gemv_tiled_packed_mma_n1, 1)
TOKEN_GEMV_TILED_PACKED_MMA(token_gemv_tiled_packed_mma_n2, 2)
TOKEN_GEMV_TILED_PACKED_MMA(token_gemv_tiled_packed_mma_n4, 4)

// A BF16 matrix as token_gemv_tiled_e4m3_block's: E4M3 codes at `codes`, a byte a value, and one
// f32 scale a 128 x 128 block at `scales` ([ceil(rows / 128)][columns / 128]). A block's scale is
// its largest magnitude times 1/448 (spark_e4m3_tile_scale), a code the value over the scale
// rounded to the nearest finite code, and a block of zeros has scale zero and zero codes. Grid
// (columns / 128, ceil(rows / 128)), 256 threads; `columns` a multiple of 128. A load-time pass:
// it is launched on its own and neither waits on nor signals a neighbour.
extern "C" __global__ void __launch_bounds__(256) token_quantise_e4m3_blocks(
    const __nv_bfloat16* __restrict__ w, unsigned char* __restrict__ codes,
    float* __restrict__ scales, int rows, int columns) {
    OPT_PDL_ENTRY();
    __shared__ float most[8];
    const int c0 = blockIdx.x * TOKEN_FP8_BLOCK;
    const int r0 = blockIdx.y * TOKEN_FP8_BLOCK;
    if (columns % TOKEN_FP8_BLOCK != 0 || c0 >= columns || r0 >= rows) return;
    const int count = min(TOKEN_FP8_BLOCK, rows - r0) * TOKEN_FP8_BLOCK;
    const unsigned long long base = (unsigned long long)r0 * columns + c0;
    float largest = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const unsigned long long at =
            base + (unsigned long long)(i / TOKEN_FP8_BLOCK) * columns + i % TOKEN_FP8_BLOCK;
        largest = fmaxf(largest, fabsf(__bfloat162float(w[at])));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
    }
    if ((threadIdx.x & 31) == 0) most[threadIdx.x >> 5] = largest;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 8; ++q) largest = fmaxf(largest, most[q]);
    const float scale = spark_e4m3_tile_scale(largest);
    if (threadIdx.x == 0) {
        scales[(unsigned long long)blockIdx.y * (columns / TOKEN_FP8_BLOCK) + blockIdx.x] = scale;
    }
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const unsigned long long at =
            base + (unsigned long long)(i / TOKEN_FP8_BLOCK) * columns + i % TOKEN_FP8_BLOCK;
        codes[at] = scale > 0.0f
                        ? (unsigned char)__nv_cvt_float_to_fp8(__bfloat162float(w[at]) / scale,
                                                               __NV_SATFINITE, __NV_E4M3)
                        : (unsigned char)0u;
    }
}

// y = W x_q for GLM-5.3-Flash's FP8 projections: W is E4M3 with one f32 scale a 128 x 128 block
// (weight_scale_inv, [ceil(rows / 128)][ceil(columns / 128)]) and x_q is x quantised as the
// checkpoint's dynamic activation scheme does it, per 128 columns (token_tg_fp8_activation), when
// `quantise` is set, and is x unquantised when it is clear. The outputs are in TokenTgPartStore's
// layout (the MLA's fused q_a and kv_a). Grid (ceil(rows / 32), splits, ceil(batch /
// TOKEN_MAX_BATCH)) as token_tg_group, TOKEN_TG_THREADS threads, and columns a multiple of 128.
extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_gemv_tiled_e4m3_block(const unsigned char* __restrict__ w,
                              const float* __restrict__ scales, const float* __restrict__ x,
                              float* __restrict__ y, int rows, int columns, int batch,
                              float* __restrict__ partials, unsigned int* __restrict__ counters,
                              int quantise, int second, int third, int fourth) {
    OPT_PDL_LAUNCH();
    const int2 group = token_tg_group(x, partials, counters, columns, batch);
    if (batch > TOKEN_MAX_BATCH * (int)gridDim.z || group.y <= 0 ||
        columns % TOKEN_FP8_BLOCK != 0) {
        OPT_PDL_WAIT();
        return;
    }
    token_tiled_gemv<TokenTgE4m3Block>(
        TokenTgBlockRows{{w, rows, columns}, scales, quantise},
        TokenTgPartStore{y, rows, batch, second, third, fourth, group.x, group.y}, x, columns,
        group.y, partials, counters);
}

// L2 prefetch of up to four weight spans (address, bytes; a zero length skips the span), each split
// into SPARK_PREFETCH_CHUNK runs over the block's threads. It runs on a side stream while the run's
// stream waits in an exchange, so the next kernels' weights arrive while DRAM would otherwise idle.
// A hint: nothing waits on it and nothing it reads is written during the run.
extern "C" __global__ void token_prefetch_l2(const uint64_t a0, const uint64_t n0, const uint64_t a1,
                                           const uint64_t n1, const uint64_t a2, const uint64_t n2,
                                           const uint64_t a3, const uint64_t n3) {
    const uint64_t address[4] = {a0, a1, a2, a3};
    const uint64_t length[4] = {n0, n1, n2, n3};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        for (uint64_t at = threadIdx.x * (uint64_t)SPARK_PREFETCH_CHUNK; at < length[s];
             at += blockDim.x * (uint64_t)SPARK_PREFETCH_CHUNK) {
            const uint64_t left = length[s] - at;
            spark_prefetch_l2(reinterpret_cast<const unsigned char*>(address[s]) + at,
                              left < SPARK_PREFETCH_CHUNK ? left : SPARK_PREFETCH_CHUNK);
        }
    }
}

// The threads below this one whose `flag` is set, and the block's count in `total`: a ballot a
// warp and the warps' counts in `counts` (one a warp). Every thread of the block calls it.
__device__ __forceinline__ int token_block_rank(bool flag, int* counts, int* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned int ballot = __ballot_sync(0xFFFFFFFFu, flag);
    if (lane == 0) {
        counts[warp] = __popc(ballot);
    }
    __syncthreads();
    int before = __popc(ballot & ((1u << lane) - 1u));
    int all = 0;
    for (int other = 0; other < (int)(blockDim.x >> 5); ++other) {
        before += other < warp ? counts[other] : 0;
        all += counts[other];
    }
    __syncthreads();
    *total = all;
    return before;
}

// The routed experts' block-scaled FP8 GEMV through the tiled body, over the router's [batch]
// [topk] picks: `table` holds each expert's E4M3 [rows, columns] weight and f32 [rows / 128]
// [columns / 128] scales ([experts][2] device pointers). Pair p reads x row p / topk (`x_per_slot`
// 0: gate_up on the token's normed input) or row p (1: down on the pair's activation), and writes
// y row p, times its routing weight when `slot_weights` is set - the product the host's combine
// rounds before it adds. `quantise` is token_gemv_tiled_e4m3_block's.
//
// The pairs that pick one expert share its weights: blockIdx.z is the z-th distinct expert in
// pair order, and its blocks run every pair that picked it (a token picks an expert once, so at
// most TOKEN_MAX_BATCH) as one batch of the tiled body, so a step reads each expert once. A pair's
// sum is the chain a batch of one gives it. grid (ceil(rows / 32), 1, batch * topk), TOKEN_TG_THREADS
// threads, batch * topk at most TOKEN_TG_THREADS; blocks past the distinct experts return.
struct TokenTgPairStore {
    float* y;
    int rows;
    const int* pairs;
    const float* slot_weights;
    int count;
    __device__ void operator()(int tile, int warp, int r, int t, float sum) const {
        const int row = tile * TOKEN_TG_TILE + warp * TOKEN_TG_ROWS + r;
        if (t < count && row < rows) {
            const int pair = pairs[t];
            y[(unsigned long long)pair * rows + row] =
                slot_weights != nullptr ? __fmul_rn(sum, slot_weights[pair]) : sum;
        }
    }
};

extern "C" __global__ void __launch_bounds__(TOKEN_TG_THREADS, 3)
    token_expert_gemv_e4m3_block(const unsigned long long* __restrict__ table,
                               const int* __restrict__ indices,
                               const float* __restrict__ slot_weights,
                               const float* __restrict__ x, float* __restrict__ y, int rows,
                               int columns, int topk, int x_per_slot, int quantise) {
    OPT_PDL_ENTRY();
    __shared__ int first_of[TOKEN_MAX_EXPERTS];
    __shared__ int counts[TOKEN_TG_WARPS];
    __shared__ int chosen;
    __shared__ int group_pairs[TOKEN_MAX_BATCH];
    __shared__ int group_rows[TOKEN_MAX_BATCH];
    const int pairs = gridDim.z;
    if (columns % TOKEN_FP8_BLOCK != 0 || topk <= 0 || pairs > TOKEN_TG_THREADS) {
        return;
    }
    for (int expert = threadIdx.x; expert < TOKEN_MAX_EXPERTS; expert += blockDim.x) {
        first_of[expert] = 0x7FFFFFFF;
    }
    const int pair = threadIdx.x;
    int expert = pair < pairs ? indices[pair] : -1;
    expert = expert < TOKEN_MAX_EXPERTS ? expert : -1;
    __syncthreads();
    if (expert >= 0) {
        atomicMin(&first_of[expert], pair);
    }
    __syncthreads();
    int groups;
    const bool opens = expert >= 0 && first_of[expert] == pair;
    const int group = token_block_rank(opens, counts, &groups);
    if (opens && group == (int)blockIdx.z) {
        chosen = expert;
    }
    __syncthreads();
    if ((int)blockIdx.z >= groups) {
        return;
    }
    const int mine = chosen;
    int count;
    const bool member = expert == mine;
    const int slot = token_block_rank(member, counts, &count);
    if (member && slot < TOKEN_MAX_BATCH) {
        group_pairs[slot] = pair;
        group_rows[slot] = x_per_slot ? pair : pair / topk;
    }
    __syncthreads();
    const unsigned char* w = reinterpret_cast<const unsigned char*>(table[2 * mine]);
    const float* scales = reinterpret_cast<const float*>(table[2 * mine + 1]);
    count = min(count, TOKEN_MAX_BATCH);
    token_tiled_gemv<TokenTgE4m3Block>(TokenTgBlockRows{{w, rows, columns}, scales, quantise},
                                   TokenTgPairStore{y, rows, group_pairs, slot_weights, count}, x,
                                   columns, count, nullptr, nullptr, group_rows);
}
