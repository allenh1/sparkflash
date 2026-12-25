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

// Qwen3.8-Flash-Next (Qwen4-Exp) attention, sparse-indexer and KV-cache token kernels, TP=1.
//
// This is the Qwen attention family that used to sit in token_sm121.cu. It is its own
// translation unit and cubin (Image::TokenAttention) so an arm that only needs attention does not
// carry the token, norm, dense and hyper kernels:
//
//   - token_cache_bf16 / token_cache_rows_bf16: the KV cache's BF16 narrowing append.
//   - token_qsa_pool / token_qsa_scores / token_qsa_pick: the sparse indexer's pooled keys, block
//     scores and budget selection.
//   - token_attn / token_attn_group / token_attn_group6: grouped-query attention over the selected
//     keys with the sigmoid output gate.
//   - token_attn_full / token_attn_full_combine: the same gated attention over every causal
//     position, split over the context (the Qwen3.5/3.6 layers that have no indexer).
//   - gqa_attn_mma{16,64,128,256}: causal grouped-query attention on the tensor cores in a BF16
//     producer's types, with a sliding window and an own-projection softplus gate (Laguna's,
//     doc 12 L3), on the shared prompt body (shared_attn_mma_sm121.cuh), its keys cut into
//     chunks fixed by absolute position; gqa_attn_mma_combine{16,64,128,256} merges a decode or
//     verify block's split chunks (doc 12 L5).
//
// The reductions and the indexer's block selection are the shared headers' (token_common and
// token_gemv); none of them is an exported symbol, so the cubins do not disagree over a global.
//
// Attribution (as in token_sm121.cu):
//   - Model architecture (Qwen4ExpForConditionalGeneration: Qwen Sparse Attention with a
//     4-token block-compressed indexer) originates from Qwen/Qwen3.8-Flash-Next by the Qwen team
//     at Alibaba Cloud and the vLLM reference implementation
//     (https://github.com/vllm-project/vllm, Apache-2.0).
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
#include <cuda_runtime.h>

// Every token kernel opens with OPT_PDL_ENTRY: the host launches them with programmatic stream
// serialization, so the next kernel's launch overlaps this one's run and stream order holds.
#include "opt_pdl_sm121.cuh"
#include "token_common_sm121.cuh"
#include "token_gemv_sm121.cuh"
#include "shared_attn_mma_sm121.cuh"

#define TOKEN_BLOCK 256

// The selected tokens token_attn stages in shared memory.
#define TOKEN_MAX_SELECTED 2304


// Widen one token's BF16 embedding row and replicate it across width = hc * hidden. With a token
// array, grid row y widens tokens[y] into out + y * width instead, so a token the device picked
// is embedded without the host reading it.

// dst[i] = BF16(src[i]), the KV cache's narrowing append: the projections and their rotary
// stay f32, and the cache keeps what the reference keeps, the model dtype.
extern "C" __global__ void token_cache_bf16(__nv_bfloat16* __restrict__ dst,
                                          const float* __restrict__ src, int count) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        dst[index] = __float2bfloat16_rn(src[index]);
    }
}

// dst[row][0..width] = BF16(src[row][0..width]) for rows rows, with independent strides: the
// indexer's per-token row into its BF16 key cache.
extern "C" __global__ void token_cache_rows_bf16(__nv_bfloat16* __restrict__ dst,
                                               const float* __restrict__ src, int width,
                                               int dst_stride, int src_stride) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    __nv_bfloat16* d = dst + (unsigned long long)row * dst_stride;
    const float* s = src + (unsigned long long)row * src_stride;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < width;
         index += blockDim.x * gridDim.x) {
        d[index] = __float2bfloat16_rn(s[index]);
    }
}

// One indexer block's pooled key: the mean of its ratio keys, RMS-normed with k_weight and
// rotated at the block's first position. It depends on the block's keys alone, so a forward pools
// each block once for every row that scores it, where the score kernel used to pool a block again
// for each row. blockIdx.x is the block; launch 128 threads.
extern "C" __global__ void token_qsa_pool(const __nv_bfloat16* index_keys,
                                        const __nv_bfloat16* k_weight, float* pooled_keys,
                                        int index_dim, int ratio, int rotary, float theta,
                                        float eps, int typed) {
    OPT_PDL_ENTRY();
    const int block = blockIdx.x;
    if (index_dim > 128 || blockDim.x < 128) {
        return;
    }
    token_indexer_pool_body<__nv_bfloat16, false>(
        index_keys + (unsigned long long)block * ratio * index_dim, nullptr, nullptr, k_weight,
        pooled_keys + (unsigned long long)block * index_dim, index_dim, ratio, rotary, theta, eps,
        block * ratio, typed != 0);
}

// token_qsa_pool for a lane whose prompt holds images: each block's key turns at its axes'
// positions of the block's first slot (token_mrope_position). A lane with no image runs
// token_qsa_pool itself.
extern "C" __global__ void token_qsa_pool_mrope(const __nv_bfloat16* index_keys,
                                              const __nv_bfloat16* k_weight, float* pooled_keys,
                                              int index_dim, int ratio, int rotary, float theta,
                                              float eps, int typed, const unsigned* spans,
                                              int images, int h_pairs, int w_pairs) {
    OPT_PDL_ENTRY();
    const int block = blockIdx.x;
    if (index_dim > 128 || blockDim.x < 128) {
        return;
    }
    token_indexer_pool_body<__nv_bfloat16, false, true>(
        index_keys + (unsigned long long)block * ratio * index_dim, nullptr, nullptr, k_weight,
        pooled_keys + (unsigned long long)block * index_dim, index_dim, ratio, rotary, theta, eps,
        block * ratio, typed != 0, spans, images, h_pairs, w_pairs);
}


#define TOKEN_QSA_TILE 64
#define TOKEN_QSA_MAX_HEADS 8

// The indexer's per-block score over the pooled keys: gridDim.x covers the compressed blocks of
// the chunk's last token TOKEN_QSA_TILE at a time, gridDim.y the tokens of the chunk. A token's
// score row is score_stride floats into `scores`, so a chunk keeps one row per token.
//
// A warp scores a block, and its sum takes the order the 128-thread block tree took before it
// (channel t + 64 into t, t + 32 into t, then halving), so the scores are bit-identical. The
// products are rounded on their own (__fmul_rn), as they were when the tree read them from
// shared memory, rather than fused into the first adds.
extern "C" __global__ void token_qsa_scores(const float* __restrict__ index_q,
                                          const float* __restrict__ pooled_keys,
                                          float* __restrict__ scores, int position,
                                          int index_heads, int index_dim, int ratio,
                                          int score_stride) {
    OPT_PDL_ENTRY();
    const int token_index = blockIdx.y;
    const int blocks = (position + token_index + 1) / ratio;
    const int first = blockIdx.x * TOKEN_QSA_TILE;
    if (first >= blocks || index_dim > 128 || index_heads > TOKEN_QSA_MAX_HEADS) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const float* index_q_t = index_q + (unsigned long long)token_index * index_heads * index_dim;
    float* scores_t = scores + (unsigned long long)token_index * score_stride;
    // Stage the token's query heads once: the score body reads every head for every block, and
    // the pre-shared form preloaded them into registers before its block loop.
    __shared__ float staged[TOKEN_QSA_MAX_HEADS * 128];
    for (int index = threadIdx.x; index < index_heads * index_dim; index += blockDim.x) {
        staged[index] = index_q_t[index];
    }
    __syncthreads();
    const int last = first + TOKEN_QSA_TILE < blocks ? first + TOKEN_QSA_TILE : blocks;
    for (int block = first + warp; block < last; block += warps) {
        const float score = token_indexer_score_body<float, false>(
            staged, nullptr, pooled_keys + (unsigned long long)block * index_dim,
            index_heads, index_dim, 1.0f, 1.0f, lane);
        if (lane == 0) scores_t[block] = score;
    }
}


extern "C" __global__ void token_qsa_pick(const float* scores, int* selected, int* count,
                                        int position, int ratio, int budget, int score_stride,
                                        int select_stride) {
    OPT_PDL_ENTRY();
    token_pick_pools(scores, selected, count, position, ratio, budget, score_stride, select_stride,
                   false);
}

// A typed attention (`typed`, a BF16 producer's softmax(dtype=float32).to(bf16) and BF16
// matmul; sparkflash_weights::gqa::attend_rounded): each slot's weight (expf, the accurate
// exponent) becomes its probability rounded to BF16, the value sum runs in f32 over those, and
// the attended value is rounded; a gated head then takes round(out * round(sigmoid(gate))).
__device__ __forceinline__ void token_attn_typed_probabilities(float* weights, int count,
                                                             float total) {
    for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
        weights[slot] = token_bf16_round(weights[slot] / total);
    }
    __syncthreads();
}

__device__ __forceinline__ float token_attn_typed_out(float accumulator, const float* gate) {
    const float out = token_bf16_round(accumulator);
    if (gate == nullptr) {
        return out;
    }
    return token_bf16_round(out * token_bf16_round(1.0f / (1.0f + expf(-*gate))));
}

// GQA attention over the selected keys, with the sigmoid output gate and f32 softmax. A null
// gate leaves the output ungated (GLM-5.3-Flash's DSA).
//
// blockIdx.x is the head and blockIdx.y the token, so one launch covers the whole chunk. The
// kernel is warp-per-slot: warp w owns slots w, w + warps, ... and reduces the head's channels
// with a shuffle instead of a block tree, which is what removes the nine __syncthreads() the
// previous block-per-slot shape spent on every single selected key. At 672 tokens that was about
// six thousand barriers per head per token, and it is why a long prompt measured slower than a
// short one.
//
// The softmax is three block-wide reductions over the whole slot array (max, sum) with the
// normalising divide folded into the value loop, so the only barriers left are one per reduction.
extern "C" __global__ void token_attn(const float* __restrict__ q, const float* __restrict__ gate,
                                    const __nv_bfloat16* __restrict__ keys,
                                    const __nv_bfloat16* __restrict__ values,
                                    const int* __restrict__ selected,
                                    const int* __restrict__ selected_count,
                                    float* __restrict__ out, int heads, int kv_heads, int head_dim,
                                    int groups, int select_stride, int typed) {
    OPT_PDL_ENTRY();
    __shared__ float logits[TOKEN_MAX_SELECTED];
    __shared__ float reduce[TOKEN_BLOCK];
    const int head = blockIdx.x;
    const int token = blockIdx.y;
    const int kv_head = head / groups;
    const int* sel = selected + (unsigned long long)token * select_stride;
    const int nsel = selected_count[token];
    if (head_dim <= 0 || head_dim > TOKEN_BLOCK) {
        return;
    }
    const float* qh = q + ((unsigned long long)token * heads + head) * head_dim;
    const float* gh =
        gate != nullptr ? gate + ((unsigned long long)token * heads + head) * head_dim : nullptr;
    float* outh = out + ((unsigned long long)token * heads + head) * head_dim;
    if (nsel <= 0) {
        // Before the indexer has a full block there is nothing to attend over, and the reference
        // keeps the row at zero rather than leaving the buffer untouched.
        for (int dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
            outh[dim] = 0.0f;
        }
        return;
    }
    if (nsel > TOKEN_MAX_SELECTED) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const float scale = sqrtf((float)head_dim);

    for (int slot = warp; slot < nsel; slot += warps) {
        const __nv_bfloat16* krow =
            keys + (unsigned long long)sel[slot] * kv_heads * head_dim + kv_head * head_dim;
        float dot = 0.0f;
        for (int dim = lane; dim < head_dim; dim += 32) {
            dot += qh[dim] * __bfloat162float(krow[dim]);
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
        const float weight = typed ? expf(logits[slot] - maximum) : __expf(logits[slot] - maximum);
        logits[slot] = weight;
        local_sum += weight;
    }
    const float total = token_block_sum(local_sum, reduce);
    if (typed) {
        token_attn_typed_probabilities(logits, nsel, total);
    }

    for (int dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float accumulator = 0.0f;
        for (int slot = 0; slot < nsel; ++slot) {
            accumulator += logits[slot] *
                           __bfloat162float(
                               values[(unsigned long long)sel[slot] * kv_heads * head_dim +
                                      kv_head * head_dim + dim]);
        }
        outh[dim] = typed ? token_attn_typed_out(accumulator, gh != nullptr ? &gh[dim] : nullptr)
                    : gh != nullptr ? accumulator / total / (1.0f + __expf(-gh[dim]))
                                    : accumulator / total;
    }
}

// ---------------------------------------------------------------------------------------------
// Full causal attention (Qwen3.5/3.6's gated GQA, no sparse indexer).
//
// Row r of a chunk that starts at `position` sees the positions 0..=position + r. token_attn_full
// splits those over up to TOKEN_FULL_SPLITS CTAs a (head, row): split s takes a contiguous run,
// walks it TOKEN_FULL_TILE keys at a time with the running maximum, sum and value accumulator of an
// online softmax, and leaves (maximum, sum, accumulator[head_dim]) in its partial slot.
// token_attn_full_combine rescales the splits to their common maximum, adds them in split order,
// normalises and applies the sigmoid output gate. A row's split count is a function of its own
// visible length (token_full_splits), so its bits do not depend on the chunk it is in or on the
// launch's grid. The dot products and the softmax's exponent are token_attn's.
// ---------------------------------------------------------------------------------------------
#define TOKEN_FULL_TILE 256
#define TOKEN_FULL_SPLITS 16

// The splits a row that sees `visible` positions takes: one a tile, at most TOKEN_FULL_SPLITS.
__device__ __forceinline__ int token_full_splits(int visible) {
    return min(TOKEN_FULL_SPLITS, (visible + TOKEN_FULL_TILE - 1) / TOKEN_FULL_TILE);
}

// grid (heads, rows, max over the rows of token_full_splits), TOKEN_BLOCK threads, head_dim at most
// TOKEN_BLOCK. q and the caches as token_attn's; `partials` holds [rows][heads][TOKEN_FULL_SPLITS]
// slots of head_dim + 2 floats.
extern "C" __global__ void token_attn_full(const float* __restrict__ q,
                                         const __nv_bfloat16* __restrict__ keys,
                                         const __nv_bfloat16* __restrict__ values,
                                         float* __restrict__ partials, int position, int heads,
                                         int kv_heads, int head_dim, int groups) {
    OPT_PDL_ENTRY();
    __shared__ float logits[TOKEN_FULL_TILE];
    __shared__ float reduce[TOKEN_BLOCK];
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int split = blockIdx.z;
    const int visible = position + row + 1;
    const int splits = token_full_splits(visible);
    if (split >= splits || head_dim <= 0 || head_dim > TOKEN_BLOCK) {
        return;
    }
    const int span = (visible + splits - 1) / splits;
    const int first = split * span;
    const int last = min(visible, first + span);
    const int kv_head = head / groups;
    const float* qh = q + ((unsigned long long)row * heads + head) * head_dim;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const float scale = sqrtf((float)head_dim);
    const unsigned long long kv_row = (unsigned long long)kv_heads * head_dim;
    float maximum = -INFINITY;
    float sum = 0.0f;
    float accumulator = 0.0f;
    for (int base = first; base < last; base += TOKEN_FULL_TILE) {
        const int count = min(TOKEN_FULL_TILE, last - base);
        for (int slot = warp; slot < count; slot += warps) {
            const __nv_bfloat16* krow =
                keys + (unsigned long long)(base + slot) * kv_row + kv_head * head_dim;
            float dot = 0.0f;
            for (int dim = lane; dim < head_dim; dim += 32) {
                dot += qh[dim] * __bfloat162float(krow[dim]);
            }
            dot = token_warp_sum(dot);
            if (lane == 0) {
                logits[slot] = dot / scale;
            }
        }
        __syncthreads();
        float local_max = -INFINITY;
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            local_max = fmaxf(local_max, logits[slot]);
        }
        const float next = fmaxf(maximum, token_block_max(local_max, reduce));
        // exp(-inf) is zero: the first tile scales the empty running values by nothing.
        const float rescale = __expf(maximum - next);
        float local_sum = 0.0f;
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            const float weight = __expf(logits[slot] - next);
            logits[slot] = weight;
            local_sum += weight;
        }
        sum = sum * rescale + token_block_sum(local_sum, reduce);
        if (threadIdx.x < head_dim) {
            float tile = 0.0f;
            for (int slot = 0; slot < count; ++slot) {
                tile += logits[slot] *
                        __bfloat162float(values[(unsigned long long)(base + slot) * kv_row +
                                                kv_head * head_dim + threadIdx.x]);
            }
            accumulator = accumulator * rescale + tile;
        }
        maximum = next;
        // The next tile's logits overwrite this one's weights.
        __syncthreads();
    }
    float* part = partials +
                  (((unsigned long long)row * heads + head) * TOKEN_FULL_SPLITS + split) *
                      (head_dim + 2);
    if (threadIdx.x == 0) {
        part[0] = maximum;
        part[1] = sum;
    }
    if (threadIdx.x < head_dim) {
        part[2 + threadIdx.x] = accumulator;
    }
}

// out = (sum of the splits rescaled to their common maximum) / (their rescaled sums), times
// sigmoid(gate): grid (heads, rows), TOKEN_BLOCK threads. An empty split (maximum -inf, sum 0)
// adds nothing.
extern "C" __global__ void token_attn_full_combine(const float* __restrict__ partials,
                                                 const float* __restrict__ gate,
                                                 float* __restrict__ out, int position,
                                                 int heads, int head_dim) {
    OPT_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int splits = token_full_splits(position + row + 1);
    const int stride = head_dim + 2;
    const float* part =
        partials + ((unsigned long long)row * heads + head) * TOKEN_FULL_SPLITS * stride;
    float maximum = -INFINITY;
    for (int split = 0; split < splits; ++split) {
        maximum = fmaxf(maximum, part[split * stride]);
    }
    float total = 0.0f;
    for (int split = 0; split < splits; ++split) {
        total += part[split * stride + 1] * __expf(part[split * stride] - maximum);
    }
    const unsigned long long at = ((unsigned long long)row * heads + head) * head_dim;
    for (int dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float accumulator = 0.0f;
        for (int split = 0; split < splits; ++split) {
            accumulator +=
                part[split * stride + 2 + dim] * __expf(part[split * stride] - maximum);
        }
        const float value = accumulator / total;
        out[at + dim] = gate != nullptr ? value / (1.0f + __expf(-gate[at + dim])) : value;
    }
}

// ---------------------------------------------------------------------------------------------
// Typed full causal attention: a BF16 producer's softmax(dtype=float32).to(bf16) and BF16 matmul
// over every causal position (sparkflash_weights::gqa::attend_rounded; token_attn's `typed`). A
// probability is rounded against the row's whole softmax, so the online form cannot round it: a
// stats pass leaves each split's maximum and sum (token_attn_full_stats), the value pass recombines
// them to the row's maximum and total in split order (each CTA of a row the same walk, so the
// same values), rounds each probability and sums its run of values in f32 (token_attn_full_typed),
// and the combine adds the splits in order and rounds the attended value, then the gate as
// token_attn's typed form does (token_attn_full_typed_combine). The splits, the tiles and the dot
// products are token_attn_full's; the exponent is the accurate expf, as token_attn's typed form.
// ---------------------------------------------------------------------------------------------

// The logits of keys base .. base + count of one (row, head): logits[slot] = q . k / sqrt(head_dim),
// a warp a key, as token_attn_full walks them. Ends with a barrier.
__device__ __forceinline__ void token_full_tile_logits(const float* qh,
                                                      const __nv_bfloat16* __restrict__ keys,
                                                      unsigned long long kv_row, int kv_head,
                                                      int head_dim, int base, int count,
                                                      float scale, float* logits) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int slot = warp; slot < count; slot += warps) {
        const __nv_bfloat16* krow = keys + (unsigned long long)(base + slot) * kv_row + kv_head * head_dim;
        float dot = 0.0f;
        for (int dim = lane; dim < head_dim; dim += 32) {
            dot += qh[dim] * __bfloat162float(krow[dim]);
        }
        dot = token_warp_sum(dot);
        if (lane == 0) {
            logits[slot] = dot / scale;
        }
    }
    __syncthreads();
}

// The split's run of keys, as token_attn_full splits a row's visible positions; false for a split
// past the row's count.
__device__ __forceinline__ bool token_full_split_run(int position, int row, int split, int* first,
                                                     int* last) {
    const int visible = position + row + 1;
    const int splits = token_full_splits(visible);
    if (split >= splits) {
        return false;
    }
    const int span = (visible + splits - 1) / splits;
    *first = split * span;
    *last = min(visible, *first + span);
    return true;
}

// The stats pass: grid and partials as token_attn_full's; each split's running maximum and its sum
// of expf(logit - maximum), rescaled as the maximum moves, in part[0] and part[1].
extern "C" __global__ void token_attn_full_stats(const float* __restrict__ q,
                                               const __nv_bfloat16* __restrict__ keys,
                                               float* __restrict__ partials, int position,
                                               int heads, int kv_heads, int head_dim, int groups) {
    OPT_PDL_ENTRY();
    __shared__ float logits[TOKEN_FULL_TILE];
    __shared__ float reduce[TOKEN_BLOCK];
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int split = blockIdx.z;
    int first = 0;
    int last = 0;
    if (head_dim <= 0 || head_dim > TOKEN_BLOCK ||
        !token_full_split_run(position, row, split, &first, &last)) {
        return;
    }
    const float* qh = q + ((unsigned long long)row * heads + head) * head_dim;
    const float scale = sqrtf((float)head_dim);
    const unsigned long long kv_row = (unsigned long long)kv_heads * head_dim;
    float maximum = -INFINITY;
    float sum = 0.0f;
    for (int base = first; base < last; base += TOKEN_FULL_TILE) {
        const int count = min(TOKEN_FULL_TILE, last - base);
        token_full_tile_logits(qh, keys, kv_row, head / groups, head_dim, base, count, scale, logits);
        float local_max = -INFINITY;
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            local_max = fmaxf(local_max, logits[slot]);
        }
        const float next = fmaxf(maximum, token_block_max(local_max, reduce));
        float local_sum = 0.0f;
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            local_sum += expf(logits[slot] - next);
        }
        sum = sum * expf(maximum - next) + token_block_sum(local_sum, reduce);
        maximum = next;
        __syncthreads();
    }
    float* part = partials +
                  (((unsigned long long)row * heads + head) * TOKEN_FULL_SPLITS + split) *
                      (head_dim + 2);
    if (threadIdx.x == 0) {
        part[0] = maximum;
        part[1] = sum;
    }
}

// The row's maximum and total over its splits' stats, in split order.
__device__ __forceinline__ void token_full_row_softmax(const float* part, int splits, int stride,
                                                       float* maximum, float* total) {
    float top = -INFINITY;
    for (int split = 0; split < splits; ++split) {
        top = fmaxf(top, part[split * stride]);
    }
    float sum = 0.0f;
    for (int split = 0; split < splits; ++split) {
        sum += part[split * stride + 1] * expf(part[split * stride] - top);
    }
    *maximum = top;
    *total = sum;
}

// The value pass: grid as token_attn_full's; each probability round(expf(logit - maximum) / total)
// against the row's softmax, the split's values summed in f32 in key order into part[2 + dim].
extern "C" __global__ void token_attn_full_typed(const float* __restrict__ q,
                                               const __nv_bfloat16* __restrict__ keys,
                                               const __nv_bfloat16* __restrict__ values,
                                               float* __restrict__ partials, int position,
                                               int heads, int kv_heads, int head_dim, int groups) {
    OPT_PDL_ENTRY();
    __shared__ float logits[TOKEN_FULL_TILE];
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int split = blockIdx.z;
    int first = 0;
    int last = 0;
    if (head_dim <= 0 || head_dim > TOKEN_BLOCK ||
        !token_full_split_run(position, row, split, &first, &last)) {
        return;
    }
    const int stride = head_dim + 2;
    float* row_parts = partials + ((unsigned long long)row * heads + head) * TOKEN_FULL_SPLITS * stride;
    float maximum = 0.0f;
    float total = 0.0f;
    token_full_row_softmax(row_parts, token_full_splits(position + row + 1), stride, &maximum,
                           &total);
    const int kv_head = head / groups;
    const float* qh = q + ((unsigned long long)row * heads + head) * head_dim;
    const float scale = sqrtf((float)head_dim);
    const unsigned long long kv_row = (unsigned long long)kv_heads * head_dim;
    float accumulator = 0.0f;
    for (int base = first; base < last; base += TOKEN_FULL_TILE) {
        const int count = min(TOKEN_FULL_TILE, last - base);
        token_full_tile_logits(qh, keys, kv_row, kv_head, head_dim, base, count, scale, logits);
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            logits[slot] = token_bf16_round(expf(logits[slot] - maximum) / total);
        }
        __syncthreads();
        if (threadIdx.x < head_dim) {
            for (int slot = 0; slot < count; ++slot) {
                accumulator += logits[slot] *
                               __bfloat162float(values[(unsigned long long)(base + slot) * kv_row +
                                                       kv_head * head_dim + threadIdx.x]);
            }
        }
        // The next tile's logits overwrite this one's probabilities.
        __syncthreads();
    }
    if (threadIdx.x < head_dim) {
        row_parts[split * stride + 2 + threadIdx.x] = accumulator;
    }
}

// out = round(the splits' value sums added in split order), gated as token_attn's typed form:
// grid (heads, rows), TOKEN_BLOCK threads.
extern "C" __global__ void token_attn_full_typed_combine(const float* __restrict__ partials,
                                                       const float* __restrict__ gate,
                                                       float* __restrict__ out, int position,
                                                       int heads, int head_dim) {
    OPT_PDL_ENTRY();
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int splits = token_full_splits(position + row + 1);
    const int stride = head_dim + 2;
    const float* part =
        partials + ((unsigned long long)row * heads + head) * TOKEN_FULL_SPLITS * stride;
    const unsigned long long at = ((unsigned long long)row * heads + head) * head_dim;
    for (int dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float accumulator = 0.0f;
        for (int split = 0; split < splits; ++split) {
            accumulator += part[split * stride + 2 + dim];
        }
        out[at + dim] = token_attn_typed_out(accumulator, gate != nullptr ? &gate[at + dim] : nullptr);
    }
}

// Block reductions of HEADS values at once, each over the same tree as token_block_max and
// token_block_sum, so each head's result is bit-identical to reducing it alone; scratch holds
// HEADS * blockDim.x floats. Reusable back to back, as those are.
template <int HEADS>
__device__ void token_block_max_heads(float* value, float* scratch) {
    const int thread = threadIdx.x;
    const int width = blockDim.x;
#pragma unroll
    for (int head = 0; head < HEADS; ++head) {
        scratch[head * width + thread] = value[head];
    }
    __syncthreads();
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
        if (thread < stride) {
#pragma unroll
            for (int head = 0; head < HEADS; ++head) {
                float* at = scratch + head * width + thread;
                at[0] = fmaxf(at[0], at[stride]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int head = 0; head < HEADS; ++head) {
        value[head] = scratch[head * width];
    }
    __syncthreads();
}

template <int HEADS>
__device__ void token_block_sum_heads(float* value, float* scratch) {
    const int thread = threadIdx.x;
    const int width = blockDim.x;
#pragma unroll
    for (int head = 0; head < HEADS; ++head) {
        scratch[head * width + thread] = value[head];
    }
    __syncthreads();
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
        if (thread < stride) {
#pragma unroll
            for (int head = 0; head < HEADS; ++head) {
                float* at = scratch + head * width + thread;
                at[0] += at[stride];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int head = 0; head < HEADS; ++head) {
        value[head] = scratch[head * width];
    }
    __syncthreads();
}

// The query heads token_attn_group computes in one CTA; it divides the released configuration's
// twelve query heads a KV head. token_attn_group6 takes six, the share of a KV head's twelve each rank
// of a four-rank group holds.
#define TOKEN_ATTN_GROUP 4
// The selected tokens token_attn_group stages in shared memory: the released configuration's 2,051
// (512 blocks of four and the incomplete tail) rounded up to a multiple of four. The host sends a
// configuration that can select more to token_attn.
#define TOKEN_ATTN_GROUP_SELECTED 2052
// Keys a warp has in flight in the key pass, and values a thread has in flight in the value pass.
#define TOKEN_ATTN_GROUP_KEYS 2
#define TOKEN_ATTN_GROUP_VALUES 16

// token_attn for HEADS query heads of one KV head at once (token_attn_group: TOKEN_ATTN_GROUP of them).
//
// Every head is computed exactly as token_attn computes it alone: the same lane takes the same
// channels of a key in the same order, the same warp and block trees reduce them, and the value
// sum runs over the slots in order, so the outputs are bit-identical. What changes is the
// reading: a token's selected keys and values, about 1 MiB each at the full budget, are read once for
// the group instead of once a head, and twelve query heads share a KV head. The loads are batched
// ahead of the arithmetic that consumes them, which reorders reads and nothing else.
//
// blockIdx.x is the head group (its first head is blockIdx.x * HEADS) and blockIdx.y the token.
// Dynamic shared memory holds a row of TOKEN_ATTN_GROUP_SELECTED logits a head, then a block of
// reduction floats a head, then the token's selection.
template <int HEADS>
__device__ __forceinline__ void token_attn_group_heads(const float* __restrict__ q,
                                                     const float* __restrict__ gate,
                                                     const __nv_bfloat16* __restrict__ keys,
                                                     const __nv_bfloat16* __restrict__ values,
                                                     const int* __restrict__ selected,
                                                     const int* __restrict__ selected_count,
                                                     float* __restrict__ out, int heads,
                                                     int kv_heads, int head_dim, int groups,
                                                     int select_stride, bool typed) {
    constexpr int IN = TOKEN_ATTN_GROUP_KEYS;
    constexpr int UNROLL = TOKEN_ATTN_GROUP_VALUES;
    extern __shared__ float token_attn_shared[];
    float* logits = token_attn_shared;
    float* reduce = logits + HEADS * TOKEN_ATTN_GROUP_SELECTED;
    int* sel = (int*)(reduce + HEADS * TOKEN_BLOCK);
    const int first = blockIdx.x * HEADS;
    const int token = blockIdx.y;
    const int kv_head = first / groups;
    const int nsel = selected_count[token];
    if (head_dim <= 0 || head_dim > TOKEN_BLOCK) {
        return;
    }
    const unsigned long long row = ((unsigned long long)token * heads + first) * head_dim;
    if (nsel <= 0) {
        for (int index = threadIdx.x; index < HEADS * head_dim; index += blockDim.x) {
            out[row + index] = 0.0f;
        }
        return;
    }
    if (nsel > TOKEN_ATTN_GROUP_SELECTED) {
        return;
    }
    const unsigned long long kv_stride = (unsigned long long)kv_heads * head_dim;
    const unsigned long long kv_offset = (unsigned long long)kv_head * head_dim;
    {
        const int* source = selected + (unsigned long long)token * select_stride;
        for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
            sel[slot] = source[slot];
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const float scale = sqrtf((float)head_dim);

    // The lane's channels of every head's query, held across its slots.
    float query[HEADS][TOKEN_BLOCK / 32];
#pragma unroll
    for (int head = 0; head < HEADS; ++head) {
#pragma unroll
        for (int step = 0; step < TOKEN_BLOCK / 32; ++step) {
            const int dim = lane + 32 * step;
            query[head][step] = dim < head_dim ? q[row + head * head_dim + dim] : 0.0f;
        }
    }
    __syncthreads();
    // Warp w still owns slots w, w + warps, ...; it loads IN of them before scoring the first. A
    // slot past the selection reloads the base slot and is not written.
    for (int base = warp; base < nsel; base += IN * warps) {
        float key[IN][TOKEN_BLOCK / 32];
#pragma unroll
        for (int k = 0; k < IN; ++k) {
            const int slot = base + k * warps < nsel ? base + k * warps : base;
            const __nv_bfloat16* krow =
                keys + (unsigned long long)sel[slot] * kv_stride + kv_offset;
#pragma unroll
            for (int step = 0; step < TOKEN_BLOCK / 32; ++step) {
                const int dim = lane + 32 * step;
                key[k][step] =
                    dim < head_dim ? __bfloat162float(krow[dim]) : 0.0f;
            }
        }
#pragma unroll
        for (int k = 0; k < IN; ++k) {
            const int slot = base + k * warps;
            float dot[HEADS];
#pragma unroll
            for (int head = 0; head < HEADS; ++head) {
                dot[head] = 0.0f;
            }
#pragma unroll
            for (int step = 0; step < TOKEN_BLOCK / 32; ++step) {
                if (lane + 32 * step < head_dim) {
#pragma unroll
                    for (int head = 0; head < HEADS; ++head) {
                        dot[head] += query[head][step] * key[k][step];
                    }
                }
            }
#pragma unroll
            for (int head = 0; head < HEADS; ++head) {
                dot[head] = token_warp_sum(dot[head]);
            }
            if (lane == 0 && slot < nsel) {
#pragma unroll
                for (int head = 0; head < HEADS; ++head) {
                    logits[head * TOKEN_ATTN_GROUP_SELECTED + slot] = dot[head] / scale;
                }
            }
        }
    }
    __syncthreads();

    float maximum[HEADS];
#pragma unroll
    for (int head = 0; head < HEADS; ++head) {
        maximum[head] = -INFINITY;
        for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
            maximum[head] = fmaxf(maximum[head], logits[head * TOKEN_ATTN_GROUP_SELECTED + slot]);
        }
    }
    token_block_max_heads<HEADS>(maximum, reduce);
    float total[HEADS];
#pragma unroll
    for (int head = 0; head < HEADS; ++head) {
        total[head] = 0.0f;
        for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
            const float shifted = logits[head * TOKEN_ATTN_GROUP_SELECTED + slot] - maximum[head];
            const float weight = typed ? expf(shifted) : __expf(shifted);
            logits[head * TOKEN_ATTN_GROUP_SELECTED + slot] = weight;
            total[head] += weight;
        }
    }
    token_block_sum_heads<HEADS>(total, reduce);
    if (typed) {
#pragma unroll
        for (int head = 0; head < HEADS; ++head) {
            for (int slot = threadIdx.x; slot < nsel; slot += blockDim.x) {
                logits[head * TOKEN_ATTN_GROUP_SELECTED + slot] =
                    token_bf16_round(logits[head * TOKEN_ATTN_GROUP_SELECTED + slot] / total[head]);
            }
        }
        __syncthreads();
    }

    for (int dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float accumulator[HEADS];
#pragma unroll
        for (int head = 0; head < HEADS; ++head) {
            accumulator[head] = 0.0f;
        }
        const __nv_bfloat16* column = values + kv_offset + dim;
        int slot = 0;
        for (; slot + UNROLL <= nsel; slot += UNROLL) {
            float value[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                value[u] = __bfloat162float(
                    column[(unsigned long long)sel[slot + u] * kv_stride]);
            }
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
#pragma unroll
                for (int head = 0; head < HEADS; ++head) {
                    accumulator[head] +=
                        logits[head * TOKEN_ATTN_GROUP_SELECTED + slot + u] * value[u];
                }
            }
        }
        for (; slot < nsel; ++slot) {
            const float value =
                __bfloat162float(column[(unsigned long long)sel[slot] * kv_stride]);
#pragma unroll
            for (int head = 0; head < HEADS; ++head) {
                accumulator[head] += logits[head * TOKEN_ATTN_GROUP_SELECTED + slot] * value;
            }
        }
#pragma unroll
        for (int head = 0; head < HEADS; ++head) {
            out[row + head * head_dim + dim] =
                typed ? token_attn_typed_out(accumulator[head], &gate[row + head * head_dim + dim])
                      : accumulator[head] / total[head] /
                            (1.0f + __expf(-gate[row + head * head_dim + dim]));
        }
    }
}

extern "C" __global__ void token_attn_group(const float* __restrict__ q,
                                          const float* __restrict__ gate,
                                          const __nv_bfloat16* __restrict__ keys,
                                          const __nv_bfloat16* __restrict__ values,
                                          const int* __restrict__ selected,
                                          const int* __restrict__ selected_count,
                                          float* __restrict__ out, int heads, int kv_heads,
                                          int head_dim, int groups, int select_stride, int typed) {
    OPT_PDL_ENTRY();
    token_attn_group_heads<TOKEN_ATTN_GROUP>(q, gate, keys, values, selected, selected_count, out,
                                         heads, kv_heads, head_dim, groups, select_stride,
                                         typed != 0);
}

extern "C" __global__ void token_attn_group6(const float* __restrict__ q,
                                           const float* __restrict__ gate,
                                           const __nv_bfloat16* __restrict__ keys,
                                           const __nv_bfloat16* __restrict__ values,
                                           const int* __restrict__ selected,
                                           const int* __restrict__ selected_count,
                                           float* __restrict__ out, int heads, int kv_heads,
                                           int head_dim, int groups, int select_stride, int typed) {
    OPT_PDL_ENTRY();
    token_attn_group_heads<6>(q, gate, keys, values, selected, selected_count, out, heads,
                            kv_heads, head_dim, groups, select_stride, typed != 0);
}

// ---------------------------------------------------------------------------------------------
// The typed grouped attention on tensor cores (token_attn_group_mma): a typed stack's (bf16_stream)
// selected attention for eight query heads of one KV head and one row, at a 256-wide head.
//
// The arithmetic is the typed body's: the logits are the BF16 queries' dots with the BF16 keys
// over the head's 256 channels, over the square root of the head width; the softmax takes the
// max, expf of the shifted logits, their f32 sum, and rounds each normalized weight to BF16; the
// output is the f32 sum of the BF16 weights times the BF16 values, rounded, gated as
// token_attn_typed_out gates. What moves is the order of the two f32 sums (mma.sync m16n8k16
// accumulates the dots and the weighted values in its own order), so the outputs land within the
// typed bar of the host's (crates/sparkflash-ops/tests/gqa_typed_device.rs), not on the scalar
// bodies' bits. The queries a typed stack attends with are BF16 values already (the rounded head
// norm and the typed turn), so reading them as BF16 is exact.
//
// The logits are the transpose, slots by heads: A is sixteen selected keys (a lane reads 16 bytes
// of a key row, so a 32-channel chunk feeds two k-steps and the queries are read in the same
// channel order), B the eight heads' queries. The weighted values are the transpose too, channels
// by heads: A is the values' transpose, built from 16-byte loads of four slots' rows with byte
// permutes, B the eight heads' BF16 weights, staged in shared memory.
//
// blockIdx.x is the group of eight heads (its first head is blockIdx.x * 8), blockIdx.y the row;
// TOKEN_ATTN_MMA_THREADS threads. Each warp scores every eighth tile of sixteen slots and holds
// its logits in registers; for the values, warp w takes 64 channels (w & 3) over half the slots
// (w >> 2), and the second half's partial sums join the first's through shared memory.
#include "opt_mma_bf16_sm121.cuh"

#define TOKEN_ATTN_MMA_HEADS 8
#define TOKEN_ATTN_MMA_DIM 256
#define TOKEN_ATTN_MMA_WARPS 8
#define TOKEN_ATTN_MMA_THREADS (32 * TOKEN_ATTN_MMA_WARPS)
#define TOKEN_ATTN_MMA_TILES ((TOKEN_ATTN_GROUP_SELECTED + 15) / 16)
#define TOKEN_ATTN_MMA_WARP_TILES ((TOKEN_ATTN_MMA_TILES + TOKEN_ATTN_MMA_WARPS - 1) / TOKEN_ATTN_MMA_WARPS)
// A head's row of weights in shared memory: past the 2,064 slots of the last tile, and 1,036
// words, so the eight heads' rows start 12 banks apart and a fragment load does not conflict.
#define TOKEN_ATTN_MMA_STRIDE 2072

__device__ __forceinline__ void token_attn_group_mma_body(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ keys, const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ selected, const int* __restrict__ selected_count,
    float* __restrict__ out, int heads, int kv_heads, int head_dim, int groups,
    int select_stride) {
    constexpr int H = TOKEN_ATTN_MMA_HEADS;
    constexpr int STRIDE = TOKEN_ATTN_MMA_STRIDE;
    extern __shared__ __align__(16) unsigned char token_attn_mma_shared[];
    __nv_bfloat16* probs = reinterpret_cast<__nv_bfloat16*>(token_attn_mma_shared);
    int* sel = reinterpret_cast<int*>(probs + H * STRIDE);
    float* reduce = reinterpret_cast<float*>(sel + TOKEN_ATTN_MMA_TILES * 16);
    // After the weighted values, the second half's partial sums: H * 256 floats over the weights.
    float* partial = reinterpret_cast<float*>(token_attn_mma_shared);

    const int first = blockIdx.x * H;
    const int token = blockIdx.y;
    const int kv_head = first / groups;
    const int nsel = selected_count[token];
    if (head_dim != TOKEN_ATTN_MMA_DIM) {
        return;
    }
    const unsigned long long row = ((unsigned long long)token * heads + first) * head_dim;
    if (nsel <= 0) {
        for (int index = threadIdx.x; index < H * head_dim; index += blockDim.x) {
            out[row + index] = 0.0f;
        }
        return;
    }
    if (nsel > TOKEN_ATTN_GROUP_SELECTED) {
        return;
    }
    const int tiles = (nsel + 15) >> 4;
    {
        // The last tile's slots past the selection read the last selected row (weight zero).
        const int* source = selected + (unsigned long long)token * select_stride;
        for (int slot = threadIdx.x; slot < tiles * 16; slot += blockDim.x) {
            sel[slot] = source[slot < nsel ? slot : nsel - 1];
        }
    }
    const unsigned long long kv_stride = (unsigned long long)kv_heads * head_dim;
    const unsigned long long kv_offset = (unsigned long long)kv_head * head_dim;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int c = lane & 3;
    const float scale = sqrtf((float)head_dim);

    // Head g's query channels 32j + 8c .. 32j + 8c + 7, as BF16 pairs: k-step 2j takes the first
    // two pairs, 2j + 1 the last two, in the order a lane reads a key's 16 bytes.
    uint32_t query[8][4];
    {
        const float* head = q + row + (unsigned long long)g * head_dim;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 lo = *reinterpret_cast<const float4*>(head + 32 * j + 8 * c);
            const float4 hi = *reinterpret_cast<const float4*>(head + 32 * j + 8 * c + 4);
            query[j][0] = ob_pack(__float2bfloat16_rn(lo.x), __float2bfloat16_rn(lo.y));
            query[j][1] = ob_pack(__float2bfloat16_rn(lo.z), __float2bfloat16_rn(lo.w));
            query[j][2] = ob_pack(__float2bfloat16_rn(hi.x), __float2bfloat16_rn(hi.y));
            query[j][3] = ob_pack(__float2bfloat16_rn(hi.z), __float2bfloat16_rn(hi.w));
        }
    }
    __syncthreads();

    // Logits: tile warp + 8i, slots 16 * tile + g and + 8, heads 2c and 2c + 1.
    float logit[TOKEN_ATTN_MMA_WARP_TILES][4];
#pragma unroll
    for (int i = 0; i < TOKEN_ATTN_MMA_WARP_TILES; ++i) {
        const int tile = warp + TOKEN_ATTN_MMA_WARPS * i;
        if (tile < tiles) {
            const uint4* k0 = reinterpret_cast<const uint4*>(
                keys + (unsigned long long)sel[16 * tile + g] * kv_stride + kv_offset + 8 * c);
            const uint4* k1 = reinterpret_cast<const uint4*>(
                keys + (unsigned long long)sel[16 * tile + g + 8] * kv_stride + kv_offset + 8 * c);
            uint4 x[8], y[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                x[j] = __ldg(k0 + 4 * j);
                y[j] = __ldg(k1 + 4 * j);
            }
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t lo[4] = {x[j].x, y[j].x, x[j].y, y[j].y};
                ob_mma(d, lo, query[j][0], query[j][1]);
                const uint32_t hi[4] = {x[j].z, y[j].z, x[j].w, y[j].w};
                ob_mma(d, hi, query[j][2], query[j][3]);
            }
            const bool low = 16 * tile + g < nsel;
            const bool high = 16 * tile + g + 8 < nsel;
            logit[i][0] = low ? d[0] / scale : -INFINITY;
            logit[i][1] = low ? d[1] / scale : -INFINITY;
            logit[i][2] = high ? d[2] / scale : -INFINITY;
            logit[i][3] = high ? d[3] / scale : -INFINITY;
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                logit[i][r] = -INFINITY;
            }
        }
    }

    // The max and the sum of each head (2c and 2c + 1 here): the lane's, the warp's over g, the
    // block's over the warps.
    float maximum[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int i = 0; i < TOKEN_ATTN_MMA_WARP_TILES; ++i) {
        maximum[0] = fmaxf(maximum[0], fmaxf(logit[i][0], logit[i][2]));
        maximum[1] = fmaxf(maximum[1], fmaxf(logit[i][1], logit[i][3]));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int mask = 4; mask < 32; mask <<= 1) {
            maximum[h] = fmaxf(maximum[h], __shfl_xor_sync(0xffffffffu, maximum[h], mask));
        }
    }
    if (g == 0) {
        reduce[warp * H + 2 * c] = maximum[0];
        reduce[warp * H + 2 * c + 1] = maximum[1];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float m = reduce[2 * c + h];
#pragma unroll
        for (int w = 1; w < TOKEN_ATTN_MMA_WARPS; ++w) {
            m = fmaxf(m, reduce[w * H + 2 * c + h]);
        }
        maximum[h] = m;
    }
    __syncthreads();
    float total[2] = {0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < TOKEN_ATTN_MMA_WARP_TILES; ++i) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float weight = expf(logit[i][r] - maximum[r & 1]);
            logit[i][r] = weight;
            total[r & 1] += weight;
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int mask = 4; mask < 32; mask <<= 1) {
            total[h] += __shfl_xor_sync(0xffffffffu, total[h], mask);
        }
    }
    if (g == 0) {
        reduce[warp * H + 2 * c] = total[0];
        reduce[warp * H + 2 * c + 1] = total[1];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < TOKEN_ATTN_MMA_WARPS; ++w) {
            sum += reduce[w * H + 2 * c + h];
        }
        total[h] = sum;
    }
    // The normalized weights, rounded to BF16, a head's row each (zero past the selection).
#pragma unroll
    for (int i = 0; i < TOKEN_ATTN_MMA_WARP_TILES; ++i) {
        const int tile = warp + TOKEN_ATTN_MMA_WARPS * i;
        if (tile < tiles) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int head = 2 * c + (r & 1);
                const int slot = 16 * tile + g + 8 * (r >> 1);
                probs[head * STRIDE + slot] = __float2bfloat16_rn(logit[i][r] / total[r & 1]);
            }
        }
    }
    __syncthreads();

    // Weighted values: channels 64 * (warp & 3) + 8g + 2t (row g of m-tile t) and + 1 (row
    // g + 8), heads 2c and 2c + 1, over k-steps [begin, end) of sixteen slots.
    const int quarter = warp & 3;
    const int half = warp >> 2;
    const int split = (tiles + 1) >> 1;
    const int begin = half == 0 ? 0 : split;
    const int end = half == 0 ? split : tiles;
    float acc[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[t][r] = 0.0f;
        }
    }
    const __nv_bfloat16* column = values + kv_offset + 64 * quarter + 8 * g;
    const uint32_t* weights = reinterpret_cast<const uint32_t*>(probs + g * STRIDE + 2 * c);
    for (int step = begin; step < end; ++step) {
        const int base = 16 * step + 2 * c;
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(column + (unsigned long long)sel[base] * kv_stride));
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(column + (unsigned long long)sel[base + 1] * kv_stride));
        const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(column + (unsigned long long)sel[base + 8] * kv_stride));
        const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(column + (unsigned long long)sel[base + 9] * kv_stride));
        const uint32_t b0 = weights[8 * step];
        const uint32_t b1 = weights[8 * step + 4];
        const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t w2[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t w3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t a[4] = {
                __byte_perm(w0[t], w1[t], 0x5410),
                __byte_perm(w0[t], w1[t], 0x7632),
                __byte_perm(w2[t], w3[t], 0x5410),
                __byte_perm(w2[t], w3[t], 0x7632),
            };
            ob_mma(acc[t], a, b0, b1);
        }
    }
    __syncthreads();
    if (half == 1) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int dim = 64 * quarter + 8 * g + 2 * t;
            partial[(2 * c) * TOKEN_ATTN_MMA_DIM + dim] = acc[t][0];
            partial[(2 * c + 1) * TOKEN_ATTN_MMA_DIM + dim] = acc[t][1];
            partial[(2 * c) * TOKEN_ATTN_MMA_DIM + dim + 1] = acc[t][2];
            partial[(2 * c + 1) * TOKEN_ATTN_MMA_DIM + dim + 1] = acc[t][3];
        }
    }
    __syncthreads();
    if (half == 0) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int dim = 64 * quarter + 8 * g + 2 * t;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int head = 2 * c + (r & 1);
                const int at = head * TOKEN_ATTN_MMA_DIM + dim + (r >> 1);
                const float sum = acc[t][r] + partial[at];
                out[row + at] = token_attn_typed_out(sum, gate != nullptr ? &gate[row + at] : nullptr);
            }
        }
    }
}

// Two blocks an SM (at most 128 registers a thread): 2.1x the four-head scalar body over a
// 128-row chunk whose rows share no picks, against 1.5x at one block an SM.
extern "C" __global__ void __launch_bounds__(TOKEN_ATTN_MMA_THREADS, 2) token_attn_group_mma(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ keys, const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ selected, const int* __restrict__ selected_count,
    float* __restrict__ out, int heads, int kv_heads, int head_dim, int groups,
    int select_stride, int typed) {
    OPT_PDL_ENTRY();
    // A typed stack's body only: the host launches it for typed configurations alone.
    (void)typed;
    token_attn_group_mma_body(q, gate, keys, values, selected, selected_count, out, heads,
                              kv_heads, head_dim, groups, select_stride);
}

// token_qsa_scores_mma: token_qsa_scores on tensor cores, for a typed stack whose index queries
// and pooled keys are BF16 values (their norms, rotaries and pool round each one), at four index
// heads of 128 channels (Qwen4's indexer). A row's score for a pool is the scalar body's: per
// head relu(q . k), folded over the heads in ascending order from zero, over sqrt(dim). The dots
// are the MMA's (exact products, f32 sums in the tensor cores' order); the fold and the divide
// are the scalar body's own, so only each dot's summation order differs from it.
//
// m16n8k16 BF16: A is sixteen pools' keys (rows) by sixteen channels, B one tile of two rows'
// four heads (columns: row 2t + n / 4, head n % 4) by the same channels. Within a sixteen-channel
// step lane c's four k slots are channels 4c .. 4c + 3 in both operands (a dot does not depend on
// which slot carries which channel), so each operand is one 16-byte load a lane a step.
//
// Grid (ceil(pools / TOKEN_QSA_MMA_POOLS), ceil(rows / TOKEN_QSA_MMA_ROWS)), 128 threads: warp w
// of block y owns rows 32 y + 8 w .. + 7 (four B tiles held in registers over the whole walk) and
// walks the block's pools sixteen at a time, up to its widest row's reach; a row writes only the
// pools it sees, as the scalar body does. The keys stream from global (the block's other warps
// find them in L1).
#define TOKEN_QSA_MMA_HEADS 4
#define TOKEN_QSA_MMA_DIM 128
#define TOKEN_QSA_MMA_WARP_ROWS 8
#define TOKEN_QSA_MMA_THREADS 128
#define TOKEN_QSA_MMA_ROWS 32
#define TOKEN_QSA_MMA_POOLS 128

__device__ __forceinline__ uint32_t token_qsa_bf16x2(float lo, float hi) {
    return ob_pack(__float2bfloat16_rn(lo), __float2bfloat16_rn(hi));
}

extern "C" __global__ void __launch_bounds__(TOKEN_QSA_MMA_THREADS) token_qsa_scores_mma(
    const float* __restrict__ index_q, const float* __restrict__ pooled_keys,
    float* __restrict__ scores, int position, int rows, int ratio, int score_stride) {
    OPT_PDL_ENTRY();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int row0 = blockIdx.y * TOKEN_QSA_MMA_ROWS + warp * TOKEN_QSA_MMA_WARP_ROWS;
    if (row0 >= rows || ratio <= 0) return;
    const int last_row = min(row0 + TOKEN_QSA_MMA_WARP_ROWS, rows) - 1;
    const int reach = (position + last_row + 1) / ratio;
    const int first = blockIdx.x * TOKEN_QSA_MMA_POOLS;
    const int end = min(first + TOKEN_QSA_MMA_POOLS, reach);
    if (first >= end) return;

    // B: tile t, column g = row row0 + 2t + g / 4, head g % 4; step s, channels 16 s + 4 c ...
    uint32_t query[4][8][2];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int row = row0 + 2 * t + (g >> 2);
        const float* qv =
            index_q + ((unsigned long long)row * TOKEN_QSA_MMA_HEADS + (g & 3)) * TOKEN_QSA_MMA_DIM;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (row < rows) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(qv + 16 * s + 4 * c));
                query[t][s][0] = token_qsa_bf16x2(v.x, v.y);
                query[t][s][1] = token_qsa_bf16x2(v.z, v.w);
            } else {
                query[t][s][0] = 0u;
                query[t][s][1] = 0u;
            }
        }
    }
    const float root = sqrtf((float)TOKEN_QSA_MMA_DIM);
    for (int base = first; base < end; base += 16) {
        // A: rows g and g + 8 are pools base + g and base + g + 8 (a pool past the reach reads the
        // last one; its outputs are never written).
        const float* key_lo =
            pooled_keys + (unsigned long long)min(base + g, reach - 1) * TOKEN_QSA_MMA_DIM;
        const float* key_hi =
            pooled_keys + (unsigned long long)min(base + g + 8, reach - 1) * TOKEN_QSA_MMA_DIM;
        float acc[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float4 lo = __ldg(reinterpret_cast<const float4*>(key_lo + 16 * s + 4 * c));
            const float4 hi = __ldg(reinterpret_cast<const float4*>(key_hi + 16 * s + 4 * c));
            const uint32_t a[4] = {token_qsa_bf16x2(lo.x, lo.y), token_qsa_bf16x2(hi.x, hi.y),
                                   token_qsa_bf16x2(lo.z, lo.w), token_qsa_bf16x2(hi.z, hi.w)};
#pragma unroll
            for (int t = 0; t < 4; ++t) ob_mma(acc[t], a, query[t][s][0], query[t][s][1]);
        }
        // acc[t][e]: pool base + g + 8 (e / 2), column 2c + e % 2 = row 2t + c / 2, head
        // 2 (c % 2) + e % 2. An even lane folds its two heads and its odd neighbour's two.
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float relu[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) relu[e] = fmaxf(acc[t][e], 0.0f);
            float next[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) next[e] = __shfl_down_sync(0xffffffffu, relu[e], 1);
            const int row = row0 + 2 * t + (c >> 1);
            if ((c & 1) == 0 && row < rows) {
                const int sees = (position + row + 1) / ratio;
                float* out = scores + (unsigned long long)row * score_stride;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int pool = base + g + 8 * half;
                    float score = 0.0f;
                    score += relu[2 * half];
                    score += relu[2 * half + 1];
                    score += next[2 * half];
                    score += next[2 * half + 1];
                    if (pool < sees) out[pool] = score / root;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Causal grouped-query attention on the tensor cores in a BF16 producer's types (doc 12 L3,
// held to its own FlashAttention arithmetic, D242): the shared prompt body (shared_attn_mma_sm121.cuh) with q and the softmax
// weights on one BF16 plane, the producer's bfloat16 attention compute. Every pass takes it: a
// decode or verify row is a block's first query row. The window is the body's (0: every causal
// position). The policy's part is the store: the attended value narrows to BF16, and where `gate`
// is not null it is multiplied by the BF16 of the softplus (threshold 20, as torch's) of the
// gate projection's value for its head (`gate_span` = D) or channel (`gate_span` = 1), the
// product narrowed again (sparkflash_engine's grouped forward, the own-projection gate).
// Grid (ceil(tokens / SHARED_ATTN_Q), kv_heads), group x 32 threads (group <= GQA_ATTN_MMA_GROUPS),
// dynamic shared memory (group SHARED_ATTN_Q + 2 SHARED_ATTN_KEYS) x D x 2 bytes.
// ---------------------------------------------------------------------------------------------
#define GQA_ATTN_MMA_GROUPS 16
#define GQA_SOFTPLUS_THRESHOLD 20.0f

template <int D>
struct GqaAttnPolicy {
    const float* __restrict__ gate;
    float* __restrict__ out;
    int out_stride;
    int gate_stride;
    int gate_span;

    __device__ __forceinline__ void keys(uint32_t, int, int, int) const {}
    __device__ __forceinline__ void values(uint32_t, int, int, int) const {}
    __device__ __forceinline__ void start(int, int, int, int, int, int) const {}
    __device__ __forceinline__ float open_max(int, int, int, int) const { return -INFINITY; }
    __device__ __forceinline__ float open_sum(int, int, int, int, int) const { return 0.0f; }
    __device__ __forceinline__ void tile(uint32_t, int, int, int, int, int) const {}
    __device__ __forceinline__ void rows(uint32_t, int, int, int, int) const {}
    __device__ __forceinline__ float score(float scaled, uint32_t, int, int, int, int,
                                           int) const {
        return scaled;
    }
    __device__ __forceinline__ float weight(float p, uint32_t, int, int, int) const { return p; }
    __device__ __forceinline__ void store(unsigned long long token, int head, int n, int t4,
                                          float v0, float v1, float denominator) const {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int local = head * D + 8 * n + 2 * t4 + e;
            float value = token_bf16_round((e == 0 ? v0 : v1) / denominator);
            if (gate != nullptr) {
                const float g = gate[token * gate_stride + local / gate_span];
                const float softplus = g > GQA_SOFTPLUS_THRESHOLD ? g : log1pf(expf(g));
                value = token_bf16_round(value * token_bf16_round(softplus));
            }
            out[token * out_stride + local] = value;
        }
    }
};

// The keys are cut into chunks of `chunk_keys` fixed by absolute position, each walked from an
// empty state over tiles at absolute multiples of SHARED_ATTN_KEYS and merged in ascending order
// (the body's CHUNKED, doc 12 L5), so a row takes the same bits in a prompt chunk, a verify block
// or a decode step. `splits` 0: each block walks and merges its chunks itself (grid z 1).
// `splits` > 0 (one block of rows, grid z `splits`): block z walks the z-th chunk from its first
// tile's and leaves it in `partials` ([tokens][heads][splits][D + 2] f32), and
// gqa_attn_mma_combine{D} merges and stores them.
#define GQA_ATTN_MMA(D)                                                                           \
    extern "C" __global__ void __launch_bounds__(GQA_ATTN_MMA_GROUPS * 32, 1) gqa_attn_mma##D(    \
        const float* __restrict__ q, const __nv_bfloat16* __restrict__ keys,                      \
        const __nv_bfloat16* __restrict__ values, const float* __restrict__ gate,                 \
        float* __restrict__ out, int position, int tokens, int heads, int kv_heads, int window,   \
        int q_stride, int out_stride, int gate_stride, int gate_span, int cache_rows,             \
        int chunk_keys, float* __restrict__ partials, int splits) {                               \
        OPT_PDL_ENTRY();                                                                          \
        GqaAttnPolicy<D> policy{gate, out, out_stride, gate_stride, gate_span};                   \
        shared_attn_mma_body<D, GqaAttnPolicy<D>, 1, true>(                                       \
            q, keys, values, position, tokens, heads, kv_heads, window, q_stride, cache_rows,     \
            policy, chunk_keys, splits > 0 ? (int)blockIdx.z : -1, partials, splits);             \
    }                                                                                             \
    /* The split chunks of (row, head) merged in ascending order as the body merges them, then */ \
    /* stored by the policy: grid (tokens, heads), D / 2 threads, a thread two channels. */       \
    extern "C" __global__ void gqa_attn_mma_combine##D(                                           \
        const float* __restrict__ partials, const float* __restrict__ gate,                       \
        float* __restrict__ out, int heads, int splits, int out_stride, int gate_stride,          \
        int gate_span) {                                                                          \
        OPT_PDL_ENTRY();                                                                          \
        GqaAttnPolicy<D> policy{gate, out, out_stride, gate_stride, gate_span};                   \
        const int token = blockIdx.x;                                                             \
        const int head = blockIdx.y;                                                              \
        const int pair = threadIdx.x;                                                             \
        if (pair >= D / 2) {                                                                      \
            return;                                                                               \
        }                                                                                         \
        const float* slot =                                                                       \
            partials + ((unsigned long long)token * heads + head) * splits * (D + 2);             \
        float M = -INFINITY, L = 0.0f, V0 = 0.0f, V1 = 0.0f;                                      \
        for (int z = 0; z < splits; ++z, slot += D + 2) {                                         \
            float a = 0.0f, b = 0.0f;                                                             \
            const int mode = shared_attn_merge_factors(M, slot[0], &a, &b);                       \
            V0 = shared_attn_merge_value(mode, a, b, V0, slot[2 + 2 * pair]);                     \
            V1 = shared_attn_merge_value(mode, a, b, V1, slot[2 + 2 * pair + 1]);                 \
            L = shared_attn_merge_value(mode, a, b, L, slot[1]);                                  \
            M = shared_attn_merge_max(mode, M, slot[0]);                                          \
        }                                                                                         \
        policy.store((unsigned long long)token, head, pair >> 2, pair & 3, V0, V1, L);            \
    }
GQA_ATTN_MMA(16)
GQA_ATTN_MMA(64)
GQA_ATTN_MMA(128)
GQA_ATTN_MMA(256)
