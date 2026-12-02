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
