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

// GLM-5.3-Flash's bulk dense-prefill kernels.
//
// The decode arm reads every weight once per eight rows. A prefill chunk of 128-1024 rows can
// read each weight once instead, which is what makes GLM's 288-expert MoE affordable: at 512 rows
// every expert is routed to and its 4.2 MiB rank slice is read once for the whole chunk.
//
// The dense projection is an m16n8k16 bf16 MMA over an f32 activation split into a bf16 head and
// remainder. A block-scaled FP8 weight (GLM's E4M3 codes with one f32 scale a 128 x 128 block) is
// widened to bf16 in shared memory with its block scale applied; the scale is constant over the
// 128 x 128 block, so one scale a stage is exact. This is the b12x SM121 tile pattern the tree's
// other packs use, with GLM's block-scaled weight layout.
//
// The chunk's routed-expert (MoE) kernels live in their own part image
// (kernels/block_routed_experts_sm121.cu), and its sparse MLA attention and per-head projections in
// kernels/sparse_mla_sm121.cu. This translation unit keeps the dense GEMM, the skinny
// projection, the exact projections of the bulk prefill's router and indexer, and
// block_quantise_rows, the dynamic activation quantiser both q8 GEMMs read.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "opt_mma_common_sm121.cuh"
#include "opt_mma_bf16_sm121.cuh"
#include "block_tile_sm121.cuh"
#include "token_gemv_sm121.cuh"


extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_mma(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    block_mma_body<false, false, true>(a, reinterpret_cast<const uint8_t *>(w), nullptr, nullptr,
                                     nullptr, out, cols, inner, tokens, inner, cols, 0, 0);
}

// The same body over the bf16 head of each activation alone: the low half of the split costs a
// second MMA chain a stage and no weight read, so a caller that can spend the precision reads
// every weight once for one chain (GLM's own weights are FP8 with a dynamic activation scale).
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_mma_bf16a(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    block_mma_body<false, false, false>(a, reinterpret_cast<const uint8_t *>(w), nullptr, nullptr,
                                      nullptr, out, cols, inner, tokens, inner, cols, 0, 0);
}

// The two above over the wide tile (shared_prefill_wide_body), their bits, a grid of
// (cols / 256, rows / 128) and BLOCK_WIDE_SHARED bytes of dynamic shared memory: the bulk prefill's
// dense BF16 projections launch these.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    shared_prefill_wide_body<true>(w, a, out, cols, inner, tokens);
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide_bf16a(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    shared_prefill_wide_body<false>(w, a, out, cols, inner, tokens);
}

// A held projection's outputs rounded to BF16 on the wide tile's store (spm_held): the two above's
// sums, each written as the separate rounding pass would leave it.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide_held(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    shared_prefill_wide_body<true, true>(w, a, out, cols, inner, tokens);
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide_bf16a_held(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    shared_prefill_wide_body<false, true>(w, a, out, cols, inner, tokens);
}

// The low-rank hyper-connection's up projection fused with its typed mix (the wide tile's kMix):
// w the up weight with a column's four streams' rows interleaved, a the bottleneck rows, normed
// the streams' normed rows [tokens][4][cols / 4], out the mix [tokens][cols / 4]. The sums are
// the two above's; the mix is token_hyper_mix's typed bits.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide_mix(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens,
    const float *__restrict__ normed) {
    shared_prefill_wide_body<true, false, true>(w, a, out, cols, inner, tokens, normed);
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide_bf16a_mix(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens,
    const float *__restrict__ normed) {
    shared_prefill_wide_body<false, false, true>(w, a, out, cols, inner, tokens, normed);
}

// The two the low-rank mix runs over its streams' normed rows stored as BF16 words: the mix's
// up projection reading them in its store, and a projection over them (the bottleneck's down
// and the injection weights on the wide tile), the f32 rows' bits in half the bytes.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide_bf16a_mix16(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens,
    const __nv_bfloat16 *__restrict__ normed) {
    shared_prefill_wide_body<false, false, true, false, true>(
        w, a, out, cols, inner, tokens, reinterpret_cast<const float *>(normed));
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_bf16_wide_a16(
    const __nv_bfloat16 *__restrict__ w, const __nv_bfloat16 *__restrict__ a,
    float *__restrict__ out, uint32_t cols, uint32_t inner, uint32_t tokens) {
    shared_prefill_wide_body<false, false, false, true>(w, reinterpret_cast<const float *>(a), out,
                                                        cols, inner, tokens);
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_fp8b128_mma(
    const uint8_t *__restrict__ w, const float *__restrict__ ws,
    const float *__restrict__ a, float *__restrict__ out, uint32_t cols, uint32_t inner,
    uint32_t tokens) {
    block_mma_body<true, false, true>(a, w, ws, nullptr, nullptr, out, cols, inner, tokens, inner,
                                    cols, 0, 0);
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_fp8b128_mma_bf16a(
    const uint8_t *__restrict__ w, const float *__restrict__ ws,
    const float *__restrict__ a, float *__restrict__ out, uint32_t cols, uint32_t inner,
    uint32_t tokens) {
    block_mma_body<true, false, false>(a, w, ws, nullptr, nullptr, out, cols, inner, tokens, inner,
                                     cols, 0, 0);
}

// The two above with their outputs rounded to BF16 on the store, as a held projection keeps them.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_fp8b128_mma_held(
    const uint8_t *__restrict__ w, const float *__restrict__ ws,
    const float *__restrict__ a, float *__restrict__ out, uint32_t cols, uint32_t inner,
    uint32_t tokens) {
    block_mma_body<true, false, true, float, true>(a, w, ws, nullptr, nullptr, out, cols, inner,
                                                   tokens, inner, cols, 0, 0);
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_fp8b128_mma_bf16a_held(
    const uint8_t *__restrict__ w, const float *__restrict__ ws,
    const float *__restrict__ a, float *__restrict__ out, uint32_t cols, uint32_t inner,
    uint32_t tokens) {
    block_mma_body<true, false, false, float, true>(a, w, ws, nullptr, nullptr, out, cols, inner,
                                                    tokens, inner, cols, 0, 0);
}

// ---- FP8 x FP8: the checkpoint's own dynamic activation scheme ----
//
// GLM's FP8 release quantises each activation row per 128 columns (scale = amax * (1/448), codes
// e4m3(x / scale)), as the decode GEMV's token_tg_fp8_activation does. The prefill's FP8 projections
// take those codes straight into an E4M3 MMA (om_mma_e4m3 at unit ue8m0 scales), and every
// 128-column block's sum is folded into the f32 total times its activation and weight scales.

// x ([rows][cols] f32, cols a multiple of 128) as codes q ([rows][cols]) and scales s
// ([rows][cols / 128]). One warp a 128-column block.
extern "C" __global__ void block_quantise_rows(const float *__restrict__ x, uint8_t *__restrict__ q,
                                             float *__restrict__ s, int rows, int cols) {
    const int unit = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int per_row = cols >> 7;
    if (unit >= rows * per_row) return;
    const uint64_t at = (uint64_t)unit * 128u + (uint64_t)lane * 4u;
    float scale;
    const uint32_t codes = block_q8_codes(*reinterpret_cast<const float4 *>(x + at), scale);
    *reinterpret_cast<uint32_t *>(q + at) = codes;
    if (lane == 0) s[unit] = scale;
}


// The dense FP8 projection over quantised activations: grid (ceil(cols / 128), ceil(tokens / 128)).
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_q8_mma(
    const uint8_t *__restrict__ w, const float *__restrict__ ws, const uint8_t *__restrict__ a,
    const float *__restrict__ as, float *__restrict__ out, uint32_t cols, uint32_t inner,
    uint32_t tokens) {
    block_q8_body<false>(a, as, w, ws, nullptr, nullptr, out, cols, inner, tokens, nullptr, 1u,
                       nullptr);
}

// The same with its outputs rounded to BF16 on the store, as a held projection keeps them.
extern "C" __global__ __launch_bounds__(OM_THREADS) void block_prefill_q8_mma_held(
    const uint8_t *__restrict__ w, const float *__restrict__ ws, const uint8_t *__restrict__ a,
    const float *__restrict__ as, float *__restrict__ out, uint32_t cols, uint32_t inner,
    uint32_t tokens) {
    block_q8_body<false, float, true>(a, as, w, ws, nullptr, nullptr, out, cols, inner, tokens,
                                      nullptr, 1u, nullptr);
}

// ---- Skinny projections ----

// out = W x for a BF16 W of `outs` <= 8 JT rows (a 24-row mixer, a 16-row gate: shapes a 128-column
// tile would mostly waste) over `rows` f32 rows of `columns` (a multiple of 8): one warp two rows,
// eight columns a lane a 256-column round, so every activation is read once. out is [rows][outs].
//
// The block stages each round's weights (outs rows of 256 columns, at most 16 KiB) in shared
// memory once, holding the next round's in registers while the warps multiply, and every warp
// reads them from there. Each warp loading them itself through L1 moved eight times the weight
// bytes from L2 as the activations from DRAM: 3.16 ms against 1.12 for a 4,096-row chunk of the
// 24-row mixer over 16,384 columns, the DRAM rate. A lane's sums are the same chain either way.
//
// kA16 reads the rows as BF16 words, widened: the same products of the same f32 values.
template <uint32_t JT, bool kA16 = false>
__device__ __forceinline__ void block_skinny_body(const __nv_bfloat16 *__restrict__ w,
                                                const float *__restrict__ x,
                                                float *__restrict__ out, uint32_t outs,
                                                uint32_t columns, uint32_t rows, bool held) {
    constexpr uint32_t J = JT * 8u;
    // [j][lane]: row j's eight columns of lane `lane` in the round, one 16-byte word.
    __shared__ __align__(16) uint4 staged[J * 32u];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 2u;
    // A warp past the rows still stages its share of every round.
    const bool live = row0 < rows;
    const bool second = row0 + 1u < rows;
    const uint64_t first = (uint64_t)(live ? row0 : 0u) * columns;
    const uint64_t other = second ? first + columns : first;
    const float *x0 = x + first;
    const float *x1 = x + other;
    const __nv_bfloat16 *x16 = reinterpret_cast<const __nv_bfloat16 *>(x);
    float acc[2][J];
#pragma unroll
    for (uint32_t j = 0; j < J; ++j) acc[0][j] = acc[1][j] = 0.0f;
    // Word i of a round is row i / 32's columns 8 (i % 32)..+8; thread t holds words t + 256 m.
    uint4 next[JT];
#pragma unroll
    for (uint32_t m = 0; m < JT; ++m) next[m] = make_uint4(0u, 0u, 0u, 0u);
    const auto fetch = [&](uint32_t k0) {
#pragma unroll
        for (uint32_t m = 0; m < JT; ++m) {
            const uint32_t word = threadIdx.x + 256u * m;
            const uint32_t j = word >> 5;
            const uint32_t k = k0 + (word & 31u) * 8u;
            if (j < outs && k < columns) {
                next[m] = __ldg(reinterpret_cast<const uint4 *>(w + (uint64_t)j * columns + k));
            }
        }
    };
    fetch(0u);
    for (uint32_t k0 = 0; k0 < columns; k0 += 256u) {
        __syncthreads();
#pragma unroll
        for (uint32_t m = 0; m < JT; ++m) staged[threadIdx.x + 256u * m] = next[m];
        __syncthreads();
        if (k0 + 256u < columns) fetch(k0 + 256u);
        const uint32_t k = k0 + lane * 8u;
        if (!live || k >= columns) continue;
        float xa[8];
        float xb[8];
        if constexpr (kA16) {
            const uint4 a = *reinterpret_cast<const uint4 *>(x16 + first + k);
            const uint4 b = *reinterpret_cast<const uint4 *>(x16 + other + k);
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (uint32_t p = 0; p < 4u; ++p) {
                xa[2u * p] = __uint_as_float(aw[p] << 16);
                xa[2u * p + 1u] = __uint_as_float(aw[p] & 0xFFFF0000u);
                xb[2u * p] = __uint_as_float(bw[p] << 16);
                xb[2u * p + 1u] = __uint_as_float(bw[p] & 0xFFFF0000u);
            }
        } else {
            const float4 a0 = *reinterpret_cast<const float4 *>(x0 + k);
            const float4 a1 = *reinterpret_cast<const float4 *>(x0 + k + 4u);
            const float4 b0 = *reinterpret_cast<const float4 *>(x1 + k);
            const float4 b1 = *reinterpret_cast<const float4 *>(x1 + k + 4u);
            xa[0] = a0.x; xa[1] = a0.y; xa[2] = a0.z; xa[3] = a0.w;
            xa[4] = a1.x; xa[5] = a1.y; xa[6] = a1.z; xa[7] = a1.w;
            xb[0] = b0.x; xb[1] = b0.y; xb[2] = b0.z; xb[3] = b0.w;
            xb[4] = b1.x; xb[5] = b1.y; xb[6] = b1.z; xb[7] = b1.w;
        }
#pragma unroll
        for (uint32_t j = 0; j < J; ++j) {
            if (j >= outs) break;
            const uint4 raw = staged[j * 32u + lane];
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (uint32_t p = 0; p < 4u; ++p) {
                const float lo = __uint_as_float(words[p] << 16);
                const float hi = __uint_as_float(words[p] & 0xFFFF0000u);
                acc[0][j] = fmaf(lo, xa[2u * p], acc[0][j]);
                acc[0][j] = fmaf(hi, xa[2u * p + 1u], acc[0][j]);
                acc[1][j] = fmaf(lo, xb[2u * p], acc[1][j]);
                acc[1][j] = fmaf(hi, xb[2u * p + 1u], acc[1][j]);
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (uint32_t j = 0; j < J; ++j) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[0][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[0][j], offset);
            acc[1][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[1][j], offset);
        }
    }
    // Lane j writes output j of both rows.
#pragma unroll
    for (uint32_t j = 0; j < J; ++j) {
        if (lane == j && j < outs) {
            out[(uint64_t)row0 * outs + j] = held ? spm_held(acc[0][j]) : acc[0][j];
            if (second) {
                out[(uint64_t)(row0 + 1u) * outs + j] = held ? spm_held(acc[1][j]) : acc[1][j];
            }
        }
    }
}

// grid (ceil(rows / 16)), 256 threads; the entry is the one whose 8 JT covers `outs`. A nonzero
// `held` rounds each output to BF16 on its store (spm_held), as a held projection keeps it.
#define BLOCK_SKINNY_ENTRY(JT)                                                                     \
    extern "C" __global__ __launch_bounds__(256) void block_prefill_skinny_bf16_##JT(              \
        const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x,                          \
        float *__restrict__ out, uint32_t outs, uint32_t columns, uint32_t rows,                   \
        uint32_t held) {                                                                           \
        block_skinny_body<JT>(w, x, out, outs, columns, rows, held != 0u);                         \
    }
BLOCK_SKINNY_ENTRY(1)
BLOCK_SKINNY_ENTRY(2)
BLOCK_SKINNY_ENTRY(3)
BLOCK_SKINNY_ENTRY(4)

// The skinny entries over rows stored as BF16 words.
#define BLOCK_SKINNY_A16_ENTRY(JT)                                                                 \
    extern "C" __global__ __launch_bounds__(256) void block_prefill_skinny_bf16_a16_##JT(          \
        const __nv_bfloat16 *__restrict__ w, const __nv_bfloat16 *__restrict__ x,                  \
        float *__restrict__ out, uint32_t outs, uint32_t columns, uint32_t rows,                   \
        uint32_t held) {                                                                           \
        block_skinny_body<JT, true>(w, reinterpret_cast<const float *>(x), out, outs, columns,     \
                                    rows, held != 0u);                                             \
    }
BLOCK_SKINNY_A16_ENTRY(1)
BLOCK_SKINNY_A16_ENTRY(2)
BLOCK_SKINNY_A16_ENTRY(3)
BLOCK_SKINNY_A16_ENTRY(4)

// ---- Exact projections ----

// out = W x for a BF16 W ([outs][columns], columns a multiple of 256) over `rows` f32 rows, as the
// tiled GEMV (token_gemv_tiled_bf16_parts) computes it over `splits` splits of the matrix's rounds:
// GLM's router, the indexer's parts and its other fused BF16 parts, whose decode-step floats a
// verified row is defined by. There split s takes rounds s share .. min(rounds, (s + 1) share),
// share = ceil(rounds / splits), and a token's sum is
//
//   lane l's chain    = fma8 over the split's rounds r of (W[r 256 + 8 l ..), x[..)), from 0.0
//   split s's partial = the xor butterfly over the 32 lane chains (0.0 for a split with no round)
//   sum               = (0 + partial_0) + partial_1 + ...     (partial_0 alone for one split)
//
// and the tiled GEMV reaches it with five shuffles for every eight multiplies a round over 512-row
// groups: 3.46 ms for the router's 288 rows over a 4,096-row chunk. Here a thread holds whole
// sums instead. Thread (rg = lane & 7, kg = (lane >> 3) + 4 warp) owns outputs rg + 8 i of the
// block's 32 and rows kg + 16 k of its 32. The butterfly is the balanced pairwise sum of the lanes
// in bit-reversed order (leaf j is lane rev5(j)), so the thread evaluates the 32 lane chains
// eight leaves at a time, each group's chains carried over the split's rounds, and folds them with
// a carry over five levels: leaf j adds the pending subtree at each set low bit of j, as the
// butterfly adds its halves. The block stages eight leaves of a round at a time (their weights and
// activations, 12 KiB) by cp.async into one of two buffers while the other is multiplied: 1.37 ms
// for the router, 0.64 for a 128-row indexer part, at one round a split.
//
// grid (ceil(outs / 32), ceil(rows / 32)), 128 threads; out is [rows][outs]; 1 <= splits <= rounds.
// A nonzero `held` rounds each sum to BF16 on its store (spm_held), as a held projection keeps it.
#define GPE_OUTS 32
#define GPE_ROWS 32
#define GPE_LEAVES 8
#define GPE_THREADS 128

__device__ __forceinline__ constexpr uint32_t gpe_lane(uint32_t j) {
    return ((j & 1u) << 4) | ((j & 2u) << 2) | (j & 4u) | ((j & 8u) >> 2) | ((j & 16u) >> 4);
}

extern "C" __global__ __launch_bounds__(GPE_THREADS) void block_prefill_exact_bf16(
    const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x, float *__restrict__ out,
    uint32_t outs, uint32_t columns, uint32_t rows, uint32_t splits, uint32_t held) {
    constexpr uint32_t kOuts = GPE_OUTS / 8u;
    constexpr uint32_t kRows = GPE_ROWS / 16u;
    constexpr uint32_t kStages = 32u / GPE_LEAVES;
    // [buffer][output][leaf ^ (output & 7)]: an output's eight columns of a leaf's lane.
    __shared__ __align__(16) uint4 ws[2][GPE_OUTS * GPE_LEAVES];
    // [buffer][(row * 8 + (leaf ^ (row & 7))) * 2 + half]: a row's four columns of each half.
    __shared__ __align__(16) float4 xs[2][GPE_ROWS * GPE_LEAVES * 2];
    const uint32_t out0 = blockIdx.x * GPE_OUTS;
    const uint32_t row0 = blockIdx.y * GPE_ROWS;
    const uint32_t rounds = columns >> 8;
    const uint32_t share = (rounds + splits - 1u) / splits;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rg = lane & 7u;
    const uint32_t kg = (lane >> 3) + 4u * (threadIdx.x >> 5);
    // Stage (round, g): leaves 8 g .. 8 g + 8 of the round.
    const auto stage = [&](uint32_t round, uint32_t g, uint32_t buffer) {
        for (uint32_t index = threadIdx.x; index < GPE_OUTS * GPE_LEAVES; index += GPE_THREADS) {
            const uint32_t o = index / GPE_LEAVES, leaf = index % GPE_LEAVES;
            const bool valid = out0 + o < outs;
            const uint32_t column = round * 256u + 8u * gpe_lane(g * GPE_LEAVES + leaf);
            om_cp16(om_smem(&ws[buffer][o * GPE_LEAVES + (leaf ^ (o & 7u))]),
                    w + (uint64_t)(valid ? out0 + o : 0u) * columns + column, valid);
        }
        for (uint32_t index = threadIdx.x; index < GPE_ROWS * GPE_LEAVES * 2u;
             index += GPE_THREADS) {
            const uint32_t half = index & 1u, e = index >> 1;
            const uint32_t r = e / GPE_LEAVES, leaf = e % GPE_LEAVES;
            const bool valid = row0 + r < rows;
            const uint32_t column = round * 256u + 8u * gpe_lane(g * GPE_LEAVES + leaf) + 4u * half;
            om_cp16(om_smem(&xs[buffer][(r * GPE_LEAVES + (leaf ^ (r & 7u))) * 2u + half]),
                    x + (uint64_t)(valid ? row0 + r : 0u) * columns + column, valid);
        }
        om_commit();
    };
    float total[kOuts][kRows];
#pragma unroll
    for (uint32_t i = 0; i < kOuts; ++i)
#pragma unroll
        for (uint32_t k = 0; k < kRows; ++k) total[i][k] = 0.0f;
    stage(0u, 0u, 0u);
    uint32_t buffer = 0u;
    for (uint32_t split = 0; split < splits; ++split) {
        const uint32_t begin = split * share;
        const uint32_t end = min(rounds, begin + share);
        float pending[5][kOuts][kRows];
        float sum[kOuts][kRows];
#pragma unroll
        for (uint32_t i = 0; i < kOuts; ++i)
#pragma unroll
            for (uint32_t k = 0; k < kRows; ++k) sum[i][k] = 0.0f;
#pragma unroll
        for (uint32_t g = 0; g < kStages; ++g) {
            if (begin >= end) break;
            float chain[GPE_LEAVES][kOuts][kRows];
#pragma unroll
            for (uint32_t leaf = 0; leaf < GPE_LEAVES; ++leaf)
#pragma unroll
                for (uint32_t i = 0; i < kOuts; ++i)
#pragma unroll
                    for (uint32_t k = 0; k < kRows; ++k) chain[leaf][i][k] = 0.0f;
            for (uint32_t round = begin; round < end; ++round) {
                // The next stage: this group's next round, the next group's first round, then the
                // next split's (its first round is this split's end).
                if (round + 1u < end) {
                    stage(round + 1u, g, buffer ^ 1u);
                } else if (g + 1u < kStages) {
                    stage(begin, g + 1u, buffer ^ 1u);
                } else if (end < rounds) {
                    stage(end, 0u, buffer ^ 1u);
                } else {
                    om_commit();
                }
                om_wait<1>();
                __syncthreads();
#pragma unroll
                for (uint32_t leaf = 0; leaf < GPE_LEAVES; ++leaf) {
                    uint4 wv[kOuts];
                    float4 xv[kRows][2];
#pragma unroll
                    for (uint32_t i = 0; i < kOuts; ++i)
                        wv[i] = ws[buffer][(rg + 8u * i) * GPE_LEAVES + (leaf ^ rg)];
#pragma unroll
                    for (uint32_t k = 0; k < kRows; ++k) {
                        const uint32_t r = kg + 16u * k;
                        const uint32_t at = (r * GPE_LEAVES + (leaf ^ (r & 7u))) * 2u;
                        xv[k][0] = xs[buffer][at];
                        xv[k][1] = xs[buffer][at + 1u];
                    }
#pragma unroll
                    for (uint32_t i = 0; i < kOuts; ++i)
#pragma unroll
                        for (uint32_t k = 0; k < kRows; ++k)
                            chain[leaf][i][k] =
                                token_tg_fma8(wv[i], xv[k][0], xv[k][1], chain[leaf][i][k]);
                }
                __syncthreads();
                buffer ^= 1u;
            }
#pragma unroll
            for (uint32_t leaf = 0; leaf < GPE_LEAVES; ++leaf) {
                const uint32_t j = g * GPE_LEAVES + leaf;
#pragma unroll
                for (uint32_t i = 0; i < kOuts; ++i) {
#pragma unroll
                    for (uint32_t k = 0; k < kRows; ++k) {
                        float v = chain[leaf][i][k];
                        uint32_t level = 0;
#pragma unroll
                        for (; level < 5u; ++level) {
                            if (((j >> level) & 1u) == 0u) break;
                            v = pending[level][i][k] + v;
                        }
                        if (level < 5u) {
                            pending[level][i][k] = v;
                        } else {
                            sum[i][k] = v;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < kOuts; ++i)
#pragma unroll
            for (uint32_t k = 0; k < kRows; ++k)
                total[i][k] = splits > 1u ? total[i][k] + sum[i][k] : sum[i][k];
    }
#pragma unroll
    for (uint32_t i = 0; i < kOuts; ++i) {
        const uint32_t o = out0 + rg + 8u * i;
#pragma unroll
        for (uint32_t k = 0; k < kRows; ++k) {
            const uint32_t r = row0 + kg + 16u * k;
            if (o < outs && r < rows) {
                out[(uint64_t)r * outs + o] = held != 0u ? spm_held(total[i][k]) : total[i][k];
            }
        }
    }
}
