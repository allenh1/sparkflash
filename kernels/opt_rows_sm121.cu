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

// kernels/opt_rows_sm121.cu
//
// The multi-row (speculative verify) twins of the decode step's per-row kernels. Row r of a launch
// is position p0 + r; blockIdx.y (or blockIdx.x where noted) selects the row, and every row's
// arithmetic is the single-row kernel's, expression for expression, so a row computed here is
// bit-identical to the same position computed by the M = 1 path.
//
// Row buffers are contiguous [rows][natural width] unless a stride argument says otherwise.
//
//   opt_rows_mhc_seam     opt_mhc_seam per row (grid 80 x rows): per-row partials, row_buf, ticket.
//   opt_rows_mhc_post     opt_mhc_post per row (grid 40 x rows).
//   opt_rows_kv           opt_kv_norm_rope + window_quant_fp8_bf16 + kv_append_bf16 per row (grid rows).
//   opt_rows_attn         opt_flash_mla_csa2_seq without the HSI prologue (grid heads x rows); the
//                         window and the selected count are derived from the row's position.
//   opt_rows_inv_rope     rope_rotate_rows_bf16 with sin_sign = -1 (grid heads x rows).
//   opt_rows_lm_head      opt_lm_head per row (grid row groups of four x chunks).
//   opt_rows_engram_wkv   opt_engram_wkv over the rows, eight to a weight read; the _s form stages
//                         sixteen rows' activations in shared memory per pass.
//   opt_rows_hostw_*      b12x_hostw_gemv_m1 per row (grid cols/32 x rows); the _ring forms write
//                         each row's compressor ring row, every lane's in one launch.
//   opt_rows_argmax_pick  the cross-rank argmax over exchanged folds (the host gather's rule).
//   opt_head_screen_*     the arg-max head behind an int8 tensor-core screen: opt_rows_lm_head's
//                         arithmetic over the entries a bound cannot rule out.
//   opt_rows_topc         a row's slice statistics for the truncated (top-k / top-p) sampler.
//   opt_rows_embed_*      the rows' embedding streams from device ids, over the exchange.

#include "opt_pdl_sm121.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "m4_common_sm121.cuh"
#include "opt_common_sm121.cuh"
#include "opt_mma_common_sm121.cuh"

// The shared header's helpers, under the names this image used.
#define or_e4m3x4 opt_e4m3x4
#define or_warp_sum opt_warp_sum
#define or_warp_sum_rn opt_warp_sum_rn
#define or_bf16_round opt_bf16_round
#define or_sigmoid opt_sigmoid
#define or_ldw opt_ldw
#define or_ldw_nc opt_ldw
#define or_fma2_bf16 opt_fma2_bf16
#define or_es_fma2 opt_fma2_f16
#define or_dot8 opt_dot8_fma
#include "m4_activation_quant_sm121.cuh"
#include "opt_sample_sm121.cuh"

// The model shape is an instance argument (kernels/instances.toml), with no default. Every body in
// this image that compiles a width in shares the one hidden argument; a cubin that names several
// entries is one shape, and the static asserts below keep a mixed list from compiling.
#if !defined(SPARK_INSTANCE_OPT_ROWS_MHC_SEAM_HIDDEN) &&     !defined(SPARK_INSTANCE_OPT_ROWS_LM_HEAD_HIDDEN) &&     !defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_BUILD_HIDDEN) &&     !defined(SPARK_INSTANCE_OPT_ROWS_SHARED_SWIGLU_HIDDEN) &&     !defined(SPARK_INSTANCE_OPT_ROWS_EMBED_OWN_HIDDEN) &&     !defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_HIDDEN) &&     !defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB1_HIDDEN) &&     !defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_EXACT_HIDDEN)
#error "opt_rows_sm121.cu: no instance macros; every shape is an argument from kernels/instances.toml"
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_SEAM_HIDDEN)
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_ROWS_MHC_SEAM_HIDDEN
#elif defined(SPARK_INSTANCE_OPT_ROWS_LM_HEAD_HIDDEN)
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_ROWS_LM_HEAD_HIDDEN
#elif defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_BUILD_HIDDEN)
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_HEAD_SCREEN_BUILD_HIDDEN
#elif defined(SPARK_INSTANCE_OPT_ROWS_SHARED_SWIGLU_HIDDEN)
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_ROWS_SHARED_SWIGLU_HIDDEN
#elif defined(SPARK_INSTANCE_OPT_ROWS_EMBED_OWN_HIDDEN)
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_ROWS_EMBED_OWN_HIDDEN
#elif defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_HIDDEN)
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_HIDDEN
#elif defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB1_HIDDEN)
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB1_HIDDEN
#else
#define OR_ROWS_HIDDEN SPARK_INSTANCE_OPT_HEAD_SCREEN_EXACT_HIDDEN
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_LM_HEAD_HIDDEN)
static_assert(SPARK_INSTANCE_OPT_ROWS_LM_HEAD_HIDDEN == OR_ROWS_HIDDEN,
              "one cubin carries one hidden width");
#endif
#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_BUILD_HIDDEN)
static_assert(SPARK_INSTANCE_OPT_HEAD_SCREEN_BUILD_HIDDEN == OR_ROWS_HIDDEN,
              "one cubin carries one hidden width");
#endif
#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_EXACT_HIDDEN)
static_assert(SPARK_INSTANCE_OPT_HEAD_SCREEN_EXACT_HIDDEN == OR_ROWS_HIDDEN,
              "one cubin carries one hidden width");
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_SHARED_SWIGLU_HIDDEN)
static_assert(SPARK_INSTANCE_OPT_ROWS_SHARED_SWIGLU_HIDDEN == OR_ROWS_HIDDEN,
              "one cubin carries one hidden width");
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB1_HIDDEN)
static_assert(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB1_HIDDEN == OR_ROWS_HIDDEN,
              "one cubin carries one hidden width");
#endif

// ---------------------------------------------------------------------------------------------
// mHC seam and post
// ---------------------------------------------------------------------------------------------
#define OR_S_HIDDEN OR_ROWS_HIDDEN
#define OR_S_HC 4u
#define OR_S_WIDTH (OR_S_HC * OR_S_HIDDEN)
#define OR_S_ROWS 24u
#define OR_S_THREADS 256u
#define OR_S_WARPS (OR_S_THREADS / 32u)
#define OR_S_COLS 64u
#define OR_S_BLOCKS (OR_S_HIDDEN / OR_S_COLS)
#define OR_S_PART 26u
#define OR_S_PART_STRIDE 32u
// The seam row split (decode-math Proposal 2): a rank's share of the 24 mix rows, and the floats a
// row's share takes behind the sublayer's exchanged rows (six mixes, the stream's sum of squares,
// one pad).
#define OR_S_SPLIT (OR_S_ROWS / 4u)
#define OR_S_SPLIT_FLOATS 8u
#define OR_S_QBLOCKS (OR_S_HIDDEN / 32u)



// __fdiv_rn(1, x)'s bits without the division's slow-path branch, for |x| in [2^-126, 2^126): the
// approximate reciprocal and one FMA Newton step, checked against __fdiv_rn for every float in that
// range. The Sinkhorn sums it serves lie in [hc_eps, 5].
__device__ __forceinline__ float or_rcp_rn(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return __fmaf_rn(__fmaf_rn(-x, r, 1.0f), r, r);
}

// __fdiv_rn(1, spark_ue8m0_decode(code)), exact: the reciprocal of 2^(code - 127) is a power of two.
__device__ __forceinline__ float or_ue8m0_inverse(uint8_t code) {
    if (code == 255u) return __uint_as_float(0x7FC00000u);
    if (code == 254u) return __uint_as_float(1u << 22);  // 2^-127, the subnormal
    return __uint_as_float((254u - code) << 23);
}


// or_warp_sum_rn of N addends per lane at once, each sum with its bits, in N/2 + N/4 + ... shuffles
// instead of 5 N: at each xor level the lane pair splits the slots, the lower lane keeping the first
// half and the upper lane the second, and trades the other half. A slot then always holds the
// shfl_down tree's partial of its addend (the same pairs; IEEE addition commutes). Afterwards lane l
// holds addend m l + i in v[i] for N >= 32 (m = N / 32), and addend l / (32 / N) in v[0] for N < 32.
// While a level is 64 or wider every lane's slot i holds an addend congruent to i mod 32, so the
// slots with i % 32 >= REAL (padding on every lane) are not traded. L0 > 0 starts at that level, v
// holding the N slots the levels before it left (so lane l ends with addend (N << L0) / 32 l + i).
template <uint32_t N, uint32_t REAL = 32u, uint32_t L0 = 0u>
__device__ __forceinline__ void or_warp_sum_many(float (&v)[N]) {
    static_assert(N != 0u && (N & (N - 1u)) == 0u, "a power of two of addends");
#pragma unroll
    for (uint32_t level = L0; level < 5u; ++level) {
        const uint32_t o = 16u >> level;
        const uint32_t c = N >> (level - L0);
        const bool upper = (threadIdx.x & o) != 0u;
        if (c >= 2u) {
#pragma unroll
            for (uint32_t i = 0; i < c / 2u; ++i) {
                if (c >= 64u && i % 32u >= REAL) continue;
                const float send = upper ? v[i] : v[c / 2u + i];
                const float keep = upper ? v[c / 2u + i] : v[i];
                v[i] = __fadd_rn(keep, __shfl_xor_sync(0xFFFFFFFFu, send, o));
            }
        } else {
            v[0] = __fadd_rn(v[0], __shfl_xor_sync(0xFFFFFFFFu, v[0], o));
        }
    }
}

__device__ __forceinline__ void or_normalise_columns(float comb[OR_S_HC][OR_S_HC], float hc_eps) {
    for (uint32_t column = 0; column < OR_S_HC; ++column) {
        float sum = hc_eps;
        for (uint32_t row = 0; row < OR_S_HC; ++row) sum = __fadd_rn(sum, comb[row][column]);
        const float inverse = __fdiv_rn(1.0f, sum);
        for (uint32_t row = 0; row < OR_S_HC; ++row) comb[row][column] = __fmul_rn(comb[row][column], inverse);
    }
}

__device__ void or_coefficient_tail(const float *raw, float sum_squares, const float *hc_scale,
                                    const float *hc_base, float norm_eps, float hc_eps,
                                    uint32_t iterations, float *mix_table, float *pre_mix_out) {
    const uint32_t hc = OR_S_HC;
    const float mean_square = __fdiv_rn(sum_squares, (float)OR_S_WIDTH);
    const float rsqrt = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_square, norm_eps)));
    float mix[OR_S_ROWS];
#pragma unroll
    for (uint32_t row = 0; row < OR_S_ROWS; ++row) mix[row] = __fmul_rn(raw[row], rsqrt);
    for (uint32_t c = 0; c < hc; ++c) {
        const float pre = __fadd_rn(or_sigmoid(__fadd_rn(__fmul_rn(mix[c], hc_scale[0]), hc_base[c])), hc_eps);
        mix_table[c] = pre;
        if (pre_mix_out != nullptr) pre_mix_out[c] = pre;
    }
    for (uint32_t c = 0; c < hc; ++c) {
        const uint32_t row = hc + c;
        mix_table[row] = __fmul_rn(2.0f, or_sigmoid(__fadd_rn(__fmul_rn(mix[row], hc_scale[1]), hc_base[row])));
    }
    float comb[OR_S_HC][OR_S_HC];
    for (uint32_t row = 0; row < hc; ++row) {
        for (uint32_t column = 0; column < hc; ++column) {
            const uint32_t k = 2u * hc + row * hc + column;
            comb[row][column] = __fadd_rn(__fmul_rn(mix[k], hc_scale[2]), hc_base[k]);
        }
    }
    for (uint32_t row = 0; row < hc; ++row) {
        float maximum = comb[row][0];
        for (uint32_t column = 1; column < hc; ++column) maximum = comb[row][column] > maximum ? comb[row][column] : maximum;
        float total = 0.0f;
        for (uint32_t column = 0; column < hc; ++column) {
            const float exponential = expf(__fadd_rn(comb[row][column], -maximum));
            comb[row][column] = exponential;
            total = __fadd_rn(total, exponential);
        }
        for (uint32_t column = 0; column < hc; ++column) comb[row][column] = __fadd_rn(__fdiv_rn(comb[row][column], total), hc_eps);
    }
    or_normalise_columns(comb, hc_eps);
    for (uint32_t iteration = 1; iteration < iterations; ++iteration) {
        for (uint32_t row = 0; row < hc; ++row) {
            float sum = 0.0f;
            for (uint32_t column = 0; column < hc; ++column) sum = __fadd_rn(sum, comb[row][column]);
            const float inverse = __fdiv_rn(1.0f, __fadd_rn(sum, hc_eps));
            for (uint32_t column = 0; column < hc; ++column) comb[row][column] = __fmul_rn(comb[row][column], inverse);
        }
        or_normalise_columns(comb, hc_eps);
    }
    for (uint32_t row = 0; row < hc; ++row)
        for (uint32_t column = 0; column < hc; ++column) mix_table[2u * hc + row * hc + column] = comb[row][column];
}

// or_coefficient_tail on one warp: lane i holds comb[(i & 15) / 4][i % 4] and gathers its row or
// column with shuffles. Every max, sum and reciprocal takes the serial tail's operands in the serial
// tail's order, so the table is bit-identical, while the twenty Sinkhorn rounds run 16 wide.
__device__ void or_coefficient_tail_warp(const float *raw, float sum_squares, const float *hc_scale,
                                         const float *hc_base, float norm_eps, float hc_eps,
                                         uint32_t iterations, float *mix_table, float *pre_mix_out) {
    const uint32_t hc = OR_S_HC;
    const uint32_t lane = threadIdx.x & 31u;
    const float mean_square = __fdiv_rn(sum_squares, (float)OR_S_WIDTH);
    const float rsqrt = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_square, norm_eps)));
    if (lane < hc) {
        const float pre =
            __fadd_rn(or_sigmoid(__fadd_rn(__fmul_rn(__fmul_rn(raw[lane], rsqrt), hc_scale[0]), hc_base[lane])), hc_eps);
        mix_table[lane] = pre;
        if (pre_mix_out != nullptr) pre_mix_out[lane] = pre;
    } else if (lane < 2u * hc) {
        mix_table[lane] =
            __fmul_rn(2.0f, or_sigmoid(__fadd_rn(__fmul_rn(__fmul_rn(raw[lane], rsqrt), hc_scale[1]), hc_base[lane])));
    }
    const uint32_t e = lane & 15u;
    const uint32_t r = e >> 2;
    const uint32_t c = e & 3u;
    const uint32_t k = 2u * hc + e;
    float v = __fadd_rn(__fmul_rn(__fmul_rn(raw[k], rsqrt), hc_scale[2]), hc_base[k]);
    {
        float row[OR_S_HC];
#pragma unroll
        for (uint32_t j = 0; j < hc; ++j) row[j] = __shfl_sync(0xFFFFFFFFu, v, r * hc + j);
        float maximum = row[0];
#pragma unroll
        for (uint32_t j = 1; j < hc; ++j) maximum = row[j] > maximum ? row[j] : maximum;
        float total = 0.0f;
        float own = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < hc; ++j) {
            const float exponential = expf(__fadd_rn(row[j], -maximum));
            if (j == c) own = exponential;
            total = __fadd_rn(total, exponential);
        }
        v = __fadd_rn(__fdiv_rn(own, total), hc_eps);
    }
    auto normalise_column = [&]() {
        float sum = hc_eps;
#pragma unroll
        for (uint32_t j = 0; j < hc; ++j) sum = __fadd_rn(sum, __shfl_sync(0xFFFFFFFFu, v, j * hc + c));
        v = __fmul_rn(v, or_rcp_rn(sum));
    };
    normalise_column();
    for (uint32_t iteration = 1; iteration < iterations; ++iteration) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < hc; ++j) sum = __fadd_rn(sum, __shfl_sync(0xFFFFFFFFu, v, r * hc + j));
        v = __fmul_rn(v, or_rcp_rn(__fadd_rn(sum, hc_eps)));
        normalise_column();
    }
    if (lane < 16u) mix_table[k] = v;
}

// The seam partials of one row's column block bx (64 columns x the 4 copies) against the block's
// fn_w slice w: the 24 mix dots and the stream's sum of squares, then the row_buf columns (the
// in_pre mix) and their sum of squares, into partials[bx * 32 ..]. Ends on a barrier.
__device__ __forceinline__ void or_seam_partials(const float *in_pre,
                                                 const float (&w)[OR_S_ROWS], float x, float *__restrict__ hc_rows,
                                                 float *partials, float *row_buf, uint32_t bx,
                                                 uint32_t native_bf16, float *xs,
                                                 float (*red)[OR_S_PART_STRIDE]) {
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t index = (t / OR_S_COLS) * OR_S_HIDDEN + bx * OR_S_COLS + (t % OR_S_COLS);
    xs[t] = x;
    if (hc_rows != nullptr) hc_rows[index] = x;
    {
        float v[32];
#pragma unroll
        for (uint32_t r = 0; r < OR_S_ROWS; ++r) v[r] = __fmul_rn(w[r], x);
        v[24] = __fmul_rn(x, x);
#pragma unroll
        for (uint32_t r = 25; r < 32u; ++r) v[r] = 0.0f;
        or_warp_sum_many<32>(v);
        if (lane < 25u) red[warp][lane] = v[0];
    }
    __syncthreads();
    if (t < OR_S_COLS) {
        float accumulated = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < OR_S_HC; ++c) {
            accumulated = __fadd_rn(__fmul_rn(in_pre[c], xs[c * OR_S_COLS + t]), accumulated);
        }
        if (native_bf16 != 0u) accumulated = or_bf16_round(accumulated);
        row_buf[bx * OR_S_COLS + t] = accumulated;
        const float rs = or_warp_sum_rn(__fmul_rn(accumulated, accumulated));
        if (lane == 0u) red[warp][25] = rs;
    }
    __syncthreads();
    if (t < OR_S_PART) {
        const uint32_t warps = t == 25u ? OR_S_COLS / 32u : OR_S_WARPS;
        float s = red[0][t];
        for (uint32_t k = 1; k < warps; ++k) s = __fadd_rn(s, red[k][t]);
        partials[bx * OR_S_PART_STRIDE + t] = s;
    }
    __syncthreads();
}

// The seam tail of one row once every column block's partials are in: the totals, the coefficient
// tail on the last warp (mix_table, pre_mix_out), and the norm (and the FP8 quantise) of row_buf on
// the others. `tail_warp_done` runs on the last warp after its tail (the ticket reset). THREADS is
// the block's: more warps share the norm and the totals, with the same arithmetic per value.
template <uint32_t THREADS = OR_S_THREADS, bool SPLIT = false, bool SPLIT_PDL = false, typename Done>
__device__ __forceinline__ void or_seam_tail(const float *partials, const float *row_buf, const float *__restrict__ hc_base,
                                             const float *__restrict__ hc_scale, const uint8_t *__restrict__ norm_w,
                                             float *mix_table, float *pre_mix_out, float *__restrict__ normed,
                                             uint8_t *__restrict__ codes, uint8_t *__restrict__ scales,
                                             __nv_bfloat16 *__restrict__ x_bf16, uint32_t norm_bf16, uint32_t native_bf16,
                                             uint32_t quant_narrow, uint32_t sinkhorn_iterations, float norm_eps,
                                             float hc_eps, float *tot, uint32_t blocks, Done tail_warp_done) {
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    constexpr uint32_t WARPS = THREADS / 32u;
    constexpr uint32_t NORM_WARPS = WARPS - 1u;
    constexpr uint32_t PER_WARP = (OR_S_QBLOCKS + NORM_WARPS - 1u) / NORM_WARPS;
    // The norm warps' weights (constant) load before OPT_PDL_WAIT() when SPLIT_PDL is set; row_buf
    // loads after the wait.
    float rows_v[PER_WARP], weights_v[PER_WARP];
    if constexpr (SPLIT_PDL) {
        if (warp != WARPS - 1u) {
#pragma unroll
            for (uint32_t i = 0; i < PER_WARP; ++i) {
                const uint32_t qb = warp + i * NORM_WARPS;
                if (qb < OR_S_QBLOCKS) {
                    const uint32_t column = qb * 32u + lane;
                    weights_v[i] = norm_bf16 != 0u
                                       ? __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(norm_w)[column])
                                       : reinterpret_cast<const float *>(norm_w)[column];
                }
            }
        }
        OPT_PDL_WAIT();
        if (warp != WARPS - 1u) {
#pragma unroll
            for (uint32_t i = 0; i < PER_WARP; ++i) {
                const uint32_t qb = warp + i * NORM_WARPS;
                if (qb < OR_S_QBLOCKS) {
                    const uint32_t column = qb * 32u + lane;
                    rows_v[i] = __ldcg(row_buf + column);
                }
            }
        }
    } else {
        if (warp != WARPS - 1u) {
#pragma unroll
            for (uint32_t i = 0; i < PER_WARP; ++i) {
                const uint32_t qb = warp + i * NORM_WARPS;
                if (qb < OR_S_QBLOCKS) {
                    const uint32_t column = qb * 32u + lane;
                    rows_v[i] = __ldcg(row_buf + column);
                    weights_v[i] = norm_bf16 != 0u
                                       ? __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(norm_w)[column])
                                       : reinterpret_cast<const float *>(norm_w)[column];
                }
            }
        }
    }
    // The totals: warp w sums values w, w + WARPS, .. over the blocks (lane b's blocks b, b + 32,
    // b + 64 in that order, then the warp sum), every load in flight at once. Under SPLIT only
    // slots 0..OR_S_SPLIT-1, 24, and 25 are live (skipping the 18 unused zero slots 6..23).
    {
        constexpr uint32_t VALUES = (OR_S_PART + WARPS - 1u) / WARPS;
        constexpr uint32_t LOADS = 3u;  // blocks <= 96
        float p[VALUES][LOADS];
#pragma unroll
        for (uint32_t i = 0; i < VALUES; ++i) {
            const uint32_t v = warp + i * WARPS;
            const bool live_v = v < OR_S_PART && (!SPLIT || v < OR_S_SPLIT || v >= 24u);
#pragma unroll
            for (uint32_t q = 0; q < LOADS; ++q) {
                const uint32_t b = lane + q * 32u;
                p[i][q] = live_v && b < blocks ? __ldcg(partials + b * OR_S_PART_STRIDE + v) : 0.0f;
            }
        }
        float s[VALUES];
#pragma unroll
        for (uint32_t i = 0; i < VALUES; ++i) {
            s[i] = 0.0f;
            const uint32_t v = warp + i * WARPS;
            const bool live_v = v < OR_S_PART && (!SPLIT || v < OR_S_SPLIT || v >= 24u);
            if (live_v) {
#pragma unroll
                for (uint32_t q = 0; q < LOADS; ++q)
                    if (lane + q * 32u < blocks) s[i] = __fadd_rn(s[i], p[i][q]);
            }
        }
        or_warp_sum_many<VALUES>(s);
        const uint32_t v = warp + (lane / (32u / VALUES)) * WARPS;
        if (lane % (32u / VALUES) == 0u && v < OR_S_PART && (!SPLIT || v < OR_S_SPLIT || v >= 24u)) {
            tot[v] = s[0];
        }
    }
    __syncthreads();

    if (warp == WARPS - 1u) {
        if constexpr (SPLIT) {
            // The rank's six mixes and the stream's sum of squares go behind its exchanged rows
            // (mix_table is that row's slot here); the kernel after the exchange maps them.
            if (lane < OR_S_SPLIT) mix_table[lane] = tot[lane];
            else if (lane == OR_S_SPLIT) mix_table[lane] = tot[24];
            else if (lane == OR_S_SPLIT + 1u) mix_table[lane] = 0.0f;
            tail_warp_done(lane);
            return;
        }
#ifdef OR_SERIAL_TAIL
        if (lane == 0u)
            or_coefficient_tail(tot, tot[24], hc_scale, hc_base, norm_eps, hc_eps, sinkhorn_iterations,
                                mix_table, pre_mix_out);
#else
        or_coefficient_tail_warp(tot, tot[24], hc_scale, hc_base, norm_eps, hc_eps, sinkhorn_iterations,
                                 mix_table, pre_mix_out);
#endif
        tail_warp_done(lane);
        return;
    }
    const float mean = __fdiv_rn(tot[25], (float)OR_S_HIDDEN);
    const float inverse = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, norm_eps)));
#pragma unroll
    for (uint32_t i = 0; i < PER_WARP; ++i) {
        const uint32_t qb = warp + i * NORM_WARPS;
        if (qb >= OR_S_QBLOCKS) break;
        const uint32_t column = qb * 32u + lane;
        float value = __fmul_rn(__fmul_rn(rows_v[i], inverse), weights_v[i]);
        if (native_bf16 != 0u) value = or_bf16_round(value);
        if (normed != nullptr) normed[column] = value;
        if (x_bf16 != nullptr) x_bf16[column] = __float2bfloat16_rn(value);
        if (codes != nullptr) {
            const float q = quant_narrow != 0u ? __bfloat162float(__float2bfloat16_rn(value)) : value;
            float amax = q < 0.0f ? -q : q;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, offset);
                amax = other > amax ? other : amax;
            }
            const uint8_t scale = spark_act_quant_scale_code(amax);
            const float inv_scale = or_ue8m0_inverse(scale);
            codes[column] = spark_fp8_e4m3_encode(__fmul_rn(q, inv_scale));
            if (lane == 0u) scales[qb] = scale;
        }
    }
}

// Row y: stream + y*WIDTH, in_pre + y*in_pre_stride, mix_table + y*mix_stride, pre_mix_out + y*hc,
// hc_rows + y*WIDTH, normed + y*dim, codes + y*dim, scales + y*dim/32, x_bf16 + y*dim,
// partials + y*80*32, row_buf + y*dim, ticket + y.
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_SEAM_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_S_THREADS) opt_rows_mhc_seam(
    const float *__restrict__ stream_all,
    const float *in_pre_all,
    const float *__restrict__ fn_w,
    const float *__restrict__ hc_base,
    const float *__restrict__ hc_scale,
    const uint8_t *__restrict__ norm_w,
    float *mix_table_all,
    float *pre_mix_out_all,
    float *__restrict__ hc_rows_all,
    float *__restrict__ normed_all,
    uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all,
    __nv_bfloat16 *__restrict__ x_bf16_all,
    float *partials_all,
    float *row_buf_all,
    uint32_t *ticket_all,
    const uint32_t norm_bf16,
    const uint32_t native_bf16,
    const uint32_t quant_narrow,
    const uint32_t sinkhorn_iterations,
    const float norm_eps,
    const float hc_eps,
    const uint32_t in_pre_stride,
    const uint32_t mix_stride) {
    OPT_PDL_LAUNCH();
    const uint32_t y = blockIdx.y;
    const float *stream = stream_all + (uint64_t)y * OR_S_WIDTH;
    const float *in_pre = in_pre_all + (uint64_t)y * in_pre_stride;
    float *mix_table = mix_table_all + (uint64_t)y * mix_stride;
    float *pre_mix_out = pre_mix_out_all != nullptr ? pre_mix_out_all + (uint64_t)y * OR_S_HC : nullptr;
    float *hc_rows = hc_rows_all != nullptr ? hc_rows_all + (uint64_t)y * OR_S_WIDTH : nullptr;
    float *normed = normed_all + (uint64_t)y * OR_S_HIDDEN;
    uint8_t *codes = codes_all != nullptr ? codes_all + (uint64_t)y * OR_S_HIDDEN : nullptr;
    uint8_t *scales = scales_all != nullptr ? scales_all + (uint64_t)y * OR_S_QBLOCKS : nullptr;
    __nv_bfloat16 *x_bf16 = x_bf16_all != nullptr ? x_bf16_all + (uint64_t)y * OR_S_HIDDEN : nullptr;
    float *partials = partials_all + (uint64_t)y * OR_S_BLOCKS * OR_S_PART_STRIDE;
    float *row_buf = row_buf_all + (uint64_t)y * OR_S_HIDDEN;
    uint32_t *ticket = ticket_all + y;

    __shared__ float xs[OR_S_THREADS];
    __shared__ float red[OR_S_WARPS][OR_S_PART_STRIDE];
    __shared__ float tot[OR_S_PART_STRIDE];
    __shared__ uint32_t s_last;
    const uint32_t t = threadIdx.x;

    {
        const uint32_t index = (t / OR_S_COLS) * OR_S_HIDDEN + blockIdx.x * OR_S_COLS + (t % OR_S_COLS);
        // fn_w is constant: it loads under the previous kernel's tail, and the stream after the wait.
        float w[OR_S_ROWS];
#pragma unroll
        for (uint32_t r = 0; r < OR_S_ROWS; ++r) w[r] = __ldg(fn_w + (uint64_t)r * OR_S_WIDTH + index);
        OPT_PDL_WAIT();
        const float x = stream[index];
        or_seam_partials(in_pre, w, x, hc_rows, partials, row_buf, blockIdx.x, native_bf16, xs, red);
    }

    __threadfence();
    __syncthreads();
    if (t == 0u) s_last = atomicAdd(ticket, 1u) == gridDim.x - 1u ? 1u : 0u;
    __syncthreads();
    if (s_last == 0u) return;
    __threadfence();

    or_seam_tail(partials, row_buf, hc_base, hc_scale, norm_w, mix_table, pre_mix_out, normed, codes, scales,
                 x_bf16, norm_bf16, native_bf16, quant_narrow, sinkhorn_iterations, norm_eps, hc_eps, tot, OR_S_BLOCKS,
                 [&](uint32_t lane) {
                     if (lane == 0u) *ticket = 0u;
                 });
}
#endif

// The decode seam in two launches, with opt_rows_mhc_seam's bits. opt_rows_mhc_partials_rb<RB>:
// grid (80, ceil(rows / RB)), 256 threads; block (bx, g) loads its threads' fn_w values once for
// rows RB g .. and computes those rows' column block bx: or_seam_partials' sums for the RB rows
// together (one fn_w read from L2 per RB rows, and the 25 RB warp sums in one or_warp_sum_many).
// opt_rows_mhc_tail: grid (rows), 256 threads; or_seam_tail per row over its 80 partials, every
// row's tail on its own block at once. No tickets.
// SPLIT_OUT: the block reads only rows OR_S_SPLIT rank.. of fn_w and computes those mixes (the
// other slots hold zero). SPLIT_IN (with POST and RANKS): the mixes of the seam whose sublayer was
// just exchanged travel behind each rank's rows (OR_S_SPLIT_FLOATS a row at gather_stride - rows *
// hidden bf16 past the rows); a warp a row gathers the 24 in rank order and evaluates the
// coefficient map (or_coefficient_tail_warp, the tail's own) into shared memory, which the post
// and the collapse read in place of mix_all and in_pre_all. Block 0 also writes the tables there.
template <uint32_t RB, bool POST = false, bool RANKS = false, bool SPLIT_IN = false, bool SPLIT_OUT = false>
__device__ __forceinline__ void or_seam_partials_rb(const float *stream_all, const float *in_pre_all,
                                                    const float *__restrict__ fn_w, float *__restrict__ hc_rows_all,
                                                    float *partials_all, float *row_buf_all,
                                                    const float *__restrict__ mix_all,
                                                    const __nv_bfloat16 *__restrict__ delta_all,
                                                    float *stream_out_all,
                                                    const uint32_t native_bf16, const uint32_t in_pre_stride,
                                                    const uint32_t mix_stride, const uint32_t rows,
                                                    const __nv_bfloat16 *__restrict__ gather_all = nullptr,
                                                    const __nv_bfloat16 *__restrict__ own_all = nullptr,
                                                    const uint32_t rank = 0u, const uint32_t world = 1u,
                                                    const float *__restrict__ hc_base = nullptr,
                                                    const float *__restrict__ hc_scale = nullptr,
                                                    const uint64_t gather_stride = 0u, const uint32_t iterations = 0u,
                                                    const float norm_eps = 0.0f, const float hc_eps = 0.0f) {
    static_assert(!SPLIT_IN || (POST && RANKS), "the split's mixes come through the rank exchange");
    OPT_PDL_LAUNCH();
    __shared__ float xs[RB][OR_S_THREADS];
    __shared__ float s_mix[SPLIT_IN ? RB : 1u][SPLIT_IN ? 32u : 1u];
    __shared__ float s_raw[SPLIT_IN ? RB : 1u][SPLIT_IN ? 32u : 1u];
    __shared__ float red[RB][OR_S_WARPS][OR_S_PART_STRIDE];
    __shared__ __nv_bfloat16 s_delta[RANKS ? RB : 1u][RANKS ? OR_S_COLS : 1u];
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t bx = blockIdx.x;
    const uint32_t y0 = blockIdx.y * RB;
    const uint32_t n = rows - y0 < RB ? rows - y0 : RB;
    const uint32_t index = (t / OR_S_COLS) * OR_S_HIDDEN + bx * OR_S_COLS + (t % OR_S_COLS);
    constexpr uint32_t W_COUNT = SPLIT_OUT ? OR_S_SPLIT : OR_S_ROWS;
    float w[W_COUNT];
#pragma unroll
    for (uint32_t r = 0; r < W_COUNT; ++r) {
        if constexpr (SPLIT_OUT)
            w[r] = __ldg(fn_w + (uint64_t)(OR_S_SPLIT * rank + r) * OR_S_WIDTH + index);
        else
            w[r] = __ldg(fn_w + (uint64_t)r * OR_S_WIDTH + index);
    }
    OPT_PDL_WAIT();
    // gather_stride is a 64-bit parameter on purpose: as a uint32_t, nvcc 13.0 (sm_121a) folded
    // gather_all + 2 * gather_stride into a 32-bit uniform add that dropped the pointer's high half.
    const uint64_t peer_stride = SPLIT_IN ? gather_stride : (uint64_t)rows * OR_S_HIDDEN;
    if constexpr (SPLIT_IN) {
        // The last RB warps (the first two sum the ranks' rows below): warp WARPS - 1 - j maps row j.
        const uint32_t j = OR_S_WARPS - 1u - warp;
        if (j < n) {
            const uint32_t y = y0 + j;
            const float *own_mix = reinterpret_cast<const float *>(own_all + (uint64_t)rows * OR_S_HIDDEN);
            if (lane < OR_S_ROWS) {
                const uint32_t r = lane / OR_S_SPLIT;
                const float *slot = r == rank
                    ? own_mix
                    : reinterpret_cast<const float *>(gather_all + (uint64_t)r * peer_stride + (uint64_t)rows * OR_S_HIDDEN);
                s_raw[j][lane] = __ldcg(slot + (uint64_t)y * OR_S_SPLIT_FLOATS + lane % OR_S_SPLIT);
            } else if (lane == OR_S_ROWS) {
                s_raw[j][lane] = __ldcg(own_mix + (uint64_t)y * OR_S_SPLIT_FLOATS + OR_S_SPLIT);
            }
            __syncwarp();
            or_coefficient_tail_warp(s_raw[j], s_raw[j][OR_S_ROWS], hc_scale, hc_base, norm_eps, hc_eps, iterations,
                                     s_mix[j], nullptr);
            __syncwarp();
            if (bx == 0u) {
                float *mix_out = const_cast<float *>(mix_all) + (uint64_t)y * mix_stride;
                float *pre_out = const_cast<float *>(in_pre_all) + (uint64_t)y * in_pre_stride;
                if (lane < OR_S_ROWS) mix_out[lane] = s_mix[j][lane];
                if (lane < OR_S_HC) pre_out[lane] = s_mix[j][lane];
            }
        }
    }
    float x[RB];
    if constexpr (POST) {
#pragma unroll
        for (uint32_t j = 0; j < RB; ++j) {
            xs[j][t] = j < n ? stream_all[(uint64_t)(y0 + j) * OR_S_WIDTH + index] : 0.0f;
            if constexpr (RANKS) {
                if (j < n && t < OR_S_COLS) {
                    const uint64_t off = (uint64_t)(y0 + j) * OR_S_HIDDEN + bx * OR_S_COLS + t;
                    float sum = 0.0f;
                    for (uint32_t r = 0; r < world; ++r) {
                        const float v = __bfloat162float(
                            r == rank ? __ldg(own_all + off)
                                      : __ldcg(gather_all + (uint64_t)r * peer_stride + off));
                        sum = __fadd_rn(sum, v);
                    }
                    s_delta[j][t] = __float2bfloat16_rn(sum);
                }
            }
        }
        __syncthreads();
        const uint32_t copy = t / OR_S_COLS;
        const uint32_t col_in_blk = t % OR_S_COLS;
        const uint32_t col = bx * OR_S_COLS + col_in_blk;
#pragma unroll
        for (uint32_t j = 0; j < RB; ++j) {
            if (j < n) {
                const float *mix_table = SPLIT_IN ? &s_mix[SPLIT_IN ? j : 0u][0] : mix_all + (uint64_t)(y0 + j) * mix_stride;
                const float d = RANKS
                    ? __bfloat162float(s_delta[j][col_in_blk])
                    : __bfloat162float(delta_all[(uint64_t)(y0 + j) * OR_S_HIDDEN + col]);
                const float post = mix_table[OR_S_HC + copy];
                float value;
                if (native_bf16 != 0u) {
                    float comb_sum = 0.0f;
#pragma unroll
                    for (uint32_t s = 0; s < OR_S_HC; ++s) {
                        comb_sum = __fadd_rn(
                            comb_sum,
                            __fmul_rn(mix_table[2u * OR_S_HC + s * OR_S_HC + copy], xs[j][s * OR_S_COLS + col_in_blk]));
                    }
                    value = or_bf16_round(__fadd_rn(__fmul_rn(post, d), comb_sum));
                } else {
                    float accumulated = __fmul_rn(post, d);
#pragma unroll
                    for (uint32_t s = 0; s < OR_S_HC; ++s) {
                        accumulated = __fadd_rn(
                            accumulated,
                            __fmul_rn(mix_table[2u * OR_S_HC + s * OR_S_HC + copy], xs[j][s * OR_S_COLS + col_in_blk]));
                    }
                    value = accumulated;
                }
                x[j] = value;
                stream_out_all[(uint64_t)(y0 + j) * OR_S_WIDTH + index] = value;
            } else {
                x[j] = 0.0f;
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0; j < RB; ++j) {
            xs[j][t] = x[j];
            if (hc_rows_all != nullptr && j < n) hc_rows_all[(uint64_t)(y0 + j) * OR_S_WIDTH + index] = x[j];
        }
    } else {
#pragma unroll
        for (uint32_t j = 0; j < RB; ++j) {
            x[j] = j < n ? stream_all[(uint64_t)(y0 + j) * OR_S_WIDTH + index] : 0.0f;
            xs[j][t] = x[j];
            if (hc_rows_all != nullptr && j < n) hc_rows_all[(uint64_t)(y0 + j) * OR_S_WIDTH + index] = x[j];
        }
    }
    if constexpr (SPLIT_OUT) {
        // Only OR_S_SPLIT (6) mix dots + sum-of-squares (slot 24) are live: pack into 8 slots/row
        // so or_warp_sum_many runs ~3.7x fewer shuffles with bit-identical pair ordering.
        if constexpr (RB == 1u) {
            float v[8];
#pragma unroll
            for (uint32_t r = 0; r < OR_S_SPLIT; ++r) v[r] = __fmul_rn(w[r], x[0]);
            v[OR_S_SPLIT] = __fmul_rn(x[0], x[0]);
            v[7] = 0.0f;
            or_warp_sum_many<8u>(v);
            if ((lane & 3u) == 0u) {
                const uint32_t slot = lane >> 2;
                if (slot < OR_S_SPLIT) red[0][warp][slot] = v[0];
                else if (slot == OR_S_SPLIT) red[0][warp][24u] = v[0];
            }
        } else {
            constexpr uint32_t H = RB / 2u;
            const bool upper = (lane & 16u) != 0u;
            float v[H * 8u];
#pragma unroll
            for (uint32_t j = 0; j < H; ++j) {
                const float keep = upper ? x[j + H] : x[j];
                const float send = upper ? x[j] : x[j + H];
#pragma unroll
                for (uint32_t r = 0; r < OR_S_SPLIT; ++r)
                    v[j * 8u + r] = __fadd_rn(__fmul_rn(w[r], keep), __shfl_xor_sync(0xFFFFFFFFu, __fmul_rn(w[r], send), 16));
                v[j * 8u + OR_S_SPLIT] = __fadd_rn(__fmul_rn(keep, keep), __shfl_xor_sync(0xFFFFFFFFu, __fmul_rn(send, send), 16));
                v[j * 8u + 7u] = 0.0f;
            }
            or_warp_sum_many<H * 8u, 7u, 1u>(v);
            if constexpr (RB == 2u) {
                if ((lane & 1u) == 0u) {
                    const uint32_t addend = lane >> 1;
                    const uint32_t row = addend >> 3;
                    const uint32_t slot = addend & 7u;
                    if (slot < OR_S_SPLIT) red[row][warp][slot] = v[0];
                    else if (slot == OR_S_SPLIT) red[row][warp][24u] = v[0];
                }
            } else {
                const uint32_t row = lane >> 3;
                const uint32_t slot = lane & 7u;
                if (slot < OR_S_SPLIT) red[row][warp][slot] = v[0];
                else if (slot == OR_S_SPLIT) red[row][warp][24u] = v[0];
            }
        }
    } else if constexpr (RB == 1u) {
        float v[32];
#pragma unroll
        for (uint32_t r = 0; r < OR_S_ROWS; ++r) v[r] = __fmul_rn(w[r], x[0]);
        v[24] = __fmul_rn(x[0], x[0]);
#pragma unroll
        for (uint32_t r = 25; r < 32u; ++r) v[r] = 0.0f;
        or_warp_sum_many<32>(v);
        if (lane < 25u) red[0][warp][lane] = v[0];
    } else {
        // or_warp_sum_many's first level done as the products are made: slot j 32 + r pairs row j
        // with row j + RB / 2, so the lane pair only picks which row it keeps.
        constexpr uint32_t H = RB / 2u;
        const bool upper = (lane & 16u) != 0u;
        float v[H * 32u];
#pragma unroll
        for (uint32_t j = 0; j < H; ++j) {
            const float keep = upper ? x[j + H] : x[j];
            const float send = upper ? x[j] : x[j + H];
#pragma unroll
            for (uint32_t r = 0; r < OR_S_ROWS; ++r)
                v[j * 32u + r] = __fadd_rn(__fmul_rn(w[r], keep), __shfl_xor_sync(0xFFFFFFFFu, __fmul_rn(w[r], send), 16));
            v[j * 32u + 24u] = __fadd_rn(__fmul_rn(keep, keep), __shfl_xor_sync(0xFFFFFFFFu, __fmul_rn(send, send), 16));
#pragma unroll
            for (uint32_t r = 25; r < 32u; ++r) v[j * 32u + r] = 0.0f;
        }
        or_warp_sum_many<H * 32u, 25u, 1u>(v);
#pragma unroll
        for (uint32_t i = 0; i < RB; ++i) {
            const uint32_t addend = RB * lane + i;
            if (addend % 32u < 25u) red[addend / 32u][warp][addend % 32u] = v[i];
        }
    }
    __syncthreads();
    if (t < OR_S_COLS) {
        float rs[RB];
#pragma unroll
        for (uint32_t j = 0; j < RB; ++j) {
            float accumulated = 0.0f;
            if (j < n) {
                const float *in_pre = SPLIT_IN ? &s_mix[SPLIT_IN ? j : 0u][0] : in_pre_all + (uint64_t)(y0 + j) * in_pre_stride;
#pragma unroll
                for (uint32_t c = 0; c < OR_S_HC; ++c) {
                    accumulated = __fadd_rn(__fmul_rn(in_pre[c], xs[j][c * OR_S_COLS + t]), accumulated);
                }
                if (native_bf16 != 0u) accumulated = or_bf16_round(accumulated);
                row_buf_all[(uint64_t)(y0 + j) * OR_S_HIDDEN + bx * OR_S_COLS + t] = accumulated;
            }
            rs[j] = __fmul_rn(accumulated, accumulated);
        }
        or_warp_sum_many<RB>(rs);
        if (lane % (32u / RB) == 0u) red[lane / (32u / RB)][warp][25] = rs[0];
    }
    __syncthreads();
    {
        const uint32_t j = t >> 5;
        const uint32_t v = t & 31u;
        if (j < n && v < OR_S_PART && (!SPLIT_OUT || v < OR_S_SPLIT || v >= 24u)) {
            const uint32_t warps = v == 25u ? OR_S_COLS / 32u : OR_S_WARPS;
            float s = red[j][0][v];
            for (uint32_t k = 1; k < warps; ++k) s = __fadd_rn(s, red[j][k][v]);
            partials_all[(uint64_t)(y0 + j) * OR_S_BLOCKS * OR_S_PART_STRIDE + bx * OR_S_PART_STRIDE + v] = s;
        }
    }
}

// The three instantiations' symbols: opt_rows_mhc_partials_rb1, opt_rows_mhc_partials_rb2 and
// opt_rows_mhc_partials_rb4.
#define OR_SEAM_PARTIALS_RB(RB)                                                                          \
    extern "C" __global__ void __launch_bounds__(OR_S_THREADS) opt_rows_mhc_partials_rb##RB(             \
        const float *__restrict__ stream_all, const float *in_pre_all, const float *__restrict__ fn_w,   \
        float *__restrict__ hc_rows_all, float *partials_all, float *row_buf_all,                        \
        const uint32_t native_bf16, const uint32_t in_pre_stride, const uint32_t rows) {                 \
        or_seam_partials_rb<RB, false>(stream_all, in_pre_all, fn_w, hc_rows_all, partials_all,          \
                                       row_buf_all, nullptr, nullptr, nullptr, native_bf16,              \
                                       in_pre_stride, 0u, rows);                                         \
    }
// The three post-fused instantiations' symbols: opt_rows_mhc_post_partials_rb1,
// opt_rows_mhc_post_partials_rb2 and opt_rows_mhc_post_partials_rb4.
#define OR_SEAM_POST_PARTIALS_RB(RB)                                                                     \
    extern "C" __global__ void __launch_bounds__(OR_S_THREADS) opt_rows_mhc_post_partials_rb##RB(        \
        const float *residual_all, const float *__restrict__ mix_all,                                    \
        const __nv_bfloat16 *__restrict__ delta_all, float *stream_out_all,                              \
        const float *in_pre_all, const float *__restrict__ fn_w, float *partials_all,                    \
        float *row_buf_all, const uint32_t native_bf16, const uint32_t in_pre_stride,                    \
        const uint32_t mix_stride, const uint32_t rows) {                                                \
        or_seam_partials_rb<RB, true>(residual_all, in_pre_all, fn_w, nullptr, partials_all,             \
                                      row_buf_all, mix_all, delta_all, stream_out_all, native_bf16,      \
                                      in_pre_stride, mix_stride, rows);                                  \
    }
// The rank-sum post-fused instantiations: opt_rows_mhc_post_partials_ranks_rb1 and
// opt_rows_mhc_post_partials_ranks_rb2.
#define OR_SEAM_POST_PARTIALS_RANKS_RB(RB)                                                               \
    extern "C" __global__ void __launch_bounds__(OR_S_THREADS) opt_rows_mhc_post_partials_ranks_rb##RB(  \
        const float *residual_all, const float *__restrict__ mix_all,                                    \
        const __nv_bfloat16 *__restrict__ gather_all, const __nv_bfloat16 *__restrict__ own_all,         \
        float *stream_out_all, const float *in_pre_all, const float *__restrict__ fn_w,                  \
        float *partials_all, float *row_buf_all, const uint32_t native_bf16,                             \
        const uint32_t in_pre_stride, const uint32_t mix_stride, const uint32_t rows,                    \
        const uint32_t rank, const uint32_t world) {                                                     \
        or_seam_partials_rb<RB, true, true>(residual_all, in_pre_all, fn_w, nullptr, partials_all,       \
                                            row_buf_all, mix_all, nullptr, stream_out_all, native_bf16,  \
                                            in_pre_stride, mix_stride, rows, gather_all, own_all, rank,  \
                                            world);                                                      \
    }
// The seam row split's instantiations (decode-math Proposal 2): opt_rows_mhc_partials_split_rb1,
// opt_rows_mhc_partials_split_rb2 and opt_rows_mhc_partials_split_rb4 (the rank's six rows of fn_w);
// opt_rows_mhc_post_partials_ranks_split_rb1 and opt_rows_mhc_post_partials_ranks_split_rb2 (the
// mixes of the exchanged seam mapped in the kernel, then the next seam's six rows); and
// opt_rows_mhc_post_partials_ranks_splitin_rb1 and opt_rows_mhc_post_partials_ranks_splitin_rb2
// (mapped in the kernel, then all 24 rows).
#define OR_SEAM_PARTIALS_SPLIT_RB(RB)                                                                    \
    extern "C" __global__ void __launch_bounds__(OR_S_THREADS) opt_rows_mhc_partials_split_rb##RB(       \
        const float *__restrict__ stream_all, const float *in_pre_all, const float *__restrict__ fn_w,   \
        float *__restrict__ hc_rows_all, float *partials_all, float *row_buf_all,                        \
        const uint32_t native_bf16, const uint32_t in_pre_stride, const uint32_t rows,                   \
        const uint32_t rank) {                                                                           \
        or_seam_partials_rb<RB, false, false, false, true>(stream_all, in_pre_all, fn_w, hc_rows_all,    \
                                                           partials_all, row_buf_all, nullptr, nullptr,  \
                                                           nullptr, native_bf16, in_pre_stride, 0u,      \
                                                           rows, nullptr, nullptr, rank, 1u);            \
    }
#define OR_SEAM_POST_PARTIALS_RANKS_SPLIT_RB(RB, NAME, OUT)                                              \
    extern "C" __global__ void __launch_bounds__(OR_S_THREADS) NAME(                                     \
        const float *residual_all, float *mix_all, const __nv_bfloat16 *__restrict__ gather_all,         \
        const __nv_bfloat16 *__restrict__ own_all, float *stream_out_all, float *in_pre_all,             \
        const float *__restrict__ fn_w, float *partials_all, float *row_buf_all,                         \
        const uint32_t native_bf16, const uint32_t in_pre_stride, const uint32_t mix_stride,             \
        const uint32_t rows, const uint32_t rank, const uint32_t world,                                  \
        const float *__restrict__ hc_base, const float *__restrict__ hc_scale,                           \
        const uint64_t gather_stride, const uint32_t iterations, const float norm_eps,                   \
        const float hc_eps) {                                                                            \
        or_seam_partials_rb<RB, true, true, true, OUT>(                                                  \
            residual_all, in_pre_all, fn_w, nullptr, partials_all, row_buf_all, mix_all, nullptr,       \
            stream_out_all, native_bf16, in_pre_stride, mix_stride, rows, gather_all, own_all, rank,     \
            world, hc_base, hc_scale, gather_stride, iterations, norm_eps, hc_eps);                      \
    }
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_SPLIT_RB1_HIDDEN)
OR_SEAM_PARTIALS_SPLIT_RB(1)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_SPLIT_RB2_HIDDEN)
OR_SEAM_PARTIALS_SPLIT_RB(2)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_SPLIT_RB4_HIDDEN)
OR_SEAM_PARTIALS_SPLIT_RB(4)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RANKS_SPLIT_RB1_HIDDEN)
OR_SEAM_POST_PARTIALS_RANKS_SPLIT_RB(1, opt_rows_mhc_post_partials_ranks_split_rb1, true)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RANKS_SPLIT_RB2_HIDDEN)
OR_SEAM_POST_PARTIALS_RANKS_SPLIT_RB(2, opt_rows_mhc_post_partials_ranks_split_rb2, true)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RANKS_SPLITIN_RB1_HIDDEN)
OR_SEAM_POST_PARTIALS_RANKS_SPLIT_RB(1, opt_rows_mhc_post_partials_ranks_splitin_rb1, false)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RANKS_SPLITIN_RB2_HIDDEN)
OR_SEAM_POST_PARTIALS_RANKS_SPLIT_RB(2, opt_rows_mhc_post_partials_ranks_splitin_rb2, false)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB1_HIDDEN)
OR_SEAM_PARTIALS_RB(1)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB2_HIDDEN)
OR_SEAM_PARTIALS_RB(2)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_PARTIALS_RB4_HIDDEN)
OR_SEAM_PARTIALS_RB(4)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RB1_HIDDEN)
OR_SEAM_POST_PARTIALS_RB(1)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RB2_HIDDEN)
OR_SEAM_POST_PARTIALS_RB(2)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RB4_HIDDEN)
OR_SEAM_POST_PARTIALS_RB(4)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RANKS_RB1_HIDDEN)
OR_SEAM_POST_PARTIALS_RANKS_RB(1)
#endif
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_PARTIALS_RANKS_RB2_HIDDEN)
OR_SEAM_POST_PARTIALS_RANKS_RB(2)
#endif

#define OR_S_TAIL_THREADS 1024u
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_TAIL_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_S_TAIL_THREADS) opt_rows_mhc_tail(
    const float *__restrict__ hc_base, const float *__restrict__ hc_scale, const uint8_t *__restrict__ norm_w,
    float *mix_table_all, float *pre_mix_out_all, float *__restrict__ normed_all, uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all, __nv_bfloat16 *__restrict__ x_bf16_all, const float *partials_all,
    const float *row_buf_all, const uint32_t norm_bf16, const uint32_t native_bf16, const uint32_t quant_narrow,
    const uint32_t sinkhorn_iterations, const float norm_eps, const float hc_eps, const uint32_t mix_stride) {
    OPT_PDL_LAUNCH();
    __shared__ float tot[OR_S_PART_STRIDE];
    const uint32_t y = blockIdx.x;
    or_seam_tail<OR_S_TAIL_THREADS, false, true>(partials_all + (uint64_t)y * OR_S_BLOCKS * OR_S_PART_STRIDE, row_buf_all + (uint64_t)y * OR_S_HIDDEN,
                 hc_base, hc_scale, norm_w, mix_table_all + (uint64_t)y * mix_stride,
                 pre_mix_out_all != nullptr ? pre_mix_out_all + (uint64_t)y * OR_S_HC : nullptr,
                 normed_all + (uint64_t)y * OR_S_HIDDEN, codes_all != nullptr ? codes_all + (uint64_t)y * OR_S_HIDDEN : nullptr,
                 scales_all != nullptr ? scales_all + (uint64_t)y * OR_S_QBLOCKS : nullptr,
                 x_bf16_all != nullptr ? x_bf16_all + (uint64_t)y * OR_S_HIDDEN : nullptr, norm_bf16, native_bf16,
                 quant_narrow, sinkhorn_iterations, norm_eps, hc_eps, tot, OR_S_BLOCKS, [](uint32_t) {});
}
#endif

// opt_rows_mhc_tail_split: opt_rows_mhc_tail for a split seam. The same totals and norm; the last
// warp writes the rank's six mixes and the stream's sum of squares to mix_table_all + y *
// mix_stride (the slot behind the row's exchanged rows) in place of the coefficient map.
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_TAIL_SPLIT_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_S_TAIL_THREADS) opt_rows_mhc_tail_split(
    const float *__restrict__ hc_base, const float *__restrict__ hc_scale, const uint8_t *__restrict__ norm_w,
    float *mix_table_all, float *pre_mix_out_all, float *__restrict__ normed_all, uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all, __nv_bfloat16 *__restrict__ x_bf16_all, const float *partials_all,
    const float *row_buf_all, const uint32_t norm_bf16, const uint32_t native_bf16, const uint32_t quant_narrow,
    const uint32_t sinkhorn_iterations, const float norm_eps, const float hc_eps, const uint32_t mix_stride) {
    OPT_PDL_LAUNCH();
    __shared__ float tot[OR_S_PART_STRIDE];
    const uint32_t y = blockIdx.x;
    (void)pre_mix_out_all;
    or_seam_tail<OR_S_TAIL_THREADS, true, true>(partials_all + (uint64_t)y * OR_S_BLOCKS * OR_S_PART_STRIDE, row_buf_all + (uint64_t)y * OR_S_HIDDEN,
                 hc_base, hc_scale, norm_w, mix_table_all + (uint64_t)y * mix_stride, nullptr,
                 normed_all + (uint64_t)y * OR_S_HIDDEN, codes_all != nullptr ? codes_all + (uint64_t)y * OR_S_HIDDEN : nullptr,
                 scales_all != nullptr ? scales_all + (uint64_t)y * OR_S_QBLOCKS : nullptr,
                 x_bf16_all != nullptr ? x_bf16_all + (uint64_t)y * OR_S_HIDDEN : nullptr, norm_bf16, native_bf16,
                 quant_narrow, sinkhorn_iterations, norm_eps, hc_eps, tot, OR_S_BLOCKS, [](uint32_t) {});
}
#endif

// The bulk chunk's seam, in two launches (not bit-identical to opt_rows_mhc_seam: the partial
// sums run in another order). opt_bulk_mhc_partials: grid (40, ceil(rows / 32)), 128 threads;
// thread t owns column 128 blockIdx.x + t over the four copies, holds its 96 fn_w values, and per
// row of the block's 32 writes hc_rows, row_buf and the block's 26 partials (partials + y * 80 * 32
// + blockIdx.x * 32, the first 40 of the row's 80 slots). opt_bulk_mhc_tail: grid (rows), 256
// threads; or_seam_tail per row over those 40 partials.
#define OR_BULK_SEAM_ROWS 32u
#define OR_BULK_SEAM_THREADS 128u
#define OR_BULK_SEAM_BLOCKS (OR_S_HIDDEN / OR_BULK_SEAM_THREADS)
// Rows of the bulk seam in flight per block (the cp.async ring: the row computed and the next
// OR_BULK_SEAM_STAGES - 1). One row ahead is about 2.3 KB per block, too little to cover the DRAM
// latency at two blocks per SM; five ahead keep the pass at the bandwidth.
#define OR_BULK_SEAM_STAGES 6u

__device__ __forceinline__ void or_cp_async16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void or_cp_async4(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}

// The partials pass of the bulk seam over rows y0.. of the block. With POST, row y's stream column
// is first computed by opt_rows_mhc_post's arithmetic (no shared row) from residual (src_all), the
// row's mix table and delta, written to stream_out_all, and the partials read it from registers.
//
// A row's operands (its 4 x 128 stream values, and with POST its delta, mix table and in_pre row)
// come through a ring of OR_BULK_SEAM_STAGES shared-memory stages, filled by cp.async rows ahead.
// The 26 warp sums are the xor butterfly's: each lane's value goes to shared memory and lane v
// adds row v of them in the butterfly's pairing (x_i + x_{i^16}, then ^8, ^4, ^2, ^1), which is
// the value every lane of the butterfly ends with, in a fifth of the instructions.
template <bool POST>
__device__ __forceinline__ void or_bulk_partials(
    const float *src_all, const float *mix_all, const __nv_bfloat16 *delta_all, float *stream_out_all,
    const uint32_t mix_stride, const float *in_pre_all, const float *__restrict__ fn_w,
    float *__restrict__ hc_rows_all, float *partials_all, float *row_buf_all, const uint32_t rows,
    const uint32_t native_bf16, const uint32_t in_pre_stride) {
    constexpr uint32_t WARPS = OR_BULK_SEAM_THREADS / 32u;
    constexpr uint32_t S = OR_BULK_SEAM_STAGES;
    constexpr uint32_t MIX = 2u * OR_S_HC + OR_S_HC * OR_S_HC;
    struct Stage {
        float x[OR_S_HC][OR_BULK_SEAM_THREADS];
        __nv_bfloat16 d[OR_BULK_SEAM_THREADS];
        float mix[MIX];
        float in_pre[OR_S_HC];
    };
    __shared__ __align__(16) Stage ring[S];
    __shared__ float tree[WARPS][OR_S_PART][33];
    __shared__ float red[2][WARPS][OR_S_PART_STRIDE];
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t column = blockIdx.x * OR_BULK_SEAM_THREADS + t;
    float w[OR_S_ROWS][OR_S_HC];
#pragma unroll
    for (uint32_t r = 0; r < OR_S_ROWS; ++r)
#pragma unroll
        for (uint32_t c = 0; c < OR_S_HC; ++c) w[r][c] = __ldg(fn_w + (uint64_t)r * OR_S_WIDTH + c * OR_S_HIDDEN + column);
    const uint32_t y0 = blockIdx.y * OR_BULK_SEAM_ROWS;
    const uint32_t y1 = y0 + OR_BULK_SEAM_ROWS < rows ? y0 + OR_BULK_SEAM_ROWS : rows;
    const uint32_t n = y0 < y1 ? y1 - y0 : 0u;

    // Row y0 + i into stage i % S, one commit group per row (empty past the block's rows).
    auto issue = [&](uint32_t i) {
        if (i < n) {
            const uint64_t y = y0 + i;
            Stage &st = ring[i % S];
            {
                const uint32_t c = t / 32u;
                const uint32_t q = (t % 32u) * 4u;
                or_cp_async16(&st.x[c][q], src_all + y * OR_S_WIDTH + c * OR_S_HIDDEN + blockIdx.x * OR_BULK_SEAM_THREADS + q);
            }
            if (POST) {
                if (t < OR_BULK_SEAM_THREADS / 8u) {
                    or_cp_async16(&st.d[t * 8u], delta_all + y * OR_S_HIDDEN + blockIdx.x * OR_BULK_SEAM_THREADS + t * 8u);
                } else if (t >= 32u && t < 32u + MIX) {
                    or_cp_async4(&st.mix[t - 32u], mix_all + y * mix_stride + (t - 32u));
                }
            }
            if (t >= 64u && t < 64u + OR_S_HC) or_cp_async4(&st.in_pre[t - 64u], in_pre_all + y * in_pre_stride + (t - 64u));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // Row y0 + i's block partials from the warps' sums in red[i & 1].
    auto finish = [&](uint32_t i) {
        if (t < OR_S_PART) {
            float s = red[i & 1u][0][t];
#pragma unroll
            for (uint32_t k = 1; k < WARPS; ++k) s += red[i & 1u][k][t];
            partials_all[(uint64_t)(y0 + i) * OR_S_BLOCKS * OR_S_PART_STRIDE + blockIdx.x * OR_S_PART_STRIDE + t] = s;
        }
    };

#pragma unroll
    for (uint32_t i = 0; i + 1u < S; ++i) issue(i);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t y = y0 + i;
        asm volatile("cp.async.wait_group %0;" ::"n"(S - 2u) : "memory");
        __syncthreads();
        // Every thread is past row y - 1: its sums are in and its stage may be refilled.
        if (i > 0u) finish(i - 1u);
        issue(i + S - 1u);
        const Stage &st = ring[i % S];
        float x[OR_S_HC];
#pragma unroll
        for (uint32_t c = 0; c < OR_S_HC; ++c) x[c] = st.x[c][t];
        if (POST) {
            const float d = __bfloat162float(st.d[t]);
            const float *mix_table = st.mix;
            float value[OR_S_HC];
#pragma unroll
            for (uint32_t c = 0; c < OR_S_HC; ++c) {
                const float post = mix_table[OR_S_HC + c];
                if (native_bf16 != 0u) {
                    float comb_sum = 0.0f;
#pragma unroll
                    for (uint32_t s = 0; s < OR_S_HC; ++s)
                        comb_sum = __fadd_rn(comb_sum, __fmul_rn(mix_table[2u * OR_S_HC + s * OR_S_HC + c], x[s]));
                    value[c] = or_bf16_round(__fadd_rn(__fmul_rn(post, d), comb_sum));
                } else {
                    float accumulated = __fmul_rn(post, d);
#pragma unroll
                    for (uint32_t s = 0; s < OR_S_HC; ++s)
                        accumulated = __fadd_rn(accumulated, __fmul_rn(mix_table[2u * OR_S_HC + s * OR_S_HC + c], x[s]));
                    value[c] = accumulated;
                }
            }
#pragma unroll
            for (uint32_t c = 0; c < OR_S_HC; ++c) {
                x[c] = value[c];
                stream_out_all[(uint64_t)y * OR_S_WIDTH + c * OR_S_HIDDEN + column] = value[c];
            }
        }
        if (hc_rows_all != nullptr) {
#pragma unroll
            for (uint32_t c = 0; c < OR_S_HC; ++c) hc_rows_all[(uint64_t)y * OR_S_WIDTH + c * OR_S_HIDDEN + column] = x[c];
        }
        float part[OR_S_PART];
#pragma unroll
        for (uint32_t r = 0; r < OR_S_ROWS; ++r) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t c = 0; c < OR_S_HC; ++c) dot = fmaf(w[r][c], x[c], dot);
            part[r] = dot;
        }
        float sq = 0.0f, mixed = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < OR_S_HC; ++c) {
            sq = fmaf(x[c], x[c], sq);
            mixed = __fadd_rn(__fmul_rn(st.in_pre[c], x[c]), mixed);
        }
        if (native_bf16 != 0u) mixed = or_bf16_round(mixed);
        row_buf_all[(uint64_t)y * OR_S_HIDDEN + column] = mixed;
        part[24] = sq;
        part[25] = mixed * mixed;
#pragma unroll
        for (uint32_t v = 0; v < OR_S_PART; ++v) tree[warp][v][lane] = part[v];
        __syncwarp();
        if (lane < OR_S_PART) {
            const float *in = tree[warp][lane];
            float a[16];
#pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) a[k] = in[k] + in[k + 16u];
#pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) a[k] = a[k] + a[k + 8u];
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) a[k] = a[k] + a[k + 4u];
#pragma unroll
            for (uint32_t k = 0; k < 2u; ++k) a[k] = a[k] + a[k + 2u];
            red[i & 1u][warp][lane] = a[0] + a[1];
        }
        __syncwarp();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (n > 0u) finish(n - 1u);
}

#if defined(SPARK_INSTANCE_OPT_BULK_MHC_PARTIALS_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_BULK_SEAM_THREADS) opt_bulk_mhc_partials(
    const float *__restrict__ stream_all, const float *in_pre_all, const float *__restrict__ fn_w,
    float *__restrict__ hc_rows_all, float *partials_all, float *row_buf_all, const uint32_t rows,
    const uint32_t native_bf16, const uint32_t in_pre_stride) {
    OPT_PDL_ENTRY();
    or_bulk_partials<false>(stream_all, nullptr, nullptr, nullptr, 0u, in_pre_all, fn_w, hc_rows_all, partials_all,
                            row_buf_all, rows, native_bf16, in_pre_stride);
}
#endif

// opt_bulk_mhc_post_partials: opt_rows_mhc_post into stream_out (which may be residual: a thread
// reads its column of a row before writing it) fused with the next seam's partials, so the stream
// is read once for both. Grid and block as opt_bulk_mhc_partials; no hc_rows copy.
#if defined(SPARK_INSTANCE_OPT_BULK_MHC_POST_PARTIALS_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_BULK_SEAM_THREADS) opt_bulk_mhc_post_partials(
    const float *residual_all, const float *mix_all, const __nv_bfloat16 *__restrict__ delta_all,
    float *stream_out_all, const uint32_t mix_stride, const float *in_pre_all, const float *__restrict__ fn_w,
    float *partials_all, float *row_buf_all, const uint32_t rows, const uint32_t native_bf16,
    const uint32_t in_pre_stride) {
    OPT_PDL_ENTRY();
    or_bulk_partials<true>(residual_all, mix_all, delta_all, stream_out_all, mix_stride, in_pre_all, fn_w, nullptr,
                           partials_all, row_buf_all, rows, native_bf16, in_pre_stride);
}
#endif

#if defined(SPARK_INSTANCE_OPT_BULK_MHC_TAIL_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_S_THREADS) opt_bulk_mhc_tail(
    const float *__restrict__ hc_base, const float *__restrict__ hc_scale, const uint8_t *__restrict__ norm_w,
    float *mix_table_all, float *pre_mix_out_all, float *__restrict__ normed_all, uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all, __nv_bfloat16 *__restrict__ x_bf16_all, const float *partials_all,
    const float *row_buf_all, const uint32_t norm_bf16, const uint32_t native_bf16, const uint32_t quant_narrow,
    const uint32_t sinkhorn_iterations, const float norm_eps, const float hc_eps, const uint32_t mix_stride) {
    OPT_PDL_LAUNCH();
    __shared__ float tot[OR_S_PART_STRIDE];
    const uint32_t y = blockIdx.x;
    or_seam_tail<OR_S_THREADS, false, true>(partials_all + (uint64_t)y * OR_S_BLOCKS * OR_S_PART_STRIDE, row_buf_all + (uint64_t)y * OR_S_HIDDEN,
                 hc_base, hc_scale, norm_w, mix_table_all + (uint64_t)y * mix_stride,
                 pre_mix_out_all != nullptr ? pre_mix_out_all + (uint64_t)y * OR_S_HC : nullptr,
                 normed_all != nullptr ? normed_all + (uint64_t)y * OR_S_HIDDEN : nullptr,
                 codes_all != nullptr ? codes_all + (uint64_t)y * OR_S_HIDDEN : nullptr,
                 scales_all != nullptr ? scales_all + (uint64_t)y * OR_S_QBLOCKS : nullptr,
                 x_bf16_all != nullptr ? x_bf16_all + (uint64_t)y * OR_S_HIDDEN : nullptr, norm_bf16, native_bf16,
                 quant_narrow, sinkhorn_iterations, norm_eps, hc_eps, tot, OR_BULK_SEAM_BLOCKS, [](uint32_t) {});
}
#endif

// opt_bulk_seam_derive: a sequence-parallel bulk seam's outputs for every row of the chunk from the
// gathered bf16 normed rows (each rank's tail wrote its own rows' x_bf16): with normed_all set,
// those widened to f32, and with codes_all set, or_seam_tail's FP8 codes and ue8m0 scales of those
// (bf16-exact) values.
// Grid (OR_S_HIDDEN / 1024, rows), 128 threads; thread t owns 8 columns, four threads a 32-block.
#define OR_DERIVE_THREADS 128u
#if defined(SPARK_INSTANCE_OPT_BULK_SEAM_DERIVE_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_DERIVE_THREADS) opt_bulk_seam_derive(
    const __nv_bfloat16 *__restrict__ x_all, float *__restrict__ normed_all, uint8_t *__restrict__ codes_all,
    uint8_t *__restrict__ scales_all) {
    OPT_PDL_ENTRY();
    const uint64_t y = blockIdx.y;
    const uint32_t column = (blockIdx.x * OR_DERIVE_THREADS + threadIdx.x) * 8u;
    const uint4 raw = __ldcs(reinterpret_cast<const uint4 *>(x_all + y * OR_S_HIDDEN + column));
    const __nv_bfloat16 *h = reinterpret_cast<const __nv_bfloat16 *>(&raw);
    float v[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) v[i] = __bfloat162float(h[i]);
    if (normed_all != nullptr) {
        float4 *normed = reinterpret_cast<float4 *>(normed_all + y * OR_S_HIDDEN + column);
        normed[0] = make_float4(v[0], v[1], v[2], v[3]);
        normed[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
    if (codes_all == nullptr) return;
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const float a = v[i] < 0.0f ? -v[i] : v[i];
        amax = a > amax ? a : amax;
    }
#pragma unroll
    for (int offset = 1; offset < 4; offset <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, offset);
        amax = other > amax ? other : amax;
    }
    const uint8_t scale = spark_act_quant_scale_code(amax);
    const float inv_scale = or_ue8m0_inverse(scale);
    uint32_t packed[2] = {0u, 0u};
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i)
        packed[i / 4u] |= (uint32_t)spark_fp8_e4m3_encode(__fmul_rn(v[i], inv_scale)) << (8u * (i % 4u));
    *reinterpret_cast<uint2 *>(codes_all + y * OR_S_HIDDEN + column) = make_uint2(packed[0], packed[1]);
    if ((threadIdx.x & 3u) == 0u) scales_all[y * OR_S_QBLOCKS + column / 32u] = scale;
}
#endif

template <bool RANKS>
__device__ __forceinline__ void or_mhc_post_body(
    const float *residual_all, const float *__restrict__ mix_all,
    const __nv_bfloat16 *__restrict__ delta_all, const __nv_bfloat16 *__restrict__ gather_all,
    const __nv_bfloat16 *__restrict__ own_all, const float *__restrict__ shared_all,
    float *stream_out_all, const uint32_t native_bf16, const uint32_t mix_stride,
    const uint32_t rank, const uint32_t world) {
    OPT_PDL_ENTRY();
    const uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= OR_S_HIDDEN) return;
    const uint32_t y = blockIdx.y;
    const uint32_t rows = gridDim.y;
    const float *residual = residual_all + (uint64_t)y * OR_S_WIDTH;
    const float *mix_table = mix_all + (uint64_t)y * mix_stride;
    const float *shared = shared_all != nullptr ? shared_all + (uint64_t)y * OR_S_HIDDEN : nullptr;
    float *stream_out = stream_out_all + (uint64_t)y * OR_S_WIDTH;
    const uint32_t hc = OR_S_HC;
    float x;
    if constexpr (RANKS) {
        const uint64_t off = (uint64_t)y * OR_S_HIDDEN + column;
        float sum = 0.0f;
        for (uint32_t r = 0; r < world; ++r) {
            const float v = __bfloat162float(
                r == rank ? own_all[off] : __ldcg(gather_all + (uint64_t)r * rows * OR_S_HIDDEN + off));
            sum = __fadd_rn(sum, v);
        }
        x = __bfloat162float(__float2bfloat16_rn(sum));
    } else {
        x = __bfloat162float(delta_all[(uint64_t)y * OR_S_HIDDEN + column]);
    }
    if (shared != nullptr) x = __fadd_rn(x, shared[column]);
    float r[OR_S_HC];
#pragma unroll
    for (uint32_t s = 0; s < hc; ++s) r[s] = residual[s * OR_S_HIDDEN + column];
#pragma unroll
    for (uint32_t c = 0; c < hc; ++c) {
        const float post = mix_table[hc + c];
        float value;
        if (native_bf16 != 0u) {
            float comb_sum = 0.0f;
#pragma unroll
            for (uint32_t s = 0; s < hc; ++s) comb_sum = __fadd_rn(comb_sum, __fmul_rn(mix_table[2u * hc + s * hc + c], r[s]));
            value = or_bf16_round(__fadd_rn(__fmul_rn(post, x), comb_sum));
        } else {
            float accumulated = __fmul_rn(post, x);
#pragma unroll
            for (uint32_t s = 0; s < hc; ++s) accumulated = __fadd_rn(accumulated, __fmul_rn(mix_table[2u * hc + s * hc + c], r[s]));
            value = accumulated;
        }
        stream_out[c * OR_S_HIDDEN + column] = value;
    }
}

// Row y: residual + y*WIDTH, mix + y*mix_stride, delta + y*dim, shared + y*dim, out + y*WIDTH.
#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_HIDDEN)
extern "C" __global__ void __launch_bounds__(128) opt_rows_mhc_post(
    const float *residual_all,
    const float *__restrict__ mix_all,
    const __nv_bfloat16 *__restrict__ delta_all,
    const float *__restrict__ shared_all,
    float *stream_out_all,
    const uint32_t native_bf16,
    const uint32_t mix_stride) {
    or_mhc_post_body<false>(residual_all, mix_all, delta_all, nullptr, nullptr, shared_all,
                            stream_out_all, native_bf16, mix_stride, 0u, 1u);
}
#endif

#if defined(SPARK_INSTANCE_OPT_ROWS_MHC_POST_RANKS_HIDDEN)
extern "C" __global__ void __launch_bounds__(128) opt_rows_mhc_post_ranks(
    const float *residual_all,
    const float *__restrict__ mix_all,
    const __nv_bfloat16 *__restrict__ gather_all,
    const __nv_bfloat16 *__restrict__ own_all,
    const float *__restrict__ shared_all,
    float *stream_out_all,
    const uint32_t native_bf16,
    const uint32_t mix_stride,
    const uint32_t rank,
    const uint32_t world) {
    or_mhc_post_body<true>(residual_all, mix_all, nullptr, gather_all, own_all, shared_all,
                           stream_out_all, native_bf16, mix_stride, rank, world);
}
#endif

// ---------------------------------------------------------------------------------------------
// kv path: norm + rope (opt_kv_norm_rope), window quantise (window_quant_fp8_bf16) into the ring
// slot of the row's position, and the bf16 cache append (kv_append_bf16). One block per row.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float or_bf16lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float or_bf16hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// A batched launch's row table (several sequences' rows in one launch): row y's {lane offset in
// bytes, position}. The offset moves the first sequence's lane state (its window ring, its
// compressed store) to row y's lane. Without a table (null) the rows are one sequence's, row y at
// position p0 + y.
__device__ __forceinline__ uint32_t or_row_position(const uint64_t *row_tab, uint32_t p0, uint32_t y) {
    return row_tab == nullptr ? p0 + y : (uint32_t)__ldg(row_tab + 2u * y + 1u);
}
__device__ __forceinline__ uint64_t or_row_lane(const uint64_t *row_tab, uint32_t y) {
    return row_tab == nullptr ? 0ull : __ldg(row_tab + 2u * y);
}

template <bool FUSE_Q, bool TREE = false>
__device__ __forceinline__ void or_kv_body(
    const __nv_bfloat16 *__restrict__ latent_all,   // [rows][head_width]
    const __nv_bfloat16 *__restrict__ norm,
    const float eps,
    const float *__restrict__ cos_table,            // [max_positions][pairs]
    const float *__restrict__ sin_table,
    __nv_bfloat16 *__restrict__ rotated_all,         // [rows][head_width]
    uint8_t *__restrict__ ring_codes,                // the layer ring's codes base (slot 0)
    uint8_t *__restrict__ ring_scales,               // the layer ring's scales base (slot 0)
    __nv_bfloat16 *__restrict__ cache,               // the layer's bf16 cache [cache_rows][2*head_width]
    const uint32_t cache_rows,
    const uint32_t ring_rows,
    const uint32_t head_width,
    const uint32_t rope_head_dim,
    const uint32_t p0,
    const uint64_t *__restrict__ row_tab,           // null, or the batched rows (cache null)
    const uint32_t bf16_norm,
    __nv_bfloat16 *__restrict__ q_all = nullptr,
    const uint32_t q_heads = 0u,
    uint8_t *__restrict__ tree_codes = nullptr,
    uint8_t *__restrict__ tree_scales = nullptr) {
    if constexpr (!TREE) {
        OPT_PDL_ENTRY();
    }
    __shared__ float s_part[8];
    const uint32_t y = blockIdx.x;
    const uint32_t position = or_row_position(row_tab, p0, y);
    ring_codes += or_row_lane(row_tab, y);
    ring_scales += or_row_lane(row_tab, y);
    const uint32_t t = threadIdx.x;
    const uint32_t pairs = head_width >> 1u;
    const uint32_t rope_pairs = rope_head_dim >> 1u;
    const uint32_t *row2 = reinterpret_cast<const uint32_t *>(latent_all + (uint64_t)y * head_width);
    const float *cos = cos_table + (uint64_t)position * rope_pairs;
    const float *sin = sin_table + (uint64_t)position * rope_pairs;
    __nv_bfloat16 *out = rotated_all + (uint64_t)y * head_width;
    if constexpr (FUSE_Q) {
        const uint32_t q_start = head_width - rope_head_dim;
        const uint32_t q_total = q_heads * rope_pairs;
        for (uint32_t idx = t; idx < q_total; idx += 256u) {
            const uint32_t head = idx / rope_pairs;
            const uint32_t pair = idx - head * rope_pairs;
            __nv_bfloat16 *q_row = q_all + ((uint64_t)y * q_heads + head) * head_width + q_start;
            const float a = __bfloat162float(q_row[2u * pair]);
            const float b = __bfloat162float(q_row[2u * pair + 1u]);
            const float c = __ldg(cos + pair), s = __ldg(sin + pair);
            q_row[2u * pair] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(a, c), -__fmul_rn(b, s)));
            q_row[2u * pair + 1u] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
        }
    }
    float sum = 0.0f;
    for (uint32_t p = t; p < pairs; p += 256u) {
        const uint32_t w = __ldg(row2 + p);
        const float a = or_bf16lo(w), b = or_bf16hi(w);
        sum = __fadd_rn(sum, __fmul_rn(a, a));
        sum = __fadd_rn(sum, __fmul_rn(b, b));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    if ((t & 31u) == 0u) s_part[t >> 5] = sum;
    __syncthreads();
    float total = s_part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) total = __fadd_rn(total, s_part[w]);
    const float mean = __fdiv_rn(total, (float)head_width);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    const uint32_t start_pair = (head_width - rope_head_dim) >> 1u;
    const uint32_t *norm2 = reinterpret_cast<const uint32_t *>(norm);
    uint32_t *out2 = reinterpret_cast<uint32_t *>(out);
    for (uint32_t p = t; p < pairs; p += 256u) {
        const uint32_t w = __ldg(row2 + p), n = __ldg(norm2 + p);
        float a = __fmul_rn(__fmul_rn(or_bf16lo(w), inv), or_bf16lo(n));
        float b = __fmul_rn(__fmul_rn(or_bf16hi(w), inv), or_bf16hi(n));
        if (bf16_norm != 0u) {
            // The release's kv_norm output is BF16 before the rope reads it (model.py:288-293,
            // 706-707; DeepSeek's released boundaries, D254).
            a = or_bf16_round(a);
            b = or_bf16_round(b);
        }
        if (p >= start_pair) {
            const uint32_t q = p - start_pair;
            const float c = __ldg(cos + q), s = __ldg(sin + q);
            const float first = __fadd_rn(__fmul_rn(a, c), -__fmul_rn(b, s));
            const float second = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
            a = first;
            b = second;
        }
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(a, b);
        out2[p] = *reinterpret_cast<const uint32_t *>(&o2);
    }
    __syncthreads();
    // Window quantiser: one thread per 32-value block, the reference's serial amax and encode.
    const uint32_t blocks = head_width / 32u;
    uint8_t *codes;
    uint8_t *scales;
    if constexpr (TREE) {
        codes = tree_codes + (uint64_t)y * head_width;
        scales = tree_scales + (uint64_t)y * blocks;
    } else {
        const uint32_t ring_slot = position % ring_rows;
        codes = ring_codes + (uint64_t)ring_slot * head_width;
        scales = ring_scales + (uint64_t)ring_slot * blocks;
    }
    if (t < blocks) {
        const uint32_t base = t * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < SPARK_M4_QUANT_BLOCK; ++i) {
            const float value = __bfloat162float(out[base + i]);
            const float magnitude = value < 0.0f ? -value : value;
            amax = magnitude > amax ? magnitude : amax;
        }
        const uint8_t scale_code = spark_act_quant_scale_code(amax);
        scales[t] = scale_code;
        const float scale = spark_ue8m0_decode(scale_code);
        for (uint32_t i = 0; i < SPARK_M4_QUANT_BLOCK; ++i) {
            const float value = __bfloat162float(out[base + i]);
            float scaled = __fdiv_rn(value, scale);
            scaled = scaled > SPARK_M4_ACT_E4M3_MAX ? SPARK_M4_ACT_E4M3_MAX : scaled;
            scaled = scaled < -SPARK_M4_ACT_E4M3_MAX ? -SPARK_M4_ACT_E4M3_MAX : scaled;
            codes[base + i] = spark_fp8_e4m3_encode(scaled);
        }
    }
    if constexpr (!TREE) {
        if (cache != nullptr) {
            const uint32_t slot = position % cache_rows;
            __nv_bfloat16 *const k_out = cache + (size_t)slot * 2u * head_width;
            __nv_bfloat16 *const v_out = k_out + head_width;
            for (uint32_t index = t; index < head_width; index += 256u) {
                k_out[index] = out[index];
                v_out[index] = out[index];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_kv(
    const __nv_bfloat16 *__restrict__ latent_all,
    const __nv_bfloat16 *__restrict__ norm,
    const float eps,
    const float *__restrict__ cos_table,
    const float *__restrict__ sin_table,
    __nv_bfloat16 *__restrict__ rotated_all,
    uint8_t *__restrict__ ring_codes,
    uint8_t *__restrict__ ring_scales,
    __nv_bfloat16 *__restrict__ cache,
    const uint32_t cache_rows,
    const uint32_t ring_rows,
    const uint32_t head_width,
    const uint32_t rope_head_dim,
    const uint32_t p0,
    const uint64_t *__restrict__ row_tab,
    const uint32_t bf16_norm) {
    or_kv_body<false>(latent_all, norm, eps, cos_table, sin_table, rotated_all, ring_codes,
                      ring_scales, cache, cache_rows, ring_rows, head_width, rope_head_dim, p0,
                      row_tab, bf16_norm);
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_kv_rope(
    const __nv_bfloat16 *__restrict__ latent_all,
    const __nv_bfloat16 *__restrict__ norm,
    const float eps,
    const float *__restrict__ cos_table,
    const float *__restrict__ sin_table,
    __nv_bfloat16 *__restrict__ rotated_all,
    uint8_t *__restrict__ ring_codes,
    uint8_t *__restrict__ ring_scales,
    __nv_bfloat16 *__restrict__ cache,
    const uint32_t cache_rows,
    const uint32_t ring_rows,
    const uint32_t head_width,
    const uint32_t rope_head_dim,
    const uint32_t p0,
    const uint64_t *__restrict__ row_tab,
    const uint32_t bf16_norm,
    __nv_bfloat16 *__restrict__ q_all,
    const uint32_t q_heads) {
    or_kv_body<true>(latent_all, norm, eps, cos_table, sin_table, rotated_all, ring_codes,
                     ring_scales, cache, cache_rows, ring_rows, head_width, rope_head_dim, p0,
                     row_tab, bf16_norm, q_all, q_heads);
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_kv(
    const __nv_bfloat16 *__restrict__ latent_all,
    const __nv_bfloat16 *__restrict__ norm,
    const float eps,
    const float *__restrict__ cos_table,
    const float *__restrict__ sin_table,
    __nv_bfloat16 *__restrict__ rotated_all,
    uint8_t *__restrict__ tree_codes,
    uint8_t *__restrict__ tree_scales,
    const uint32_t head_width,
    const uint32_t rope_head_dim,
    const uint32_t p0,
    const uint64_t *__restrict__ row_tab,
    const uint32_t bf16_norm) {
    OPT_PDL_ENTRY();
    or_kv_body<false, true>(latent_all, norm, eps, cos_table, sin_table, rotated_all, nullptr,
                            nullptr, nullptr, 1u, 1u, head_width, rope_head_dim, p0, row_tab,
                            bf16_norm, nullptr, 0u, tree_codes, tree_scales);
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_kv_rope(
    const __nv_bfloat16 *__restrict__ latent_all,
    const __nv_bfloat16 *__restrict__ norm,
    const float eps,
    const float *__restrict__ cos_table,
    const float *__restrict__ sin_table,
    __nv_bfloat16 *__restrict__ rotated_all,
    uint8_t *__restrict__ tree_codes,
    uint8_t *__restrict__ tree_scales,
    const uint32_t head_width,
    const uint32_t rope_head_dim,
    const uint32_t p0,
    const uint64_t *__restrict__ row_tab,
    const uint32_t bf16_norm,
    __nv_bfloat16 *__restrict__ q_all,
    const uint32_t q_heads) {
    OPT_PDL_ENTRY();
    or_kv_body<true, true>(latent_all, norm, eps, cos_table, sin_table, rotated_all, nullptr,
                           nullptr, nullptr, 1u, 1u, head_width, rope_head_dim, p0, row_tab,
                           bf16_norm, q_all, q_heads, tree_codes, tree_scales);
}

// ---------------------------------------------------------------------------------------------
// Attention body (opt_flash_mla_csa2_seq without the HSI prologue)
// ---------------------------------------------------------------------------------------------
#define OR_A_LATENT 512u
#define OR_A_THREADS 256u
#define OR_A_WARPS 8u
#define OR_A_MAX_SELECTED 512u
#define OR_A_MAX_ATTENDED 640u
#define OR_A_WINDOW 128u
#define OR_A_WSCALES 16u
#define OR_A_KSCALES 32u



// Eight E2M1 values (the nibbles of `word`, low nibble first) as four f16 pairs, by the hardware
// conversion: every E2M1 value is exact in f16, so each is spark_fp4_e2m1_decode's float, -0
// included.
__device__ __forceinline__ void or_e2m1x8(uint32_t word, uint32_t halves[4]) {
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\ncvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(halves[0]), "=r"(halves[1]), "=r"(halves[2]), "=r"(halves[3])
        : "r"(word));
}

// A union slot's sixteen key/value channels [16 * lane, 16 * lane + 16), in two halves so a warp can
// have several slots' loads in flight: or_load16 issues a slot's loads (the window's 16 B of E4M3
// codes and its ue8m0 scale, or the store's 8 B of E2M1 and its E4M3 scale), and or_decode16 turns
// them into the reference's key values (window: bf16(e4m3 * ue8m0), store: e2m1 * e4m3 scale).
__device__ __forceinline__ void or_load16(uint32_t slot, uint32_t window_rows, uint32_t lane,
                                          const uint8_t *__restrict__ window_codes,
                                          const uint8_t *__restrict__ window_scales,
                                          const uint8_t *__restrict__ kv_fp4,
                                          const uint8_t *__restrict__ kv_scales,
                                          const uint32_t *s_candidates, uint4 &raw, uint32_t &scale) {
    if (slot < window_rows) {
        raw = __ldg(reinterpret_cast<const uint4 *>(window_codes + (uint64_t)slot * OR_A_LATENT) + lane);
        scale = window_scales[(uint64_t)slot * OR_A_WSCALES + (lane >> 1)];
    } else {
        const uint32_t candidate = s_candidates[slot - window_rows];
        const uint2 packed = __ldg(reinterpret_cast<const uint2 *>(kv_fp4 + (uint64_t)candidate * (OR_A_LATENT / 2u)) + lane);
        raw = make_uint4(packed.x, packed.y, 0u, 0u);
        scale = kv_scales[(uint64_t)candidate * OR_A_KSCALES + lane];
    }
}

__device__ __forceinline__ void or_decode16(bool window, const uint4 raw, uint32_t scale_byte, float k[16]) {
    if (window) {
        const float scale = spark_ue8m0_decode((uint8_t)scale_byte);
        or_e4m3x4(raw.x, k);
        or_e4m3x4(raw.y, k + 4);
        or_e4m3x4(raw.z, k + 8);
        or_e4m3x4(raw.w, k + 12);
#pragma unroll
        for (int i = 0; i < 16; ++i) k[i] = __bfloat162float(__float2bfloat16_rn(k[i] * scale));
    } else {
        const float scale = spark_fp8_e4m3_decode((uint8_t)scale_byte);
        uint32_t halves[8];
        or_e2m1x8(raw.x, halves);
        or_e2m1x8(raw.y, halves + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 pair = __half22float2(*reinterpret_cast<const __half2 *>(&halves[i]));
            k[2 * i] = pair.x * scale;
            k[2 * i + 1] = pair.y * scale;
        }
    }
}

// Slots a warp loads at once: warp w still visits its slots w, w + 8, w + 16, ... in order, so
// every score, every exp and every value accumulation is the one-slot loop's, in its order.
#define OR_A_UNROLL 4u

// Row y is position p0 + y: window_rows = min(position + 1, 128) ending at the position in the
// layer's linear ring (codes at ring_codes + slot * 512, scales at ring_scales + slot * 16); the
// selected count is min(topk, (position + 1) / ratio) when ratio > 0, else 0; the row's selected
// list is selected_all + y * selected_stride.
extern "C" __global__ void __launch_bounds__(OR_A_THREADS) opt_rows_attn(
    const __nv_bfloat16 *__restrict__ q_all,          // [rows][heads][512]
    const uint8_t *__restrict__ kv_fp4,
    const uint8_t *__restrict__ kv_scales,
    const uint8_t *__restrict__ ring_codes,
    const uint8_t *__restrict__ ring_scales,
    const uint32_t *__restrict__ selected_all,
    const float *__restrict__ sink,
    __nv_bfloat16 *__restrict__ out_all,              // [rows][heads][512]
    const uint32_t p0,
    const uint32_t ratio,
    const uint32_t topk,
    const uint32_t selected_stride,
    const uint32_t ring_rows) {
    OPT_PDL_ENTRY();
    const uint32_t head = blockIdx.x;
    const uint32_t heads = gridDim.x;
    const uint32_t y = blockIdx.y;
    const uint32_t position = p0 + y;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t window_rows = position + 1u < OR_A_WINDOW ? position + 1u : OR_A_WINDOW;
    const uint32_t window_start = position + 1u - window_rows;
    uint32_t selected_count = 0u;
    if (ratio > 0u) {
        const uint32_t n_pos = (position + 1u) / ratio;
        selected_count = n_pos < topk ? n_pos : topk;
    }
    const uint32_t window_slot = window_start % ring_rows;
    const uint8_t *window_codes = ring_codes + (uint64_t)window_slot * OR_A_LATENT;
    const uint8_t *window_scales = ring_scales + (uint64_t)window_slot * OR_A_WSCALES;
    const uint32_t *selected = selected_all + (uint64_t)y * selected_stride;
    const __nv_bfloat16 *q = q_all + (uint64_t)y * heads * OR_A_LATENT;
    __nv_bfloat16 *out = out_all + (uint64_t)y * heads * OR_A_LATENT;
    if (selected_count > OR_A_MAX_SELECTED || window_rows + selected_count > OR_A_MAX_ATTENDED) {
        for (uint32_t i = t; i < OR_A_LATENT; i += OR_A_THREADS)
            out[(uint64_t)head * OR_A_LATENT + i] = __float2bfloat16_rn(__uint_as_float(0x7FC00000u));
        return;
    }
    __shared__ float s_scores[OR_A_MAX_ATTENDED];
    __shared__ __align__(16) float s_q[OR_A_LATENT];
    __shared__ uint32_t s_candidates[OR_A_MAX_SELECTED];
    __shared__ __align__(16) float s_red[OR_A_WARPS][OR_A_LATENT];
    __shared__ float s_wmax[OR_A_WARPS];
    __shared__ float s_wsum[OR_A_WARPS];

    const uint32_t union_total = window_rows + selected_count;
    const __nv_bfloat16 *q_head = q + (uint64_t)head * OR_A_LATENT;
    s_q[t] = __bfloat162float(q_head[t]);
    s_q[t + OR_A_THREADS] = __bfloat162float(q_head[t + OR_A_THREADS]);
    for (uint32_t i = t; i < selected_count; i += OR_A_THREADS) s_candidates[i] = selected[i];
    __syncthreads();

    float qv[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v = reinterpret_cast<const float4 *>(s_q)[4u * lane + j];
        qv[4 * j] = v.x; qv[4 * j + 1] = v.y; qv[4 * j + 2] = v.z; qv[4 * j + 3] = v.w;
    }

    // A union slot is live unless it is a selected store entry past the row's position.
    const auto live = [&](uint32_t slot) {
        return slot < union_total && !(slot >= window_rows && s_candidates[slot - window_rows] > position);
    };
    float wmax = -3.402823466e38f;
    for (uint32_t base = warp; base < union_total; base += OR_A_WARPS * OR_A_UNROLL) {
        uint4 raw[OR_A_UNROLL];
        uint32_t scale[OR_A_UNROLL];
#pragma unroll
        for (uint32_t u = 0; u < OR_A_UNROLL; ++u) {
            const uint32_t slot = base + u * OR_A_WARPS;
            if (live(slot))
                or_load16(slot, window_rows, lane, window_codes, window_scales, kv_fp4, kv_scales, s_candidates,
                          raw[u], scale[u]);
        }
#pragma unroll
        for (uint32_t u = 0; u < OR_A_UNROLL; ++u) {
            const uint32_t slot = base + u * OR_A_WARPS;
            if (slot >= union_total) break;
            float score;
            if (!live(slot)) {
                score = -3.402823466e38f;
            } else {
                float k[16];
                or_decode16(slot < window_rows, raw[u], scale[u], k);
                float partial = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) partial = fmaf(qv[i], k[i], partial);
                score = or_warp_sum(partial) * SPARK_M4_MLA_SCORE_SCALE;
            }
            if (lane == 0u) s_scores[slot] = score;
            wmax = score > wmax ? score : wmax;
        }
    }
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();
    float smax = s_wmax[0];
#pragma unroll
    for (uint32_t w = 1; w < OR_A_WARPS; ++w) smax = s_wmax[w] > smax ? s_wmax[w] : smax;

    float lsum = 0.0f;
    for (uint32_t slot = t; slot < union_total; slot += OR_A_THREADS) {
        const float probability = spark_exp(s_scores[slot] - smax);
        s_scores[slot] = __bfloat162float(__float2bfloat16_rn(probability));
        lsum += probability;
    }
    lsum = or_warp_sum(lsum);
    if (lane == 0u) s_wsum[warp] = lsum;
    __syncthreads();
    float ssum = spark_exp(sink[head] - smax);
#pragma unroll
    for (uint32_t w = 0; w < OR_A_WARPS; ++w) ssum += s_wsum[w];
    ssum = ssum > 0.0f ? ssum : 1.0f;

    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (uint32_t base = warp; base < union_total; base += OR_A_WARPS * OR_A_UNROLL) {
        uint4 raw[OR_A_UNROLL];
        uint32_t scale[OR_A_UNROLL];
#pragma unroll
        for (uint32_t u = 0; u < OR_A_UNROLL; ++u) {
            const uint32_t slot = base + u * OR_A_WARPS;
            if (live(slot))
                or_load16(slot, window_rows, lane, window_codes, window_scales, kv_fp4, kv_scales, s_candidates,
                          raw[u], scale[u]);
        }
#pragma unroll
        for (uint32_t u = 0; u < OR_A_UNROLL; ++u) {
            const uint32_t slot = base + u * OR_A_WARPS;
            if (!live(slot)) continue;
            const float prob = s_scores[slot];
            float v[16];
            or_decode16(slot < window_rows, raw[u], scale[u], v);
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = fmaf(prob, v[i], acc[i]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        reinterpret_cast<float4 *>(s_red[warp])[4u * lane + j] =
            make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t i = t + r * OR_A_THREADS;
        float total = s_red[0][i];
#pragma unroll
        for (uint32_t w = 1; w < OR_A_WARPS; ++w) total += s_red[w][i];
        out[(uint64_t)head * OR_A_LATENT + i] = __float2bfloat16_rn(total / ssum);
    }
}

// opt_rows_attn in three kernels for 16 heads a rank, bit-identical to it. opt_rows_attn's block
// (head, row) loads and decodes every slot once per head and pass; here each slot is decoded once
// per four heads (scores) or per 64 channels (values):
//  - opt_rows_attn_scores: every score is opt_rows_attn's 16-channel fma chains and xor butterfly.
//    A warp holds four heads' q and reduces four slots' sixteen partials together: at each
//    butterfly level a lane keeps half its values and trades the other half with its partner, so
//    every add is the butterfly's (own + partner's) and the 16 scores take 16 shuffles, not 80.
//  - opt_rows_attn_softmax: opt_rows_attn's max, bf16 probabilities and sums, once per (row, head).
//  - opt_rows_attn_values: opt_rows_attn's eight warps' value passes over 64 channels a block, the
//    probabilities read from shared memory.
#define OR_A3_HEADS 16u
#define OR_A3_CHUNK 32u
#define OR_A3_UV 8u  // value slots a warp loads at once

// e4m3 * 2^(e - 127) is exact in f32 and so already bf16 when the product is normal: 2^-9 (the
// least e4m3) * 2^(e - 127) >= 2^-126 and 448 * 2^(e - 127) < 2^128. Zero stays zero, and an
// e4m3 NaN gives a NaN either way, which the fma chains take the same.
__device__ __forceinline__ bool or_a3_window_exact(uint32_t e) { return e >= 10u && e <= 246u; }

// Window codes (16 e4m3) times their ue8m0 scale, as or_decode16's window branch.
__device__ __forceinline__ void or_a3_window16(const uint4 raw, uint32_t scale_byte, float k[16]) {
    const float scale = spark_ue8m0_decode((uint8_t)scale_byte);
    or_e4m3x4(raw.x, k);
    or_e4m3x4(raw.y, k + 4);
    or_e4m3x4(raw.z, k + 8);
    or_e4m3x4(raw.w, k + 12);
    if (or_a3_window_exact(scale_byte)) {
#pragma unroll
        for (int i = 0; i < 16; ++i) k[i] *= scale;
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) k[i] = __bfloat162float(__float2bfloat16_rn(k[i] * scale));
    }
}

// spark_fp8_e4m3_decode by the hardware conversion: every e4m3 value is exact in f16, -0 included;
// the NaN codes give a NaN, which every use (a product) turns into the same canonical NaN.
__device__ __forceinline__ float or_a3_e4m3(uint32_t byte) {
    uint32_t h01;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"((uint16_t)(byte & 0xffu)));
    return __half2float(__ushort_as_half((unsigned short)(h01 & 0xffffu)));
}

// Sixteen E2M1 values times their e4m3 scale, as or_decode16's store branch.
__device__ __forceinline__ void or_a3_fp4x16(const uint4 raw, uint32_t scale_byte, float k[16]) {
    const float scale = or_a3_e4m3(scale_byte);
    uint32_t halves[8];
    or_e2m1x8(raw.x, halves);
    or_e2m1x8(raw.y, halves + 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 pair = __half22float2(*reinterpret_cast<const __half2 *>(&halves[i]));
        k[2 * i] = pair.x * scale;
        k[2 * i + 1] = pair.y * scale;
    }
}

// The transpose reduction of 16 partials: on return lane L holds the butterfly sum of partial
// (L >> 1) & 15 (both lanes of a pair hold it).
__device__ __forceinline__ float or_a3_reduce16(float v[16], uint32_t lane) {
#pragma unroll
    for (uint32_t o = 16u, n = 8u; n >= 1u; o >>= 1, n >>= 1) {
        const bool up = (lane & o) != 0u;
#pragma unroll
        for (uint32_t i = 0; i < n; ++i) {
            const float send = up ? v[i] : v[n + i];
            const float keep = up ? v[n + i] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
}

// Scores: block (chunk, row), 8 warps; warp w scores heads 4 (w & 3) .. + 3 over the chunk's slots
// first + 16 (w >> 2) .. + 15, four at a time, into scores[row][head][640] (-FLT_MAX where the
// slot is not live).
template <bool TREE = false>
__device__ __forceinline__ void or_attn_scores_body(
    const __nv_bfloat16 *__restrict__ q_all, const uint8_t *__restrict__ kv_fp4,
    const uint8_t *__restrict__ kv_scales, const uint8_t *__restrict__ ring_codes,
    const uint8_t *__restrict__ ring_scales, const uint32_t *__restrict__ selected_all,
    float *__restrict__ scores_all, const uint32_t p0, const uint32_t ratio, const uint32_t topk,
    const uint32_t selected_stride, const uint32_t ring_rows, const uint64_t *__restrict__ row_tab,
    const uint8_t *__restrict__ tree_codes = nullptr,
    const uint8_t *__restrict__ tree_scales = nullptr,
    const uint32_t *__restrict__ tree_anc = nullptr,
    const uint32_t tree_p0 = 0u) {
    if constexpr (!TREE) {
        OPT_PDL_ENTRY();
    }
    const uint32_t y = blockIdx.y;
    const uint32_t position = or_row_position(row_tab, p0, y);
    ring_codes += or_row_lane(row_tab, y);
    ring_scales += or_row_lane(row_tab, y);
    if (ratio > 0u) {
        kv_fp4 += or_row_lane(row_tab, y);
        kv_scales += or_row_lane(row_tab, y);
    }
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t window_rows = position + 1u < OR_A_WINDOW ? position + 1u : OR_A_WINDOW;
    const uint32_t window_start = position + 1u - window_rows;
    uint32_t selected_count = 0u;
    if (ratio > 0u) {
        const uint32_t n_pos = (position + 1u) / ratio;
        selected_count = n_pos < topk ? n_pos : topk;
    }
    if (selected_count > OR_A_MAX_SELECTED || window_rows + selected_count > OR_A_MAX_ATTENDED) return;
    const uint32_t union_total = window_rows + selected_count;
    const uint32_t first = blockIdx.x * OR_A3_CHUNK;
    if (first >= union_total) return;
    const uint32_t window_slot = window_start % ring_rows;
    const uint8_t *window_codes = ring_codes + (uint64_t)window_slot * OR_A_LATENT;
    const uint8_t *window_scales = ring_scales + (uint64_t)window_slot * OR_A_WSCALES;
    const uint32_t *selected = selected_all + (uint64_t)y * selected_stride;

    __shared__ uint32_t s_cand[OR_A3_CHUNK];
    if (t < OR_A3_CHUNK) {
        const uint32_t slot = first + t;
        s_cand[t] = slot >= window_rows && slot < union_total ? selected[slot - window_rows] : 0u;
    }
    const uint32_t h0 = (warp & 3u) * 4u;
    // Keep q packed as 32 bf16x2 registers instead of 64 f32 registers, freeing 32 regs/thread
    // so the K-slot loads can be software-pipelined with zero stack frame at 2 CTAs/SM.
    uint32_t qv_pk[4][8];
#pragma unroll
    for (uint32_t h = 0; h < 4; ++h) {
        const uint4 *src = reinterpret_cast<const uint4 *>(q_all + ((uint64_t)y * OR_A3_HEADS + h0 + h) * OR_A_LATENT) + 2u * lane;
        const uint4 a = __ldg(src), b = __ldg(src + 1);
        qv_pk[h][0] = a.x; qv_pk[h][1] = a.y; qv_pk[h][2] = a.z; qv_pk[h][3] = a.w;
        qv_pk[h][4] = b.x; qv_pk[h][5] = b.y; qv_pk[h][6] = b.z; qv_pk[h][7] = b.w;
    }
    __syncthreads();
    float *scores = scores_all + (uint64_t)y * OR_A3_HEADS * OR_A_MAX_ATTENDED;
    const uint32_t base = first + (warp >> 2) * 16u;
    const uint32_t plain_window_rows =
        TREE ? (tree_p0 > window_start ? min(window_rows, tree_p0 - window_start) : 0u) : window_rows;
    const uint32_t cand_limit = TREE ? (position + 64u) : position;

    auto fetch_slots = [&](const uint32_t s0, uint4 (&r)[4], uint32_t (&sc)[4], bool (&lv)[4]) {
        if (s0 + 3u < plain_window_rows) {
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const uint32_t slot = s0 + u;
                lv[u] = true;
                r[u] = __ldg(reinterpret_cast<const uint4 *>(window_codes + (uint64_t)slot * OR_A_LATENT) + lane);
                sc[u] = window_scales[(uint64_t)slot * OR_A_WSCALES + (lane >> 1)];
            }
            return;
        }
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
            const uint32_t slot = s0 + u;
            const uint32_t candidate = slot < union_total ? s_cand[slot - first] : 0u;
            lv[u] = slot < union_total && !(slot >= window_rows && candidate > cand_limit);
            r[u] = make_uint4(0u, 0u, 0u, 0u);
            sc[u] = 127u;
            if (lv[u]) {
                if (slot < window_rows) {
                    if constexpr (TREE) {
                        if (slot >= plain_window_rows) {
                            const uint32_t anc = tree_anc[y * 16u + (window_start + slot - tree_p0)];
                            r[u] = __ldg(reinterpret_cast<const uint4 *>(
                                tree_codes + (uint64_t)anc * OR_A_LATENT) + lane);
                            sc[u] = tree_scales[(uint64_t)anc * OR_A_WSCALES + (lane >> 1)];
                        } else {
                            r[u] = __ldg(reinterpret_cast<const uint4 *>(
                                window_codes + (uint64_t)slot * OR_A_LATENT) + lane);
                            sc[u] = window_scales[(uint64_t)slot * OR_A_WSCALES + (lane >> 1)];
                        }
                    } else {
                        r[u] = __ldg(reinterpret_cast<const uint4 *>(
                            window_codes + (uint64_t)slot * OR_A_LATENT) + lane);
                        sc[u] = window_scales[(uint64_t)slot * OR_A_WSCALES + (lane >> 1)];
                    }
                } else {
                    const uint2 packed = __ldg(reinterpret_cast<const uint2 *>(kv_fp4 + (uint64_t)candidate * (OR_A_LATENT / 2u)) + lane);
                    r[u] = make_uint4(packed.x, packed.y, 0u, 0u);
                    sc[u] = kv_scales[(uint64_t)candidate * OR_A_KSCALES + lane];
                }
            }
        }
    };

    uint4 raw_cur[4], raw_nxt[4];
    uint32_t scale_cur[4], scale_nxt[4];
    bool live_cur[4], live_nxt[4];
    if (base < union_total) {
        fetch_slots(base, raw_cur, scale_cur, live_cur);
    }
#pragma unroll 1
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t s0 = base + it * 4u;
        if (s0 >= union_total) break;
        const uint32_t s_next = s0 + 4u;
        if (it + 1u < 4u && s_next < union_total) {
            fetch_slots(s_next, raw_nxt, scale_nxt, live_nxt);
        }
        float v[16];
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
            float k[16];
            if (s0 + u < window_rows) or_a3_window16(raw_cur[u], scale_cur[u], k);
            else or_a3_fp4x16(raw_cur[u], scale_cur[u], k);
#pragma unroll
            for (uint32_t h = 0; h < 4; ++h) {
                float partial = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t pk = qv_pk[h][i];
                    partial = fmaf(__uint_as_float(pk << 16), k[2 * i], partial);
                    partial = fmaf(__uint_as_float(pk & 0xffff0000u), k[2 * i + 1], partial);
                }
                v[u * 4u + h] = partial;
            }
        }
        const float sum = or_a3_reduce16(v, lane);
        const uint32_t j = (lane >> 1) & 15u, u = j >> 2, h = j & 3u;
        const uint32_t slot = s0 + u;
        if ((lane & 1u) == 0u && slot < union_total)
            scores[(h0 + h) * OR_A_MAX_ATTENDED + slot] = live_cur[u] ? sum * SPARK_M4_MLA_SCORE_SCALE : -3.402823466e38f;
#pragma unroll
        for (uint32_t u2 = 0; u2 < 4; ++u2) {
            raw_cur[u2] = raw_nxt[u2];
            scale_cur[u2] = scale_nxt[u2];
            live_cur[u2] = live_nxt[u2];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) opt_rows_attn_scores(
    const __nv_bfloat16 *__restrict__ q_all, const uint8_t *__restrict__ kv_fp4,
    const uint8_t *__restrict__ kv_scales, const uint8_t *__restrict__ ring_codes,
    const uint8_t *__restrict__ ring_scales, const uint32_t *__restrict__ selected_all,
    float *__restrict__ scores_all, const uint32_t p0, const uint32_t ratio, const uint32_t topk,
    const uint32_t selected_stride, const uint32_t ring_rows, const uint64_t *__restrict__ row_tab) {
    or_attn_scores_body<false>(q_all, kv_fp4, kv_scales, ring_codes, ring_scales, selected_all,
                               scores_all, p0, ratio, topk, selected_stride, ring_rows, row_tab);
}

extern "C" __global__ void __launch_bounds__(256, 2) opt_rows_tree_attn_scores(
    const __nv_bfloat16 *__restrict__ q_all, const uint8_t *__restrict__ kv_fp4,
    const uint8_t *__restrict__ kv_scales, const uint8_t *__restrict__ ring_codes,
    const uint8_t *__restrict__ ring_scales, const uint32_t *__restrict__ selected_all,
    float *__restrict__ scores_all, const uint32_t p0, const uint32_t ratio, const uint32_t topk,
    const uint32_t selected_stride, const uint32_t ring_rows, const uint64_t *__restrict__ row_tab,
    const uint8_t *__restrict__ tree_codes, const uint8_t *__restrict__ tree_scales,
    const uint32_t *__restrict__ tree_anc, const uint32_t tree_p0) {
    OPT_PDL_ENTRY();
    or_attn_scores_body<true>(q_all, kv_fp4, kv_scales, ring_codes, ring_scales, selected_all,
                              scores_all, p0, ratio, topk, selected_stride, ring_rows, row_tab,
                              tree_codes, tree_scales, tree_anc, tree_p0);
}

// Softmax: block (head, row). opt_rows_attn's max over the slots, probabilities p = exp(score -
// max) (thread t over slots t, t + 256, ...), stored bf16-rounded as floats at probs[row][slot][head],
// and its sum: exp(sink - max) plus the warps' butterfly sums of the unrounded p, in warp order.
extern "C" __global__ void __launch_bounds__(256) opt_rows_attn_softmax(
    const float *__restrict__ scores_all, const float *__restrict__ sink, float *__restrict__ probs_all,
    float *__restrict__ ssum_all, const uint32_t p0, const uint32_t ratio, const uint32_t topk,
    const uint64_t *__restrict__ row_tab) {
    OPT_PDL_ENTRY();
    constexpr uint32_t SPT = (OR_A_MAX_ATTENDED + 255u) / 256u;
    const uint32_t h = blockIdx.x, y = blockIdx.y;
    const uint32_t position = or_row_position(row_tab, p0, y);
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t window_rows = position + 1u < OR_A_WINDOW ? position + 1u : OR_A_WINDOW;
    uint32_t selected_count = 0u;
    if (ratio > 0u) {
        const uint32_t n_pos = (position + 1u) / ratio;
        selected_count = n_pos < topk ? n_pos : topk;
    }
    if (selected_count > OR_A_MAX_SELECTED || window_rows + selected_count > OR_A_MAX_ATTENDED) return;
    const uint32_t union_total = window_rows + selected_count;
    const float *scores = scores_all + ((uint64_t)y * OR_A3_HEADS + h) * OR_A_MAX_ATTENDED;
    __shared__ float s_max[OR_A_WARPS], s_sum[OR_A_WARPS];
    float sc[SPT];
    float m = -3.402823466e38f;
#pragma unroll
    for (uint32_t k = 0; k < SPT; ++k) {
        const uint32_t slot = t + 256u * k;
        sc[k] = slot < union_total ? __ldcg(scores + slot) : -3.402823466e38f;
        m = sc[k] > m ? sc[k] : m;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, m, o);
        m = other > m ? other : m;
    }
    if (lane == 0u) s_max[warp] = m;
    __syncthreads();
    float smax = s_max[0];
#pragma unroll
    for (uint32_t w = 1; w < OR_A_WARPS; ++w) smax = s_max[w] > smax ? s_max[w] : smax;
    float *probs = probs_all + (uint64_t)y * OR_A_MAX_ATTENDED * OR_A3_HEADS + h;
    float lsum = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < SPT; ++k) {
        const uint32_t slot = t + 256u * k;
        if (slot < union_total) {
            const float probability = spark_exp(sc[k] - smax);
            probs[(uint64_t)slot * OR_A3_HEADS] = __bfloat162float(__float2bfloat16_rn(probability));
            lsum += probability;
        }
    }
    lsum = or_warp_sum(lsum);
    if (lane == 0u) s_sum[warp] = lsum;
    __syncthreads();
    if (t == 0u) {
        float ssum = spark_exp(sink[h] - smax);
#pragma unroll
        for (uint32_t w = 0; w < OR_A_WARPS; ++w) ssum += s_sum[w];
        ssum_all[y * OR_A3_HEADS + h] = ssum > 0.0f ? ssum : 1.0f;
    }
}

// One slot's value accumulation for a lane's two channels c0, c0 + 1 over all sixteen heads.
template <bool WINDOW>
__device__ __forceinline__ void or_a3_value_step(uint32_t raw, uint32_t scale, const float *prob, float acc[OR_A3_HEADS][2]) {
    float v0, v1;
    if constexpr (WINDOW) {
        const float s = spark_ue8m0_decode((uint8_t)scale);
        uint32_t h01;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"((uint16_t)raw));
        const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&h01));
        if (or_a3_window_exact(scale)) {
            v0 = a.x * s;
            v1 = a.y * s;
        } else {
            v0 = __bfloat162float(__float2bfloat16_rn(a.x * s));
            v1 = __bfloat162float(__float2bfloat16_rn(a.y * s));
        }
    } else {
        const float s = or_a3_e4m3(scale);
        uint32_t h01;
        asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %1;\ncvt.rn.f16x2.e2m1x2 %0, b0;\n}" : "=r"(h01) : "r"(raw));
        const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&h01));
        v0 = a.x * s;
        v1 = a.y * s;
    }
    const float4 *p4 = reinterpret_cast<const float4 *>(prob);
#pragma unroll
    for (uint32_t q = 0; q < 4; ++q) {
        const float4 p = p4[q];
        const float pv[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            acc[4 * q + i][0] = fmaf(pv[i], v0, acc[4 * q + i][0]);
            acc[4 * q + i][1] = fmaf(pv[i], v1, acc[4 * q + i][1]);
        }
    }
}

// Values: block (split, row), 8 warps = opt_rows_attn's 8 warps; a lane holds channels
// 64 split + 2 lane, + 1 for all sixteen heads. Warp w accumulates its slots w, w + 8, ... in
// order; the window slots (all live) come first, then the selected ones. When FUSE_ROPE is set,
// also applies inverse RoPE on tail channels and optional in-place MXFP8 rounding in SMEM.
template <bool FUSE_ROPE, bool TREE = false>
__device__ __forceinline__ void or_attn_values_body(
    const uint8_t *__restrict__ kv_fp4, const uint8_t *__restrict__ kv_scales,
    const uint8_t *__restrict__ ring_codes, const uint8_t *__restrict__ ring_scales,
    const uint32_t *__restrict__ selected_all, const float *__restrict__ probs_all,
    const float *__restrict__ ssum_all, __nv_bfloat16 *__restrict__ out_all, const uint32_t p0,
    const uint32_t ratio, const uint32_t topk, const uint32_t selected_stride, const uint32_t ring_rows,
    const uint64_t *__restrict__ row_tab,
    const float *__restrict__ cos_table = nullptr, const float *__restrict__ sin_table = nullptr,
    const uint32_t rope_head_dim = 0u, const uint32_t fp8_round = 0u,
    const uint8_t *__restrict__ tree_codes = nullptr,
    const uint8_t *__restrict__ tree_scales = nullptr,
    const uint32_t *__restrict__ tree_anc = nullptr,
    const uint32_t tree_p0 = 0u) {
    if constexpr (!TREE) {
        OPT_PDL_ENTRY();
    }
    constexpr uint32_t CPB = 64u;
    const uint32_t y = blockIdx.y;
    const uint32_t position = or_row_position(row_tab, p0, y);
    ring_codes += or_row_lane(row_tab, y);
    ring_scales += or_row_lane(row_tab, y);
    if (ratio > 0u) {
        kv_fp4 += or_row_lane(row_tab, y);
        kv_scales += or_row_lane(row_tab, y);
    }
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t window_rows = position + 1u < OR_A_WINDOW ? position + 1u : OR_A_WINDOW;
    const uint32_t window_start = position + 1u - window_rows;
    uint32_t selected_count = 0u;
    if (ratio > 0u) {
        const uint32_t n_pos = (position + 1u) / ratio;
        selected_count = n_pos < topk ? n_pos : topk;
    }
    __nv_bfloat16 *out = out_all + (uint64_t)y * OR_A3_HEADS * OR_A_LATENT;
    const uint32_t cb = blockIdx.x * CPB;
    if (selected_count > OR_A_MAX_SELECTED || window_rows + selected_count > OR_A_MAX_ATTENDED) {
        for (uint32_t i = t; i < OR_A3_HEADS * CPB; i += 256u)
            out[(uint64_t)(i / CPB) * OR_A_LATENT + cb + i % CPB] = __float2bfloat16_rn(__uint_as_float(0x7FC00000u));
        return;
    }
    const uint32_t union_total = window_rows + selected_count;
    const uint32_t window_slot = window_start % ring_rows;
    const uint8_t *window_codes = ring_codes + (uint64_t)window_slot * OR_A_LATENT;
    const uint8_t *window_scales = ring_scales + (uint64_t)window_slot * OR_A_WSCALES;
    const uint32_t *selected = selected_all + (uint64_t)y * selected_stride;

    // The probabilities, then (after the value pass) the warp partials.
    __shared__ __align__(16) float s_buf[OR_A_MAX_ATTENDED * OR_A3_HEADS];
    __shared__ uint32_t s_candidates[OR_A_MAX_SELECTED];
    {
        const float4 *src = reinterpret_cast<const float4 *>(probs_all + (uint64_t)y * OR_A_MAX_ATTENDED * OR_A3_HEADS);
        float4 *dst = reinterpret_cast<float4 *>(s_buf);
        for (uint32_t i = t; i < union_total * (OR_A3_HEADS / 4u); i += 256u) dst[i] = __ldcg(src + i);
        for (uint32_t i = t; i < selected_count; i += 256u) s_candidates[i] = selected[i];
    }
    __syncthreads();

    const uint32_t c0 = cb + lane * 2u;
    float acc[OR_A3_HEADS][2];
#pragma unroll
    for (uint32_t h = 0; h < OR_A3_HEADS; ++h) acc[h][0] = acc[h][1] = 0.0f;

    // Window slots warp, warp + 8, ... < window_rows. Even in TREE mode, all slots before
    // tree_p0 (113..127 of the 128 window slots) are plain ring slots and run the 8x batched loop.
    uint32_t slot = warp;
    const uint32_t plain_window_rows =
        TREE ? (tree_p0 > window_start ? min(window_rows, tree_p0 - window_start) : 0u) : window_rows;
    for (; slot + (OR_A3_UV - 1u) * OR_A_WARPS < plain_window_rows; slot += OR_A3_UV * OR_A_WARPS) {
        uint32_t raw[OR_A3_UV], scale[OR_A3_UV];
#pragma unroll
        for (uint32_t u = 0; u < OR_A3_UV; ++u) {
            const uint32_t s = slot + u * OR_A_WARPS;
            raw[u] = __ldg(reinterpret_cast<const uint16_t *>(window_codes + (uint64_t)s * OR_A_LATENT + c0));
            scale[u] = window_scales[(uint64_t)s * OR_A_WSCALES + c0 / 32u];
        }
#pragma unroll
        for (uint32_t u = 0; u < OR_A3_UV; ++u) or_a3_value_step<true>(raw[u], scale[u], s_buf + (slot + u * OR_A_WARPS) * OR_A3_HEADS, acc);
    }
    for (; slot < window_rows; slot += OR_A_WARPS) {
        const uint32_t cand_pos = window_start + slot;
        uint32_t raw, sc;
        if constexpr (TREE) {
            if (cand_pos >= tree_p0) {
                const uint32_t anc = tree_anc[y * 16u + (cand_pos - tree_p0)];
                raw = __ldg(reinterpret_cast<const uint16_t *>(tree_codes + (uint64_t)anc * OR_A_LATENT + c0));
                sc = tree_scales[(uint64_t)anc * OR_A_WSCALES + c0 / 32u];
            } else {
                raw = __ldg(reinterpret_cast<const uint16_t *>(window_codes + (uint64_t)slot * OR_A_LATENT + c0));
                sc = window_scales[(uint64_t)slot * OR_A_WSCALES + c0 / 32u];
            }
        } else {
            raw = __ldg(reinterpret_cast<const uint16_t *>(window_codes + (uint64_t)slot * OR_A_LATENT + c0));
            sc = window_scales[(uint64_t)slot * OR_A_WSCALES + c0 / 32u];
        }
        or_a3_value_step<true>(raw, sc, s_buf + slot * OR_A3_HEADS, acc);
    }
    // Selected slots: a non-live one (candidate past the position) is skipped, as in opt_rows_attn.
    const uint32_t cand_limit = TREE ? (position + 64u) : position;
    bool all_live = true;
    for (uint32_t s = slot + lane * OR_A_WARPS; s < union_total + 31u * OR_A_WARPS; s += 32u * OR_A_WARPS)
        if (s < union_total && s_candidates[s - window_rows] > cand_limit) all_live = false;
    all_live = __all_sync(0xffffffffu, all_live);
    if (all_live && slot + (OR_A3_UV - 1u) * OR_A_WARPS < union_total) {
        // Software-pipelined: the next group's loads are in flight while this group accumulates.
        uint32_t raw[OR_A3_UV], scale[OR_A3_UV], nraw[OR_A3_UV], nscale[OR_A3_UV];
        const auto load = [&](uint32_t s0, uint32_t (&r)[OR_A3_UV], uint32_t (&sc)[OR_A3_UV]) {
#pragma unroll
            for (uint32_t u = 0; u < OR_A3_UV; ++u) {
                const uint32_t candidate = s_candidates[s0 + u * OR_A_WARPS - window_rows];
                r[u] = __ldg(kv_fp4 + (uint64_t)candidate * (OR_A_LATENT / 2u) + c0 / 2u);
                sc[u] = kv_scales[(uint64_t)candidate * OR_A_KSCALES + c0 / 16u];
            }
        };
        load(slot, nraw, nscale);
        for (; slot + (OR_A3_UV - 1u) * OR_A_WARPS < union_total; slot += OR_A3_UV * OR_A_WARPS) {
#pragma unroll
            for (uint32_t u = 0; u < OR_A3_UV; ++u) { raw[u] = nraw[u]; scale[u] = nscale[u]; }
            const uint32_t next = slot + OR_A3_UV * OR_A_WARPS;
            if (next + (OR_A3_UV - 1u) * OR_A_WARPS < union_total) load(next, nraw, nscale);
#pragma unroll
            for (uint32_t u = 0; u < OR_A3_UV; ++u) or_a3_value_step<false>(raw[u], scale[u], s_buf + (slot + u * OR_A_WARPS) * OR_A3_HEADS, acc);
        }
    }
    for (; slot < union_total; slot += OR_A_WARPS) {
        const uint32_t candidate = s_candidates[slot - window_rows];
        if (candidate > cand_limit) continue;
        const uint32_t raw = __ldg(kv_fp4 + (uint64_t)candidate * (OR_A_LATENT / 2u) + c0 / 2u);
        or_a3_value_step<false>(raw, kv_scales[(uint64_t)candidate * OR_A_KSCALES + c0 / 16u], s_buf + slot * OR_A3_HEADS, acc);
    }

    // The warp partials, summed in warp order per channel, over the sum.
    __syncthreads();
    float (*s_red)[OR_A3_HEADS][CPB] = reinterpret_cast<float (*)[OR_A3_HEADS][CPB]>(s_buf);
#pragma unroll
    for (uint32_t h = 0; h < OR_A3_HEADS; ++h) {
        s_red[warp][h][lane * 2u] = acc[h][0];
        s_red[warp][h][lane * 2u + 1u] = acc[h][1];
    }
    __syncthreads();
    const float *ssum = ssum_all + y * OR_A3_HEADS;
    if constexpr (!FUSE_ROPE) {
        for (uint32_t i = t; i < OR_A3_HEADS * CPB; i += 256u) {
            const uint32_t h = i / CPB, c = i % CPB;
            float total = s_red[0][h][c];
#pragma unroll
            for (uint32_t w = 1; w < OR_A_WARPS; ++w) total += s_red[w][h][c];
            out[(uint64_t)h * OR_A_LATENT + cb + c] = __float2bfloat16_rn(total / __ldcg(ssum + h));
        }
    } else {
        float (*s_out)[CPB] = reinterpret_cast<float (*)[CPB]>(s_buf + OR_A_WARPS * OR_A3_HEADS * CPB);
        for (uint32_t i = t; i < OR_A3_HEADS * CPB; i += 256u) {
            const uint32_t h = i / CPB, c = i % CPB;
            float total = s_red[0][h][c];
#pragma unroll
            for (uint32_t w = 1; w < OR_A_WARPS; ++w) total += s_red[w][h][c];
            s_out[h][c] = or_bf16_round(total / __ldcg(ssum + h));
        }
        __syncthreads();
        const uint32_t tail = OR_A_LATENT - rope_head_dim;
        if (rope_head_dim > 0u && cb + CPB > tail) {
            const uint32_t pairs = rope_head_dim >> 1u;
            const float *cos = cos_table + (uint64_t)position * pairs;
            const float *sin = sin_table + (uint64_t)position * pairs;
            const float sign = -1.0f;
            for (uint32_t i = t; i < OR_A3_HEADS * (CPB / 2u); i += 256u) {
                const uint32_t h = i / (CPB / 2u);
                const uint32_t c2 = (i % (CPB / 2u)) * 2u;
                const uint32_t gc = cb + c2;
                if (gc >= tail && gc < OR_A_LATENT) {
                    const uint32_t pair = (gc - tail) >> 1u;
                    const float a = s_out[h][c2];
                    const float b = s_out[h][c2 + 1u];
                    const float cv = __ldg(cos + pair), sv = __ldg(sin + pair);
                    const float first = __fadd_rn(__fmul_rn(a, cv), -__fmul_rn(sign, __fmul_rn(b, sv)));
                    const float second = __fadd_rn(__fmul_rn(sign, __fmul_rn(a, sv)), __fmul_rn(b, cv));
                    s_out[h][c2] = or_bf16_round(first);
                    s_out[h][c2 + 1u] = or_bf16_round(second);
                }
            }
            __syncthreads();
        }
        if (fp8_round != 0u) {
            constexpr uint32_t BLKS_PER_HEAD = CPB / SPARK_M4_QUANT_BLOCK;
            for (uint32_t m = warp; m < OR_A3_HEADS * BLKS_PER_HEAD; m += OR_A_WARPS) {
                const uint32_t h = m / BLKS_PER_HEAD;
                const uint32_t blk_c = (m % BLKS_PER_HEAD) * SPARK_M4_QUANT_BLOCK;
                const float value = s_out[h][blk_c + lane];
                float amax = value < 0.0f ? -value : value;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, offset);
                    amax = other > amax ? other : amax;
                }
                const float scale = spark_ue8m0_decode(spark_act_quant_scale_code(amax));
                float scaled = __fdiv_rn(value, scale);
                scaled = scaled > SPARK_M4_ACT_E4M3_MAX ? SPARK_M4_ACT_E4M3_MAX : scaled;
                scaled = scaled < -SPARK_M4_ACT_E4M3_MAX ? -SPARK_M4_ACT_E4M3_MAX : scaled;
                out[(uint64_t)h * OR_A_LATENT + cb + blk_c + lane] =
                    __float2bfloat16_rn(__fmul_rn(spark_fp8_e4m3_decode(spark_fp8_e4m3_encode(scaled)), scale));
            }
        } else {
            for (uint32_t i = t; i < OR_A3_HEADS * CPB; i += 256u) {
                const uint32_t h = i / CPB, c = i % CPB;
                out[(uint64_t)h * OR_A_LATENT + cb + c] = __float2bfloat16_rn(s_out[h][c]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_attn_values(
    const uint8_t *__restrict__ kv_fp4, const uint8_t *__restrict__ kv_scales,
    const uint8_t *__restrict__ ring_codes, const uint8_t *__restrict__ ring_scales,
    const uint32_t *__restrict__ selected_all, const float *__restrict__ probs_all,
    const float *__restrict__ ssum_all, __nv_bfloat16 *__restrict__ out_all, const uint32_t p0,
    const uint32_t ratio, const uint32_t topk, const uint32_t selected_stride, const uint32_t ring_rows,
    const uint64_t *__restrict__ row_tab) {
    or_attn_values_body<false>(kv_fp4, kv_scales, ring_codes, ring_scales, selected_all, probs_all,
                               ssum_all, out_all, p0, ratio, topk, selected_stride, ring_rows,
                               row_tab);
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_attn_values_rope(
    const uint8_t *__restrict__ kv_fp4, const uint8_t *__restrict__ kv_scales,
    const uint8_t *__restrict__ ring_codes, const uint8_t *__restrict__ ring_scales,
    const uint32_t *__restrict__ selected_all, const float *__restrict__ probs_all,
    const float *__restrict__ ssum_all, __nv_bfloat16 *__restrict__ out_all, const uint32_t p0,
    const uint32_t ratio, const uint32_t topk, const uint32_t selected_stride, const uint32_t ring_rows,
    const uint64_t *__restrict__ row_tab, const float *__restrict__ cos_table,
    const float *__restrict__ sin_table, const uint32_t rope_head_dim, const uint32_t fp8_round) {
    or_attn_values_body<true>(kv_fp4, kv_scales, ring_codes, ring_scales, selected_all, probs_all,
                              ssum_all, out_all, p0, ratio, topk, selected_stride, ring_rows,
                              row_tab, cos_table, sin_table, rope_head_dim, fp8_round);
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_attn_values(
    const uint8_t *__restrict__ kv_fp4, const uint8_t *__restrict__ kv_scales,
    const uint8_t *__restrict__ ring_codes, const uint8_t *__restrict__ ring_scales,
    const uint32_t *__restrict__ selected_all, const float *__restrict__ probs_all,
    const float *__restrict__ ssum_all, __nv_bfloat16 *__restrict__ out_all, const uint32_t p0,
    const uint32_t ratio, const uint32_t topk, const uint32_t selected_stride, const uint32_t ring_rows,
    const uint64_t *__restrict__ row_tab,
    const uint8_t *__restrict__ tree_codes, const uint8_t *__restrict__ tree_scales,
    const uint32_t *__restrict__ tree_anc, const uint32_t tree_p0) {
    OPT_PDL_ENTRY();
    or_attn_values_body<false, true>(kv_fp4, kv_scales, ring_codes, ring_scales, selected_all,
                                     probs_all, ssum_all, out_all, p0, ratio, topk, selected_stride,
                                     ring_rows, row_tab, nullptr, nullptr, 0u, 0u, tree_codes,
                                     tree_scales, tree_anc, tree_p0);
}

extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_attn_values_rope(
    const uint8_t *__restrict__ kv_fp4, const uint8_t *__restrict__ kv_scales,
    const uint8_t *__restrict__ ring_codes, const uint8_t *__restrict__ ring_scales,
    const uint32_t *__restrict__ selected_all, const float *__restrict__ probs_all,
    const float *__restrict__ ssum_all, __nv_bfloat16 *__restrict__ out_all, const uint32_t p0,
    const uint32_t ratio, const uint32_t topk, const uint32_t selected_stride, const uint32_t ring_rows,
    const uint64_t *__restrict__ row_tab, const float *__restrict__ cos_table,
    const float *__restrict__ sin_table, const uint32_t rope_head_dim, const uint32_t fp8_round,
    const uint8_t *__restrict__ tree_codes, const uint8_t *__restrict__ tree_scales,
    const uint32_t *__restrict__ tree_anc, const uint32_t tree_p0) {
    OPT_PDL_ENTRY();
    or_attn_values_body<true, true>(kv_fp4, kv_scales, ring_codes, ring_scales, selected_all,
                                    probs_all, ssum_all, out_all, p0, ratio, topk, selected_stride,
                                    ring_rows, row_tab, cos_table, sin_table, rope_head_dim,
                                    fp8_round, tree_codes, tree_scales, tree_anc, tree_p0);
}

// Commits the accepted win_len KV vectors ([0..win_len]) from per-layer tree scratch to the
// canonical kv_ring across all n_layers simultaneously. Grid (win_len, n_layers), block 256.
extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_commit_kv(
    const uint8_t *__restrict__ tree_codes,
    const uint8_t *__restrict__ tree_scales,
    uint8_t *__restrict__ ring_codes_0,
    uint8_t *__restrict__ ring_scales_0,
    const uint32_t *__restrict__ win_orig,
    const uint32_t *__restrict__ win_compact,
    const uint32_t split_layer,
    const uint32_t p0,
    const uint32_t ring_rows,
    const uint32_t head_width,
    const uint64_t layer_ring_stride) {
    OPT_PDL_ENTRY();
    const uint32_t i = blockIdx.x;
    const uint32_t layer = blockIdx.y;
    const uint32_t node = (layer <= split_layer) ? win_orig[i] : win_compact[i];
    const uint32_t dst_slot = (p0 + i) % ring_rows;
    const uint32_t blocks = head_width >> 5u;
    const uint64_t src_base = (uint64_t)(layer * 16u + node) * head_width;
    const uint64_t src_sbase = (uint64_t)(layer * 16u + node) * blocks;
    const uint64_t layer_off = (uint64_t)layer * layer_ring_stride;
    const uint32_t t = threadIdx.x;
    for (uint32_t idx = t; idx < head_width; idx += 256u) {
        ring_codes_0[layer_off + (uint64_t)dst_slot * head_width + idx] = tree_codes[src_base + idx];
    }
    if (t < blocks) {
        ring_scales_0[layer_off + (uint64_t)dst_slot * blocks + t] = tree_scales[src_sbase + t];
    }
}

// Compacts winning rows [win_nodes[0..win_len]] of an f32 tensor or ring (e.g. draft.taps in place
// sequentially with dst_is_ring=0, or seam_ring wkv/wgate with dst_is_ring=1). Grid (n_groups),
// block 256 so sequential i = 0..win_len-1 stays race-free for in-place monotonic win_nodes[i] >= i.
extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_commit_rows(
    const float *__restrict__ src,
    float *__restrict__ dst,
    const uint32_t *__restrict__ win_nodes,
    const uint32_t win_len,
    const uint32_t row_floats,
    const uint64_t src_grp_stride,
    const uint64_t dst_grp_stride,
    const uint32_t p0,
    const uint32_t dst_ring_rows,
    const uint32_t dst_is_ring) {
    OPT_PDL_ENTRY();
    const uint32_t grp = blockIdx.x;
    const float *sg = src + (uint64_t)grp * src_grp_stride;
    float *dg = dst + (uint64_t)grp * dst_grp_stride;
    const uint32_t t = threadIdx.x;
    for (uint32_t i = 0; i < win_len; ++i) {
        const uint32_t src_r = win_nodes[i];
        const uint32_t dst_r = dst_is_ring != 0u ? ((p0 + i) % dst_ring_rows) : i;
        if (src != dst || src_r != dst_r) {
            const uint64_t sb = (uint64_t)src_r * row_floats;
            const uint64_t db = (uint64_t)dst_r * row_floats;
            for (uint32_t c = t; c < row_floats; c += 256u) {
                dg[db + c] = sg[sb + c];
            }
        }
        __syncthreads();
    }
}

// Batch-score the per-row D1 tree extra ancestor index keys [base_comp .. reach(row)) for all
// `n` tree rows in one launch: grid (n), block 256. Bit-identical arithmetic and rounding to
// opt_select_scores. `extra_slots` has shape [n][16] holding key slot indices in `keys`.
extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_idx_extra(
    const float *__restrict__ q_index,
    const float *__restrict__ keys,
    const float *__restrict__ weights,
    float *__restrict__ scores,
    const uint64_t *__restrict__ row_tab,
    const uint32_t *__restrict__ extra_slots,
    const uint32_t ratio,
    const uint32_t base_comp,
    const uint32_t score_stride,
    const uint32_t heads,
    const uint32_t head_dim) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    const uint32_t position = static_cast<uint32_t>(row_tab[2u * row + 1u]);
    const uint32_t reach = (position + 1u) / ratio;
    if (reach <= base_comp) return;
    const uint32_t raw_extra = reach - base_comp;
    const uint32_t n_extra = raw_extra < 16u ? raw_extra : 16u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t h_end = heads < 128u ? heads : 128u;
    __shared__ float s_c[128];
    const float *q_row = q_index + (uint64_t)row * heads * head_dim;
    const float *w_row = weights + (uint64_t)row * heads;
    float *out_row = scores + (uint64_t)row * score_stride;
    const uint32_t *row_slots = extra_slots + (uint64_t)row * 16u;
    for (uint32_t k = 0u; k < n_extra; ++k) {
        const uint32_t slot = row_slots[k];
        const float *key = keys + (uint64_t)slot * head_dim;
        for (uint32_t head = warp; head < h_end; head += 8u) {
            const float *q = q_row + (uint64_t)head * head_dim;
            float acc = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                acc = fmaf(q[d], key[d], acc);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, o);
            }
            if (lane == 0u) {
                const float raw = or_bf16_round(acc);
                s_c[head] = raw > 0.0f ? or_bf16_round(__fmul_rn(raw, w_row[head])) : 0.0f;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float sum = 0.0f;
            for (uint32_t head = 0u; head < h_end; ++head) {
                sum = __fadd_rn(sum, s_c[head]);
            }
            out_row[base_comp + k] = or_bf16_round(sum);
        }
        __syncthreads();
    }
}

// Remap selected expanded store rows in `selected_all[row]` for temporary D1 tree ancestor
// groups `[base_comp .. reach(row))` onto their isolated tree group slots `remap_slots`.
// Grid (n), block 256; `remap_slots` has shape [n][16].
extern "C" __global__ void __launch_bounds__(256) opt_rows_tree_remap_selected(
    uint32_t *__restrict__ selected_all,
    const uint32_t selected_stride,
    const uint64_t *__restrict__ row_tab,
    const uint32_t ratio,
    const uint32_t base_comp,
    const uint32_t *__restrict__ remap_slots,
    const uint32_t count) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    const uint32_t position = static_cast<uint32_t>(row_tab[2u * row + 1u]);
    const uint32_t reach = (position + 1u) / ratio;
    if (reach <= base_comp) return;
    const uint32_t raw_extra = reach - base_comp;
    const uint32_t n_extra = raw_extra < 16u ? raw_extra : 16u;
    const uint32_t *row_remap = remap_slots + (uint64_t)row * 16u;
    uint32_t *sel = selected_all + (uint64_t)row * selected_stride;
    for (uint32_t i = threadIdx.x; i < count; i += 256u) {
        const uint32_t v = sel[i];
        if (v == 0xffffffffu) continue;
        const uint32_t g = v / ratio;
        if (g >= base_comp && (g - base_comp) < n_extra) {
            sel[i] = row_remap[g - base_comp] * ratio + (v - g * ratio);
        }
    }
}

// D3 Funnel verification: score candidate (parent_row, global_tok_id) edges against the residual
// collapsed over hc, normed by head_norm, dotted with the owner rank's head_weight row. Non-owner
// ranks write (0, 0) so all ranks sum identically over the exchange. Grid (n_edges), block 256.
extern "C" __global__ void __launch_bounds__(256) opt_rows_funnel_scores(
    const float *__restrict__ stream,
    const __nv_bfloat16 *__restrict__ head_norm,
    const __nv_bfloat16 *__restrict__ head_weight,
    const uint32_t *__restrict__ edges,      // [n_edges][2]: {parent_row, global_tok_id}
    const uint32_t vocab_per_rank,
    const uint32_t rank,
    const uint32_t hc,
    const float eps,
    float *__restrict__ out_scores) {        // [n_edges][2]: {logit, cosine}
    OPT_PDL_ENTRY();
    const uint32_t e = blockIdx.x;
    const uint32_t parent = edges[2u * e];
    const uint32_t tok = edges[2u * e + 1u];
    const uint32_t owner = tok / vocab_per_rank;
    const uint32_t t = threadIdx.x;
    if (owner != rank) {
        if (t == 0u) {
            out_scores[2u * e] = 0.0f;
            out_scores[2u * e + 1u] = 0.0f;
        }
        return;
    }
    __shared__ float s_x[OR_ROWS_HIDDEN];
    __shared__ float s_part[8];
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const float *base = stream + (uint64_t)parent * hc * OR_ROWS_HIDDEN;
    const float inv_hc = 1.0f / (float)hc;
    float ssq = 0.0f;
    for (uint32_t c = t; c < OR_ROWS_HIDDEN; c += 256u) {
        float x = 0.0f;
        for (uint32_t h = 0; h < hc; ++h) x += base[(uint64_t)h * OR_ROWS_HIDDEN + c];
        x *= inv_hc;
        s_x[c] = x;
        ssq = fmaf(x, x, ssq);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
    if (lane == 0u) s_part[warp] = ssq;
    __syncthreads();
    if (t == 0u) {
        float tot = s_part[0];
        for (uint32_t w = 1; w < 8u; ++w) tot += s_part[w];
        s_part[0] = rsqrtf(tot / (float)OR_ROWS_HIDDEN + eps);
    }
    __syncthreads();
    const float inv_rms = s_part[0];
    const uint32_t local_tok = tok - owner * vocab_per_rank;
    const __nv_bfloat16 *w = head_weight + (uint64_t)local_tok * OR_ROWS_HIDDEN;
    float dot = 0.0f, x2 = 0.0f, w2 = 0.0f;
    for (uint32_t c = t; c < OR_ROWS_HIDDEN; c += 256u) {
        const float nx = s_x[c] * inv_rms * __bfloat162float(head_norm[c]);
        const float wv = __bfloat162float(w[c]);
        dot = fmaf(nx, wv, dot);
        x2 = fmaf(nx, nx, x2);
        w2 = fmaf(wv, wv, w2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, o);
        x2 += __shfl_xor_sync(0xffffffffu, x2, o);
        w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    }
    __shared__ float s_dot[8], s_x2[8], s_w2[8];
    if (lane == 0u) {
        s_dot[warp] = dot;
        s_x2[warp] = x2;
        s_w2[warp] = w2;
    }
    __syncthreads();
    if (t == 0u) {
        float d = 0.0f, xx = 0.0f, ww = 0.0f;
        for (uint32_t w_i = 0; w_i < 8u; ++w_i) {
            d += s_dot[w_i];
            xx += s_x2[w_i];
            ww += s_w2[w_i];
        }
        out_scores[2u * e] = d;
        out_scores[2u * e + 1u] = d * rsqrtf(fmaxf(xx * ww, 1e-12f));
    }
}

// Compact live verified/tree rows [kept_map[0..keep_n]] in place across all active layer buffers
// synchronously after D3 funnel truncation. Grid 48, block 256; each CTA owns a disjoint column
// range and walks i = 0..keep_n sequentially so in-place compaction (kept_map[i] >= i) has zero
// cross-CTA hazards.
extern "C" __global__ void __launch_bounds__(256) opt_rows_funnel_compact(
    float *__restrict__ stream,
    float *__restrict__ ffn_mix,
    uint16_t *__restrict__ moe_reduced,
    uint16_t *__restrict__ sum_gather,
    uint32_t *__restrict__ selected,
    uint32_t *__restrict__ masks,
    const uint32_t *__restrict__ kept_map,
    const uint32_t keep_n,
    const uint32_t old_n,
    const uint32_t hc,
    const uint32_t dim,
    const uint32_t mix_rows,
    const uint32_t world,
    const uint32_t selected_stride,
    const uint32_t mask_words) {
    OPT_PDL_ENTRY();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint64_t stream_row = (uint64_t)hc * dim;
    for (uint32_t i = 0; i < keep_n; ++i) {
        const uint32_t src_r = kept_map[i];
        if (src_r != i) {
            for (uint32_t c = tid; c < stream_row; c += stride) {
                stream[(uint64_t)i * stream_row + c] = stream[(uint64_t)src_r * stream_row + c];
            }
            for (uint32_t c = tid; c < mix_rows; c += stride) {
                ffn_mix[(uint64_t)i * mix_rows + c] = ffn_mix[(uint64_t)src_r * mix_rows + c];
            }
            for (uint32_t c = tid; c < dim; c += stride) {
                moe_reduced[(uint64_t)i * dim + c] = moe_reduced[(uint64_t)src_r * dim + c];
            }
            for (uint32_t c = tid; c < selected_stride; c += stride) {
                selected[(uint64_t)i * selected_stride + c] =
                    selected[(uint64_t)src_r * selected_stride + c];
            }
            if (masks != nullptr && mask_words > 0u) {
                for (uint32_t c = tid; c < mask_words; c += stride) {
                    masks[(uint64_t)i * mask_words + c] = masks[(uint64_t)src_r * mask_words + c];
                }
            }
        }
    }
    if (sum_gather != nullptr && world > 0u) {
        for (uint32_t r = 0; r < world; ++r) {
            const uint16_t *sg = sum_gather + (uint64_t)r * old_n * dim;
            uint16_t *dg = sum_gather + (uint64_t)r * keep_n * dim;
            for (uint32_t i = 0; i < keep_n; ++i) {
                const uint32_t src_r = kept_map[i];
                for (uint32_t c = tid; c < dim; c += stride) {
                    dg[(uint64_t)i * dim + c] = sg[(uint64_t)src_r * dim + c];
                }
            }
        }
    }
}

// rope_rotate_rows_bf16 with sin_sign = -1 for head row (y, head) at position p0 + y (or the row
// table's), in place. With fp8_round set, the head row then takes the reference's in-place
// act_quant before wo_a (model.py:786-787: o viewed per group, 32-value blocks, ue8m0 scales,
// E4M3 codes, written back as their BF16 values), which a head's blocks never cross. One warp a
// head row: the launch is (heads, rows) blocks of 32 threads.
extern "C" __global__ void opt_rows_inv_rope(
    __nv_bfloat16 *__restrict__ rows_all,      // [rows][heads][head_width]
    const float *__restrict__ cos_table,       // [max_positions][pairs]
    const float *__restrict__ sin_table,
    const uint32_t head_width,
    const uint32_t rope_head_dim,
    const uint32_t p0,
    const uint64_t *__restrict__ row_tab,
    const uint32_t fp8_round) {
    OPT_PDL_ENTRY();
    const uint32_t head = blockIdx.x;
    const uint32_t heads = gridDim.x;
    const uint32_t y = blockIdx.y;
    const uint32_t pairs = rope_head_dim / 2u;
    const uint32_t tail = head_width - rope_head_dim;
    const uint32_t position = or_row_position(row_tab, p0, y);
    __nv_bfloat16 *row = rows_all + ((uint64_t)y * heads + head) * head_width;
    const float *cos = cos_table + (uint64_t)position * pairs;
    const float *sin = sin_table + (uint64_t)position * pairs;
    const float sign = -1.0f;
    for (uint32_t pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
        const float a = __bfloat162float(row[tail + 2u * pair]);
        const float b = __bfloat162float(row[tail + 2u * pair + 1u]);
        const float first = __fadd_rn(__fmul_rn(a, cos[pair]),
                                       -__fmul_rn(sign, __fmul_rn(b, sin[pair])));
        const float second = __fadd_rn(__fmul_rn(sign, __fmul_rn(a, sin[pair])),
                                        __fmul_rn(b, cos[pair]));
        row[tail + 2u * pair] = __float2bfloat16_rn(first);
        row[tail + 2u * pair + 1u] = __float2bfloat16_rn(second);
    }
    if (fp8_round == 0u) return;
    __syncwarp();
    const uint32_t lane = threadIdx.x;
    for (uint32_t base = 0u; base < head_width; base += SPARK_M4_QUANT_BLOCK) {
        const float value = __bfloat162float(row[base + lane]);
        float amax = value < 0.0f ? -value : value;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, offset);
            amax = other > amax ? other : amax;
        }
        const float scale = spark_ue8m0_decode(spark_act_quant_scale_code(amax));
        float scaled = __fdiv_rn(value, scale);
        scaled = scaled > SPARK_M4_ACT_E4M3_MAX ? SPARK_M4_ACT_E4M3_MAX : scaled;
        scaled = scaled < -SPARK_M4_ACT_E4M3_MAX ? -SPARK_M4_ACT_E4M3_MAX : scaled;
        row[base + lane] =
            __float2bfloat16_rn(__fmul_rn(spark_fp8_e4m3_decode(spark_fp8_e4m3_encode(scaled)), scale));
    }
}

// ---------------------------------------------------------------------------------------------
// LM head per row (opt_lm_head arithmetic): block (chunk, y) scores 1024 entries of row y.
// ---------------------------------------------------------------------------------------------
#define OR_LM_HIDDEN OR_ROWS_HIDDEN
#define OR_LM_THREADS 512u
#define OR_LM_WARPS (OR_LM_THREADS / 32u)
#define OR_LM_CHUNK 1024u
// A warp reads a weight row 32 uint4 (256 bf16 values) a step, so the steps a row takes are its
// width over 256 - 20 for the released 5,120 and 16 for the second shape's 4,096. A literal step
// count reads past the row on any narrower shape, and past the tensor on its last row.
#define OR_LM_STEPS (OR_LM_HIDDEN / 256u)
static_assert(OR_LM_HIDDEN % 256u == 0u, "the head's row width is a whole number of warp steps");


// The mixed-precision FMA takes the bf16 operands as they are: their product is exact in f32, so
// each step rounds exactly as fmaf on the widened values does (opt_lm_head's), without the widening.


// Block (g, c) scores chunk c's 1024 entries for the OR_LM_ROWS rows g * OR_LM_ROWS ..: every warp
// row is loaded once and dotted against each row's hidden (staged in shared memory, 10 KB a row), so
// the per-row value is opt_lm_head's (same FMA order per row). Lane y keeps row y's running best
// (every lane holds the warp's sum after the shuffle), so the rows cost two registers, not two each.
// Four rows a block keeps the weight reads of the row groups close together in L2 and the staged rows
// within the static shared limit; the groups' blocks read each weight row from L2 after the first.
//
// Sampling: with inv_t == 0 the block maxima are the raw logits' (greedy, unchanged). Otherwise the
// score of entry v on row y is logit * inv_t + G(seed, pos0 + y, id_base + v) (opt_sample_sm121.cuh),
// so the maxima's argmax is a sample of softmax(logits / T) at the position row y produces. With
// logits_out non-null every raw logit is also written ([rows][vocab]) for opt_rows_topc.
#define OR_LM_ROWS 4u
#if defined(SPARK_INSTANCE_OPT_ROWS_LM_HEAD_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_LM_THREADS) opt_rows_lm_head(
    const __nv_bfloat16 *__restrict__ hidden_all,    // [rows][5120]
    const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ block_max_all,               // [rows][chunks]
    uint32_t *__restrict__ block_argmax_all,         // [rows][chunks]
    const uint32_t vocab,
    const uint32_t rows,
    float *__restrict__ logits_out,                  // [rows][vocab] or null
    const float inv_t,
    const uint64_t seed,
    const uint32_t pos0,
    const uint32_t id_base,
    const uint32_t *__restrict__ row_params) {     // [rows][4] or null (see below)
    OPT_PDL_ENTRY();
    __shared__ float s_best[OR_LM_ROWS][OR_LM_WARPS];
    __shared__ uint32_t s_best_i[OR_LM_ROWS][OR_LM_WARPS];
    // Each row's noise: (inv_t, seed, position). Without row_params every row takes the scalar
    // arguments at position pos0 + y; with them (rows of different requests) row y reads
    // {inv_t bits, position, seed low, seed high} from row_params[4y..].
    __shared__ float s_inv_t[OR_LM_ROWS];
    __shared__ uint64_t s_seed[OR_LM_ROWS];
    __shared__ uint32_t s_pos[OR_LM_ROWS];
    __shared__ __align__(16) uint4 s_h[OR_LM_ROWS * (OR_LM_HIDDEN / 8u)];
    const uint32_t row0 = blockIdx.x * OR_LM_ROWS;
    const uint32_t chunk = blockIdx.y;
    const uint32_t chunks = gridDim.y;
    const uint32_t live = rows - row0 < OR_LM_ROWS ? rows - row0 : OR_LM_ROWS;
    if (threadIdx.x < OR_LM_ROWS) {
        const uint32_t y = threadIdx.x;
        if (row_params != nullptr && y < live) {
            const uint32_t *p = row_params + 4u * (row0 + y);
            s_inv_t[y] = __uint_as_float(p[0]);
            s_pos[y] = p[1];
            s_seed[y] = (uint64_t)p[2] | ((uint64_t)p[3] << 32);
        } else {
            s_inv_t[y] = inv_t;
            s_pos[y] = pos0 + row0 + y;
            s_seed[y] = seed;
        }
    }
    const uint32_t per = OR_LM_HIDDEN / 8u;
    const uint4 *hidden4 = reinterpret_cast<const uint4 *>(hidden_all) + (uint64_t)row0 * per;
    for (uint32_t i = threadIdx.x; i < live * per; i += OR_LM_THREADS) s_h[i] = __ldg(hidden4 + i);
    __syncthreads();
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t base = chunk * OR_LM_CHUNK;
    float best = -3.402823466e38f;
    uint32_t best_i = 0xffffffffu;
    for (uint32_t r = warp; r < OR_LM_CHUNK; r += OR_LM_WARPS) {
        const uint32_t entry = base + r;
        if (entry >= vocab) break;
        const uint4 *row = reinterpret_cast<const uint4 *>(w + (uint64_t)entry * OR_LM_HIDDEN);
        uint4 wv[OR_LM_STEPS];
#pragma unroll
        for (uint32_t i = 0; i < OR_LM_STEPS; ++i) wv[i] = or_ldw(row + lane + 32u * i);
#pragma unroll
        for (uint32_t y = 0; y < OR_LM_ROWS; ++y) {
            if (y < live) {
                const uint4 *h = s_h + y * per;
                float acc = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < OR_LM_STEPS; ++i) acc = or_dot8(wv[i], h[lane + 32u * i], acc);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (logits_out != nullptr && lane == 0u) logits_out[(uint64_t)(row0 + y) * vocab + entry] = acc;
                if (lane == y) {
                    const float row_inv_t = s_inv_t[y];
                    const float score = row_inv_t == 0.0f
                        ? acc
                        : fmaf(acc, row_inv_t, opt_sample_gumbel(s_seed[y], s_pos[y], id_base + entry));
                    if (best_i == 0xffffffffu || score > best) { best = score; best_i = entry; }
                }
            }
        }
    }
    if (lane < OR_LM_ROWS) { s_best[lane][warp] = best; s_best_i[lane][warp] = best_i; }
    __syncthreads();
    if (t < live) {
        const uint32_t y = t;
        float v = s_best[y][0];
        uint32_t idx = s_best_i[y][0];
        for (uint32_t k = 1; k < OR_LM_WARPS; ++k) {
            const uint32_t oi = s_best_i[y][k];
            if (oi == 0xffffffffu) continue;
            if (idx == 0xffffffffu || s_best[y][k] > v || (s_best[y][k] == v && oi < idx)) { v = s_best[y][k]; idx = oi; }
        }
        block_max_all[(uint64_t)(row0 + y) * chunks + chunk] = v;
        block_argmax_all[(uint64_t)(row0 + y) * chunks + chunk] = idx == 0xffffffffu ? 0u : idx;
    }
}
#endif

// Per row: fold the chunk maxima (lower chunk wins ties, as the host fold does: strictly greater
// replaces) into one (value, local index) pair. Grid rows, 32 threads.
extern "C" __global__ void opt_rows_argmax_fold(
    const float *__restrict__ block_max_all,
    const uint32_t *__restrict__ block_argmax_all,
    const uint32_t chunks,
    float *__restrict__ out_value,      // [rows]
    uint32_t *__restrict__ out_index) { // [rows]
    OPT_PDL_ENTRY();
    if (threadIdx.x != 0u) return;
    const uint32_t y = blockIdx.x;
    float best = 0.0f;
    uint32_t index = 0u;
    bool have = false;
    for (uint32_t c = 0; c < chunks; ++c) {
        const float v = block_max_all[(uint64_t)y * chunks + c];
        if (!have || v > best) { best = v; index = block_argmax_all[(uint64_t)y * chunks + c]; have = true; }
    }
    out_value[y] = best;
    out_index[y] = index;
}

// The cross-rank argmax over the exchanged folds: gather is [world][values rows | indices rows]
// (each rank's opt_rows_argmax_fold output, rank-major). Row r's winner is the first rank holding
// the greatest value (strictly greater replaces, as the host gather does), its index offset by
// rank * vocab. ids_out[r] = global index, values_out[r] (when given) = value. One thread per row.
extern "C" __global__ void opt_rows_argmax_pick(
    const uint32_t *__restrict__ gather,
    const uint32_t rows,
    const uint32_t world,
    const uint32_t vocab,
    uint32_t *__restrict__ ids_out,
    float *__restrict__ values_out) {
    OPT_PDL_ENTRY();
    const uint32_t r = threadIdx.x;
    if (r >= rows) return;
    float best = 0.0f;
    uint32_t index = 0u;
    bool have = false;
    for (uint32_t k = 0; k < world; ++k) {
        const float v = __uint_as_float(gather[(uint64_t)k * 2u * rows + r]);
        if (!have || v > best) {
            best = v;
            index = gather[(uint64_t)k * 2u * rows + rows + r] + k * vocab;
            have = true;
        }
    }
    ids_out[r] = index;
    if (values_out != nullptr) values_out[r] = best;
}

// ---------------------------------------------------------------------------------------------
// The arg-max head behind a screen
// ---------------------------------------------------------------------------------------------
// The verify head behind a screen (crates/sparkflash-forward/src/tp4_forward/rows.rs,
// head_rows_multi_c). A greedy step wants only the arg-max of the rank's 32,320 logits per row (a
// temperature-sampled one the arg-max of its noised scores: see "Sampled rows" below), but
// opt_rows_lm_head reads the whole bf16 head (331 MB a rank) to get it. Here an int8 copy of the head
// (half the bytes) goes through the integer tensor cores and bounds every logit from both sides; the
// few entries whose upper bound reaches the best lower bound are then scored by opt_rows_lm_head's
// own arithmetic. The arg-max and its value are that kernel's bits: nothing the screen computes
// reaches the output except the decision of which entries need not be scored.
//
//   opt_head_screen_build  once: the head slice as int8 codes in 128-entry tiles, and per entry its
//                          scale and the two error coefficients (grid entries rounded up to 128).
//   opt_head_screen_rows   a step's hidden rows as two int8 digits each, with the row's scale, its
//                          norm and the norm of what the digits drop (grid rows).
//   opt_head_screen_mma    every (row, entry) proxy logit as an exact integer dot product on
//                          mma.sync m16n8k32 s8 x s8, its upper bound, and each tile's best lower
//                          bound (grid ceil(rows / 32) x tiles).
//   opt_head_screen_exact  opt_rows_lm_head over the entries the bounds do not rule out (grid
//                          ceil(rows / 4) x chunks).
//
// The bound. Write E for the logit opt_rows_lm_head computes for (row h, entry w): 160 FMAs a lane
// from zero and a five-level lane sum, every product exact (bf16 x bf16). With u = 2^-24,
//     |E - w.h| <= gamma_165 * sum |w_j h_j| <= 1e-5 * |w| |h|                       (gamma_165 = 165 u / (1 - 165 u)).
// The codes are q (int8) with one scale s per entry, and the row's digits are an integer H = 128 p1
// + p0 with one scale t per row. The screen's value is P = fl(fl(s t) * fl(q.H)), q.H an exact
// integer (|q.p| <= 5120 * 127 * 127 < 2^31 per digit; the digits are combined in 64 bits), so
//     |P - s t (q.H)| <= 3 u |P| (1 + 3 u),
//     |s t (q.H) - w.h| = |(s q - w).h + (s q).(t H - h)| <= |w - s q| |h| + |s q| |h - t H|.
// So |P - E| <= a |h| + b |h - t H| + 3.1 u |P| with a = |w - s q| + 1e-5 |w| and b = |s q|, 2-norms.
// The kernels store a and b 1% high and take the row norms 0.05% high (their own f32 sums are
// accurate to far better than that, and an absolute 1e-17 covers squares that underflow), and add
// 1e-6 |P| + 1e-30, which also covers the rounding of P +- bound and anything that underflows.
// The first line assumes no partial sum overflows: a row whose squares sum to 1e30 or more, and an
// entry whose squares do, are never ruled out (an infinite norm, an infinite a), so everywhere a
// bound is used |w| |h| < 1e30. Every comparison is written so that a NaN keeps the entry: a row
// with a non-finite or all-zero hidden state gets an infinite norm, hence every entry, hence
// opt_rows_lm_head's result for it.
//
// Why the result is opt_rows_lm_head's. Let M be the row's best E on this rank and T the best lower
// bound; T <= M. Every entry with E = M has an upper bound >= M >= T, so it is scored. In the chunk
// that holds the lowest such entry the scored set contains every entry that ties the maximum and
// nothing above it, so the chunk's (value, lowest index) is the full kernel's; every other chunk
// reports a value <= M, and < M before that chunk, or -infinity when nothing in it was scored. The
// fold (opt_rows_argmax_fold: first chunk, then strictly greater) therefore returns the same pair.
//
// Sampled rows. opt_rows_lm_head's score of a temperature-sampled row is fmaf(E, inv_t, G) with G the
// entry's noise (opt_sample_sm121.cuh), a function of (seed, position, id) only. A correctly rounded
// FMA is monotone in its first argument for inv_t > 0, so fmaf(P - bound, inv_t, G) and fmaf(P +
// bound, inv_t, G) bound the score from both sides with no further slack, and the paragraph above
// holds with the score in place of E (an infinite score keeps its entry: its upper bound is infinite
// too). A row whose inv_t is not a positive finite number gets infinite bounds, hence every entry.
// The noise arguments are opt_rows_lm_head's own (the scalar triple, or row_params per row).
//
// Attribution: the mma.sync / ldmatrix / cp.async tiling follows kernels/opt_mma_sm121.cu's tiled
// head (opt_mma_head_fp8t_f32o) and uses kernels/opt_mma_common_sm121.cuh's primitives; see that
// header's attribution (b12x and NVIDIA Flare, Apache-2.0) and the root NOTICE file.

#define OHS_HIDDEN OR_ROWS_HIDDEN
#define OHS_KB (OHS_HIDDEN / 32u)     // K blocks of 32
#define OHS_TILE 128u                 // entries a tile
#define OHS_ROWS 32u                  // hidden rows a screen block (two MMA rows each)
#define OHS_STAGES 4u
#define OHS_W_BYTES (OHS_TILE * 32u)  // a stage's codes
#define OHS_A_BYTES (OHS_ROWS * 2u * 32u)
#define OHS_DIGIT 16256.0f            // |H| <= 127 * 128
#define OHS_INF __uint_as_float(0x7f800000u)
#define OHS_SS_MAX 1e30f              // a sum of squares the bound's no-overflow premise allows

__device__ __forceinline__ float ohs_bf16(const __nv_bfloat16 *p) {
    return __uint_as_float((uint32_t)(*reinterpret_cast<const uint16_t *>(p)) << 16);
}

// The block's maximum (NaN-free inputs) or sum of one value per thread, 256 threads.
__device__ __forceinline__ float ohs_block_max(float v, float *s_red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31u) == 0u) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = s_red[0];
#pragma unroll
    for (uint32_t k = 1; k < 8u; ++k) m = fmaxf(m, s_red[k]);
    __syncthreads();
    return m;
}
__device__ __forceinline__ float ohs_block_sum(float v, float *s_red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31u) == 0u) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = s_red[0];
#pragma unroll
    for (uint32_t k = 1; k < 8u; ++k) m += s_red[k];
    __syncthreads();
    return m;
}

// Entry v of w (bf16 [vocab][5120]) as int8 codes q = rint(w / s), s = max |w| / 127, in the screen's
// tiles: K block b of entry v at ((v / 128 * 160 + b) * 128 + v % 128) * 32. coef[4 v] = {s, a, b, 0}
// (the header's a and b, 1% high; a is infinite, or a NaN, for an entry the bound does not cover).
// Entries past the slice get zero codes and coefficients. Grid vocab rounded up to 128, 256 threads.
#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_BUILD_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_head_screen_build(
    const __nv_bfloat16 *__restrict__ w, int8_t *__restrict__ codes, float *__restrict__ coef,
    const uint32_t vocab) {
    OPT_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint64_t row = blockIdx.x;
    const uint64_t tile = row >> 7;
    const uint32_t col = (uint32_t)row & 127u;
    if (row >= vocab) {
        for (uint32_t b = warp; b < OHS_KB; b += 8u) codes[((tile * OHS_KB + b) * OHS_TILE + col) * 32u + lane] = 0;
        if (threadIdx.x == 0u) *reinterpret_cast<float4 *>(coef + 4u * row) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const __nv_bfloat16 *src = w + row * OHS_HIDDEN;
    float amax = 0.0f;
    for (uint32_t b = warp; b < OHS_KB; b += 8u) amax = fmaxf(amax, fabsf(ohs_bf16(src + b * 32u + lane)));
    amax = ohs_block_max(amax, s_red);
    const float scale = amax / 127.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    float ss_r = 0.0f, ss_q = 0.0f, ss_w = 0.0f;
    for (uint32_t b = warp; b < OHS_KB; b += 8u) {
        const float v = ohs_bf16(src + b * 32u + lane);
        const float q = fminf(fmaxf(rintf(v * inv), -127.0f), 127.0f);
        const float r = fmaf(-scale, q, v);
        const float wq = scale * q;
        ss_r = fmaf(r, r, ss_r);
        ss_q = fmaf(wq, wq, ss_q);
        ss_w = fmaf(v, v, ss_w);
        codes[((tile * OHS_KB + b) * OHS_TILE + col) * 32u + lane] = (int8_t)(int)q;
    }
    ss_r = ohs_block_sum(ss_r, s_red);
    ss_q = ohs_block_sum(ss_q, s_red);
    ss_w = ohs_block_sum(ss_w, s_red);
    if (threadIdx.x == 0u) {
        // !(x < max) is also true of a NaN.
        const float a = !(ss_w < OHS_SS_MAX) ? OHS_INF : 1.01f * (sqrtf(ss_r) + 1e-5f * sqrtf(ss_w)) + 1e-17f;
        const float b = 1.01f * sqrtf(ss_q) + 1e-17f;
        *reinterpret_cast<float4 *>(coef + 4u * row) = make_float4(scale, a, b, 0.0f);
    }
}
#endif

// The MMA row of digit d of hidden row y: rows 0 .. 7 of a 16-row MMA tile are the low digits of
// eight hidden rows and rows 8 .. 15 their high digits, so one lane's accumulators hold both.
__device__ __forceinline__ uint32_t ohs_act_row(uint32_t y, uint32_t digit) {
    return (y >> 3) * 16u + digit * 8u + (y & 7u);
}

// Hidden row y (bf16 [rows][5120]) as H = rint(h / t), t = max |h| / 16256, split into int8 digits
// H = 128 p1 + p0 (p0 in [-64, 63]) at act[ohs_act_row(y, digit)][5120]. meta[4 y] = {t, |h| high,
// |h - t H| high, 0}; a row that is all zero, not finite or too large for the bound gets t = 0, zero
// digits and an infinite norm, which keeps every entry. Grid rows, 256 threads.
#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_ROWS_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_head_screen_rows(
    const __nv_bfloat16 *__restrict__ hidden, int8_t *__restrict__ act, float *__restrict__ meta) {
    OPT_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t y = blockIdx.x;
    const __nv_bfloat16 *src = hidden + (uint64_t)y * OHS_HIDDEN;
    float amax = 0.0f;
    float ss_h = 0.0f;
    for (uint32_t b = warp; b < OHS_KB; b += 8u) {
        const float v = ohs_bf16(src + b * 32u + lane);
        amax = fmaxf(amax, fabsf(v));
        ss_h = fmaf(v, v, ss_h);
    }
    amax = ohs_block_max(amax, s_red);
    ss_h = ohs_block_sum(ss_h, s_red);
    // ss_h is NaN when any value is, and infinite when the squares overflow.
    const bool usable = amax > 0.0f && ss_h < OHS_SS_MAX;
    const float t = usable ? amax / OHS_DIGIT : 0.0f;
    const float inv = usable ? 1.0f / t : 0.0f;
    int8_t *lo = act + (uint64_t)ohs_act_row(y, 0u) * OHS_HIDDEN;
    int8_t *hi = act + (uint64_t)ohs_act_row(y, 1u) * OHS_HIDDEN;
    float ss_d = 0.0f;
    for (uint32_t b = warp; b < OHS_KB; b += 8u) {
        const float v = usable ? ohs_bf16(src + b * 32u + lane) : 0.0f;
        const float hf = fminf(fmaxf(rintf(v * inv), -OHS_DIGIT), OHS_DIGIT);
        const float r = fmaf(-t, hf, v);
        ss_d = fmaf(r, r, ss_d);
        const int h = (int)hf;
        const int p1 = (h + 64) >> 7;
        lo[b * 32u + lane] = (int8_t)(h - p1 * 128);
        hi[b * 32u + lane] = (int8_t)p1;
    }
    ss_d = ohs_block_sum(ss_d, s_red);
    if (threadIdx.x == 0u) {
        const float hn = usable ? sqrtf(ss_h * 1.001f) * 1.0001f + 1e-17f : OHS_INF;
        const float dn = sqrtf(ss_d * 1.001f) * 1.0001f + 1e-17f;
        *reinterpret_cast<float4 *>(meta + 4u * y) = make_float4(t, hn, dn, 0.0f);
    }
}
#endif

// Row y's noise arguments, as opt_rows_lm_head reads them: the scalar triple at position pos0 + y, or
// {inv_t bits, position, seed low, seed high} from row_params[4 y ..].
struct OhsNoise {
    float inv_t;
    uint32_t pos;
    uint64_t seed;
};
__device__ __forceinline__ OhsNoise ohs_noise(
    uint32_t y, float inv_t, uint64_t seed, uint32_t pos0, const uint32_t *row_params) {
    OhsNoise n;
    if (row_params != nullptr) {
        const uint32_t *p = row_params + 4u * y;
        n.inv_t = __uint_as_float(p[0]);
        n.pos = p[1];
        n.seed = (uint64_t)p[2] | ((uint64_t)p[3] << 32);
    } else {
        n.inv_t = inv_t;
        n.pos = pos0 + y;
        n.seed = seed;
    }
    return n;
}

// A stage is [rows][32 bytes]; half h of row r lives at h ^ ((r / 4) % 2), so the eight rows of an
// ldmatrix phase fall in distinct banks (opt_mma_sm121.cu's om_w_off).
__device__ __forceinline__ uint32_t ohs_off(uint32_t row, uint32_t half) {
    return row * 32u + ((half ^ ((row >> 2) & 1u)) << 4);
}

// D += A x B over int8: the fragment layout of the E4M3 m16n8k32 form (om_mma_e4m3).
__device__ __forceinline__ void ohs_mma(int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Block (g, tile): the screen of hidden rows 32 g .. against the tile's 128 entries. upper[row][v]
// (row stride `vocab`) takes the score's upper bound for every entry below `vocab` (P + bound, and
// for a sampled row that through the row's noise); tile_lo[row][tile] the row's best lower bound in
// the tile (-infinity when it has none that is a number). A cp.async pipeline
// keeps OHS_STAGES - 1 K blocks of codes and digits in flight, as opt_mma_head_fp8t_f32o's does; a
// stage's 4 KB of codes are one contiguous read. Warp w owns entries 16 w .. 16 w + 15 of every
// 16-row MMA tile the block's rows reach. Grid (ceil(rows / 32), tiles), 256 threads: a tile's row
// blocks are adjacent in launch order.
#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_MMA_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_head_screen_mma(
    const int8_t *__restrict__ act, const float *__restrict__ meta, const int8_t *__restrict__ codes,
    const float *__restrict__ coef, float *__restrict__ upper, float *__restrict__ tile_lo,
    const uint32_t vocab, const uint32_t rows,
    const float inv_t, const uint64_t seed, const uint32_t pos0, const uint32_t id_base,
    const uint32_t *__restrict__ row_params) {   // opt_rows_lm_head's noise arguments
    OPT_PDL_LAUNCH();
    __shared__ __align__(16) uint8_t s_w[OHS_STAGES][OHS_W_BYTES];
    __shared__ __align__(16) uint8_t s_a[OHS_STAGES][OHS_A_BYTES];
    __shared__ float s_lo[8][OHS_ROWS];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t y0 = blockIdx.x * OHS_ROWS;
    const uint32_t tile = blockIdx.y;
    const uint32_t tiles = gridDim.y;
    const uint32_t n0 = tile * OHS_TILE;
    const uint32_t live = min(OHS_ROWS, rows - y0);
    const uint32_t row_tiles = (live + 7u) >> 3;   // 16-row MMA tiles with a live hidden row
    const int8_t *w_tile = codes + (uint64_t)tile * OHS_KB * OHS_W_BYTES;

    // Thread t copies 16 bytes of codes (entry t / 2, half t % 2) and, for t < 128, 16 bytes of MMA
    // row t / 2 (zero past the last hidden row).
    const uint32_t c_row = tid >> 1;
    const uint32_t c_half = tid & 1u;
    const uint32_t a_hidden = y0 + (c_row >> 4) * 8u + (c_row & 7u);
    const bool a_live = tid < OHS_ROWS * 4u && a_hidden < rows;
    const int8_t *a_src = act + (uint64_t)(a_live ? blockIdx.x * (OHS_ROWS * 2u) + c_row : 0u) * OHS_HIDDEN + c_half * 16u;
    auto load_w = [&](uint32_t kb) {
        om_cp16(om_smem(&s_w[kb % OHS_STAGES][ohs_off(c_row, c_half)]), w_tile + (uint64_t)kb * OHS_W_BYTES + tid * 16u, true);
    };
    auto load_a = [&](uint32_t kb) {
        if (tid < OHS_ROWS * 4u) om_cp16(om_smem(&s_a[kb % OHS_STAGES][ohs_off(c_row, c_half)]), a_src + kb * 32u, a_live);
    };

    int32_t acc[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

    // The codes are constant once the tail stage has built them (it waits for the build before any
    // step runs), so their first stages stream while the previous grid (the rows' digits) finishes;
    // the digits are read only after the wait. Commit group i completes stage i: the first holds the
    // early codes and stage 0's digits, each later one a whole stage.
#pragma unroll
    for (uint32_t kb = 0; kb + 1u < OHS_STAGES; ++kb) load_w(kb);
    OPT_PDL_WAIT();
#pragma unroll
    for (uint32_t kb = 0; kb + 1u < OHS_STAGES; ++kb) {
        load_a(kb);
        om_commit();
    }
    for (uint32_t kb = 0; kb < OHS_KB; ++kb) {
        om_wait<OHS_STAGES - 2u>();
        // Behind this barrier stage kb is visible to every thread and the slot refilled next (stage
        // kb - 1's) has been read by all of them.
        __syncthreads();
        if (kb + OHS_STAGES - 1u < OHS_KB) {
            load_w(kb + OHS_STAGES - 1u);
            load_a(kb + OHS_STAGES - 1u);
        }
        om_commit();
        const uint32_t slot = kb % OHS_STAGES;
        uint32_t b[2][2];
        {
            const uint32_t n = warp * 16u + 8u * (lane >> 4) + (lane & 7u);
            om_ldsm4(om_smem(&s_w[slot][ohs_off(n, (lane >> 3) & 1u)]), b[0][0], b[0][1], b[1][0], b[1][1]);
        }
#pragma unroll
        for (uint32_t mt = 0; mt < 4u; ++mt) {
            if (mt < row_tiles) {
                const uint32_t row = mt * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
                uint32_t af[4];
                om_ldsm4(om_smem(&s_a[slot][ohs_off(row, lane >> 4)]), af[0], af[1], af[2], af[3]);
#pragma unroll
                for (uint32_t nt = 0; nt < 2u; ++nt) ohs_mma(acc[mt][nt], af, b[nt][0], b[nt][1]);
            }
        }
    }
    om_wait<0>();

    // Lane l holds, for MMA tile mt and entry tile nt, row l / 4 (low digit sums in [0], [1], high
    // digit sums in [2], [3]) at entries 2 (l % 4) and 2 (l % 4) + 1.
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t v0 = n0 + warp * 16u + 2u * q;   // this lane's entries: v0 + 8 nt + e
    float4 c[2][2];
#pragma unroll
    for (uint32_t nt = 0; nt < 2u; ++nt)
#pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t v = v0 + nt * 8u + e;
            c[nt][e] = v < vocab ? __ldg(reinterpret_cast<const float4 *>(coef) + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    float best[4];
#pragma unroll
    for (uint32_t mt = 0; mt < 4u; ++mt) {
        best[mt] = -OHS_INF;
        const uint32_t y = y0 + mt * 8u + g;
        if (mt >= row_tiles || y >= rows) continue;
        const float4 row_meta = *reinterpret_cast<const float4 *>(meta + 4u * y);
        const OhsNoise noise = ohs_noise(y, inv_t, seed, pos0, row_params);
        // A NaN is not tempered either.
        const bool tempered = noise.inv_t > 0.0f && noise.inv_t < OHS_INF;
#pragma unroll
        for (uint32_t nt = 0; nt < 2u; ++nt) {
#pragma unroll
            for (uint32_t e = 0; e < 2u; ++e) {
                const uint32_t v = v0 + nt * 8u + e;
                if (v >= vocab) continue;
                const long long dot = (long long)acc[mt][nt][2u + e] * 128ll + (long long)acc[mt][nt][e];
                const float p = (c[nt][e].x * row_meta.x) * __ll2float_rn(dot);
                const float bound = c[nt][e].y * row_meta.y + c[nt][e].z * row_meta.z + 1e-6f * fabsf(p) + 1e-30f;
                float hi = p + bound;
                float lower = p - bound;
                if (noise.inv_t != 0.0f) {
                    if (tempered) {
                        const float g = opt_sample_gumbel(noise.seed, noise.pos, id_base + v);
                        hi = fmaf(hi, noise.inv_t, g);
                        lower = fmaf(lower, noise.inv_t, g);
                    } else {
                        hi = OHS_INF;
                        lower = -OHS_INF;
                    }
                }
                upper[(uint64_t)y * vocab + v] = hi;
                if (lower > best[mt]) best[mt] = lower;
            }
        }
    }
#pragma unroll
    for (uint32_t mt = 0; mt < 4u; ++mt) {
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best[mt], o);
            if (other > best[mt]) best[mt] = other;
        }
        if (q == 0u) s_lo[warp][mt * 8u + g] = best[mt];
    }
    __syncthreads();
    if (tid < live) {
        float m = s_lo[0][tid];
#pragma unroll
        for (uint32_t k = 1; k < 8u; ++k)
            if (s_lo[k][tid] > m) m = s_lo[k][tid];
        tile_lo[(uint64_t)(y0 + tid) * tiles + tile] = m;
    }
}

__device__ __forceinline__ uint2 ohs_ldw2_cs(const uint2 *p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// Decode-specialized head screen (rows <= 8, 1 MMA row tile): zero s_w/s_a shared memory,
// zero __syncthreads() in the 160-step K-loop, 2-stage streaming uint2 register pipeline with
// Split-PDL weight preload. Fits 5-6 CTAs/SM so all 253 tiles run in ~1 wave with bit-identical
// bounds to opt_head_screen_mma. Grid (1, tiles, 1), 256 threads.
extern "C" __global__ void __launch_bounds__(256) opt_head_screen_mma_m8(
    const int8_t *__restrict__ act, const float *__restrict__ meta, const int8_t *__restrict__ codes,
    const float *__restrict__ coef, float *__restrict__ upper, float *__restrict__ tile_lo,
    const uint32_t vocab, const uint32_t rows,
    const float inv_t, const uint64_t seed, const uint32_t pos0, const uint32_t id_base,
    const uint32_t *__restrict__ row_params) {
    OPT_PDL_LAUNCH();
    __shared__ float s_lo[8][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t tile = blockIdx.y;
    const uint32_t tiles = gridDim.y;
    const uint32_t n0 = tile * OHS_TILE;
    const uint32_t live = min(8u, rows);
    const int8_t *w_tile = codes + (uint64_t)tile * OHS_KB * OHS_W_BYTES;

    const uint2 *w0_base = reinterpret_cast<const uint2 *>(w_tile + (uint64_t)(warp * 16u + g) * 32u + q * 8u);
    const uint2 *w1_base = reinterpret_cast<const uint2 *>(w_tile + (uint64_t)(warp * 16u + 8u + g) * 32u + q * 8u);
    constexpr uint32_t W_KB_U2 = OHS_W_BYTES / 8u;

    uint2 cur0 = ohs_ldw2_cs(w0_base);
    uint2 cur1 = ohs_ldw2_cs(w1_base);
    uint2 nxt0 = ohs_ldw2_cs(w0_base + W_KB_U2);
    uint2 nxt1 = ohs_ldw2_cs(w1_base + W_KB_U2);
    OPT_PDL_WAIT();

    const bool row_live = g < live;
    const uint32_t *a_lo = reinterpret_cast<const uint32_t *>(act + (uint64_t)(row_live ? g : 0u) * OHS_HIDDEN);
    const uint32_t *a_hi = reinterpret_cast<const uint32_t *>(act + (uint64_t)(row_live ? 8u + g : 8u) * OHS_HIDDEN);

    int32_t acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0;

    const uint32_t src_lo = (lane & ~3u) | (q >> 1);
    const uint32_t src_hi = (lane & ~3u) | (2u | (q >> 1));
    const bool odd_q = (q & 1u) != 0u;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < OHS_KB; ++kb) {
        uint2 pre0, pre1;
        if (kb + 2u < OHS_KB) {
            const uint32_t off = (kb + 2u) * W_KB_U2;
            pre0 = ohs_ldw2_cs(w0_base + off);
            pre1 = ohs_ldw2_cs(w1_base + off);
        }
        const uint32_t a_off = kb * 8u;
        uint32_t af[4];
        af[0] = row_live ? __ldg(a_lo + a_off + q) : 0u;
        af[1] = row_live ? __ldg(a_hi + a_off + q) : 0u;
        af[2] = row_live ? __ldg(a_lo + a_off + 4u + q) : 0u;
        af[3] = row_live ? __ldg(a_hi + a_off + 4u + q) : 0u;

        {
            const uint32_t x_lo = __shfl_sync(0xffffffffu, cur0.x, src_lo);
            const uint32_t y_lo = __shfl_sync(0xffffffffu, cur0.y, src_lo);
            const uint32_t x_hi = __shfl_sync(0xffffffffu, cur0.x, src_hi);
            const uint32_t y_hi = __shfl_sync(0xffffffffu, cur0.y, src_hi);
            ohs_mma(acc[0], af, odd_q ? y_lo : x_lo, odd_q ? y_hi : x_hi);
        }
        {
            const uint32_t x_lo = __shfl_sync(0xffffffffu, cur1.x, src_lo);
            const uint32_t y_lo = __shfl_sync(0xffffffffu, cur1.y, src_lo);
            const uint32_t x_hi = __shfl_sync(0xffffffffu, cur1.x, src_hi);
            const uint32_t y_hi = __shfl_sync(0xffffffffu, cur1.y, src_hi);
            ohs_mma(acc[1], af, odd_q ? y_lo : x_lo, odd_q ? y_hi : x_hi);
        }
        cur0 = nxt0;
        cur1 = nxt1;
        nxt0 = pre0;
        nxt1 = pre1;
    }

    const uint32_t v0 = n0 + warp * 16u + 2u * q;
    float4 c[2][2];
#pragma unroll
    for (uint32_t nt = 0; nt < 2u; ++nt)
#pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t v = v0 + nt * 8u + e;
            c[nt][e] = v < vocab ? __ldg(reinterpret_cast<const float4 *>(coef) + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    float best = -OHS_INF;
    if (row_live) {
        const float4 row_meta = *reinterpret_cast<const float4 *>(meta + 4u * g);
        const OhsNoise noise = ohs_noise(g, inv_t, seed, pos0, row_params);
        const bool tempered = noise.inv_t > 0.0f && noise.inv_t < OHS_INF;
#pragma unroll
        for (uint32_t nt = 0; nt < 2u; ++nt) {
#pragma unroll
            for (uint32_t e = 0; e < 2u; ++e) {
                const uint32_t v = v0 + nt * 8u + e;
                if (v >= vocab) continue;
                const long long dot = (long long)acc[nt][2u + e] * 128ll + (long long)acc[nt][e];
                const float p = (c[nt][e].x * row_meta.x) * __ll2float_rn(dot);
                const float bound = c[nt][e].y * row_meta.y + c[nt][e].z * row_meta.z + 1e-6f * fabsf(p) + 1e-30f;
                float hi = p + bound;
                float lower = p - bound;
                if (noise.inv_t != 0.0f) {
                    if (tempered) {
                        const float gn = opt_sample_gumbel(noise.seed, noise.pos, id_base + v);
                        hi = fmaf(hi, noise.inv_t, gn);
                        lower = fmaf(lower, noise.inv_t, gn);
                    } else {
                        hi = OHS_INF;
                        lower = -OHS_INF;
                    }
                }
                upper[(uint64_t)g * vocab + v] = hi;
                if (lower > best) best = lower;
            }
        }
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, best, o);
        if (other > best) best = other;
    }
    if (q == 0u) s_lo[warp][g] = best;
    __syncthreads();
    if (tid < live) {
        float m = s_lo[0][tid];
#pragma unroll
        for (uint32_t k = 1; k < 8u; ++k)
            if (s_lo[k][tid] > m) m = s_lo[k][tid];
        tile_lo[(uint64_t)tid * tiles + tile] = m;
    }
}
#endif

// opt_rows_lm_head over the entries the screen keeps: block (g, chunk) scores entry v of the chunk
// for row y only where !(upper[y][v] < T_y), T_y the best of tile_lo[y][..]. A score is that
// kernel's (the same loads, FMA order, lane sum and noise), and so are the per-warp and cross-warp
// tie rules; a chunk with nothing scored for a row reports -infinity and index 0. With
// counts non-null, counts[y] gains the entries scored for row y. Grid (ceil(rows / 4), chunks), 512
// threads.
#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_EXACT_HIDDEN)
extern "C" __global__ void __launch_bounds__(OR_LM_THREADS) opt_head_screen_exact(
    const __nv_bfloat16 *__restrict__ hidden_all,    // [rows][5120]
    const __nv_bfloat16 *__restrict__ w,
    const float *__restrict__ upper,                 // [rows][vocab]
    const float *__restrict__ tile_lo,               // [rows][tiles]
    float *__restrict__ block_max_all,               // [rows][chunks]
    uint32_t *__restrict__ block_argmax_all,         // [rows][chunks]
    const uint32_t vocab,
    const uint32_t rows,
    const uint32_t tiles,
    uint32_t *__restrict__ counts,                   // [rows] or null
    const float inv_t,                               // opt_rows_lm_head's noise arguments
    const uint64_t seed,
    const uint32_t pos0,
    const uint32_t id_base,
    const uint32_t *__restrict__ row_params) {
    OPT_PDL_ENTRY();
    __shared__ float s_best[OR_LM_ROWS][OR_LM_WARPS];
    __shared__ uint32_t s_best_i[OR_LM_ROWS][OR_LM_WARPS];
    __shared__ float s_thr[OR_LM_ROWS];
    __shared__ float s_inv_t[OR_LM_ROWS];
    __shared__ uint64_t s_seed[OR_LM_ROWS];
    __shared__ uint32_t s_pos[OR_LM_ROWS];
    __shared__ __align__(16) uint4 s_h[OR_LM_ROWS * (OR_LM_HIDDEN / 8u)];
    const uint32_t row0 = blockIdx.x * OR_LM_ROWS;
    const uint32_t chunk = blockIdx.y;
    const uint32_t chunks = gridDim.y;
    const uint32_t live = rows - row0 < OR_LM_ROWS ? rows - row0 : OR_LM_ROWS;
    const uint32_t per = OR_LM_HIDDEN / 8u;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    if (t < live) {
        const OhsNoise noise = ohs_noise(row0 + t, inv_t, seed, pos0, row_params);
        s_inv_t[t] = noise.inv_t;
        s_pos[t] = noise.pos;
        s_seed[t] = noise.seed;
    }
    const uint4 *hidden4 = reinterpret_cast<const uint4 *>(hidden_all) + (uint64_t)row0 * per;
    for (uint32_t i = t; i < live * per; i += OR_LM_THREADS) s_h[i] = __ldg(hidden4 + i);
    // Warp y folds row y's tile bounds; a NaN never wins, so T is the best bound that is a number.
    if (warp < live) {
        const float *lo = tile_lo + (uint64_t)(row0 + warp) * tiles;
        float m = -OHS_INF;
        for (uint32_t i = lane; i < tiles; i += 32u) {
            const float v = lo[i];
            if (v > m) m = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, m, o);
            if (other > m) m = other;
        }
        if (lane == 0u) s_thr[warp] = m;
    }
    __syncthreads();
    const uint32_t base = chunk * OR_LM_CHUNK;
    float best = -3.402823466e38f;
    uint32_t best_i = 0xffffffffu;
    uint32_t scored = 0u;
    for (uint32_t r = warp; r < OR_LM_CHUNK; r += OR_LM_WARPS) {
        const uint32_t entry = base + r;
        if (entry >= vocab) break;
        bool want = false;
        if (lane < live) want = !(upper[(uint64_t)(row0 + lane) * vocab + entry] < s_thr[lane]);
        const uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask == 0u) continue;
        scored += want ? 1u : 0u;
        const uint4 *row = reinterpret_cast<const uint4 *>(w + (uint64_t)entry * OR_LM_HIDDEN);
        uint4 wv[OR_LM_STEPS];
#pragma unroll
        for (uint32_t i = 0; i < OR_LM_STEPS; ++i) wv[i] = or_ldw(row + lane + 32u * i);
#pragma unroll
        for (uint32_t y = 0; y < OR_LM_ROWS; ++y) {
            if ((mask >> y) & 1u) {
                const uint4 *h = s_h + y * per;
                float acc = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < OR_LM_STEPS; ++i) acc = or_dot8(wv[i], h[lane + 32u * i], acc);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (lane == y) {
                    const float row_inv_t = s_inv_t[y];
                    const float score = row_inv_t == 0.0f
                        ? acc
                        : fmaf(acc, row_inv_t, opt_sample_gumbel(s_seed[y], s_pos[y], id_base + entry));
                    if (best_i == 0xffffffffu || score > best) { best = score; best_i = entry; }
                }
            }
        }
    }
    if (lane < OR_LM_ROWS) { s_best[lane][warp] = best; s_best_i[lane][warp] = best_i; }
    if (counts != nullptr && lane < live && scored != 0u) atomicAdd(counts + row0 + lane, scored);
    __syncthreads();
    if (t < live) {
        const uint32_t y = t;
        float v = s_best[y][0];
        uint32_t idx = s_best_i[y][0];
        for (uint32_t k = 1; k < OR_LM_WARPS; ++k) {
            const uint32_t oi = s_best_i[y][k];
            if (oi == 0xffffffffu) continue;
            if (idx == 0xffffffffu || s_best[y][k] > v || (s_best[y][k] == v && oi < idx)) { v = s_best[y][k]; idx = oi; }
        }
        block_max_all[(uint64_t)(row0 + y) * chunks + chunk] = idx == 0xffffffffu ? -OHS_INF : v;
        block_argmax_all[(uint64_t)(row0 + y) * chunks + chunk] = idx == 0xffffffffu ? 0u : idx;
    }
}
#endif

// Shared FP8 tiled vocabulary screen (opt_head_screen_fp8t_*): builds E4M3 codes + ue8m0
// scales in the exact [tile][kb][128][32] layout that DSpark's opt_mma_head_fp8t_f32o reads,
// letting HeadScreen and DSpark share one ~163 MiB vocab table instead of holding separate copies.
#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_FP8T_BUILD_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_head_screen_fp8t_build(
    const __nv_bfloat16 *__restrict__ w, uint8_t *__restrict__ codes, uint8_t *__restrict__ scales,
    float *__restrict__ coef, const uint32_t vocab) {
    OPT_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint64_t row = blockIdx.x;
    const uint64_t tile = row >> 7;
    const uint32_t col = (uint32_t)row & 127u;
    const __nv_bfloat16 *src = w + row * OHS_HIDDEN;
    float ss_err = 0.0f;
    float ss_w = 0.0f;
    for (uint32_t b = warp; b < OHS_KB; b += 8u) {
        const uint64_t at = (tile * OHS_KB + b) * OHS_TILE + col;
        if (row >= vocab) {
            codes[at * 32u + lane] = 0u;
            if (lane == 0u) scales[at] = 0u;
            continue;
        }
        const float v = ohs_bf16(src + b * 32u + lane);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t scale = spark_act_quant_scale_code(amax);
        const float s_val = spark_ue8m0_decode(scale);
        const uint8_t code = spark_fp8_e4m3_encode(v * (1.0f / s_val));
        codes[at * 32u + lane] = code;
        if (lane == 0u) scales[at] = scale;
        float qf[4];
        or_e4m3x4((uint32_t)code, qf);
        const float v_hat = qf[0] * s_val;
        const float err = v - v_hat;
        ss_err = fmaf(err, err, ss_err);
        ss_w = fmaf(v_hat, v_hat, ss_w);
    }
    ss_err = ohs_block_sum(ss_err, s_red);
    ss_w = ohs_block_sum(ss_w, s_red);
    if (threadIdx.x == 0u) {
        const bool ok = row < vocab && ss_w < OHS_SS_MAX && ss_err < OHS_SS_MAX;
        const float w_err = row >= vocab ? 0.0f : (ok ? sqrtf(ss_err) * 1.005f + 1e-12f : OHS_INF);
        const float w_norm = row >= vocab ? 0.0f : (ok ? sqrtf(ss_w) * 1.005f + 1e-12f : OHS_INF);
        *reinterpret_cast<float4 *>(coef + 4u * row) = make_float4(w_err, w_norm, 0.0f, 0.0f);
    }
}
#endif

#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_FP8T_ROWS_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_head_screen_fp8t_rows(
    const __nv_bfloat16 *__restrict__ hidden, uint8_t *__restrict__ act,
    uint8_t *__restrict__ act_scales, float *__restrict__ meta) {
    OPT_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t y = blockIdx.x;
    const __nv_bfloat16 *src = hidden + (uint64_t)y * OHS_HIDDEN;
    uint8_t *dst_c = act + (uint64_t)y * OHS_HIDDEN;
    uint8_t *dst_s = act_scales + (uint64_t)y * OHS_KB;
    float ss_a = 0.0f;
    float ss_da = 0.0f;
    for (uint32_t b = warp; b < OHS_KB; b += 8u) {
        const float v = ohs_bf16(src + b * 32u + lane);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t scale = spark_act_quant_scale_code(amax);
        const float s_val = spark_ue8m0_decode(scale);
        const uint8_t code = spark_fp8_e4m3_encode(v * (1.0f / s_val));
        dst_c[b * 32u + lane] = code;
        if (lane == 0u) dst_s[b] = scale;
        float qf[4];
        or_e4m3x4((uint32_t)code, qf);
        const float da = v - qf[0] * s_val;
        ss_a = fmaf(v, v, ss_a);
        ss_da = fmaf(da, da, ss_da);
    }
    ss_a = ohs_block_sum(ss_a, s_red);
    ss_da = ohs_block_sum(ss_da, s_red);
    if (threadIdx.x == 0u) {
        const bool usable = ss_a < OHS_SS_MAX && ss_da < OHS_SS_MAX;
        const float a_norm = usable ? sqrtf(ss_a) * 1.005f + 1e-12f : OHS_INF;
        const float da_norm = usable ? sqrtf(ss_da) * 1.005f + 1e-12f : OHS_INF;
        *reinterpret_cast<float4 *>(meta + 4u * y) = make_float4(a_norm, da_norm, 0.0f, 0.0f);
    }
}
#endif

#if defined(SPARK_INSTANCE_OPT_HEAD_SCREEN_FP8T_MMA_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_head_screen_fp8t_mma(
    const uint8_t *__restrict__ act, const uint8_t *__restrict__ act_scales,
    const float *__restrict__ meta, const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ w_scales, const float *__restrict__ coef,
    float *__restrict__ upper, float *__restrict__ tile_lo, const uint32_t vocab,
    const uint32_t rows, const float inv_t, const uint64_t seed, const uint32_t pos0,
    const uint32_t id_base, const uint32_t *__restrict__ row_params) {
    OPT_PDL_LAUNCH();
    __shared__ __align__(16) uint8_t s_w[OHS_STAGES][OHS_W_BYTES];
    __shared__ __align__(16) uint8_t s_ws[OHS_STAGES][OHS_TILE];
    __shared__ __align__(16) uint8_t s_a[OHS_STAGES][OHS_ROWS * 32u];
    __shared__ __align__(16) uint8_t s_as[OHS_STAGES][OHS_ROWS];
    __shared__ float s_lo[8][OHS_ROWS];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t y0 = blockIdx.x * OHS_ROWS;
    const uint32_t tile = blockIdx.y;
    const uint32_t tiles = gridDim.y;
    const uint32_t n0 = tile * OHS_TILE;
    const uint32_t live = min(OHS_ROWS, rows - y0);
    const uint32_t row_tiles = (live + 15u) >> 4;
    const uint8_t *w_tile = codes + (uint64_t)tile * OHS_KB * OHS_W_BYTES;
    const uint8_t *ws_tile = w_scales + (uint64_t)tile * OHS_KB * OHS_TILE;

    const uint32_t c_row = tid >> 1;
    const uint32_t c_half = tid & 1u;
    const uint32_t a_row = tid >> 1;
    const uint32_t a_half = tid & 1u;
    const bool a_live = tid < OHS_ROWS * 2u && y0 + a_row < rows;
    const uint8_t *a_src = act + (uint64_t)(a_live ? y0 + a_row : 0u) * OHS_HIDDEN + a_half * 16u;
    auto load_w = [&](uint32_t kb) {
        const uint32_t slot = kb % OHS_STAGES;
        om_cp16(om_smem(&s_w[slot][ohs_off(c_row, c_half)]), w_tile + (uint64_t)kb * OHS_W_BYTES + tid * 16u, true);
        if (tid < OHS_TILE / 16u) {
            om_cp16(om_smem(&s_ws[slot][tid * 16u]), ws_tile + (uint64_t)kb * OHS_TILE + tid * 16u, true);
        }
    };
    auto load_a = [&](uint32_t kb) {
        const uint32_t slot = kb % OHS_STAGES;
        if (tid < OHS_ROWS * 2u) {
            om_cp16(om_smem(&s_a[slot][ohs_off(a_row, a_half)]), a_src + kb * 32u, a_live);
        }
        if (tid < OHS_ROWS) {
            s_as[slot][tid] = y0 + tid < rows ? __ldg(act_scales + (uint64_t)(y0 + tid) * OHS_KB + kb) : 0u;
        }
    };

    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (uint32_t kb = 0; kb + 1u < OHS_STAGES; ++kb) load_w(kb);
    OPT_PDL_WAIT();
#pragma unroll
    for (uint32_t kb = 0; kb + 1u < OHS_STAGES; ++kb) {
        load_a(kb);
        om_commit();
    }
    for (uint32_t kb = 0; kb < OHS_KB; ++kb) {
        om_wait<OHS_STAGES - 2u>();
        __syncthreads();
        if (kb + OHS_STAGES - 1u < OHS_KB) {
            load_w(kb + OHS_STAGES - 1u);
            load_a(kb + OHS_STAGES - 1u);
        }
        om_commit();
        const uint32_t slot = kb % OHS_STAGES;
        uint32_t b[2][2];
        {
            const uint32_t n = warp * 16u + 8u * (lane >> 4) + (lane & 7u);
            om_ldsm4(om_smem(&s_w[slot][ohs_off(n, (lane >> 3) & 1u)]), b[0][0], b[0][1], b[1][0], b[1][1]);
        }
#pragma unroll
        for (uint32_t mt = 0; mt < 2u; ++mt) {
            if (mt < row_tiles) {
                const uint32_t row = mt * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
                uint32_t af[4];
                om_ldsm4(om_smem(&s_a[slot][ohs_off(row, lane >> 4)]), af[0], af[1], af[2], af[3]);
                const uint32_t sfa = s_as[slot][mt * 16u + (lane >> 2) + 8u * (lane & 1u)];
#pragma unroll
                for (uint32_t nt = 0; nt < 2u; ++nt) {
                    const uint32_t sfb = s_ws[slot][warp * 16u + nt * 8u + (lane >> 2)];
                    om_mma_e4m3(acc[mt][nt], af, b[nt][0], b[nt][1], sfa, sfb);
                }
            }
        }
    }
    om_wait<0>();

    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t v0 = n0 + warp * 16u + 2u * q;
    float4 c[2][2];
#pragma unroll
    for (uint32_t nt = 0; nt < 2u; ++nt)
#pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t v = v0 + nt * 8u + e;
            c[nt][e] = v < vocab ? __ldg(reinterpret_cast<const float4 *>(coef) + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    float best[2][2];
#pragma unroll
    for (uint32_t mt = 0; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t half = 0; half < 2u; ++half) {
            best[mt][half] = -OHS_INF;
            const uint32_t y = y0 + mt * 16u + g + 8u * half;
            if (mt >= row_tiles || y >= rows) continue;
            const float4 row_meta = *reinterpret_cast<const float4 *>(meta + 4u * y);
            const OhsNoise noise = ohs_noise(y, inv_t, seed, pos0, row_params);
            const bool tempered = noise.inv_t > 0.0f && noise.inv_t < OHS_INF;
            const bool row_bad = !(row_meta.x < OHS_INF);
#pragma unroll
            for (uint32_t nt = 0; nt < 2u; ++nt) {
#pragma unroll
                for (uint32_t e = 0; e < 2u; ++e) {
                    const uint32_t v = v0 + nt * 8u + e;
                    if (v >= vocab) continue;
                    const float p = acc[mt][nt][2u * half + e];
                    const bool bad = row_bad || !(c[nt][e].x < OHS_INF) || !(p == p);
                    const float bound = c[nt][e].x * row_meta.x + c[nt][e].y * row_meta.y +
                                        1e-4f * c[nt][e].y * row_meta.x + 1e-12f;
                    float hi = bad ? OHS_INF : p + bound;
                    float lower = bad ? -OHS_INF : p - bound;
                    if (noise.inv_t != 0.0f) {
                        if (!bad && tempered) {
                            const float gn = opt_sample_gumbel(noise.seed, noise.pos, id_base + v);
                            hi = fmaf(hi, noise.inv_t, gn);
                            lower = fmaf(lower, noise.inv_t, gn);
                        } else {
                            hi = OHS_INF;
                            lower = -OHS_INF;
                        }
                    }
                    upper[(uint64_t)y * vocab + v] = hi;
                    if (lower > best[mt][half]) best[mt][half] = lower;
                }
            }
        }
    }
#pragma unroll
    for (uint32_t mt = 0; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t half = 0; half < 2u; ++half) {
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best[mt][half], o);
                if (other > best[mt][half]) best[mt][half] = other;
            }
            if (q == 0u) s_lo[warp][mt * 16u + g + 8u * half] = best[mt][half];
        }
    }
    __syncthreads();
    if (tid < live) {
        float m = s_lo[0][tid];
#pragma unroll
        for (uint32_t k = 1; k < 8u; ++k)
            if (s_lo[k][tid] > m) m = s_lo[k][tid];
        tile_lo[(uint64_t)(y0 + tid) * tiles + tile] = m;
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// Truncated sampling (top-k / top-p): one row's slice statistics for the host cut.
// ---------------------------------------------------------------------------------------------
#define OR_TOPC 128u
#define OR_TOPC_THREADS 1024u
#define OR_TOPC_WARPS (OR_TOPC_THREADS / 32u)
#define OR_TOPC_WORDS (2u + 2u * OR_TOPC)

// The order-preserving key of a logit: a larger float has a larger key.
__device__ __forceinline__ uint32_t or_topc_key(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Row y's slot ([OR_TOPC_WORDS] u32): [0] the slice's largest logit, [1] the sum over the slice of
// exp((logit - largest) * inv_t), then OR_TOPC (logit bits, global id) pairs: the slice's OR_TOPC
// largest logits, ties to the lower id, in no particular order. The C-th largest key comes from a
// four-pass byte radix select; thread t owns the contiguous ids [t * per, (t + 1) * per), so a
// block prefix over the per-thread tie counts orders the tied ids ascending. Every reduction runs
// in one fixed order, so the slot is the same bytes on every run. Grid rows, block 1024.
extern "C" __global__ void __launch_bounds__(OR_TOPC_THREADS) opt_rows_topc(
    const float *__restrict__ logits_all,  // [rows][vocab]
    const uint32_t vocab,
    const float inv_t_all,
    const uint32_t id_base,
    uint32_t *__restrict__ slot_all,       // [rows][OR_TOPC_WORDS]
    const uint32_t *__restrict__ row_params) {  // opt_rows_lm_head's, or null: inv_t_all
    OPT_PDL_ENTRY();
    __shared__ uint32_t s_hist[256];
    __shared__ float s_red[OR_TOPC_WARPS];
    __shared__ uint32_t s_scan[OR_TOPC_WARPS];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_want;
    __shared__ uint32_t s_written;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t y = blockIdx.x;
    const float inv_t = row_params != nullptr ? __uint_as_float(row_params[4u * y]) : inv_t_all;
    const float *logits = logits_all + (uint64_t)y * vocab;
    uint32_t *slot = slot_all + (uint64_t)y * OR_TOPC_WORDS;
    const uint32_t per = (vocab + OR_TOPC_THREADS - 1u) / OR_TOPC_THREADS;
    const uint32_t lo = t * per < vocab ? t * per : vocab;
    const uint32_t hi = lo + per < vocab ? lo + per : vocab;

    // The slice maximum.
    float m = -3.402823466e38f;
    for (uint32_t v = lo; v < hi; ++v) m = fmaxf(m, logits[v]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0u) s_red[warp] = m;
    __syncthreads();
    m = s_red[0];
    for (uint32_t k = 1; k < OR_TOPC_WARPS; ++k) m = fmaxf(m, s_red[k]);
    __syncthreads();

    // The slice normaliser relative to the maximum, at the request's temperature.
    float z = 0.0f;
    for (uint32_t v = lo; v < hi; ++v) z += expf((logits[v] - m) * inv_t);
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (lane == 0u) s_red[warp] = z;
    __syncthreads();
    if (t == 0u) {
        float total = 0.0f;
        for (uint32_t k = 0; k < OR_TOPC_WARPS; ++k) total += s_red[k];
        slot[0] = __float_as_uint(m);
        slot[1] = __float_as_uint(total);
        s_prefix = 0u;
        s_want = OR_TOPC;
        s_written = 0u;
    }
    __syncthreads();

    // The OR_TOPC-th largest key, one byte per pass from the top.
    uint32_t mask = 0u;
    for (int pass = 3; pass >= 0; --pass) {
        const uint32_t shift = (uint32_t)pass * 8u;
        for (uint32_t b = t; b < 256u; b += OR_TOPC_THREADS) s_hist[b] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        for (uint32_t v = lo; v < hi; ++v) {
            const uint32_t key = or_topc_key(logits[v]);
            if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0u) {
            uint32_t want = s_want;
            for (int b = 255; b >= 0; --b) {
                const uint32_t count = s_hist[b];
                if (count >= want) {
                    s_prefix = prefix | ((uint32_t)b << shift);
                    break;
                }
                want -= count;
            }
            s_want = want;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t kth = s_prefix;
    const uint32_t ties_wanted = s_want;
    const uint32_t above = OR_TOPC - ties_wanted;

    // The keys above the cut, in any order, then the tied keys in ascending id order.
    uint32_t ties = 0u;
    for (uint32_t v = lo; v < hi; ++v) {
        const float value = logits[v];
        const uint32_t key = or_topc_key(value);
        if (key > kth) {
            const uint32_t at = atomicAdd(&s_written, 1u);
            slot[2u + 2u * at] = __float_as_uint(value);
            slot[3u + 2u * at] = id_base + v;
        } else if (key == kth) {
            ++ties;
        }
    }
    uint32_t before = ties;
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t other = __shfl_up_sync(0xffffffffu, before, o);
        if (lane >= (uint32_t)o) before += other;
    }
    if (lane == 31u) s_scan[warp] = before;
    __syncthreads();
    uint32_t base = 0u;
    for (uint32_t k = 0; k < warp; ++k) base += s_scan[k];
    uint32_t rank = base + before - ties;
    for (uint32_t v = lo; v < hi && rank < ties_wanted; ++v) {
        const float value = logits[v];
        if (or_topc_key(value) == kth) {
            const uint32_t at = above + rank;
            slot[2u + 2u * at] = __float_as_uint(value);
            slot[3u + 2u * at] = id_base + v;
            ++rank;
        }
    }
}

// L2 prefetch of up to four weight spans (address, bytes; a zero length skips the span) as 32 KB
// bulk prefetches from one warp. It runs on the side stream while the run's stream waits in an
// all-reduce, so the next kernels' weights arrive while DRAM would otherwise idle. A hint: nothing
// waits on it and nothing it reads is written during the run.
extern "C" __global__ void opt_rows_prefetch_l2(
    const uint64_t a0, const uint64_t n0, const uint64_t a1, const uint64_t n1,
    const uint64_t a2, const uint64_t n2, const uint64_t a3, const uint64_t n3,
    const volatile unsigned long long *ctrl, const uint64_t seq, const uint32_t poll_mask,
    const uint32_t abort_idx) {
    const uint64_t address[4] = {a0, a1, a2, a3};
    const uint64_t length[4] = {n0, n1, n2, n3};
    constexpr uint64_t CHUNK = 8192u;
    const uint32_t lane = threadIdx.x;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + lane;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    auto rdma_done = [&]() -> bool {
        if (ctrl == nullptr) return false;
        const bool here = ((poll_mask & (1u << lane)) == 0u) || ctrl[lane] >= seq;
        if (__all_sync(0xffffffffu, here)) return true;
        bool aborted = false;
        if (lane == 0u && ctrl[abort_idx] != 0ull) aborted = true;
        return __any_sync(0xffffffffu, aborted);
    };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        // Rounded inward to 16 bytes, so the prefetch never touches bytes outside the span.
        const uint64_t begin = (address[s] + 15ull) & ~15ull;
        const uint64_t end = (address[s] + length[s]) & ~15ull;
        if (end <= begin) continue;
        for (uint64_t base = begin; base < end; base += stride * CHUNK) {
            if (rdma_done()) return;
            const uint64_t at = base + tid * CHUNK;
            if (at < end) {
                const uint32_t bytes = (uint32_t)(end - at < CHUNK ? end - at : CHUNK);
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(at), "r"(bytes) : "memory");
            }
        }
    }
}

// hc_pre_collapse_bf16 over several rows in one launch: grid (dim / 256, k, groups), 256 threads.
// Output row g k + r is source row g group_stride + r: the stream's four copies mixed by its pre_mix
// row in ascending copy order and narrowed to bf16, the one-row kernel's arithmetic. Block (0, 0, 0)
// zeroes *certified_count (when given), as every one-row launch did.
#if defined(SPARK_INSTANCE_OPT_ROWS_HC_PRE_COLLAPSE_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_rows_hc_pre_collapse(
    const float *__restrict__ pre_mix_all, const float *__restrict__ stream_all,
    __nv_bfloat16 *__restrict__ out_all, uint32_t *__restrict__ certified_count,
    const uint32_t group_stride) {
    OPT_PDL_ENTRY();
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col == 0u && blockIdx.y == 0u && blockIdx.z == 0u && certified_count != nullptr) *certified_count = 0u;
    if (col >= OR_S_HIDDEN) return;
    const uint64_t row = (uint64_t)blockIdx.z * group_stride + blockIdx.y;
    const uint64_t out = (uint64_t)blockIdx.z * gridDim.y + blockIdx.y;
    const float *pre_mix = pre_mix_all + row * OR_S_HC;
    const float *stream = stream_all + row * OR_S_WIDTH;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t copy = 0u; copy < OR_S_HC; ++copy) {
        acc = __fadd_rn(acc, __fmul_rn(pre_mix[copy], stream[copy * OR_S_HIDDEN + col]));
    }
    out_all[out * OR_S_HIDDEN + col] = __float2bfloat16_rn(acc);
}
#endif

// dst[0] = value: a host-chosen id written in stream order, without a host copy.
extern "C" __global__ void opt_rows_store_u32(uint32_t *__restrict__ dst, const uint32_t value) {
    OPT_PDL_ENTRY();
    if (threadIdx.x == 0u) dst[0] = value;
}

// ---------------------------------------------------------------------------------------------
// Embedding rows from device ids (the host all-gather of the owners' bf16 rows, on the device).
// ---------------------------------------------------------------------------------------------
#define OR_E_WORDS (OR_S_HIDDEN * 2u / 16u)

// Row r of `slot` is the embedding row of ids[r] when this rank owns it (ids[r] / vocab == rank);
// the rows other ranks own come from their slots. grid rows, block 256.
#if defined(SPARK_INSTANCE_OPT_ROWS_EMBED_OWN_HIDDEN)
extern "C" __global__ void opt_rows_embed_own(const uint4 *__restrict__ embed, const uint32_t *__restrict__ ids, const uint32_t rank, const uint32_t vocab, uint4 *__restrict__ slot) {
    OPT_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    const uint32_t token = ids[r];
    if (token / vocab != rank) return;
    const uint4 *src = embed + (uint64_t)(token % vocab) * OR_E_WORDS;
    uint4 *dst = slot + (uint64_t)r * OR_E_WORDS;
    for (uint32_t i = threadIdx.x; i < OR_E_WORDS; i += blockDim.x) dst[i] = src[i];
}
#endif

// Row r's stream: rows below n are ids[r]'s row from its owner's slot of the exchanged gather
// (`[world][n][hidden]` bf16), rows from n on are `noise` (f32); each is widened to f32 and copied
// over the hc axis, and the row's pre mix is the identity seed (begin_position's layout).
// grid rows, block 256.
#if defined(SPARK_INSTANCE_OPT_ROWS_EMBED_STREAM_HIDDEN)
extern "C" __global__ void opt_rows_embed_stream(const uint2 *__restrict__ gather, const uint32_t *__restrict__ ids, const uint32_t n, const uint32_t vocab, const float4 *__restrict__ noise, float4 *__restrict__ stream, float *__restrict__ pre_mix) {
    OPT_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    const uint32_t quads = OR_S_HIDDEN / 4u;
    float4 *dst = stream + (uint64_t)r * OR_S_HC * quads;
    const uint2 *src = nullptr;
    if (r < n) src = gather + ((uint64_t)(ids[r] / vocab) * n + r) * quads;
    for (uint32_t q = threadIdx.x; q < quads; q += blockDim.x) {
        float4 v;
        if (src != nullptr) {
            const uint2 w = src[q];
            v = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
        } else {
            v = noise[q];
        }
#pragma unroll
        for (uint32_t c = 0; c < OR_S_HC; ++c) dst[c * quads + q] = v;
    }
    if (threadIdx.x < OR_S_HC) pre_mix[r * OR_S_HC + threadIdx.x] = threadIdx.x == 0u ? 1.0f : 0.0f;
}
#endif

// opt_rows_embed_stream's rows from the whole embedding table on this rank (`[vocab][hidden]`
// bf16) instead of an exchanged gather: rows below n are ids[r]'s row, rows from n on `noise`.
// grid rows, block 256.
#if defined(SPARK_INSTANCE_OPT_ROWS_EMBED_TABLE_HIDDEN)
extern "C" __global__ void opt_rows_embed_table(const uint2 *__restrict__ table, const uint32_t *__restrict__ ids, const uint32_t n, const float4 *__restrict__ noise, float4 *__restrict__ stream, float *__restrict__ pre_mix) {
    OPT_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    const uint32_t quads = OR_S_HIDDEN / 4u;
    float4 *dst = stream + (uint64_t)r * OR_S_HC * quads;
    const uint2 *src = r < n ? table + (uint64_t)ids[r] * quads : nullptr;
    for (uint32_t q = threadIdx.x; q < quads; q += blockDim.x) {
        float4 v;
        if (src != nullptr) {
            const uint2 w = src[q];
            v = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
        } else {
            v = noise[q];
        }
#pragma unroll
        for (uint32_t c = 0; c < OR_S_HC; ++c) dst[c * quads + q] = v;
    }
    if (threadIdx.x < OR_S_HC) pre_mix[r * OR_S_HC + threadIdx.x] = threadIdx.x == 0u ? 1.0f : 0.0f;
}
#endif

// ---------------------------------------------------------------------------------------------
// Engram wkv over up to 8 rows (opt_engram_wkv arithmetic per row, one weight read).
// ---------------------------------------------------------------------------------------------

// Outputs row_base .. row_end of out_width (a rank's slice when split), written at
// out_all[y * out_stride + (row - row_base)].
#define OR_E_MAXR 8
extern "C" __global__ void __launch_bounds__(256) opt_rows_engram_wkv(
    const uint8_t *__restrict__ act_codes_all,     // [rows][inner]
    const uint8_t *__restrict__ act_scales_all,    // [rows][inner/32]
    const uint8_t *__restrict__ weight,
    const uint8_t *__restrict__ weight_scales,
    __nv_bfloat16 *__restrict__ out_all,           // [rows][out_stride]
    const uint32_t out_width,
    const uint32_t inner,
    const uint32_t rows,
    const uint32_t row_base,
    const uint32_t row_end,
    const uint32_t out_stride) {
    OPT_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = row_base + blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= row_end || row >= out_width) return;
    const uint32_t k_blocks = inner / 32u;
    const uint8_t *weight_row = weight + (uint64_t)row * inner;
    const uint8_t *scale_row = weight_scales + (uint64_t)(row / 32u) * k_blocks;
    // OR_E_MAXR rows at a time; a later group re-reads the weight row (from L2).
    for (uint32_t y0 = 0u; y0 < rows; y0 += OR_E_MAXR) {
        const uint32_t live_rows = rows - y0 < OR_E_MAXR ? rows - y0 : OR_E_MAXR;
        const uint8_t *act_codes = act_codes_all + (uint64_t)y0 * inner;
        const uint8_t *act_scales = act_scales_all + (uint64_t)y0 * k_blocks;
        __nv_bfloat16 *out = out_all + (uint64_t)y0 * out_stride;
        float acc[OR_E_MAXR];
#pragma unroll
        for (int y = 0; y < OR_E_MAXR; ++y) acc[y] = 0.0f;
#pragma unroll 2
        for (uint32_t base = 0; base < inner; base += 512u) {
            const uint32_t col = base + 16u * lane;
            float wf[16];
            bool live = col < inner;
            if (live) {
                const uint4 wv = or_ldw_nc(weight_row + col);
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) or_e4m3x4(ww[k], wf + 4 * k);
            }
            const uint32_t kb = col / 32u;
            const float wscale = live ? spark_ue8m0_decode(scale_row[kb]) : 0.0f;
#pragma unroll
            for (int y = 0; y < OR_E_MAXR; ++y) {
                if ((uint32_t)y >= live_rows) break;
                float d = 0.0f;
                if (live) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(act_codes + (uint64_t)y * inner + col));
                    const uint32_t aa[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float af[4];
                        or_e4m3x4(aa[k], af);
#pragma unroll
                        for (int j = 0; j < 4; ++j) d = fmaf(af[j], wf[4 * k + j], d);
                    }
                }
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                if ((lane & 1u) == 0u && live) {
                    acc[y] = __fadd_rn(acc[y], __fmul_rn(__fmul_rn(d, spark_ue8m0_decode(act_scales[(uint64_t)y * k_blocks + kb])), wscale));
                }
            }
        }
#pragma unroll
        for (int y = 0; y < OR_E_MAXR; ++y) {
            if ((uint32_t)y >= live_rows) break;
            float a = acc[y];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0u) out[(uint64_t)y * out_stride + (row - row_base)] = __float2bfloat16_rn(a);
        }
    }
}

// opt_rows_engram_wkv_s: opt_rows_engram_wkv with the rows' activations staged once per block and
//   two outputs a warp. Per 512-wide K chunk the block widens up to 16 rows' E4M3 codes to f16 in
//   shared memory (and their scales to f32); lane l of a warp then reads its 16 values of each row
//   there and runs opt_engram_wkv's chain on them for both of its outputs: the 16 products in
//   order from zero on the mixed-precision FMA (E4M3 is exact in f16, the products exact in f32,
//   so each is the f32 FMA's rounding), the pair sum with lane l ^ 1, the scaled add into the even
//   lane's accumulator, and the warp's tree at the end. So every output is the single-row kernel's
//   bits. Grid ceil((row_end - row_base) / 16), 256 threads; rows past 16 take further passes.
#define OR_ES_K 512u

// Lane l's 32 staged bytes (16 f16) hold its values 8 h .. 8 h + 7 at 16 (h ^ (l / 4 % 2)), so the
// eight lanes of a 16-byte phase fall in distinct banks.
__device__ __forceinline__ uint32_t or_es_half(uint32_t l, uint32_t h) {
    return l * 32u + ((h ^ ((l >> 2) & 1u)) << 4);
}

__device__ __forceinline__ uint32_t or_es_e4m3x2(uint32_t two) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)(two & 0xffffu)));
    return h;
}

// c + a.lo * b.lo, then + a.hi * b.hi, on f16x2 pairs: two single-rounding f32 FMAs.

template <uint32_t OR_ES_ROWS>
__device__ __forceinline__ void or_engram_wkv_staged(
    const uint8_t *__restrict__ act_codes_all, const uint8_t *__restrict__ act_scales_all,
    const uint8_t *__restrict__ weight, const uint8_t *__restrict__ weight_scales,
    __nv_bfloat16 *__restrict__ out_all, const uint32_t out_width, const uint32_t inner,
    const uint32_t rows, const uint32_t row_base, const uint32_t row_end, const uint32_t out_stride) {
    __shared__ __align__(16) uint8_t s_act[OR_ES_ROWS * OR_ES_K * 2u];
    __shared__ float s_scale[OR_ES_ROWS * (OR_ES_K / 32u)];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t k_blocks = inner / 32u;
    const uint32_t out0 = row_base + blockIdx.x * 16u + warp * 2u;
    const bool live_out[2] = {out0 < row_end && out0 < out_width, out0 + 1u < row_end && out0 + 1u < out_width};
    for (uint32_t y0 = 0u; y0 < rows; y0 += OR_ES_ROWS) {
        const uint32_t live_rows = rows - y0 < OR_ES_ROWS ? rows - y0 : OR_ES_ROWS;
        float acc[2][OR_ES_ROWS];
#pragma unroll
        for (int o = 0; o < 2; ++o)
#pragma unroll
            for (int y = 0; y < (int)OR_ES_ROWS; ++y) acc[o][y] = 0.0f;
        for (uint32_t base = 0u; base < inner; base += OR_ES_K) {
            __syncthreads();
            // Thread t widens row t / 32's lane-t % 32 group of 16 codes, eight rows apart.
            for (uint32_t i = threadIdx.x; i < OR_ES_ROWS * 32u; i += 256u) {
                const uint32_t y = i >> 5;
                const uint32_t l = i & 31u;
                const uint32_t col = base + 16u * l;
                uint4 u = make_uint4(0u, 0u, 0u, 0u);
                if (y < live_rows && col < inner)
                    u = __ldg(reinterpret_cast<const uint4 *>(act_codes_all + (uint64_t)(y0 + y) * inner + col));
                uint8_t *row = s_act + y * (OR_ES_K * 2u);
                *reinterpret_cast<uint4 *>(row + or_es_half(l, 0u)) =
                    make_uint4(or_es_e4m3x2(u.x), or_es_e4m3x2(u.x >> 16), or_es_e4m3x2(u.y), or_es_e4m3x2(u.y >> 16));
                *reinterpret_cast<uint4 *>(row + or_es_half(l, 1u)) =
                    make_uint4(or_es_e4m3x2(u.z), or_es_e4m3x2(u.z >> 16), or_es_e4m3x2(u.w), or_es_e4m3x2(u.w >> 16));
            }
            for (uint32_t i = threadIdx.x; i < OR_ES_ROWS * (OR_ES_K / 32u); i += 256u) {
                const uint32_t y = i / (OR_ES_K / 32u);
                const uint32_t kb = base / 32u + i % (OR_ES_K / 32u);
                s_scale[i] = y < live_rows && kb < k_blocks
                                 ? spark_ue8m0_decode(act_scales_all[(uint64_t)(y0 + y) * k_blocks + kb])
                                 : 0.0f;
            }
            __syncthreads();
            const uint32_t col = base + 16u * lane;
            const bool live = col < inner;
            const uint32_t kb = col / 32u;
            uint32_t w[2][8];
            float wscale[2];
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                wscale[o] = 0.0f;
                if (live && live_out[o]) {
                    wv = or_ldw_nc(weight + (uint64_t)(out0 + o) * inner + col);
                    wscale[o] = spark_ue8m0_decode(weight_scales[(uint64_t)((out0 + o) / 32u) * k_blocks + kb]);
                }
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    w[o][2 * k] = or_es_e4m3x2(ww[k]);
                    w[o][2 * k + 1] = or_es_e4m3x2(ww[k] >> 16);
                }
            }
#pragma unroll
            for (uint32_t y = 0; y < OR_ES_ROWS; ++y) {
                if (y >= live_rows) break;
                const uint8_t *row = s_act + y * (OR_ES_K * 2u);
                const uint4 lo = *reinterpret_cast<const uint4 *>(row + or_es_half(lane, 0u));
                const uint4 hi = *reinterpret_cast<const uint4 *>(row + or_es_half(lane, 1u));
                const uint32_t a[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                float d[2] = {0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    d[0] = or_es_fma2(a[j], w[0][j], d[0]);
                    d[1] = or_es_fma2(a[j], w[1][j], d[1]);
                }
                const float ascale = s_scale[y * (OR_ES_K / 32u) + lane / 2u];
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    d[o] += __shfl_xor_sync(0xffffffffu, d[o], 1);
                    if ((lane & 1u) == 0u && live && live_out[o])
                        acc[o][y] = __fadd_rn(acc[o][y], __fmul_rn(__fmul_rn(d[o], ascale), wscale[o]));
                }
            }
        }
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (!live_out[o]) continue;
#pragma unroll
            for (uint32_t y = 0; y < OR_ES_ROWS; ++y) {
                if (y >= live_rows) break;
                float a = acc[o][y];
#pragma unroll
                for (int s = 16; s > 0; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
                if (lane == 0u) out_all[(uint64_t)(y0 + y) * out_stride + (out0 + o - row_base)] = __float2bfloat16_rn(a);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) opt_rows_engram_wkv_s(
    const uint8_t *__restrict__ act_codes_all,     // [rows][inner]
    const uint8_t *__restrict__ act_scales_all,    // [rows][inner/32]
    const uint8_t *__restrict__ weight,
    const uint8_t *__restrict__ weight_scales,
    __nv_bfloat16 *__restrict__ out_all,           // [rows][out_stride]
    const uint32_t out_width,
    const uint32_t inner,
    const uint32_t rows,
    const uint32_t row_base,
    const uint32_t row_end,
    const uint32_t out_stride) {
    OPT_PDL_ENTRY();
    or_engram_wkv_staged<16u>(act_codes_all, act_scales_all, weight, weight_scales, out_all, out_width, inner, rows,
                              row_base, row_end, out_stride);
}

// [world][rows] chunks of chunk_vecs at a src_pitch_vecs pitch (the split wkv's gathered slices,
// or the first chunk_vecs of each rank's Engram rows) -> rows at a dst_pitch_vecs pitch, rank r's
// chunk at r * chunk_vecs; 16-byte moves. The split wkv's pitches are chunk_vecs and
// world * chunk_vecs.
extern "C" __global__ void __launch_bounds__(256) opt_rows_rank_permute(
    const uint4 *__restrict__ src, uint4 *__restrict__ dst, const uint32_t rows,
    const uint32_t chunk_vecs, const uint32_t world, const uint32_t src_pitch_vecs,
    const uint32_t dst_pitch_vecs) {
    OPT_PDL_ENTRY();
    const uint32_t total = world * rows * chunk_vecs;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const uint32_t v = i % chunk_vecs;
        const uint32_t y = (i / chunk_vecs) % rows;
        const uint32_t r = i / (chunk_vecs * rows);
        dst[(uint64_t)y * dst_pitch_vecs + r * chunk_vecs + v] =
            src[((uint64_t)r * rows + y) * src_pitch_vecs + v];
    }
}

// ---------------------------------------------------------------------------------------------
// Activation quantiser and shared SwiGLU (layer_seams' kernels with the PDL entry)
// ---------------------------------------------------------------------------------------------
// w8a8_prologue_bf16_e4m3 over [rows][cols] bf16, a warp per MX block instead of a thread: lane i
// reads the block's value i, the warp takes the amax by shuffles (a max, so the same value in any
// order; a NaN never wins a > compare in either form, and 0 seeds both), and each lane encodes its
// own value with the block's scale. Grid ceil(rows * cols / 32 / 8), 256 threads.
extern "C" __global__ void __launch_bounds__(256) opt_rows_prologue_bf16(
    const __nv_bfloat16 *__restrict__ normed, uint8_t *__restrict__ codes,
    uint8_t *__restrict__ scales, const uint32_t cols, const uint32_t rows) {
    OPT_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t block = blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    const uint32_t blocks_per_row = cols / SPARK_M4_QUANT_BLOCK;
    if (block >= blocks_per_row * rows) return;
    const uint32_t row = block / blocks_per_row;
    const uint32_t within = block % blocks_per_row;
    const uint64_t at = (uint64_t)row * cols + (uint64_t)within * SPARK_M4_QUANT_BLOCK + lane;
    const float value = __bfloat162float(normed[at]);
    const float magnitude = value < 0.0f ? -value : value;
    float amax = magnitude > 0.0f ? magnitude : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, o);
        amax = other > amax ? other : amax;
    }
    const uint8_t scale = spark_act_quant_scale_code(amax);
    const float inverse = __fdiv_rn(1.0f, spark_ue8m0_decode(scale));
    if (lane == 0u) scales[(uint64_t)row * blocks_per_row + within] = scale;
    codes[at] = spark_fp8_e4m3_encode(__fmul_rn(value, inverse));
}

// shared_swiglu_f32 with the PDL entry: out = silu(clamped gate) * clamped up, per element.
//
// With `released` set it is the released expert's (model.py:843-853, D254: DeepSeek's five released BF16/fp8 boundaries): gate and up are the
// BF16 outputs of w1 and w3, widened; the product is rounded to BF16 (`x.to(dtype)`) and then
// takes w2's act_quant, 32-value blocks with ue8m0 scales and E4M3 codes. Each output is the code's
// value times its scale, exact in f32, so w2's f32-activation GEMV reads the quantised activation.
// A warp's 32 lanes are one block: `inter` (rows * cols) and each row's cols are whole blocks.
template <bool FP8_OUT>
__device__ __forceinline__ void or_shared_swiglu_body(
    const void *__restrict__ gate_in, const void *__restrict__ up_in, void *__restrict__ out,
    uint8_t *__restrict__ scales_out, const float limit, const uint32_t inter, const uint32_t released) {
    OPT_PDL_ENTRY();
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= inter) return;
    float g, u;
    if (released != 0u) {
        g = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(gate_in)[index]);
        u = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(up_in)[index]);
    } else {
        g = reinterpret_cast<const float *>(gate_in)[index];
        u = reinterpret_cast<const float *>(up_in)[index];
    }
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float silu = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    const float value = __fmul_rn(silu, u);
    if constexpr (!FP8_OUT) {
        if (released == 0u) {
            reinterpret_cast<float *>(out)[index] = value;
            return;
        }
    }
    const float h = or_bf16_round(value);
    float amax = h < 0.0f ? -h : h;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, offset);
        amax = other > amax ? other : amax;
    }
    const uint8_t scale_code = spark_act_quant_scale_code(amax);
    const float scale = spark_ue8m0_decode(scale_code);
    float scaled = __fdiv_rn(h, scale);
    scaled = scaled > SPARK_M4_ACT_E4M3_MAX ? SPARK_M4_ACT_E4M3_MAX : scaled;
    scaled = scaled < -SPARK_M4_ACT_E4M3_MAX ? -SPARK_M4_ACT_E4M3_MAX : scaled;
    const uint8_t code = spark_fp8_e4m3_encode(scaled);
    if constexpr (FP8_OUT) {
        reinterpret_cast<uint8_t *>(out)[index] = code;
        if ((threadIdx.x & 31u) == 0u) scales_out[index >> 5] = scale_code;
    } else {
        reinterpret_cast<float *>(out)[index] = __fmul_rn(spark_fp8_e4m3_decode(code), scale);
    }
}

#if defined(SPARK_INSTANCE_OPT_ROWS_SHARED_SWIGLU_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_rows_shared_swiglu(
    const void *__restrict__ gate_in, const void *__restrict__ up_in, float *__restrict__ out,
    const float limit, const uint32_t inter, const uint32_t released) {
    or_shared_swiglu_body<false>(gate_in, up_in, out, nullptr, limit, inter, released);
}
#endif

#if defined(SPARK_INSTANCE_OPT_ROWS_SHARED_SWIGLU_FP8_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_rows_shared_swiglu_fp8(
    const void *__restrict__ gate_in, const void *__restrict__ up_in, uint8_t *__restrict__ codes_out,
    uint8_t *__restrict__ scales_out, const float limit, const uint32_t inter) {
    or_shared_swiglu_body<true>(gate_in, up_in, codes_out, scales_out, limit, inter, 1u);
}
#endif

// ---------------------------------------------------------------------------------------------
// Host-weight GEMVs over rows
// ---------------------------------------------------------------------------------------------
// b12x_hostw_gemv_m1's body once per row (grid cols/32 x rows, one warp per block): row y reads
// a_all + y * a_stride and writes out_all + y * out_stride elements, and its chain is the M = 1
// kernel's own, so each row is bit-identical to that row's single-row launch.
// The included host-weight body takes its reduction bound from its own instance macros; these
// aliases compile its entry points with this image's hidden argument too.
#if !defined(SPARK_INSTANCE_B12X_HOSTW_GEMV_M1_BF16W_SM121_HIDDEN)
#define SPARK_INSTANCE_B12X_HOSTW_GEMV_M1_BF16W_SM121_HIDDEN \
    SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_HIDDEN
#define SPARK_INSTANCE_B12X_HOSTW_GEMV_M1_BF16W_F32O_SM121_HIDDEN \
    SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_F32O_HIDDEN
#define SPARK_INSTANCE_B12X_HOSTW_GEMV_M1_F32W_F32O_SM121_HIDDEN \
    SPARK_INSTANCE_OPT_ROWS_HOSTW_F32W_F32O_HIDDEN
#endif
#include "b12x_hostw_gemv_m1_sm121.cu"

template <typename W, bool k_out_f32>
__device__ __forceinline__ void or_hostw_rows(const float *a_all, const W *w, void *out_all,
                                              uint32_t cols, uint32_t inner, uint32_t a_stride,
                                              uint32_t out_stride) {
    const uint64_t y = blockIdx.y;
    uint8_t *out = reinterpret_cast<uint8_t *>(out_all) + y * out_stride * (k_out_f32 ? 4u : 2u);
    spark_hw_gemv_m1_body<W, k_out_f32>(a_all + y * a_stride, w, out, 1u, cols, inner, nullptr, 0u,
                                        0u);
}

#if defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_HIDDEN)
extern "C" __global__ void __launch_bounds__(32) opt_rows_hostw_bf16w(
    const float *a_all, const __nv_bfloat16 *__restrict__ w, void *out_all, const uint32_t cols,
    const uint32_t inner, const uint32_t a_stride, const uint32_t out_stride) {
    OPT_PDL_ENTRY();
    or_hostw_rows<__nv_bfloat16, false>(a_all, w, out_all, cols, inner, a_stride, out_stride);
}
#endif

#if defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_F32O_HIDDEN)
extern "C" __global__ void __launch_bounds__(32) opt_rows_hostw_bf16w_f32o(
    const float *a_all, const __nv_bfloat16 *__restrict__ w, void *out_all, const uint32_t cols,
    const uint32_t inner, const uint32_t a_stride, const uint32_t out_stride) {
    OPT_PDL_ENTRY();
    or_hostw_rows<__nv_bfloat16, true>(a_all, w, out_all, cols, inner, a_stride, out_stride);
}
#endif

#if defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_F32W_F32O_HIDDEN)
extern "C" __global__ void __launch_bounds__(32) opt_rows_hostw_f32w_f32o(
    const float *a_all, const float *__restrict__ w, void *out_all, const uint32_t cols,
    const uint32_t inner, const uint32_t a_stride, const uint32_t out_stride) {
    OPT_PDL_ENTRY();
    or_hostw_rows<float, true>(a_all, w, out_all, cols, inner, a_stride, out_stride);
}
#endif

// The f32-output forms into a ring of `ring_rows` positions of [cols] f32: row y writes the ring row
// of its position at the lane offset, out_base + offset + (position % ring_rows) * cols, with
// {offset, position} the row table's row y (null: offset 0, position p0 + y). Every lane's
// compressor rows in one launch.
template <typename W>
__device__ __forceinline__ void or_hostw_ring(const float *a_all, const W *w, uint8_t *out_base,
                                              uint32_t cols, uint32_t inner, uint32_t a_stride,
                                              const uint64_t *row_tab, uint32_t p0,
                                              uint32_t ring_rows) {
    const uint64_t y = blockIdx.y;
    const uint64_t offset = row_tab != nullptr ? __ldg(row_tab + 2u * y) : 0u;
    const uint64_t position = row_tab != nullptr ? __ldg(row_tab + 2u * y + 1u) : p0 + y;
    uint8_t *out = out_base + offset + (position % ring_rows) * cols * 4u;
    spark_hw_gemv_m1_body<W, true>(a_all + y * a_stride, w, out, 1u, cols, inner, nullptr, 0u, 0u);
}

#if defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_F32O_RING_HIDDEN)
extern "C" __global__ void __launch_bounds__(32) opt_rows_hostw_bf16w_f32o_ring(
    const float *a_all, const __nv_bfloat16 *__restrict__ w, uint8_t *out_base,
    const uint32_t cols, const uint32_t inner, const uint32_t a_stride, const uint64_t *row_tab,
    const uint32_t p0, const uint32_t ring_rows) {
    OPT_PDL_ENTRY();
    or_hostw_ring<__nv_bfloat16>(a_all, w, out_base, cols, inner, a_stride, row_tab, p0, ring_rows);
}
#endif

#if defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_F32W_F32O_RING_HIDDEN)
extern "C" __global__ void __launch_bounds__(32) opt_rows_hostw_f32w_f32o_ring(
    const float *a_all, const float *__restrict__ w, uint8_t *out_base, const uint32_t cols,
    const uint32_t inner, const uint32_t a_stride, const uint64_t *row_tab, const uint32_t p0,
    const uint32_t ring_rows) {
    OPT_PDL_ENTRY();
    or_hostw_ring<float>(a_all, w, out_base, cols, inner, a_stride, row_tab, p0, ring_rows);
}
#endif

// D24/ec9: multi-row B12x BF16->F32 projection reading each weight matrix ONCE for up to 8 rows
// per pass with 1 warp/CTA (32 threads), explicit register double-buffering (STACK:0), and
// Split-PDL weight prefetch. Accumulates K-blocks in exact serial order (0-ULP bit-identical to
// opt_rows_hostw_bf16w_f32o[_ring]) while fusing wkv + wgate into one 2*n_tiles grid launch.
#if defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_BF16W_F32O_MR_HIDDEN)
extern "C" __global__ void __launch_bounds__(32) opt_rows_hostw_bf16w_f32o_mr(
    const float *__restrict__ a_all, const __nv_bfloat16 *__restrict__ w0,
    const __nv_bfloat16 *__restrict__ w1, uint8_t *out0_base, uint8_t *out1_base,
    const uint32_t cols, const uint32_t inner, const uint32_t a_stride, const uint32_t rows,
    const uint64_t *row_tab, const uint32_t p0, const uint32_t ring_rows) {
    OPT_PDL_LAUNCH();
    const uint32_t n_tiles = cols / SPARK_HW_GEMV_OUTPUTS_PER_TILE;
    const bool second = (blockIdx.x >= n_tiles);
    const uint32_t tile_n = second ? (blockIdx.x - n_tiles) : blockIdx.x;
    const __nv_bfloat16 *__restrict__ w = second ? w1 : w0;
    uint8_t *out_base = second ? out1_base : out0_base;
    if (w == nullptr || tile_n >= n_tiles || inner % SPARK_M4_QUANT_BLOCK != 0u) {
        OPT_PDL_WAIT();
        return;
    }
    const uint32_t lane = threadIdx.x;
    const uint32_t col = tile_n * SPARK_HW_GEMV_OUTPUTS_PER_TILE + lane;
    const uint32_t k_blocks = inner / SPARK_M4_QUANT_BLOCK;
    const __nv_bfloat16 *column = w + (uint64_t)tile_n * k_blocks * SPARK_HW_GEMV_TILE_VALUES +
                                  (uint64_t)lane * SPARK_HW_GEMV_LANE_VALUES;
    __shared__ __align__(16) float s_a[8][32];

    uint4 cur[4], nxt[4];
    auto load_blk = [&](uint32_t kb, uint4 (&dst)[4]) {
        const uint4 *src = reinterpret_cast<const uint4 *>(
            column + (uint64_t)kb * SPARK_HW_GEMV_TILE_VALUES);
#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) dst[v] = spark_hw_gemv_load128(src + v);
    };

    if (k_blocks > 0u) load_blk(0u, cur);
    OPT_PDL_WAIT();

    for (uint32_t y0 = 0u; y0 < rows; y0 += 8u) {
        const uint32_t live = (rows - y0 < 8u) ? (rows - y0) : 8u;
        if (y0 > 0u && k_blocks > 0u) load_blk(0u, cur);
        float acc[8];
#pragma unroll
        for (uint32_t y = 0u; y < 8u; ++y) acc[y] = 0.0f;

        for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
            if (kb + 1u < k_blocks) load_blk(kb + 1u, nxt);
            const uint32_t k_base = kb * 32u;
            for (uint32_t y = 0u; y < live; ++y) {
                s_a[y][lane] = __ldg(a_all + (uint64_t)(y0 + y) * a_stride + k_base + lane);
            }
            __syncwarp(0xffffffffu);
            const uint32_t *words = reinterpret_cast<const uint32_t *>(cur);
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t word = words[i];
                const float lo = spark_bits_float((word & 0xffffu) << 16);
                const float hi = spark_bits_float(word & 0xffff0000u);
#pragma unroll
                for (uint32_t y = 0u; y < 8u; ++y) {
                    if (y < live) {
                        acc[y] = __fadd_rn(acc[y], __fmul_rn(s_a[y][2u * i], lo));
                        acc[y] = __fadd_rn(acc[y], __fmul_rn(s_a[y][2u * i + 1u], hi));
                    }
                }
            }
            if (kb + 1u < k_blocks) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) cur[v] = nxt[v];
            }
        }
        for (uint32_t y = 0u; y < live; ++y) {
            const uint64_t row_idx = (uint64_t)(y0 + y);
            if (ring_rows != 0u) {
                const uint64_t offset = row_tab != nullptr ? __ldg(row_tab + 2u * row_idx) : 0u;
                const uint64_t position =
                    row_tab != nullptr ? __ldg(row_tab + 2u * row_idx + 1u) : ((uint64_t)p0 + row_idx);
                float *dst = reinterpret_cast<float *>(
                    out_base + offset + (position % ring_rows) * (uint64_t)cols * 4u);
                dst[col] = acc[y];
            } else {
                float *dst = reinterpret_cast<float *>(out_base) + row_idx * cols;
                dst[col] = acc[y];
            }
        }
    }
}
#endif

// D24/ec8: 8-warp split-K B12x BF16 weights_proj (cols == 32) fused with
// scale_index_weights_bf16_to_f32. Explicit register double-buffering (STACK:0) + Split-PDL,
// reducing 160 K-blocks to 20 K-blocks per warp. Grid (rows, 1, 1), 256 threads.
#if defined(SPARK_INSTANCE_OPT_ROWS_HOSTW_WEIGHTS_F32_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_rows_hostw_weights_f32(
    const float *__restrict__ a_all, const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ out_f32, const uint32_t inner, const uint32_t a_stride,
    const uint32_t rows, const uint32_t factor_bits) {
    OPT_PDL_LAUNCH();
    constexpr uint32_t WARPS = 8u;
    const uint32_t y = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (y >= rows || inner % SPARK_M4_QUANT_BLOCK != 0u) {
        OPT_PDL_WAIT();
        return;
    }
    const uint32_t k_blocks = inner / SPARK_M4_QUANT_BLOCK;
    const __nv_bfloat16 *column = w + (uint64_t)lane * SPARK_HW_GEMV_LANE_VALUES;
    const float *a_row = a_all + (uint64_t)y * a_stride;
    __shared__ float s_a[WARPS][32];
    __shared__ float s_red[WARPS][32];

    uint4 cur[4], nxt[4];
    auto load_blk = [&](uint32_t kb, uint4 (&dst)[4]) {
        const uint4 *src = reinterpret_cast<const uint4 *>(
            column + (uint64_t)kb * SPARK_HW_GEMV_TILE_VALUES);
#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) dst[v] = spark_hw_gemv_load128(src + v);
    };

    if (warp < k_blocks) load_blk(warp, cur);
    OPT_PDL_WAIT();

    float acc = 0.0f;
    for (uint32_t kb = warp; kb < k_blocks; kb += WARPS) {
        const uint32_t next_kb = kb + WARPS;
        if (next_kb < k_blocks) load_blk(next_kb, nxt);
        s_a[warp][lane] = __ldg(a_row + kb * SPARK_M4_QUANT_BLOCK + lane);
        __syncwarp(0xffffffffu);
        const uint32_t *words = reinterpret_cast<const uint32_t *>(cur);
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t word = words[i];
            const float lo = spark_bits_float((word & 0xffffu) << 16);
            const float hi = spark_bits_float(word & 0xffff0000u);
            acc = __fadd_rn(acc, __fmul_rn(s_a[warp][2u * i], lo));
            acc = __fadd_rn(acc, __fmul_rn(s_a[warp][2u * i + 1u], hi));
        }
        if (next_kb < k_blocks) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) cur[v] = nxt[v];
        }
    }
    s_red[warp][lane] = acc;
    __syncthreads();
    if (warp == 0u) {
        float total = s_red[0][lane];
#pragma unroll
        for (uint32_t q = 1u; q < WARPS; ++q) total = __fadd_rn(total, s_red[q][lane]);
        const float narrowed = __bfloat162float(__float2bfloat16_rn(total));
        const float scaled = __fmul_rn(narrowed, __uint_as_float(factor_bits));
        out_f32[(uint64_t)y * 32u + lane] = __bfloat162float(__float2bfloat16_rn(scaled));
    }
}
#endif
