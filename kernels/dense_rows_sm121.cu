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

// kernels/dense_rows_sm121.cu
//
// The dense format route's decode rows (crates/sparkflash-kernels/src/dense_format.rs): a BF16
// projection over at most DR_MAX_ROWS rows, one warp an output column. The shared tile
// (dense_format_sm121.cu) cuts 128 columns a block, which leaves a decode-sized projection a few
// dozen blocks to stream its weight with; here every column is its own warp, so a 512-column
// projection still spreads over 64 blocks. The weight is read once, through no L1 line; the rows
// are read through the cache by every warp.
//
// The arguments are dense_format_sm121.cu's (DF_ENTRY), so the route launches either with one
// argument list:
//
//   * `a` is [groups][tokens][inner] rows (a_tok_stride values a token, a_grp_stride a group),
//     f32 or BF16;
//   * `w` is [groups][cols][inner] row-major BF16 (w_grp_stride bytes a group); `ws` is unread;
//   * `out` is [groups][tokens][cols] (out_tok_stride values a token), f32 or BF16 rounded once
//     from the f32 sum.
//
// Grid (ceil(cols / 8), 1, groups), 256 threads. `inner` is a multiple of 8.

#include <cuda_bf16.h>
#include <stdint.h>

#include "opt_common_sm121.cuh"

#define DR_MAX_ROWS 8u
#define DR_THREADS 256u
#define DR_WARPS (DR_THREADS / 32u)

__device__ __forceinline__ float dr_dot8(uint4 w, const float *__restrict__ a, float acc) {
    const float4 lo = __ldg(reinterpret_cast<const float4 *>(a));
    const float4 hi = __ldg(reinterpret_cast<const float4 *>(a) + 1);
    acc = fmaf(opt_bf16lo(w.x), lo.x, acc);
    acc = fmaf(opt_bf16hi(w.x), lo.y, acc);
    acc = fmaf(opt_bf16lo(w.y), lo.z, acc);
    acc = fmaf(opt_bf16hi(w.y), lo.w, acc);
    acc = fmaf(opt_bf16lo(w.z), hi.x, acc);
    acc = fmaf(opt_bf16hi(w.z), hi.y, acc);
    acc = fmaf(opt_bf16lo(w.w), hi.z, acc);
    acc = fmaf(opt_bf16hi(w.w), hi.w, acc);
    return acc;
}

__device__ __forceinline__ float dr_dot8(uint4 w, const __nv_bfloat16 *__restrict__ a, float acc) {
    return opt_dot8_bf16(w, __ldg(reinterpret_cast<const uint4 *>(a)), acc);
}

__device__ __forceinline__ void dr_store(float *out, float value) { *out = value; }

__device__ __forceinline__ void dr_store(__nv_bfloat16 *out, float value) { *out = __float2bfloat16_rn(value); }

template <typename AT, typename OutT>
__device__ __forceinline__ void dr_project(const AT *__restrict__ a, const uint8_t *__restrict__ w,
                                           OutT *__restrict__ out, uint32_t cols, uint32_t inner,
                                           uint32_t tokens, uint64_t a_tok_stride, uint64_t out_tok_stride,
                                           uint64_t a_grp_stride, uint64_t out_grp_stride,
                                           uint64_t w_grp_stride) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * DR_WARPS + (threadIdx.x >> 5);
    if (col >= cols || tokens > DR_MAX_ROWS) return;
    const uint64_t group = blockIdx.z;
    const AT *rows = a + group * a_grp_stride;
    const uint4 *weight =
        reinterpret_cast<const uint4 *>(w + group * w_grp_stride + (uint64_t)col * inner * 2u);
    float acc[DR_MAX_ROWS];
#pragma unroll
    for (uint32_t t = 0; t < DR_MAX_ROWS; ++t) acc[t] = 0.0f;
    const uint32_t steps = inner >> 3;
#pragma unroll 4
    for (uint32_t s = lane; s < steps; s += 32u) {
        const uint4 wv = opt_ldw(weight + s);
#pragma unroll
        for (uint32_t t = 0; t < DR_MAX_ROWS; ++t) {
            if (t < tokens) acc[t] = dr_dot8(wv, rows + t * a_tok_stride + (uint64_t)s * 8u, acc[t]);
        }
    }
    OutT *dst = out + group * out_grp_stride + col;
#pragma unroll
    for (uint32_t t = 0; t < DR_MAX_ROWS; ++t) {
        if (t < tokens) {
            const float total = opt_warp_sum(acc[t]);
            if (lane == 0u) dr_store(dst + t * out_tok_stride, total);
        }
    }
}

#define DR_ENTRY(name, a_t, out_t)                                                            \
    extern "C" __global__ __launch_bounds__(DR_THREADS) void name(                            \
        const a_t *__restrict__ a, const uint8_t *__restrict__ w,                             \
        const void *__restrict__ ws, out_t *__restrict__ out, uint32_t cols, uint32_t inner,  \
        uint32_t tokens, uint64_t a_tok_stride, uint64_t out_tok_stride,                      \
        uint64_t a_grp_stride, uint64_t out_grp_stride, uint64_t w_grp_stride,                \
        uint64_t ws_grp_stride) {                                                             \
        (void)ws;                                                                             \
        (void)ws_grp_stride;                                                                  \
        dr_project<a_t, out_t>(a, w, out, cols, inner, tokens, a_tok_stride, out_tok_stride,  \
                               a_grp_stride, out_grp_stride, w_grp_stride);                   \
    }

// In crates/sparkflash-kernels/src/dense_format.rs DenseIo::ALL order.
DR_ENTRY(dense_rows_f32a_f32o_bf16_sm121, float, float)
DR_ENTRY(dense_rows_f32a_bf16o_bf16_sm121, float, __nv_bfloat16)
DR_ENTRY(dense_rows_bf16a_f32o_bf16_sm121, __nv_bfloat16, float)
DR_ENTRY(dense_rows_bf16a_bf16o_bf16_sm121, __nv_bfloat16, __nv_bfloat16)
