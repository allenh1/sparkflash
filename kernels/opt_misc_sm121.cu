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

// kernels/opt_misc_sm121.cu
//
// Small decode-step kernels that replace launch-per-item loops.
//
// opt_rope_heads_bf16: the q rope of every head of the rank in one launch, in place. Grid (heads,
//   tokens), one warp per head; the arithmetic is rope_rotate_bf16's (adjacent pairs, rounded
//   multiplies and adds, one bf16 rounding), so the result is bit-identical to the per-head launch.
//   With a row table ({lane offset, position} per token, the batched rows of several sequences)
//   token t's cos row is the table's row at its position instead.

#include "opt_pdl_sm121.cuh"
#include <cuda_bf16.h>
#include <stdint.h>

#include "m4_common_sm121.cuh"
#include "opt_common_sm121.cuh"

// The shared header's helpers, under the names this image used.
#define opt_m_e4m3x4 opt_e4m3x4
#define opt_m_ldw opt_ldw
#define opt_m_dot8 opt_dot8_bf16
#include "m4_activation_quant_sm121.cuh"

extern "C" __global__ void opt_rope_heads_bf16(
    __nv_bfloat16 *__restrict__ rows,   // [tokens][heads][head_width], rotated in place
    const float *__restrict__ cos,      // [tokens][pair_stride] (this position's cos at token 0)
    const float *__restrict__ sin,
    const uint32_t head_width,
    const uint32_t rope_head_dim,
    const uint32_t heads,
    const uint32_t pair_stride,          // floats between consecutive tokens' cos rows
    const uint64_t *__restrict__ row_tab) {  // null, or the batched rows (cos is the table base)
    OPT_PDL_ENTRY();
    const uint32_t head = blockIdx.x;
    const uint32_t token = blockIdx.y;
    __nv_bfloat16 *row = rows + ((uint64_t)token * heads + head) * head_width;
    const uint64_t at = row_tab == nullptr ? token : __ldg(row_tab + 2u * token + 1u);
    const float *c = cos + at * pair_stride;
    const float *s = sin + at * pair_stride;
    const uint32_t start = head_width - rope_head_dim;
    const uint32_t pairs = rope_head_dim >> 1u;
    for (uint32_t pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
        const float a = __bfloat162float(row[start + 2u * pair]);
        const float b = __bfloat162float(row[start + 2u * pair + 1u]);
        const float first = __fadd_rn(__fmul_rn(a, c[pair]), -__fmul_rn(b, s[pair]));
        const float second = __fadd_rn(__fmul_rn(a, s[pair]), __fmul_rn(b, c[pair]));
        row[start + 2u * pair] = __float2bfloat16_rn(first);
        row[start + 2u * pair + 1u] = __float2bfloat16_rn(second);
    }
}

// opt_rmsnorm_bf16: rmsnorm_sm121's ABI with one block of 256 per row instead of one thread. The
//   per-element expressions are the reference's (rounded square-and-add, inv = 1/sqrt(mean + eps),
//   (x * inv) * w, bf16 RNE); the sum of squares is a block tree instead of a serial scan.
__device__ __forceinline__ float opt_m_bf16lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float opt_m_bf16hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

extern "C" __global__ void __launch_bounds__(256) opt_rmsnorm_bf16(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out,
    const uint32_t rows,
    const uint32_t cols,
    const float eps,
    void *trace_ring,
    const uint32_t layer_id,
    const uint64_t step_seq) {
    OPT_PDL_ENTRY();
    (void)trace_ring; (void)layer_id; (void)step_seq;
    __shared__ float s_part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *x_row = x + (uint64_t)row * cols;
    __nv_bfloat16 *out_row = out + (uint64_t)row * cols;
    const uint32_t t = threadIdx.x;
    float sum = 0.0f;
    const bool vectorised = (cols & 7u) == 0u;
    if (vectorised) {
        const uint4 *xv = reinterpret_cast<const uint4 *>(x_row);
        for (uint32_t c = t; c < (cols >> 3); c += 256u) {
            const uint4 v = __ldg(xv + c);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float lo = opt_m_bf16lo(w[k]), hi = opt_m_bf16hi(w[k]);
                sum = __fadd_rn(sum, __fmul_rn(lo, lo));
                sum = __fadd_rn(sum, __fmul_rn(hi, hi));
            }
        }
    } else {
        for (uint32_t c = t; c < cols; c += 256u) {
            const float v = __bfloat162float(x_row[c]);
            sum = __fadd_rn(sum, __fmul_rn(v, v));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    if ((t & 31u) == 0u) s_part[t >> 5] = sum;
    __syncthreads();
    float total = s_part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) total = __fadd_rn(total, s_part[w]);
    const float mean = __fdiv_rn(total, (float)cols);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    if (vectorised) {
        const uint4 *xv = reinterpret_cast<const uint4 *>(x_row);
        const uint4 *wv = reinterpret_cast<const uint4 *>(weight);
        uint4 *ov = reinterpret_cast<uint4 *>(out_row);
        for (uint32_t c = t; c < (cols >> 3); c += 256u) {
            const uint4 v = __ldg(xv + c);
            const uint4 g = __ldg(wv + c);
            const uint32_t a[4] = {v.x, v.y, v.z, v.w};
            const uint32_t b[4] = {g.x, g.y, g.z, g.w};
            uint32_t o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float lo = __fmul_rn(__fmul_rn(opt_m_bf16lo(a[k]), inv), opt_m_bf16lo(b[k]));
                const float hi = __fmul_rn(__fmul_rn(opt_m_bf16hi(a[k]), inv), opt_m_bf16hi(b[k]));
                const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
                o[k] = *reinterpret_cast<const uint32_t *>(&pair);
            }
            ov[c] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    } else {
        for (uint32_t c = t; c < cols; c += 256u) {
                out_row[c] = __float2bfloat16_rn(
                    __fmul_rn(__fmul_rn(__bfloat162float(x_row[c]), inv), __bfloat162float(weight[c])));
            }
        }
}

// Fused RMS norm + MXFP8 block quantiser (one warp per 32-element block, bit-identical to
// opt_rmsnorm_bf16 followed by opt_rows_prologue_bf16). `out_bf16` may be null if callers do not
// read the unquantised normed buffer.
extern "C" __global__ void __launch_bounds__(256) opt_rmsnorm_quant_bf16(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out_bf16,
    uint8_t *__restrict__ out_codes,
    uint8_t *__restrict__ out_scales,
    const uint32_t rows,
    const uint32_t cols,
    const float eps) {
    OPT_PDL_ENTRY();
    __shared__ float s_part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *x_row = x + (uint64_t)row * cols;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    float sum = 0.0f;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x_row);
    for (uint32_t c = t; c < (cols >> 3); c += 256u) {
        const uint4 v = __ldg(xv + c);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float lo = opt_m_bf16lo(w[k]), hi = opt_m_bf16hi(w[k]);
            sum = __fadd_rn(sum, __fmul_rn(lo, lo));
            sum = __fadd_rn(sum, __fmul_rn(hi, hi));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    if (lane == 0u) s_part[warp] = sum;
    __syncthreads();
    float total = s_part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) total = __fadd_rn(total, s_part[w]);
    const float mean = __fdiv_rn(total, (float)cols);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    const uint32_t blocks = cols / SPARK_M4_QUANT_BLOCK;
    __nv_bfloat16 *out_b = out_bf16 != nullptr ? out_bf16 + (uint64_t)row * cols : nullptr;
    uint8_t *codes_row = out_codes + (uint64_t)row * cols;
    uint8_t *scales_row = out_scales + (uint64_t)row * blocks;
    for (uint32_t blk = warp; blk < blocks; blk += 8u) {
        const uint32_t col = blk * SPARK_M4_QUANT_BLOCK + lane;
        const float raw = __fmul_rn(__fmul_rn(__bfloat162float(x_row[col]), inv), __bfloat162float(weight[col]));
        const __nv_bfloat16 bval = __float2bfloat16_rn(raw);
        if (out_b != nullptr) out_b[col] = bval;
        const float qval = __bfloat162float(bval);
        const float mag = qval < 0.0f ? -qval : qval;
        float amax = mag > 0.0f ? mag : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            amax = other > amax ? other : amax;
        }
        const uint8_t scale = spark_act_quant_scale_code(amax);
        const float inverse = __fdiv_rn(1.0f, spark_ue8m0_decode(scale));
        if (lane == 0u) scales_row[blk] = scale;
        codes_row[col] = spark_fp8_e4m3_encode(__fmul_rn(qval, inverse));
    }
}

// opt_lm_head: cert_lm_head_sm121's ABI and grid (one block per 1024-entry chunk) computing every
//   logit exactly - warp per row, sixteen-byte weight loads, the hidden row in shared memory - so no
//   entry is pruned (certified is all zero and the count stays at the caller's zero). The chunk's
//   max/argmax keeps the reference tie rule (lower entry wins).
#define OPT_LM_HIDDEN 5120u
#define OPT_LM_THREADS 512u
#define OPT_LM_WARPS (OPT_LM_THREADS / 32u)
#define OPT_LM_CHUNK 1024u



#if defined(SPARK_INSTANCE_OPT_LM_HEAD_HIDDEN)
extern "C" __global__ void __launch_bounds__(OPT_LM_THREADS) opt_lm_head(
    const __nv_bfloat16 *__restrict__ hidden,
    const __nv_bfloat16 *__restrict__ w,
    const __nv_bfloat16 *__restrict__ w_block_max,
    float *__restrict__ logits,
    uint8_t *__restrict__ certified,
    unsigned int *__restrict__ certified_count,
    float *__restrict__ block_max,
    uint32_t *__restrict__ block_argmax,
    const uint32_t vocab,
    void *trace_ring,
    const uint32_t layer_id,
    const uint64_t step_seq) {
    OPT_PDL_ENTRY();
    (void)w_block_max; (void)certified_count; (void)trace_ring; (void)layer_id; (void)step_seq;
    __shared__ uint4 s_h[OPT_LM_HIDDEN / 8u];
    __shared__ float s_best[OPT_LM_WARPS];
    __shared__ uint32_t s_best_i[OPT_LM_WARPS];
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    for (uint32_t i = t; i < OPT_LM_HIDDEN / 8u; i += OPT_LM_THREADS) s_h[i] = reinterpret_cast<const uint4 *>(hidden)[i];
    __syncthreads();
    const uint32_t base = blockIdx.x * OPT_LM_CHUNK;
    float best = -3.402823466e38f;
    uint32_t best_i = 0xffffffffu;
    for (uint32_t r = warp; r < OPT_LM_CHUNK; r += OPT_LM_WARPS) {
        const uint32_t entry = base + r;
        if (entry >= vocab) break;
        const uint4 *row = reinterpret_cast<const uint4 *>(w + (uint64_t)entry * OPT_LM_HIDDEN);
        uint4 wv[20];
#pragma unroll
        for (uint32_t i = 0; i < 20u; ++i) wv[i] = opt_m_ldw(row + lane + 32u * i);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 20u; ++i) acc = opt_m_dot8(wv[i], s_h[lane + 32u * i], acc);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0u) { logits[entry] = acc; certified[entry] = 0u; }
        if (best_i == 0xffffffffu || acc > best) { best = acc; best_i = entry; }
    }
    if (lane == 0u) { s_best[warp] = best; s_best_i[warp] = best_i; }
    __syncthreads();
    if (t == 0u) {
        float v = s_best[0];
        uint32_t idx = s_best_i[0];
        for (uint32_t k = 1; k < OPT_LM_WARPS; ++k) {
            const uint32_t oi = s_best_i[k];
            if (oi == 0xffffffffu) continue;
            if (idx == 0xffffffffu || s_best[k] > v || (s_best[k] == v && oi < idx)) { v = s_best[k]; idx = oi; }
        }
        block_max[blockIdx.x] = v;
        block_argmax[blockIdx.x] = idx == 0xffffffffu ? 0u : idx;
    }
}
#endif

// opt_engram_wkv: engram_wkv_sm121's ABI and grid (warp per output row, 8 rows per block) with
//   sixteen-byte loads: lane l reads codes [16 l, 16 l + 16) of each 512-code step, the lane pair
//   folds one 32-code block, and the block's dot is scaled (dot * act_scale) * weight_scale as the
//   reference does before it joins the row sum. Only the summation order differs.
#include <cuda_fp16.h>



extern "C" __global__ void __launch_bounds__(256) opt_engram_wkv(
    const uint8_t *__restrict__ act_codes,
    const uint8_t *__restrict__ act_scales,
    const uint8_t *__restrict__ weight,
    const uint8_t *__restrict__ weight_scales,
    __nv_bfloat16 *__restrict__ out,
    const uint32_t out_width,
    const uint32_t inner,
    void *trace_ring,
    const uint32_t layer_id,
    const uint64_t step_seq) {
    OPT_PDL_ENTRY();
    (void)trace_ring; (void)layer_id; (void)step_seq;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= out_width) return;
    const uint32_t k_blocks = inner / 32u;
    const uint8_t *weight_row = weight + (uint64_t)row * inner;
    const uint8_t *scale_row = weight_scales + (uint64_t)(row / 32u) * k_blocks;
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t base = 0; base < inner; base += 512u) {
        const uint32_t col = base + 16u * lane;
        float d = 0.0f;
        if (col < inner) {
            const uint4 wv = opt_m_ldw(weight_row + col);
            const uint4 av = __ldg(reinterpret_cast<const uint4 *>(act_codes + col));
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t aa[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float wf[4], af[4];
                opt_m_e4m3x4(ww[k], wf);
                opt_m_e4m3x4(aa[k], af);
#pragma unroll
                for (int j = 0; j < 4; ++j) d = fmaf(af[j], wf[j], d);
            }
        }
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        if ((lane & 1u) == 0u && col < inner) {
            const uint32_t kb = col / 32u;
            acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(d, spark_ue8m0_decode(act_scales[kb])), spark_ue8m0_decode(scale_row[kb])));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0u) out[row] = __float2bfloat16_rn(acc);
}

// opt_kv_norm_rope: kv_norm_rope_bf16's ABI (one row) with a block of 256 instead of one thread. The
//   per-value expressions are the reference's; the sum of squares is a block tree.
extern "C" __global__ void __launch_bounds__(256) opt_kv_norm_rope(
    const __nv_bfloat16 *__restrict__ row,
    const __nv_bfloat16 *__restrict__ norm,
    const float eps,
    const float *__restrict__ cos,
    const float *__restrict__ sin,
    __nv_bfloat16 *__restrict__ out,
    const uint32_t head_width,
    const uint32_t rope_head_dim) {
    OPT_PDL_ENTRY();
    __shared__ float s_part[8];
    const uint32_t t = threadIdx.x;
    const uint32_t pairs = head_width >> 1u;
    const uint32_t *row2 = reinterpret_cast<const uint32_t *>(row);
    float sum = 0.0f;
    for (uint32_t p = t; p < pairs; p += 256u) {
        const uint32_t w = __ldg(row2 + p);
        const float a = opt_m_bf16lo(w), b = opt_m_bf16hi(w);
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
        float a = __fmul_rn(__fmul_rn(opt_m_bf16lo(w), inv), opt_m_bf16lo(n));
        float b = __fmul_rn(__fmul_rn(opt_m_bf16hi(w), inv), opt_m_bf16hi(n));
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
}

// opt_engram_gate_write: engram_gate_write_sm121's ABI with one block of 256 per hc copy (grid hc).
//   A copy's output only needs its own gate, so the copies are independent; the three sums are block
//   trees instead of a serial scan. Gate arithmetic is the reference's.
extern "C" __global__ void __launch_bounds__(256) opt_engram_gate_write(
    const __nv_bfloat16 *__restrict__ kv,
    const __nv_bfloat16 *__restrict__ stream,
    const float *__restrict__ product,
    __nv_bfloat16 *__restrict__ out,
    float *__restrict__ gates,
    const uint32_t dim,
    const uint32_t hc,
    const float eps,
    void *trace_ring,
    const uint32_t layer_id,
    const uint64_t step_seq) {
    OPT_PDL_ENTRY();
    (void)trace_ring; (void)layer_id; (void)step_seq;
    __shared__ float s_part[3][8];
    __shared__ float s_gate;
    const uint32_t copy = blockIdx.x;
    if (copy >= hc) return;
    const uint32_t t = threadIdx.x;
    const uint32_t *h2 = reinterpret_cast<const uint32_t *>(stream + (uint64_t)copy * dim);
    const uint32_t *k2 = reinterpret_cast<const uint32_t *>(kv + (uint64_t)copy * dim);
    const float2 *p2 = reinterpret_cast<const float2 *>(product + (uint64_t)copy * dim);
    float hs = 0.0f, ks = 0.0f, dot = 0.0f;
    for (uint32_t p = t; p < (dim >> 1); p += 256u) {
        const uint32_t hw = __ldg(h2 + p), kw = __ldg(k2 + p);
        const float2 pr = __ldg(p2 + p);
        const float h0 = opt_m_bf16lo(hw), h1 = opt_m_bf16hi(hw);
        const float k0 = opt_m_bf16lo(kw), k1 = opt_m_bf16hi(kw);
        hs = __fadd_rn(__fadd_rn(hs, __fmul_rn(h0, h0)), __fmul_rn(h1, h1));
        ks = __fadd_rn(__fadd_rn(ks, __fmul_rn(k0, k0)), __fmul_rn(k1, k1));
        dot = __fadd_rn(__fadd_rn(dot, __fmul_rn(__fmul_rn(h0, pr.x), k0)), __fmul_rn(__fmul_rn(h1, pr.y), k1));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        hs = __fadd_rn(hs, __shfl_xor_sync(0xffffffffu, hs, o));
        ks = __fadd_rn(ks, __shfl_xor_sync(0xffffffffu, ks, o));
        dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, o));
    }
    if ((t & 31u) == 0u) { s_part[0][t >> 5] = hs; s_part[1][t >> 5] = ks; s_part[2][t >> 5] = dot; }
    __syncthreads();
    if (t == 0u) {
        float a = s_part[0][0], b = s_part[1][0], d = s_part[2][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) { a = __fadd_rn(a, s_part[0][w]); b = __fadd_rn(b, s_part[1][w]); d = __fadd_rn(d, s_part[2][w]); }
        const float dim_f = (float)dim;
        const float stream_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(a, dim_f), eps)));
        const float key_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(b, dim_f), eps)));
        const float rstd = __fmul_rn(stream_inv, key_inv);
        const float scale = __fdiv_rn(1.0f, __fsqrt_rn(dim_f));
        const float scaled_dot = __fmul_rn(__fmul_rn(d, rstd), scale);
        const float magnitude = fabsf(scaled_dot);
        const float clamped = magnitude > 1.0e-6f ? magnitude : 1.0e-6f;
        const float root = __fsqrt_rn(clamped);
        const float signed_root = scaled_dot < 0.0f ? -root : root;
        const float gate = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-signed_root)));
        s_gate = gate;
        gates[copy] = gate;
    }
    __syncthreads();
    const float gate = s_gate;
    const uint32_t *v2 = reinterpret_cast<const uint32_t *>(kv + (uint64_t)hc * dim);
    uint32_t *o2 = reinterpret_cast<uint32_t *>(out + (uint64_t)copy * dim);
    for (uint32_t p = t; p < (dim >> 1); p += 256u) {
        const uint32_t hw = __ldg(h2 + p), vw = __ldg(v2 + p);
        const __nv_bfloat162 r = __floats2bfloat162_rn(
            __fadd_rn(opt_m_bf16lo(hw), __fmul_rn(gate, opt_m_bf16lo(vw))),
            __fadd_rn(opt_m_bf16hi(hw), __fmul_rn(gate, opt_m_bf16hi(vw))));
        o2[p] = *reinterpret_cast<const uint32_t *>(&r);
    }
}

// opt_sum_ranks_bf16: the one-shot all-reduce's local fold. out[j] = bf16(sum over r = 0..world-1 in
//   rank order of row_r[j]), where row_r is `own` for this rank and gather[r * count ..] otherwise.
//   Every rank folds the same rows in the same order, so every rank gets the same bits.
extern "C" __global__ void __launch_bounds__(256) opt_sum_ranks_bf16(
    const __nv_bfloat16 *__restrict__ gather,
    const __nv_bfloat16 *__restrict__ own,
    __nv_bfloat16 *__restrict__ out,
    const uint32_t count,
    const uint32_t rank,
    const uint32_t world) {
    OPT_PDL_ENTRY();
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (2u * p >= count) return;
    const uint32_t *own2 = reinterpret_cast<const uint32_t *>(own);
    const uint32_t *g2 = reinterpret_cast<const uint32_t *>(gather);
    float a = 0.0f, b = 0.0f;
    for (uint32_t r = 0; r < world; ++r) {
        // __ldcg and not a plain load: on the exchange path `gather` is the peer rows this rank's
        // NIC wrote into host-mapped memory. A plain load may be served from L1, which the NIC does
        // not invalidate, and the same row set is re-read every second round - exactly the shape of
        // an intermittent wrong token. It keeps the arithmetic identical: same bits, same order,
        // only the cache operator changes.
        const uint32_t w = r == rank ? own2[p] : __ldcg(g2 + (uint64_t)r * (count >> 1) + p);
        a = __fadd_rn(a, opt_m_bf16lo(w));
        b = __fadd_rn(b, opt_m_bf16hi(w));
    }
    const __nv_bfloat162 o = __floats2bfloat162_rn(a, b);
    reinterpret_cast<uint32_t *>(out)[p] = *reinterpret_cast<const uint32_t *>(&o);
}

#include "opt_exchange_sm121.cuh"

// opt_pool_rows: pool_group_f32 over a chunk's completed compressor groups at once. Group i pools
//   rows i * ratio .. i * ratio + ratio - 1 of kv / score ([rows][head_dim] f32) into dest[i]; the
//   arithmetic per element is pool_group_f32's (the max, the ascending exp sum, the ascending
//   weighted sum with a division per row). Grid (ceil(head_dim / 128), groups), 128 threads.
__device__ __forceinline__ void opt_pool_element(const float *__restrict__ kv,
                                                 const float *__restrict__ score,
                                                 float *__restrict__ out, const uint32_t ratio,
                                                 const uint32_t head_dim, const uint32_t element) {
    float max = -__builtin_huge_valf();
    for (uint32_t row = 0; row < ratio; ++row) max = fmaxf(max, score[(uint64_t)row * head_dim + element]);
    if (!isfinite(max)) {
        out[element] = 0.0f;
        return;
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint32_t row = 0; row < ratio; ++row) total += expf(score[(uint64_t)row * head_dim + element] - max);
    for (uint32_t row = 0; row < ratio; ++row) {
        const float weight = expf(score[(uint64_t)row * head_dim + element] - max);
        const float normalised = total > 0.0f ? weight / total : 0.0f;
        acc += normalised * kv[(uint64_t)row * head_dim + element];
    }
    out[element] = acc;
}

extern "C" __global__ void __launch_bounds__(128) opt_pool_rows(
    const float *__restrict__ kv, const float *__restrict__ score, float *__restrict__ dest,
    const uint32_t ratio, const uint32_t head_dim) {
    OPT_PDL_ENTRY();
    const uint32_t element = blockIdx.x * blockDim.x + threadIdx.x;
    if (element >= head_dim) return;
    const uint64_t base = (uint64_t)blockIdx.y * ratio * head_dim;
    opt_pool_element(kv + base, score + base, dest + (uint64_t)blockIdx.y * head_dim, ratio,
                     head_dim, element);
}

// opt_k_norm_rows: k_norm_f32_to_bf16 over `rows` key rows, one thread per row with that kernel's
//   sequential sums, so every row is bit-identical to the single-row launch. Grid ceil(rows / 128).
extern "C" __global__ void __launch_bounds__(128) opt_k_norm_rows(
    const float *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out, const uint32_t cols, const float eps, const uint32_t rows) {
    OPT_PDL_ENTRY();
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || cols == 0u) return;
    const float *xr = x + (uint64_t)r * cols;
    __nv_bfloat16 *o = out + (uint64_t)r * cols;
    float sum = 0.0f;
    for (uint32_t c = 0u; c < cols; ++c) sum = __fadd_rn(sum, __fmul_rn(xr[c], xr[c]));
    const float mean = __fdiv_rn(sum, static_cast<float>(cols));
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    for (uint32_t c = 0u; c < cols; ++c) o[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(xr[c], inv), __bfloat162float(weight[c])));
}

// opt_bulk_engram_embed: engram_embed_sm121 over a chunk's rows at once. Row r's arena entry is
//   entries + r * stride (its scales at + scales_at); a thread re-quantises one 32-value block, which
//   shares one source scale, with that kernel's arithmetic, so every row is bit-identical to the
//   single-row launch. Grid (rows), 256 threads.
extern "C" __global__ void __launch_bounds__(256) opt_bulk_engram_embed(
    const uint8_t *__restrict__ entries, const uint64_t stride, const uint64_t scales_at,
    uint8_t *__restrict__ act_codes, uint8_t *__restrict__ act_scales, const uint32_t inner) {
    OPT_PDL_ENTRY();
    const uint32_t blocks = inner / SPARK_M4_QUANT_BLOCK;
    const uint8_t *codes = entries + (uint64_t)blockIdx.x * stride;
    const uint8_t *scales = codes + scales_at;
    uint8_t *out_codes = act_codes + (uint64_t)blockIdx.x * inner;
    uint8_t *out_scales = act_scales + (uint64_t)blockIdx.x * blocks;
    for (uint32_t block = threadIdx.x; block < blocks; block += blockDim.x) {
        const uint4 *src = reinterpret_cast<const uint4 *>(codes + block * SPARK_M4_QUANT_BLOCK);
        uint4 raw[2] = {__ldg(src), __ldg(src + 1)};
        const uint8_t *in = reinterpret_cast<const uint8_t *>(raw);
        const float source_scale = spark_ue8m0_decode(__ldg(scales + block));
        float values[SPARK_M4_QUANT_BLOCK];
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < SPARK_M4_QUANT_BLOCK; ++i) {
            const float value = __bfloat162float(
                __float2bfloat16_rn(__fmul_rn(spark_fp8_e4m3_decode(in[i]), source_scale)));
            values[i] = value;
            const float magnitude = value < 0.0f ? -value : value;
            amax = magnitude > amax ? magnitude : amax;
        }
        const uint8_t scale_code = spark_act_quant_scale_code(amax);
        out_scales[block] = scale_code;
        const float scale = spark_ue8m0_decode(scale_code);
        uint4 packed[2];
        uint8_t *out = reinterpret_cast<uint8_t *>(packed);
#pragma unroll
        for (uint32_t i = 0; i < SPARK_M4_QUANT_BLOCK; ++i) {
            float scaled = __fdiv_rn(values[i], scale);
            if (scaled > 448.0f) {
                scaled = 448.0f;
            }
            if (scaled < -448.0f) {
                scaled = -448.0f;
            }
            out[i] = spark_fp8_e4m3_encode(scaled);
        }
        uint4 *dst = reinterpret_cast<uint4 *>(out_codes + block * SPARK_M4_QUANT_BLOCK);
        dst[0] = packed[0];
        dst[1] = packed[1];
    }
}

// opt_engram_post_row: the Engram stage after the wkv for one row: the narrow, opt_engram_gate_write's
//   gates, the widen and engram_write_bf16. The row's stream ([hc][dim] f32) becomes bf16(stream +
//   gate[c] * value), its kv row is key [hc][dim] then value [dim] (bf16). Each copy's three sums take
//   opt_engram_gate_write's order (a thread's pairs, the warp's shuffle tree, then the 8 warps in
//   turn), so the row is bit-identical to the single-row launches. 256 threads; hc <= 4, dim even.
__device__ __forceinline__ void opt_engram_post_row(
    float *__restrict__ stream, const __nv_bfloat16 *__restrict__ kv,
    const float *__restrict__ product, const uint32_t dim, const uint32_t hc, const float eps) {
    __shared__ float s_part[4][3][8];
    __shared__ float s_gate[4];
    const uint32_t t = threadIdx.x;
    const uint32_t pairs = dim >> 1u;
    for (uint32_t copy = 0u; copy < hc; ++copy) {
        const float2 *s2 = reinterpret_cast<const float2 *>(stream + (uint64_t)copy * dim);
        const uint32_t *k2 = reinterpret_cast<const uint32_t *>(kv + (uint64_t)copy * dim);
        const float2 *p2 = reinterpret_cast<const float2 *>(product + (uint64_t)copy * dim);
        float hs = 0.0f, ks = 0.0f, dot = 0.0f;
        for (uint32_t p = t; p < pairs; p += 256u) {
            const float2 sv = s2[p];
            const uint32_t kw = __ldg(k2 + p);
            const float2 pr = __ldg(p2 + p);
            const float h0 = __bfloat162float(__float2bfloat16_rn(sv.x));
            const float h1 = __bfloat162float(__float2bfloat16_rn(sv.y));
            const float k0 = opt_m_bf16lo(kw), k1 = opt_m_bf16hi(kw);
            hs = __fadd_rn(__fadd_rn(hs, __fmul_rn(h0, h0)), __fmul_rn(h1, h1));
            ks = __fadd_rn(__fadd_rn(ks, __fmul_rn(k0, k0)), __fmul_rn(k1, k1));
            dot = __fadd_rn(__fadd_rn(dot, __fmul_rn(__fmul_rn(h0, pr.x), k0)),
                            __fmul_rn(__fmul_rn(h1, pr.y), k1));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            hs = __fadd_rn(hs, __shfl_xor_sync(0xffffffffu, hs, o));
            ks = __fadd_rn(ks, __shfl_xor_sync(0xffffffffu, ks, o));
            dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, o));
        }
        if ((t & 31u) == 0u) {
            s_part[copy][0][t >> 5] = hs;
            s_part[copy][1][t >> 5] = ks;
            s_part[copy][2][t >> 5] = dot;
        }
    }
    __syncthreads();
    if (t < hc) {
        float a = s_part[t][0][0], b = s_part[t][1][0], d = s_part[t][2][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            a = __fadd_rn(a, s_part[t][0][w]);
            b = __fadd_rn(b, s_part[t][1][w]);
            d = __fadd_rn(d, s_part[t][2][w]);
        }
        const float dim_f = (float)dim;
        const float stream_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(a, dim_f), eps)));
        const float key_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(b, dim_f), eps)));
        const float rstd = __fmul_rn(stream_inv, key_inv);
        const float scale = __fdiv_rn(1.0f, __fsqrt_rn(dim_f));
        const float scaled_dot = __fmul_rn(__fmul_rn(d, rstd), scale);
        const float magnitude = fabsf(scaled_dot);
        const float clamped = magnitude > 1.0e-6f ? magnitude : 1.0e-6f;
        const float root = __fsqrt_rn(clamped);
        const float signed_root = scaled_dot < 0.0f ? -root : root;
        s_gate[t] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-signed_root)));
    }
    __syncthreads();
    const uint32_t *v2 = reinterpret_cast<const uint32_t *>(kv + (uint64_t)hc * dim);
    for (uint32_t copy = 0u; copy < hc; ++copy) {
        const float gate = s_gate[copy];
        float2 *s2 = reinterpret_cast<float2 *>(stream + (uint64_t)copy * dim);
        for (uint32_t p = t; p < pairs; p += 256u) {
            const float2 sv = s2[p];
            const uint32_t vw = __ldg(v2 + p);
            float2 o;
            o.x = __bfloat162float(__float2bfloat16_rn(__fadd_rn(sv.x, __fmul_rn(gate, opt_m_bf16lo(vw)))));
            o.y = __bfloat162float(__float2bfloat16_rn(__fadd_rn(sv.y, __fmul_rn(gate, opt_m_bf16hi(vw)))));
            s2[p] = o;
        }
    }
}

// opt_bulk_engram_post: opt_engram_post_row over a chunk's rows at once, row r's stream at
//   stream_all + r * hc * dim and its kv row at kv_all + r * kv_stride; a row with live[r] == 0 is
//   left alone. Grid (rows), 256 threads.
extern "C" __global__ void __launch_bounds__(256) opt_bulk_engram_post(
    float *__restrict__ stream_all, const __nv_bfloat16 *__restrict__ kv_all,
    const float *__restrict__ product, const uint8_t *__restrict__ live, const uint32_t dim,
    const uint32_t hc, const float eps, const uint32_t kv_stride) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (live[row] == 0u || hc > 4u) return;
    opt_engram_post_row(stream_all + (uint64_t)row * hc * dim, kv_all + (uint64_t)row * kv_stride,
                        product, dim, hc, eps);
}

// opt_rows_engram_post: opt_bulk_engram_post over a rows step's rows (at most 64), row r live when
//   bit r of `live` is set: the flags travel with the launch, so the host can write the next step's
//   while this one is queued. Grid (rows), 256 threads.
extern "C" __global__ void __launch_bounds__(256) opt_rows_engram_post(
    float *__restrict__ stream_all, const __nv_bfloat16 *__restrict__ kv_all,
    const float *__restrict__ product, const uint64_t live, const uint32_t dim, const uint32_t hc,
    const float eps, const uint32_t kv_stride) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row >= 64u || ((live >> row) & 1u) == 0u || hc > 4u) return;
    opt_engram_post_row(stream_all + (uint64_t)row * hc * dim, kv_all + (uint64_t)row * kv_stride,
                        product, dim, hc, eps);
}

// ---------------------------------------------------------------------------------------------
// A rows step's completed compressor groups, every lane's at once
// ---------------------------------------------------------------------------------------------
// The group table has a row per completed group: {lane offset, first position}, where the group
// pools positions first .. first + ratio - 1 and is compressed row first / ratio of its lane, and the
// lane offset (the row table's) moves every lane region the bases point at to the group's lane.
// Without a table group g is the one at first position (g0 + g) * ratio of the bases' own lane.
// Each kernel is the single-group launch's arithmetic, so every group is bit-identical to the
// per-row chain's.
// The included compressor source carries its own instance macros (D.2). The group append is
// this cubin's compression entry, so its instance is the one that supplies the included released
// entries' shape; the proof cubin is a separate compile and never reaches this include.
#if defined(SPARK_INSTANCE_OPT_ROWS_GROUP_APPEND_HEAD_DIM)
#define SPARK_INSTANCE_COMPRESSED_APPEND_SM121_HIDDEN \
    SPARK_INSTANCE_OPT_ROWS_GROUP_APPEND_HIDDEN
#define SPARK_INSTANCE_COMPRESSED_APPEND_SM121_HEAD_DIM \
    SPARK_INSTANCE_OPT_ROWS_GROUP_APPEND_HEAD_DIM
#define SPARK_INSTANCE_COMPRESSED_APPEND_SM121_RATIO \
    SPARK_INSTANCE_OPT_ROWS_GROUP_APPEND_RATIO
#define SPARK_INSTANCE_COMPRESSED_APPEND_SM121_POSITIONS \
    SPARK_INSTANCE_OPT_ROWS_GROUP_APPEND_POSITIONS
#endif
#include "compressed_append_sm121.cu"

__device__ __forceinline__ void opt_group_at(const uint64_t *__restrict__ tab, const uint32_t g0,
                                             const uint32_t ratio, const uint32_t g,
                                             uint64_t &offset, uint64_t &first) {
    if (tab != nullptr) {
        offset = __ldg(tab + 2u * g);
        first = __ldg(tab + 2u * g + 1u);
    } else {
        offset = 0u;
        first = (uint64_t)(g0 + g) * ratio;
    }
}

// opt_rows_group_pool: opt_pool_rows over the groups of a table, group g's rows read from its
//   lane's compressor rings (kv / score, `ring_rows` positions of [head_dim] f32; a group never
//   wraps a ring) into dest[g]. Grid (ceil(head_dim / 128), groups), 128 threads.
extern "C" __global__ void __launch_bounds__(128) opt_rows_group_pool(
    const uint8_t *__restrict__ kv_base, const uint8_t *__restrict__ score_base,
    float *__restrict__ dest, const uint64_t *__restrict__ tab, const uint32_t g0,
    const uint32_t ratio, const uint32_t head_dim, const uint32_t ring_rows) {
    OPT_PDL_ENTRY();
    const uint32_t element = blockIdx.x * blockDim.x + threadIdx.x;
    if (element >= head_dim) return;
    uint64_t offset, first;
    opt_group_at(tab, g0, ratio, blockIdx.y, offset, first);
    const uint64_t at = offset + (first % ring_rows) * head_dim * 4u;
    opt_pool_element(reinterpret_cast<const float *>(kv_base + at),
                     reinterpret_cast<const float *>(score_base + at),
                     dest + (uint64_t)blockIdx.y * head_dim, ratio, head_dim, element);
}

// fp4_round_trip_bf16_to_f32's E8M0 ceiling scale code.
__device__ __forceinline__ uint8_t opt_e8m0_encode_ceil(float value) {
    if (!(value > 0.0f)) return 0u;
    const uint32_t bits = spark_float_bits(value);
    const uint32_t field = (bits >> 23) & 0xFFu;
    if (field == 0xFFu) return 255u;
    const uint32_t mantissa = bits & 0x007FFFFFu;
    int32_t exponent = static_cast<int32_t>(field) - 127 + (mantissa != 0u ? 1 : 0);
    int32_t code = exponent + 127;
    if (code < 0) code = 0;
    if (code > 254) code = 254;
    return static_cast<uint8_t>(code);
}

// opt_rows_group_keys: fp4_round_trip_bf16_to_f32 of each group's roped index key (src[g], [dim]
//   bf16) into the key row of its compressed row, keys_base + offset + (first / ratio) * dim f32.
//   Grid (groups), a thread per 32-value block.
extern "C" __global__ void opt_rows_group_keys(
    const __nv_bfloat16 *__restrict__ src, uint8_t *__restrict__ keys_base,
    const uint64_t *__restrict__ tab, const uint32_t g0, const uint32_t ratio,
    const uint32_t dim) {
    OPT_PDL_ENTRY();
    if (threadIdx.x >= dim / 32u) return;
    uint64_t offset, first;
    opt_group_at(tab, g0, ratio, blockIdx.x, offset, first);
    const __nv_bfloat16 *s = src + (uint64_t)blockIdx.x * dim + threadIdx.x * 32u;
    float *d = reinterpret_cast<float *>(keys_base + offset + (first / ratio) * dim * 4u) +
               threadIdx.x * 32u;
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = fabsf(__bfloat162float(s[i]));
        amax = v > amax ? v : amax;
    }
    const float floor_val = 6.0f * spark_bits_float(0x00800000u);
    const float floored = amax > floor_val ? amax : floor_val;
    const float max_inv = 1.0f / 6.0f;
    const uint8_t code = opt_e8m0_encode_ceil(__fmul_rn(floored, max_inv));
    const float scale = spark_ue8m0_decode(code);
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = __bfloat162float(s[i]);
        const float scaled = fminf(fmaxf(__fdiv_rn(v, scale), -6.0f), 6.0f);
        const uint8_t nibble = spark_fp4_e2m1_encode_fallback(scaled);
        d[i] = __fmul_rn(spark_fp4_e2m1_decode(nibble), scale);
    }
}

// opt_rows_group_append: compressed_append_sm121's body for each group's roped latent (latent[g],
//   [REF_DIM] f32) at store row `first` of its lane's codes / scales. Grid (groups), 256 threads.
extern "C" __global__ void __launch_bounds__(256) opt_rows_group_append(
    const float *__restrict__ latent, uint8_t *__restrict__ codes_base,
    uint8_t *__restrict__ scales_base, const uint64_t *__restrict__ tab, const uint32_t g0,
    const uint32_t ratio) {
    OPT_PDL_ENTRY();
    uint64_t offset, first;
    opt_group_at(tab, g0, ratio, blockIdx.x, offset, first);
    unsigned char *codes = codes_base + offset;
    unsigned char *scales = scales_base + offset;
    const unsigned tid = threadIdx.x;
    const unsigned store_row = static_cast<unsigned>(first);
    const float *__restrict__ values = latent + (size_t)blockIdx.x * REF_DIM;
    __shared__ float s_scale[REF_SCALE_BYTES];
    if (tid < REF_SCALE_BYTES) {
        const float *group = values + tid * REF_SCALE_GROUP;
        float amax = 0.0f;
        for (unsigned at = 0; at < REF_SCALE_GROUP; ++at) amax = fmaxf(amax, fabsf(group[at]));
        const float floored = fmaxf(amax, REF_AMAX_FLOOR);
        s_scale[tid] = ref_e4m3_decode(ref_e4m3_encode(floored / REF_E2M1_MAX));
        scales[store_row * REF_SCALE_BYTES + tid] =
            (unsigned char)ref_e4m3_encode(floored / REF_E2M1_MAX);
    }
    __syncthreads();
    if (tid < REF_CODE_BYTES) {
        const unsigned at = tid * 2u;
        const float scale = s_scale[at / REF_SCALE_GROUP];
        const float a = values[at] / scale;
        const float b = values[at + 1u] / scale;
        const unsigned code_a = ref_e2m1_encode(fminf(fmaxf(a, -REF_E2M1_MAX), REF_E2M1_MAX));
        const unsigned code_b = ref_e2m1_encode(fminf(fmaxf(b, -REF_E2M1_MAX), REF_E2M1_MAX));
        codes[store_row * REF_CODE_BYTES + tid] =
            (unsigned char)((code_a & 0xFu) | ((code_b & 0xFu) << 4));
    }
}

// opt_rows_group_fused: fuses a compressed-KV layer's entire completed-group write chain
// (pool + narrow + rmsnorm + widen + B12x wk_proj + k_norm + RoPE(key, latent) + FP4 round-trip
// index key + MXFP4 compressed_append) into one CTA per completed group (grid (groups), 256
// threads) for both linear steps (tree_desc == nullptr) and D1 tree steps (tree_desc != nullptr).
// Every rounding, reduction order, and scale floor reproduces the per-stage reference chain bit
// for bit (head_dim == 512, index_dim == 128).
#if defined(SPARK_INSTANCE_OPT_ROWS_GROUP_APPEND_HEAD_DIM)
extern "C" __global__ void __launch_bounds__(256) opt_rows_group_fused(
    uint8_t *__restrict__ ring_wkv_base,
    uint8_t *__restrict__ ring_wgate_base,
    const float *__restrict__ tree_wkv_owner,
    const float *__restrict__ tree_wgate_owner,
    const uint32_t *__restrict__ tree_desc,
    const uint64_t *__restrict__ tab,
    const uint32_t g0,
    const uint32_t ratio,
    const uint32_t ring_rows,
    const __nv_bfloat16 *__restrict__ norm_w,
    const __nv_bfloat16 *__restrict__ wk_w,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    const float *__restrict__ cos_base,
    const float *__restrict__ sin_base,
    const uint32_t rope_head_dim,
    const uint32_t pair_stride,
    const float eps,
    uint8_t *__restrict__ keys_base,
    uint8_t *__restrict__ codes_base,
    uint8_t *__restrict__ scales_base) {
    OPT_PDL_ENTRY();
    static_assert(REF_DIM == 512u, "opt_rows_group_fused requires head_dim == 512");
    __shared__ float s_buf[512];
    __shared__ float s_key[128];
    __shared__ __nv_bfloat16 s_kbf[128];
    __shared__ float s_scale[REF_SCALE_BYTES];
    __shared__ float s_inv;

    const uint32_t g = blockIdx.x;
    const uint32_t t = threadIdx.x;
    uint64_t lane_off = 0u;
    uint32_t src_kind = 0u;
    uint32_t rope_pos = 0u;
    uint32_t aux = 0u;
    uint32_t target_group = 0u;
    uint32_t store_row = 0u;
    if (tree_desc == nullptr) {
        uint64_t first = 0u;
        opt_group_at(tab, g0, ratio, g, lane_off, first);
        src_kind = 0u;
        rope_pos = static_cast<uint32_t>(first);
        target_group = static_cast<uint32_t>(first / ratio);
        store_row = static_cast<uint32_t>(first);
    } else {
        src_kind = tree_desc[4u * g + 0u];
        rope_pos = tree_desc[4u * g + 1u];
        aux = tree_desc[4u * g + 2u];
        target_group = tree_desc[4u * g + 3u];
        store_row = target_group * ratio;
    }

    // Stage 1: pool ratio rows + BF16 narrow (engram_narrow_bf16).
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t e = t + pass * 256u;
        float val = 0.0f;
        if (src_kind == 1u) {
            const uint32_t ring_slot = aux;
            const float root_kv = tree_wkv_owner[e];
            float *rwkv = reinterpret_cast<float *>(ring_wkv_base);
            rwkv[(uint64_t)ring_slot * 512u + e] = root_kv;
            float root_sc = 0.0f;
            if (ring_wgate_base != nullptr && tree_wgate_owner != nullptr) {
                root_sc = tree_wgate_owner[e];
                reinterpret_cast<float *>(ring_wgate_base)[(uint64_t)ring_slot * 512u + e] = root_sc;
            }
            if (ratio == 1u) {
                val = root_kv;
            } else {
                const uint32_t base_slot = rope_pos % ring_rows;
                const float *rwgate = reinterpret_cast<const float *>(ring_wgate_base);
                float mx = -__builtin_huge_valf();
                for (uint32_t r = 0u; r < ratio; ++r) {
                    const float sc = (r + 1u == ratio) ? root_sc : rwgate[(uint64_t)(base_slot + r) * 512u + e];
                    mx = fmaxf(mx, sc);
                }
                if (isfinite(mx)) {
                    float total = 0.0f;
                    float acc = 0.0f;
                    for (uint32_t r = 0u; r < ratio; ++r) {
                        const float sc = (r + 1u == ratio) ? root_sc : rwgate[(uint64_t)(base_slot + r) * 512u + e];
                        total += expf(sc - mx);
                    }
                    for (uint32_t r = 0u; r < ratio; ++r) {
                        const float sc = (r + 1u == ratio) ? root_sc : rwgate[(uint64_t)(base_slot + r) * 512u + e];
                        const float kv = (r + 1u == ratio) ? root_kv : rwkv[(uint64_t)(base_slot + r) * 512u + e];
                        const float w = expf(sc - mx);
                        acc += (total > 0.0f ? w / total : 0.0f) * kv;
                    }
                    val = acc;
                }
            }
        } else if (src_kind == 2u) {
            const uint32_t p_row = aux >> 16;
            const uint32_t row = aux & 0xffffu;
            if (ratio == 1u) {
                val = tree_wkv_owner[(uint64_t)row * 512u + e];
            } else {
                const float sc0 = tree_wgate_owner[(uint64_t)p_row * 512u + e];
                const float sc1 = tree_wgate_owner[(uint64_t)row * 512u + e];
                float mx = -__builtin_huge_valf();
                mx = fmaxf(mx, sc0);
                mx = fmaxf(mx, sc1);
                if (isfinite(mx)) {
                    const float w0 = expf(sc0 - mx);
                    const float w1 = expf(sc1 - mx);
                    const float total = w0 + w1;
                    float acc = 0.0f;
                    acc += (total > 0.0f ? w0 / total : 0.0f) * tree_wkv_owner[(uint64_t)p_row * 512u + e];
                    acc += (total > 0.0f ? w1 / total : 0.0f) * tree_wkv_owner[(uint64_t)row * 512u + e];
                    val = acc;
                }
            }
        } else {
            const uint64_t at = lane_off + (uint64_t)(rope_pos % ring_rows) * 512u * 4u;
            const float *kv_p = reinterpret_cast<const float *>(ring_wkv_base + at);
            if (ratio == 1u) {
                val = kv_p[e];
            } else {
                const float *sc_p = reinterpret_cast<const float *>(ring_wgate_base + at);
                float mx = -__builtin_huge_valf();
                for (uint32_t r = 0u; r < ratio; ++r) mx = fmaxf(mx, sc_p[(uint64_t)r * 512u + e]);
                if (isfinite(mx)) {
                    float total = 0.0f;
                    float acc = 0.0f;
                    for (uint32_t r = 0u; r < ratio; ++r) total += expf(sc_p[(uint64_t)r * 512u + e] - mx);
                    for (uint32_t r = 0u; r < ratio; ++r) {
                        const float w = expf(sc_p[(uint64_t)r * 512u + e] - mx);
                        acc += (total > 0.0f ? w / total : 0.0f) * kv_p[(uint64_t)r * 512u + e];
                    }
                    val = acc;
                }
            }
        }
        s_buf[e] = __bfloat162float(__float2bfloat16_rn(val));
    }
    __syncthreads();

    // Stage 2: exact opt_rmsnorm_bf16 8-warp reduction over 512 BF16 values (bit-identical to
    // rmsnorm_launch::launch with install_opt active).
    __shared__ float s_part[8];
    float rms_sum = 0.0f;
    if (t < 64u) {
        const float *chunk = s_buf + t * 8u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = chunk[k];
            rms_sum = __fadd_rn(rms_sum, __fmul_rn(v, v));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        rms_sum = __fadd_rn(rms_sum, __shfl_xor_sync(0xffffffffu, rms_sum, o));
    }
    if ((t & 31u) == 0u) s_part[t >> 5] = rms_sum;
    __syncthreads();
    float rms_total = s_part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) rms_total = __fadd_rn(rms_total, s_part[w]);
    const float norm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(rms_total, 512.0f), eps)));
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t e = t + pass * 256u;
        const float v = __fmul_rn(__fmul_rn(s_buf[e], norm_inv), __bfloat162float(norm_w[e]));
        s_buf[e] = __bfloat162float(__float2bfloat16_rn(v));
    }
    __syncthreads();

    // Stage 3: B12x tiled wk_proj [128 x 512] BF16 -> f32 (matches b12x_hostw_gemv_m1 bit-for-bit).
    if (t < 128u) {
        const uint32_t n_tile = t >> 5;
        const uint32_t n_local = t & 31u;
        const __nv_bfloat16 *col_w = wk_w + (uint64_t)n_tile * 16u * 1024u + (uint64_t)n_local * 32u;
        float acc = 0.0f;
        for (uint32_t kb = 0u; kb < 16u; ++kb) {
            const uint4 *src = reinterpret_cast<const uint4 *>(col_w + (uint64_t)kb * 1024u);
            const uint4 v0 = opt_m_ldw(src + 0u);
            const uint4 v1 = opt_m_ldw(src + 1u);
            const uint4 v2 = opt_m_ldw(src + 2u);
            const uint4 v3 = opt_m_ldw(src + 3u);
            const uint32_t words[16] = {
                v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
            };
            const float *a = s_buf + kb * 32u;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t w = words[i];
                const float lo = spark_bits_float((w & 0xffffu) << 16);
                const float hi = spark_bits_float(w & 0xffff0000u);
                acc = __fadd_rn(acc, __fmul_rn(a[2u * i], lo));
                acc = __fadd_rn(acc, __fmul_rn(a[2u * i + 1u], hi));
            }
        }
        s_key[t] = acc;
    }
    __syncthreads();

    // Stage 4: exact sequential k_norm [128] + RoPE(index_key[128], latent[512]).
    if (t == 0u) {
        float sum = 0.0f;
        for (uint32_t c = 0u; c < 128u; ++c) {
            const float v = s_key[c];
            sum = __fadd_rn(sum, __fmul_rn(v, v));
        }
        const float mean = __fdiv_rn(sum, 128.0f);
        s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    }
    __syncthreads();
    if (t < 128u) {
        s_kbf[t] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(s_key[t], s_inv), __bfloat162float(k_norm_w[t])));
    }
    __syncthreads();
    const uint32_t rpairs = rope_head_dim >> 1u;
    if (t < rpairs) {
        const float cv = cos_base[(uint64_t)rope_pos * pair_stride + t];
        const float sv = sin_base[(uint64_t)rope_pos * pair_stride + t];
        const uint32_t k0 = (128u - rope_head_dim) + 2u * t;
        const float ka = __bfloat162float(s_kbf[k0]);
        const float kb = __bfloat162float(s_kbf[k0 + 1u]);
        s_kbf[k0] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(ka, cv), -__fmul_rn(kb, sv)));
        s_kbf[k0 + 1u] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(ka, sv), __fmul_rn(kb, cv)));
        const uint32_t l0 = (512u - rope_head_dim) + 2u * t;
        const float la = s_buf[l0];
        const float lb = s_buf[l0 + 1u];
        s_buf[l0] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(__fmul_rn(la, cv), -__fmul_rn(lb, sv))));
        s_buf[l0 + 1u] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(__fmul_rn(la, sv), __fmul_rn(lb, cv))));
    }
    __syncthreads();

    // Stage 5: write FP4-round-tripped index_key[128] and MXFP4 compressed_append[512].
    if (t < 4u) {
        const __nv_bfloat16 *s = s_kbf + t * 32u;
        float *d = reinterpret_cast<float *>(keys_base + lane_off + (uint64_t)target_group * 128u * 4u) + t * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float v = fabsf(__bfloat162float(s[i]));
            amax = v > amax ? v : amax;
        }
        const float floor_val = 6.0f * spark_bits_float(0x00800000u);
        const float floored = amax > floor_val ? amax : floor_val;
        const uint8_t code = opt_e8m0_encode_ceil(__fmul_rn(floored, 1.0f / 6.0f));
        const float scale = spark_ue8m0_decode(code);
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float v = __bfloat162float(s[i]);
            const float scaled = fminf(fmaxf(__fdiv_rn(v, scale), -6.0f), 6.0f);
            const uint8_t nibble = spark_fp4_e2m1_encode_fallback(scaled);
            d[i] = __fmul_rn(spark_fp4_e2m1_decode(nibble), scale);
        }
    }
    if (t < REF_SCALE_BYTES) {
        const float *group = s_buf + t * REF_SCALE_GROUP;
        float amax = 0.0f;
        for (unsigned at = 0u; at < REF_SCALE_GROUP; ++at) amax = fmaxf(amax, fabsf(group[at]));
        const float floored = fmaxf(amax, REF_AMAX_FLOOR);
        const unsigned enc = ref_e4m3_encode(floored / REF_E2M1_MAX);
        s_scale[t] = ref_e4m3_decode(enc);
        (scales_base + lane_off)[(uint64_t)store_row * REF_SCALE_BYTES + t] = (unsigned char)enc;
    }
    __syncthreads();
    if (t < REF_CODE_BYTES) {
        const unsigned at = t * 2u;
        const float scale = s_scale[at / REF_SCALE_GROUP];
        const float a = s_buf[at] / scale;
        const float b = s_buf[at + 1u] / scale;
        const unsigned code_a = ref_e2m1_encode(fminf(fmaxf(a, -REF_E2M1_MAX), REF_E2M1_MAX));
        const unsigned code_b = ref_e2m1_encode(fminf(fmaxf(b, -REF_E2M1_MAX), REF_E2M1_MAX));
        (codes_base + lane_off)[(uint64_t)store_row * REF_CODE_BYTES + t] =
            (unsigned char)((code_a & 0xFu) | ((code_b & 0xFu) << 4));
    }
}
#endif
