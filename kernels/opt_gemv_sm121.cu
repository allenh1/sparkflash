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

// kernels/opt_gemv_sm121.cu
//
// Split-K MXFP8 GEMV for the decode step (M = 1..8 tokens) over the B12x 32x32 tiled weights.
//
// One block = 8 warps = one 32-column tile of one group. Warp w owns K-blocks w, w+8, w+16, ... of
// that tile; lane l owns column l and reads its 32 contiguous code bytes per K-block (the warp reads
// the 1024-byte tile contiguously, as streaming loads). Per K-block the 32 products are folded into
// one f32 block partial with FMAs, scaled once by the (power-of-two) ue8m0 weight scale - and, in the
// E4M3 activation mode, by the activation block scale - and added to the lane's accumulator. The
// eight warp partials of a column are summed in fixed warp order through shared memory, so the
// result is deterministic.
//
// Activations: when the block's token rows (and E4M3 scales) fit in OPT_G_STAGE bytes they are
// copied to shared memory once, behind the weight prologue, and read from there as broadcast loads;
// otherwise they are read from global memory as broadcast loads. Read from global memory, a row is
// an L2 round trip on every first touch per SM and is evicted by the streaming weights, which costs
// several microseconds per extra token; staged, a token costs about its arithmetic.
//
// Activation modes: OPT_A_BF16 (bf16 row), OPT_A_FP8 (E4M3 codes + one ue8m0 per 32), OPT_A_F32.
// Output: bf16 (round to nearest) or f32.
//
// With E4M3 activations and more than one token per block, both operands stay f16x2 (E4M3 is exact
// in f16) and the products use the mixed-precision FMA (f16 x f16 into f32). An f16 product is exact
// in f32, so that is one rounding, the same bits as the f32 FMA on the widened values, without the
// per-token widening.
//
// Shapes: cols % 32 == 0, inner % 32 == 0. Grid (cols / 32, groups, ceil(tokens / MAXT)), block
// 256: each block serves one tile and tokens z * MAXT .. z * MAXT + MAXT - 1 (fewer in the last). The
// blocks are numbered token split fastest (block (x, z) runs tile (z * gridDim.x + x) / gridDim.z), so
// a tile's splits run side by side and all but the first read its weights from L2, not DRAM. A
// token's chain does not depend on MAXT, the split, the numbering or the staging, so every
// instantiation and grid gives the same bits.

#include "opt_pdl_sm121.cuh"
#include "opt_common_sm121.cuh"
#include "m4_activation_quant_sm121.cuh"

// The shared streaming load, under the name this image used.
#define opt_g_ldw opt_ldw_cs

// The shared header's helpers, under the names this image used.
#define opt_g_fma2_f16 opt_fma2_f16
#define opt_g_fma2_bf16 opt_fma2_bf16
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define OPT_G_WARPS 8u
#define OPT_G_THREADS (OPT_G_WARPS * 32u)
#define OPT_G_DEPTH 4u
// Staging bytes per block: two blocks per SM (the register bound) fit in the SM's 100 KB. The
// one-token form runs three blocks per SM and needs at most one row.
#define OPT_G_STAGE 48128u
#define OPT_G_STAGE_T1 20480u

#define OPT_A_BF16 0
#define OPT_A_FP8 1
#define OPT_A_F32 2


// 16 activation bytes from the staged rows (shared memory) or from global memory.
template <bool STAGED>
__device__ __forceinline__ uint4 opt_g_lda(const uint8_t *p) {
    if constexpr (STAGED) {
        uint4 v;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"((uint32_t)__cvta_generic_to_shared(p)));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint4 *>(p));
    }
}

template <bool STAGED>
__device__ __forceinline__ uint8_t opt_g_lds8(const uint8_t *p) {
    if constexpr (STAGED) {
        return *p;
    } else {
        return __ldg(p);
    }
}

__device__ __forceinline__ float opt_g_ue8m0(uint8_t code) {
    // 2^(code - 127); code 0 is 2^-127 (subnormal), 255 is NaN in the format but never produced.
    return code == 0u ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t)code << 23);
}

// 4 bytes of E4M3 -> 4 floats.
__device__ __forceinline__ void opt_g_e4m3x4(uint32_t w, float &f0, float &f1, float &f2, float &f3) {
    uint32_t h01, h23;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"((uint16_t)(w & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"((uint16_t)(w >> 16)));
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&h01));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&h23));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

// Two E4M3 bytes (the low 16 bits) -> f16x2, the low byte in the low half.
__device__ __forceinline__ uint32_t opt_g_e4m3x2(uint32_t two) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)(two & 0xffffu)));
    return h;
}

// c + a.lo * b.lo, then + a.hi * b.hi, on f16x2 pairs: two single-rounding f32 FMAs.

// The 32 E4M3 activation values of K-block kb of one token row as 16 f16x2 pairs, plus the scale.
template <bool STAGED>
__device__ __forceinline__ void opt_g_act_fp8_pairs(const uint8_t *row, const uint8_t *srow, uint32_t kb,
                                                    uint32_t v[16], float &scale) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint4 u = opt_g_lda<STAGED>(row + kb * 32u + q * 16u);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[8 * q + 2 * i] = opt_g_e4m3x2(w[i]);
            v[8 * q + 2 * i + 1] = opt_g_e4m3x2(w[i] >> 16);
        }
    }
    scale = opt_g_ue8m0(opt_g_lds8<STAGED>(srow + kb));
}

// The 32 activation values of K-block kb of one row staged as f16 (64 bytes), as 16 f16x2 pairs.
__device__ __forceinline__ void opt_g_act_f16_pairs(const uint8_t *row, uint32_t kb, uint32_t v[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 u = opt_g_lda<true>(row + kb * 64u + q * 16u);
        v[4 * q] = u.x; v[4 * q + 1] = u.y; v[4 * q + 2] = u.z; v[4 * q + 3] = u.w;
    }
}

// The 32 activation values of K-block kb of one token row, as f32, plus the block scale (1 unless
// FP8). `row` is the row's first byte; `srow` its first E4M3 scale.
template <int AMODE, bool STAGED>
__device__ __forceinline__ void opt_g_act(const uint8_t *row, const uint8_t *srow, uint32_t kb, float v[32],
                                          float &scale) {
    if constexpr (AMODE == OPT_A_BF16) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 u = opt_g_lda<STAGED>(row + kb * 64u + q * 16u);
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[q * 8 + 2 * i] = __uint_as_float(w[i] << 16);
                v[q * 8 + 2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
            }
        }
        scale = 1.0f;
    } else if constexpr (AMODE == OPT_A_FP8) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 u = opt_g_lda<STAGED>(row + kb * 32u + q * 16u);
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                opt_g_e4m3x4(w[i], v[q * 16 + 4 * i], v[q * 16 + 4 * i + 1], v[q * 16 + 4 * i + 2], v[q * 16 + 4 * i + 3]);
            }
        }
        scale = opt_g_ue8m0(opt_g_lds8<STAGED>(srow + kb));
    } else {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint4 u = opt_g_lda<STAGED>(row + kb * 128u + q * 16u);
            v[q * 4] = __uint_as_float(u.x); v[q * 4 + 1] = __uint_as_float(u.y);
            v[q * 4 + 2] = __uint_as_float(u.z); v[q * 4 + 3] = __uint_as_float(u.w);
        }
        scale = 1.0f;
    }
}

// Where a block's token rows are read from: global memory, shared memory as staged (the input
// encoding), or shared memory widened (E4M3 rows as f16, their scales as f32).
#define OPT_G_GLOBAL 0
#define OPT_G_STAGED 1
#define OPT_G_WIDE 2

template <int S>
struct opt_g_tag {
    static constexpr int value = S;
};

template <int AMODE, bool OUT_F32, int MAXT>
__device__ __forceinline__ void opt_gemv_body(
    const void *__restrict__ a, const uint8_t *__restrict__ a_scales,
    const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,
    const uint32_t cols, const uint32_t inner, const uint32_t tokens,
    const uint64_t a_tok_stride, const uint64_t out_tok_stride,
    const uint64_t a_grp_stride, const uint64_t w_grp_stride, const uint64_t s_grp_stride,
    const uint64_t out_grp_stride, const uint32_t k_stride_blocks) {
    // E4M3 activations with several tokens, or widened in shared memory: f16x2 operands and the
    // mixed-precision FMA (one token converted per lane is faster on the f32 chain).
    constexpr uint32_t EB = AMODE == OPT_A_BF16 ? 2u : AMODE == OPT_A_FP8 ? 1u : 4u;
    constexpr uint32_t STAGE = MAXT == 1 ? OPT_G_STAGE_T1 : OPT_G_STAGE;
    static_assert(STAGE >= OPT_G_WARPS * MAXT * 32u * 4u, "the warp partials reuse the staging bytes");
    __shared__ __align__(16) uint8_t s_mem[STAGE];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    // Token split fastest: consecutive blocks are the splits of one tile.
    const uint32_t lin = blockIdx.z * gridDim.x + blockIdx.x;
    const uint32_t tile = lin / gridDim.z;
    const uint32_t group = blockIdx.y;
    const uint32_t k_blocks = inner >> 5;
    const uint32_t z0 = (lin - tile * gridDim.z) * (uint32_t)MAXT;
    const uint32_t live = tokens - z0 < (uint32_t)MAXT ? tokens - z0 : (uint32_t)MAXT;

    // A K-slice of a wider matrix keeps the full matrix's tile-row stride.
    const uint32_t k_row = k_stride_blocks != 0u ? k_stride_blocks : k_blocks;
    const uint8_t *wt = w + group * w_grp_stride + (uint64_t)tile * k_row * 1024u + lane * 32u;
    const uint8_t *st = ws + group * s_grp_stride + (uint64_t)tile * k_row;
    // A token-split launch offsets the activation and output rows by this block's first token.
    const uint64_t a_base = group * a_grp_stride + (uint64_t)z0 * a_tok_stride;

    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) acc[t] = 0.0f;

    // This warp's K-blocks: warp, warp + 8, ...; DEPTH of them in flight.
    const uint32_t mine = warp < k_blocks ? (k_blocks - warp + OPT_G_WARPS - 1u) / OPT_G_WARPS : 0u;
    uint4 lo[OPT_G_DEPTH], hi[OPT_G_DEPTH];
    uint8_t sc[OPT_G_DEPTH];
#pragma unroll
    for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
        if (d < mine) {
            const uint32_t kb = warp + d * OPT_G_WARPS;
            lo[d] = opt_g_ldw(wt + (uint64_t)kb * 1024u);
            hi[d] = opt_g_ldw(wt + (uint64_t)kb * 1024u + 16u);
            sc[d] = __ldg(st + kb);
        }
    }

    // Stage the rows behind the weight prologue: row t at t * row_bytes, the E4M3 scales after them.
    // E4M3 rows are widened to f16 (exact) and their scales to f32 when that fits, so a lane reads
    // operands instead of converting every token's codes itself (32 lanes converting the same bytes);
    // otherwise they are copied as they are.
    const uint32_t row_bytes = inner * EB;
    const uint32_t wide_bytes = inner * 2u;
    const uint32_t wide_scale_off = live * wide_bytes;
    const bool wide = AMODE == OPT_A_FP8 && wide_scale_off + live * k_blocks * 4u <= STAGE;
    const uint32_t scale_off = live * row_bytes;
    const uint32_t need = scale_off + (AMODE == OPT_A_FP8 ? live * k_blocks : 0u);
    const bool staged = wide || need <= STAGE;
    if (wide) {
        const uint32_t row16 = inner / 16u;
#pragma unroll 4
        for (uint32_t idx = threadIdx.x; idx < live * row16; idx += OPT_G_THREADS) {
            const uint32_t t = idx / row16;
            const uint32_t c = idx - t * row16;
            const uint8_t *src = reinterpret_cast<const uint8_t *>(a) + a_base + (uint64_t)t * a_tok_stride;
            const uint4 u = __ldg(reinterpret_cast<const uint4 *>(src) + c);
            uint8_t *dst = s_mem + t * wide_bytes + c * 32u;
            *reinterpret_cast<uint4 *>(dst) = make_uint4(opt_g_e4m3x2(u.x), opt_g_e4m3x2(u.x >> 16),
                                                         opt_g_e4m3x2(u.y), opt_g_e4m3x2(u.y >> 16));
            *reinterpret_cast<uint4 *>(dst + 16u) = make_uint4(opt_g_e4m3x2(u.z), opt_g_e4m3x2(u.z >> 16),
                                                               opt_g_e4m3x2(u.w), opt_g_e4m3x2(u.w >> 16));
        }
        float *s_scale = reinterpret_cast<float *>(s_mem + wide_scale_off);
        for (uint32_t idx = threadIdx.x; idx < live * k_blocks; idx += OPT_G_THREADS) {
            const uint32_t t = idx / k_blocks;
            const uint32_t c = idx - t * k_blocks;
            s_scale[idx] = opt_g_ue8m0(__ldg(a_scales + (a_base + (uint64_t)t * a_tok_stride) / 32u + c));
        }
        __syncthreads();
    } else if (staged) {
        const uint32_t row16 = row_bytes / 16u;
#pragma unroll 4
        for (uint32_t idx = threadIdx.x; idx < live * row16; idx += OPT_G_THREADS) {
            const uint32_t t = idx / row16;
            const uint32_t c = idx - t * row16;
            const uint8_t *src = reinterpret_cast<const uint8_t *>(a) + (a_base + (uint64_t)t * a_tok_stride) * EB;
            *reinterpret_cast<uint4 *>(s_mem + idx * 16u) = __ldg(reinterpret_cast<const uint4 *>(src) + c);
        }
        if constexpr (AMODE == OPT_A_FP8) {
            for (uint32_t idx = threadIdx.x; idx < live * k_blocks; idx += OPT_G_THREADS) {
                const uint32_t t = idx / k_blocks;
                const uint32_t c = idx - t * k_blocks;
                s_mem[scale_off + idx] = __ldg(a_scales + (a_base + (uint64_t)t * a_tok_stride) / 32u + c);
            }
        }
        __syncthreads();
    }

    auto main_loop = [&](auto tag) {
        constexpr int SRC = decltype(tag)::value;
        constexpr bool STAGED = SRC != OPT_G_GLOBAL;
        constexpr bool PAIRS = AMODE == OPT_A_FP8 && (MAXT > 1 || SRC == OPT_G_WIDE);
        for (uint32_t i0 = 0; i0 < mine; i0 += OPT_G_DEPTH) {
#pragma unroll
            for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
                const uint32_t i = i0 + d;
                if (i < mine) {
                    const uint32_t kb = warp + i * OPT_G_WARPS;
                    // The weights as 32 f32, or as 16 f16x2 pairs on the pairs path.
                    float wf[PAIRS ? 1 : 32];
                    uint32_t wp[PAIRS ? 16 : 1];
                    {
                        const uint32_t ww[8] = {lo[d].x, lo[d].y, lo[d].z, lo[d].w, hi[d].x, hi[d].y, hi[d].z, hi[d].w};
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            if constexpr (PAIRS) {
                                wp[2 * q] = opt_g_e4m3x2(ww[q]);
                                wp[2 * q + 1] = opt_g_e4m3x2(ww[q] >> 16);
                            } else {
                                opt_g_e4m3x4(ww[q], wf[4 * q], wf[4 * q + 1], wf[4 * q + 2], wf[4 * q + 3]);
                            }
                        }
                    }
                    const float wscale = opt_g_ue8m0(sc[d]);
                    // Refill this slot DEPTH blocks ahead before the arithmetic.
                    const uint32_t nx = i + OPT_G_DEPTH;
                    if (nx < mine) {
                        const uint32_t kbn = warp + nx * OPT_G_WARPS;
                        lo[d] = opt_g_ldw(wt + (uint64_t)kbn * 1024u);
                        hi[d] = opt_g_ldw(wt + (uint64_t)kbn * 1024u + 16u);
                        sc[d] = __ldg(st + kbn);
                    }
#pragma unroll
                    for (int t = 0; t < MAXT; ++t) {
                        if (t < (int)live) {
                            const uint64_t base = a_base + (uint64_t)t * a_tok_stride;
                            float ascale;
                            float blk = 0.0f;
                            if constexpr (SRC == OPT_G_WIDE) {
                                uint32_t ap[16];
                                opt_g_act_f16_pairs(s_mem + t * wide_bytes, kb, ap);
                                ascale = reinterpret_cast<const float *>(s_mem + wide_scale_off)[t * k_blocks + kb];
#pragma unroll
                                for (int j = 0; j < 16; ++j) blk = opt_g_fma2_f16(ap[j], wp[j], blk);
                            } else {
                                const uint8_t *row = STAGED ? s_mem + t * row_bytes
                                                            : reinterpret_cast<const uint8_t *>(a) + base * EB;
                                const uint8_t *srow = STAGED ? s_mem + scale_off + t * k_blocks : a_scales + base / 32u;
                                if constexpr (PAIRS) {
                                    uint32_t ap[16];
                                    opt_g_act_fp8_pairs<STAGED>(row, srow, kb, ap, ascale);
#pragma unroll
                                    for (int j = 0; j < 16; ++j) blk = opt_g_fma2_f16(ap[j], wp[j], blk);
                                } else {
                                    float av[32];
                                    opt_g_act<AMODE, STAGED>(row, srow, kb, av, ascale);
#pragma unroll
                                    for (int e = 0; e < 32; ++e) blk = __fmaf_rn(av[e], wf[e], blk);
                                }
                            }
                            acc[t] = __fmaf_rn(blk, wscale * ascale, acc[t]);
                        }
                    }
                }
            }
        }
    };
    if constexpr (AMODE == OPT_A_FP8) {
        if (wide) {
            main_loop(opt_g_tag<OPT_G_WIDE>{});
        } else if (staged) {
            main_loop(opt_g_tag<OPT_G_STAGED>{});
        } else {
            main_loop(opt_g_tag<OPT_G_GLOBAL>{});
        }
    } else if (staged) {
        main_loop(opt_g_tag<OPT_G_STAGED>{});
    } else {
        main_loop(opt_g_tag<OPT_G_GLOBAL>{});
    }

    // The warp partials reuse the staging bytes once every warp is done with the rows.
    float (*red)[MAXT][32] = reinterpret_cast<float (*)[MAXT][32]>(s_mem);
    if (staged) __syncthreads();
#pragma unroll
    for (int t = 0; t < MAXT; ++t) red[warp][t][lane] = acc[t];
    __syncthreads();
    for (uint32_t idx = threadIdx.x; idx < live * 32u; idx += OPT_G_THREADS) {
        const uint32_t t = idx >> 5;
        const uint32_t c = idx & 31u;
        float s = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < OPT_G_WARPS; ++q) s += red[q][t][c];
        if (tile * 32u + c >= cols) continue;
        const uint64_t o = group * out_grp_stride + ((uint64_t)t + z0) * out_tok_stride + (uint64_t)tile * 32u + c;
        if constexpr (OUT_F32) {
            reinterpret_cast<float *>(out)[o] = s;
        } else {
            reinterpret_cast<__nv_bfloat16 *>(out)[o] = __float2bfloat16_rn(s);
        }
    }
}

#define OPT_GEMV_ENTRY(name, AMODE, OUTF32, MAXT)                                                   \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS) name(                              \
        const void *__restrict__ a, const uint8_t *__restrict__ a_scales,                            \
        const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,     \
        const uint32_t cols, const uint32_t inner, const uint32_t tokens,                          \
        const uint64_t a_tok_stride, const uint64_t out_tok_stride, const uint64_t a_grp_stride,   \
        const uint64_t w_grp_stride, const uint64_t s_grp_stride, const uint64_t out_grp_stride,  \
        const uint32_t k_stride_blocks) {                                                          \
        OPT_PDL_ENTRY();                                                                           \
        opt_gemv_body<AMODE, OUTF32, MAXT>(a, a_scales, w, ws, out, cols, inner, tokens,           \
                                           a_tok_stride, out_tok_stride, a_grp_stride,             \
                                           w_grp_stride, s_grp_stride, out_grp_stride,             \
                                           k_stride_blocks);                                       \
    }

OPT_GEMV_ENTRY(opt_gemv_bf16a_bf16o_t1, OPT_A_BF16, false, 1)
OPT_GEMV_ENTRY(opt_gemv_fp8a_bf16o_t1, OPT_A_FP8, false, 1)
OPT_GEMV_ENTRY(opt_gemv_f32a_f32o_t1, OPT_A_F32, true, 1)
OPT_GEMV_ENTRY(opt_gemv_f32a_bf16o_t1, OPT_A_F32, false, 1)
OPT_GEMV_ENTRY(opt_gemv_fp8a_f32o_t1, OPT_A_FP8, true, 1)
OPT_GEMV_ENTRY(opt_gemv_bf16a_bf16o_t2, OPT_A_BF16, false, 2)
OPT_GEMV_ENTRY(opt_gemv_fp8a_bf16o_t2, OPT_A_FP8, false, 2)
OPT_GEMV_ENTRY(opt_gemv_f32a_f32o_t2, OPT_A_F32, true, 2)
OPT_GEMV_ENTRY(opt_gemv_f32a_bf16o_t2, OPT_A_F32, false, 2)
OPT_GEMV_ENTRY(opt_gemv_bf16a_bf16o_t4, OPT_A_BF16, false, 4)
OPT_GEMV_ENTRY(opt_gemv_fp8a_bf16o_t4, OPT_A_FP8, false, 4)
OPT_GEMV_ENTRY(opt_gemv_f32a_f32o_t4, OPT_A_F32, true, 4)
OPT_GEMV_ENTRY(opt_gemv_f32a_bf16o_t4, OPT_A_F32, false, 4)
OPT_GEMV_ENTRY(opt_gemv_bf16a_bf16o_t8, OPT_A_BF16, false, 8)
OPT_GEMV_ENTRY(opt_gemv_fp8a_bf16o_t8, OPT_A_FP8, false, 8)
OPT_GEMV_ENTRY(opt_gemv_fp8a_f32o_t8, OPT_A_FP8, true, 8)
OPT_GEMV_ENTRY(opt_gemv_f32a_f32o_t8, OPT_A_F32, true, 8)
OPT_GEMV_ENTRY(opt_gemv_f32a_bf16o_t8, OPT_A_F32, false, 8)

// ---------------------------------------------------------------------------------------------
// Rows GEMV (a few to a few dozen tokens): the same per-token chains, cheaper per token.
// ---------------------------------------------------------------------------------------------
//
// opt_gemv_rows_*: grid (ceil(cols / (32 * CPL)), groups, ceil(tokens / TB)), 256 threads. A block
// serves CPL 32-column tiles (lane l: column l of each) and up to TB tokens, numbered token split
// fastest as above. K goes eight blocks at a time, one a warp (warp w: K blocks w, w + 8, ... as in
// opt_gemv_body), and the chunk's activations for the block's tokens are staged in shared memory
// (two buffers: the next chunk is loaded while this one computes): E4M3 widened to f16 pairs with
// its scales as f32, bf16 pairs and f32 as they are. A warp converts its K block's weights once for
// all the block's tokens, and each staged activation it reads serves all CPL columns, where the
// t1..t8 forms convert a tile's weights once per eight tokens at most, read a token's activations
// once per column and stage whole rows before the first product.
//
// Every token's chain is opt_gemv_body's: the K block's 32 products in ascending order, each one
// rounding (E4M3 and bf16 pairs on the mixed-precision FMA, whose products are exact in f32 like
// those of the f32 FMA on the widened values; f32 rows on the f32 FMA), the chain over the warp's
// K blocks, the eight warp partials summed in warp order. So the bits are the same.
#define OPT_GR_CHUNK OPT_G_WARPS

// c + a.lo * b.lo, then + a.hi * b.hi, on bf16x2 pairs: two single-rounding f32 FMAs.

// Two E4M3 bytes (the low 16 bits) -> bf16x2, the low byte in the low half (E4M3 is exact in bf16).
__device__ __forceinline__ uint32_t opt_g_e4m3x2_bf16(uint32_t two) {
    const uint32_t h = opt_g_e4m3x2(two);
    const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&h));
    uint32_t b;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b) : "f"(f.y), "f"(f.x));
    return b;
}

template <int AMODE, bool OUT_F32, uint32_t TB, uint32_t CPL>
__device__ __forceinline__ void opt_gemv_rows_body(
    const uint8_t *__restrict__ a, const uint8_t *__restrict__ a_scales,
    const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,
    const uint32_t cols, const uint32_t inner, const uint32_t tokens,
    const uint64_t a_tok_stride, const uint64_t out_tok_stride,
    const uint64_t a_grp_stride, const uint64_t w_grp_stride, const uint64_t s_grp_stride,
    const uint64_t out_grp_stride, const uint32_t k_stride_blocks) {
    constexpr bool FP8 = AMODE == OPT_A_FP8;
    constexpr bool F32 = AMODE == OPT_A_F32;
    constexpr uint32_t EB = AMODE == OPT_A_BF16 ? 2u : FP8 ? 1u : 4u;
    // Staged words of a token's K block: 16 f16 or bf16 pairs, or 32 f32.
    constexpr uint32_t KW = F32 ? 32u : 16u;
    // 16-byte source loads per token per chunk, and per thread.
    constexpr uint32_t UPT = OPT_GR_CHUNK * 2u * EB;
    constexpr uint32_t NU = (TB * UPT + OPT_G_THREADS - 1u) / OPT_G_THREADS;
    // One staged chunk: [token][K block][KW words], then (E4M3) [token][K block] f32 scales.
    constexpr uint32_t ACT_WORDS = TB * OPT_GR_CHUNK * KW;
    constexpr uint32_t BUF_WORDS = ACT_WORDS + (FP8 ? TB * OPT_GR_CHUNK : 0u);
    constexpr uint32_t RED_WORDS = OPT_G_WARPS * TB * 32u * CPL;
    constexpr uint32_t SMEM_WORDS = RED_WORDS > 2u * BUF_WORDS ? RED_WORDS : 2u * BUF_WORDS;
    static_assert(!FP8 || TB * OPT_GR_CHUNK <= OPT_G_THREADS, "one scale a thread a chunk");
    __shared__ __align__(16) uint32_t s_mem[SMEM_WORDS];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    // Token split fastest: consecutive blocks are the splits of one tile group.
    const uint32_t lin = blockIdx.z * gridDim.x + blockIdx.x;
    const uint32_t pair = lin / gridDim.z;
    const uint32_t group = blockIdx.y;
    const uint32_t tiles = cols >> 5;
    const uint32_t k_blocks = inner >> 5;
    const uint32_t z0 = (lin - pair * gridDim.z) * TB;
    const uint32_t live = tokens - z0 < TB ? tokens - z0 : TB;
    const uint32_t k_row = k_stride_blocks != 0u ? k_stride_blocks : k_blocks;
    const uint64_t a_base = group * a_grp_stride + (uint64_t)z0 * a_tok_stride;

    const uint8_t *wt[CPL];
    const uint8_t *st[CPL];
    bool have[CPL];
#pragma unroll
    for (uint32_t c = 0; c < CPL; ++c) {
        const uint32_t tile = pair * CPL + c;
        have[c] = tile < tiles;
        const uint32_t t_ = have[c] ? tile : 0u;
        wt[c] = w + group * w_grp_stride + (uint64_t)t_ * k_row * 1024u + lane * 32u;
        st[c] = ws + group * s_grp_stride + (uint64_t)t_ * k_row;
    }

    // Staging: load u (u = tid + 256 i) is 16 bytes of token u / UPT's chunk, at byte 16 * (u % UPT)
    // of it (K block 16 * (u % UPT) / (32 * EB)); thread i < TB * 8 also loads the E4M3 scale of
    // token i / 8, K block i % 8.
    auto stage_load = [&](uint32_t chunk, uint4 (&u)[NU], uint8_t &sc) {
#pragma unroll
        for (uint32_t i = 0; i < NU; ++i) {
            const uint32_t idx = tid + i * OPT_G_THREADS;
            const uint32_t t = idx / UPT;
            const uint32_t r = idx - t * UPT;
            const uint32_t kb = chunk * OPT_GR_CHUNK + r * 16u / (32u * EB);
            u[i] = make_uint4(0u, 0u, 0u, 0u);
            if (idx < TB * UPT && t < live && kb < k_blocks) {
                const uint8_t *src = a + (a_base + (uint64_t)t * a_tok_stride) * EB +
                                     (uint64_t)chunk * OPT_GR_CHUNK * 32u * EB + r * 16u;
                u[i] = __ldg(reinterpret_cast<const uint4 *>(src));
            }
        }
        sc = 0u;
        if constexpr (FP8) {
            const uint32_t kb = chunk * OPT_GR_CHUNK + (tid & 7u);
            if (tid < TB * OPT_GR_CHUNK && (tid >> 3) < live && kb < k_blocks) {
                sc = __ldg(a_scales + (a_base + (uint64_t)(tid >> 3) * a_tok_stride) / 32u + kb);
            }
        }
    };
    auto stage_store = [&](uint32_t buf, const uint4 (&u)[NU], uint8_t sc) {
        uint32_t *base = s_mem + buf * BUF_WORDS;
#pragma unroll
        for (uint32_t i = 0; i < NU; ++i) {
            const uint32_t idx = tid + i * OPT_G_THREADS;
            if (idx < TB * UPT) {
                const uint32_t t = idx / UPT;
                const uint32_t r = idx - t * UPT;
                if constexpr (FP8) {
                    uint4 *dst = reinterpret_cast<uint4 *>(base + t * OPT_GR_CHUNK * KW + r * 8u);
                    dst[0] = make_uint4(opt_g_e4m3x2(u[i].x), opt_g_e4m3x2(u[i].x >> 16), opt_g_e4m3x2(u[i].y),
                                        opt_g_e4m3x2(u[i].y >> 16));
                    dst[1] = make_uint4(opt_g_e4m3x2(u[i].z), opt_g_e4m3x2(u[i].z >> 16), opt_g_e4m3x2(u[i].w),
                                        opt_g_e4m3x2(u[i].w >> 16));
                } else {
                    *reinterpret_cast<uint4 *>(base + t * OPT_GR_CHUNK * KW + r * 4u) = u[i];
                }
            }
        }
        if constexpr (FP8) {
            if (tid < TB * OPT_GR_CHUNK) {
                reinterpret_cast<float *>(base + ACT_WORDS)[tid] = opt_g_ue8m0(sc);
            }
        }
    };

    float acc[TB][CPL];
#pragma unroll
    for (uint32_t t = 0; t < TB; ++t) {
#pragma unroll
        for (uint32_t c = 0; c < CPL; ++c) acc[t][c] = 0.0f;
    }

    const uint32_t chunks = (k_blocks + OPT_GR_CHUNK - 1u) / OPT_GR_CHUNK;
    // A missing second tile (odd tile count) converts zeros and stores nothing.
    uint4 lo[CPL], hi[CPL];
    uint8_t sc[CPL];
#pragma unroll
    for (uint32_t c = 0; c < CPL; ++c) {
        lo[c] = make_uint4(0u, 0u, 0u, 0u);
        hi[c] = lo[c];
        sc[c] = 0u;
    }
    auto load_w = [&](uint32_t chunk) {
        const uint32_t kb = chunk * OPT_GR_CHUNK + warp;
#pragma unroll
        for (uint32_t c = 0; c < CPL; ++c) {
            if (have[c] && kb < k_blocks) {
                lo[c] = opt_g_ldw(wt[c] + (uint64_t)kb * 1024u);
                hi[c] = opt_g_ldw(wt[c] + (uint64_t)kb * 1024u + 16u);
                sc[c] = __ldg(st[c] + kb);
            }
        }
    };
    load_w(0u);
    {
        uint4 u[NU];
        uint8_t s8;
        stage_load(0u, u, s8);
        stage_store(0u, u, s8);
    }
    __syncthreads();

    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t kb = chunk * OPT_GR_CHUNK + warp;
        const bool more = chunk + 1u < chunks;
        uint4 nu[NU];
        uint8_t ns;
        if (more) stage_load(chunk + 1u, nu, ns);
        if (kb < k_blocks) {
            // The weights as f16 or bf16 pairs, or as 32 f32.
            uint32_t wp[CPL][F32 ? 1 : 16];
            float wf[CPL][F32 ? 32 : 1];
            float wscale[CPL];
#pragma unroll
            for (uint32_t c = 0; c < CPL; ++c) {
                const uint32_t ww[8] = {lo[c].x, lo[c].y, lo[c].z, lo[c].w, hi[c].x, hi[c].y, hi[c].z, hi[c].w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if constexpr (F32) {
                        opt_g_e4m3x4(ww[q], wf[c][4 * q], wf[c][4 * q + 1], wf[c][4 * q + 2], wf[c][4 * q + 3]);
                    } else if constexpr (FP8) {
                        wp[c][2 * q] = opt_g_e4m3x2(ww[q]);
                        wp[c][2 * q + 1] = opt_g_e4m3x2(ww[q] >> 16);
                    } else {
                        wp[c][2 * q] = opt_g_e4m3x2_bf16(ww[q]);
                        wp[c][2 * q + 1] = opt_g_e4m3x2_bf16(ww[q] >> 16);
                    }
                }
                wscale[c] = opt_g_ue8m0(sc[c]);
            }
            if (more) load_w(chunk + 1u);
            const uint32_t *buf = s_mem + (chunk & 1u) * BUF_WORDS;
#pragma unroll
            for (uint32_t t = 0; t < TB; ++t) {
                if (t < live) {
                    const uint4 *src = reinterpret_cast<const uint4 *>(buf + (t * OPT_GR_CHUNK + warp) * KW);
                    float blk[CPL];
#pragma unroll
                    for (uint32_t c = 0; c < CPL; ++c) blk[c] = 0.0f;
                    if constexpr (F32) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const uint4 v = src[q];
                            const float av[4] = {__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z),
                                                 __uint_as_float(v.w)};
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
#pragma unroll
                                for (uint32_t c = 0; c < CPL; ++c) blk[c] = __fmaf_rn(av[e], wf[c][4 * q + e], blk[c]);
                            }
                        }
                    } else {
                        uint32_t ap[16];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint4 v = src[q];
                            ap[4 * q] = v.x; ap[4 * q + 1] = v.y; ap[4 * q + 2] = v.z; ap[4 * q + 3] = v.w;
                        }
#pragma unroll
                        for (uint32_t c = 0; c < CPL; ++c) {
#pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                if constexpr (FP8) {
                                    blk[c] = opt_g_fma2_f16(ap[j], wp[c][j], blk[c]);
                                } else {
                                    blk[c] = opt_g_fma2_bf16(ap[j], wp[c][j], blk[c]);
                                }
                            }
                        }
                    }
                    float ascale = 1.0f;
                    if constexpr (FP8) {
                        ascale = reinterpret_cast<const float *>(buf + ACT_WORDS)[t * OPT_GR_CHUNK + warp];
                    }
#pragma unroll
                    for (uint32_t c = 0; c < CPL; ++c) acc[t][c] = __fmaf_rn(blk[c], wscale[c] * ascale, acc[t][c]);
                }
            }
        }
        if (more) stage_store((chunk + 1u) & 1u, nu, ns);
        __syncthreads();
    }

    // The warp partials reuse the staging words; the loop's last barrier freed them.
    float *red = reinterpret_cast<float *>(s_mem);
#pragma unroll
    for (uint32_t t = 0; t < TB; ++t) {
#pragma unroll
        for (uint32_t c = 0; c < CPL; ++c) {
            red[(warp * TB + t) * (32u * CPL) + c * 32u + lane] = acc[t][c];
        }
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < live * 32u * CPL; idx += OPT_G_THREADS) {
        const uint32_t t = idx / (32u * CPL);
        const uint32_t cc = idx % (32u * CPL);
        const uint32_t tile = pair * CPL + cc / 32u;
        if (tile >= tiles) continue;
        float s = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < OPT_G_WARPS; ++q) s += red[(q * TB + t) * (32u * CPL) + cc];
        const uint64_t o = group * out_grp_stride + ((uint64_t)t + z0) * out_tok_stride + (uint64_t)tile * 32u + cc % 32u;
        if constexpr (OUT_F32) {
            reinterpret_cast<float *>(out)[o] = s;
        } else {
            reinterpret_cast<__nv_bfloat16 *>(out)[o] = __float2bfloat16_rn(s);
        }
    }
}

#define OPT_GEMV_ROWS_ENTRY(name, AMODE, OUTF32, TB, CPL, MINB)                                     \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS, MINB) name(                        \
        const void *__restrict__ a, const uint8_t *__restrict__ a_scales,                            \
        const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,     \
        const uint32_t cols, const uint32_t inner, const uint32_t tokens,                          \
        const uint64_t a_tok_stride, const uint64_t out_tok_stride, const uint64_t a_grp_stride,   \
        const uint64_t w_grp_stride, const uint64_t s_grp_stride, const uint64_t out_grp_stride,  \
        const uint32_t k_stride_blocks) {                                                          \
        OPT_PDL_ENTRY();                                                                           \
        opt_gemv_rows_body<AMODE, OUTF32, TB, CPL>(reinterpret_cast<const uint8_t *>(a), a_scales,  \
                                                   w, ws, out, cols, inner, tokens, a_tok_stride,  \
                                                   out_tok_stride, a_grp_stride, w_grp_stride,     \
                                                   s_grp_stride, out_grp_stride, k_stride_blocks); \
    }

// Three shapes of block for E4M3 rows, by sweep over the decode projections at 2 to 32 tokens: eight
// tokens and two tiles (wide matrices), eight tokens and one tile, four tokens and one tile (narrow
// matrices, three blocks an SM).
OPT_GEMV_ROWS_ENTRY(opt_gemv_rows_fp8a_bf16o_r8c2, OPT_A_FP8, false, 8u, 2u, 2)
OPT_GEMV_ROWS_ENTRY(opt_gemv_rows_fp8a_bf16o_r8c1, OPT_A_FP8, false, 8u, 1u, 3)
OPT_GEMV_ROWS_ENTRY(opt_gemv_rows_fp8a_bf16o_r4c1, OPT_A_FP8, false, 4u, 1u, 3)
// bf16 rows (wo_a): eight tokens and two tiles or one. f32 rows (the shared expert): four tokens and
// two tiles (the wide down projection) or one (gate/up).
OPT_GEMV_ROWS_ENTRY(opt_gemv_rows_bf16a_bf16o_r8c2, OPT_A_BF16, false, 8u, 2u, 2)
OPT_GEMV_ROWS_ENTRY(opt_gemv_rows_bf16a_bf16o_r8c1, OPT_A_BF16, false, 8u, 1u, 3)
OPT_GEMV_ROWS_ENTRY(opt_gemv_rows_f32a_f32o_r4c2, OPT_A_F32, true, 4u, 2u, 2)
OPT_GEMV_ROWS_ENTRY(opt_gemv_rows_f32a_f32o_r4c1, OPT_A_F32, true, 4u, 1u, 3)

// ---------------------------------------------------------------------------------------------
// Tensor-core forms (the default; SPARKFLASH_DECODE_MMA=off keeps FMA): same split, MMA products.
// ---------------------------------------------------------------------------------------------
//
// opt_gemv_mma_*_m{1,2}: the opt GEMV's operands and argument list, and its split of the
// reduction (8 warps over one 32-column tile, warp w owning K blocks w, w + 8, ...), with a K
// block's products on mma.sync instead of the FMA chain. Grid (cols / 32, groups, ceil(tokens /
// (16 MT))), 256 threads, numbered token split fastest as above; a block serves MT m16 tiles of
// rows. A warp keeps OPT_G_DEPTH K blocks of weights, scales and its rows' activations in flight in
// registers (the rows are read straight from L2: a warp reads only its own K blocks of them).
//
// A row's bits do not depend on how many rows share the launch. An output is one warp's chain of
// MMAs over its K blocks in ascending order, from zero, then the eight warp partials summed in warp
// order; an MMA's output element depends only on its A row, its B column, their scales and its own
// accumulator. So neither the row count, MT, the split nor the row's slot in its m16 tile enters
// it, and rows past `tokens` (zero operands) change nothing. The bits are not the FMA forms' (the
// MMA sums a K block's 32 products in its own order and rounding) nor the bulk GEMMs' in
// opt_mma_sm121.cu (those fold every K block into one accumulator per output).
//
// K order inside a block: lane (g = lane / 4, t = lane % 4) reads bytes 8t..8t+7 of each of its
// rows with one 8-byte load and feeds the first half to the MMA's k slots for 4t..4t+3 (E4M3) or
// 2t..2t+1 of the first k16 MMA (bf16), the second half to the next ones; A and B use the same map,
// so the products are the K block's 32 and the permutation is fixed.
//
// fp8a: E4M3 rows (one ue8m0 per 32 along K) x B12x E4M3 tiles, m16n8k32 kind::mxf8f6f4 with both
//   scales applied by the MMA. bf16a: bf16 rows x the same tiles widened to bf16 times the tile scale
//   (exact), two m16n8k16 bf16 MMAs per K block, as in opt_mma_bf16_body.
#include "opt_mma_bf16_sm121.cuh"

__device__ __forceinline__ uint2 opt_gm_ldw(const uint8_t *p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

struct OptPdlNoop {
    __device__ __forceinline__ void operator()() const {}
};

// docs/decode-math.tex Proposal 3, layout B: a dense E4M3 plane in seven-bit groups. Record r of a
// plane is its r-th 32x32 tile (tile32 * k_blocks + kb, the raw plane's order) and holds the tile's
// 128 groups of eight codes, group 32 j + l being row 8 j + l / 4, bytes 8 (l % 4) .. + 7: the
// group a lane of opt_gemv_mma_tile loads. A group whose eight codes all have the exponent field's
// top bit set (bit 6) is regular and stored in 56 bits, code i as bits 7 i .. 7 i + 6 holding
// (sign, the exponent's low three bits, mantissa); any other group is stored raw in 64. The record
// is 16 bytes of flags (bit 32 j + l set: group 32 j + l raw), then the groups in order, padded to
// 16 bytes; dir[r] is its offset in 16-byte units and dir[r + 1] - dir[r] its length. Decoding a
// regular code puts the exponent's top bit back, so the MMA receives the plane's own bytes.
#define OG7_STAGE_WORDS 264u

__device__ __forceinline__ uint4 opt_gm_ldw4(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Four seven-bit codes (bits 0..27) spread to the low seven bits of four bytes.
__device__ __forceinline__ uint32_t og7_spread4(uint32_t y) {
    return (y & 0x7Fu) | ((y << 1) & 0x7F00u) | ((y << 2) & 0x7F0000u) | ((y << 3) & 0x7F000000u);
}

// Four seven-bit codes, one a byte, back to their E4M3 bytes: the sign to bit 7, bit 6 set.
__device__ __forceinline__ uint32_t og7_dec4(uint32_t r) {
    return ((r & 0x40404040u) << 1) | 0x40404040u | (r & 0x3F3F3F3Fu);
}

// Group idx of a record staged as words at st: its eight E4M3 bytes as two words, low byte first.
__device__ __forceinline__ uint2 og7_group(const uint32_t *st, uint32_t idx) {
    const uint32_t jf = idx >> 5;
    const uint32_t l = idx & 31u;
    uint32_t before = __popc(st[jf] & ((1u << l) - 1u));
#pragma unroll
    for (uint32_t k = 0; k < 3u; ++k) before += k < jf ? __popc(st[k]) : 0u;
    const bool raw = ((st[jf] >> l) & 1u) != 0u;
    const uint32_t pos = 16u + 7u * idx + before;
    const uint32_t q = pos >> 2;
    const uint32_t sh = (pos & 3u) * 8u;
    const uint32_t b0 = __funnelshift_r(st[q], st[q + 1u], sh);
    const uint32_t b1 = __funnelshift_r(st[q + 1u], st[q + 2u], sh);
    if (raw) return make_uint2(b0, b1);
    return make_uint2(og7_dec4(og7_spread4(b0 & 0x0FFFFFFFu)),
                      og7_dec4(og7_spread4(__funnelshift_r(b0, b1, 28) & 0x0FFFFFFFu)));
}

// The record at w + dir[rec] (16-byte units) into the warp's stage, coalesced, 16 bytes a lane.
__device__ __forceinline__ void og7_stage_load(const uint4 *w, uint32_t off, uint32_t len, uint32_t lane,
                                               uint4 v[3]) {
#pragma unroll
    for (uint32_t r = 0; r < 3u; ++r) {
        const uint32_t i = r * 32u + lane;
        v[r] = i < len ? opt_gm_ldw4(w + off + i) : make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void og7_stage_store(uint32_t *st, uint32_t len, uint32_t lane, const uint4 v[3]) {
#pragma unroll
    for (uint32_t r = 0; r < 3u; ++r) {
        const uint32_t i = r * 32u + lane;
        if (i < len) reinterpret_cast<uint4 *>(st)[i] = v[r];
    }
}

// P7: w is a plane's seven-bit records and wdir their directory (one group, k_stride_blocks 0 or
// k_blocks, 32 columns a block); the bytes handed to the MMA are the raw plane's.
template <bool BF16A, int MT, bool OUT_F32 = false, int NCOLS = 32, bool SPLIT_PDL = false,
          typename WaitFn = OptPdlNoop, bool P7 = false>
__device__ __forceinline__ void opt_gemv_mma_tile(
    const uint8_t *__restrict__ a, const uint8_t *__restrict__ a_scales,
    const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,
    const uint32_t cols, const uint32_t inner, const uint32_t tokens,
    const uint64_t a_tok_stride, const uint64_t out_tok_stride,
    const uint64_t a_grp_stride, const uint64_t w_grp_stride, const uint64_t s_grp_stride,
    const uint64_t out_grp_stride, const uint32_t k_stride_blocks,
    const uint32_t tile, const uint32_t group, const uint32_t z0,
    WaitFn pdl_wait = OptPdlNoop{}, const uint32_t *__restrict__ wdir = nullptr) {
    static_assert(!(P7 && BF16A), "seven-bit records serve the E4M3-activation forms");
    static_assert(!P7 || NCOLS == 32, "seven-bit records serve the 32-column blocks");
    static_assert(NCOLS == 8 || NCOLS == 16 || NCOLS == 32, "NCOLS must be 8, 16, or 32");
    constexpr int NT = NCOLS / 8;
    constexpr uint32_t ROWS = 16u * (uint32_t)MT;
    constexpr uint32_t EB = BF16A ? 2u : 1u;
    // Activation words per row per K block per lane: 8 bf16 or 8 E4M3.
    constexpr int AW = BF16A ? 4 : 2;
    // One m16 sub-tile's warp partials, [warp][accumulator register][lane].
    __shared__ float red[OPT_G_WARPS][NT * 4][32];
    __shared__ __align__(16) uint32_t og7_st[P7 ? OPT_G_WARPS : 1u][P7 ? OG7_STAGE_WORDS : 4u];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t k_blocks = inner >> 5;
    const uint32_t live = tokens - z0 < ROWS ? tokens - z0 : ROWS;

    const uint32_t k_row = k_stride_blocks != 0u ? k_stride_blocks : k_blocks;
    const uint32_t col0 = tile * (uint32_t)NCOLS;
    const uint32_t tile32 = col0 >> 5;
    const uint32_t col_in_32 = col0 & 31u;
    // This lane's 8 bytes of weight row col_in_32 + 8j + g (j = 0..NT-1) of the 32-col MX tile.
    const uint8_t *wt =
        w + group * w_grp_stride + (uint64_t)tile32 * k_row * 1024u + (col_in_32 + g) * 32u + t * 8u;
    const uint8_t *st = ws + group * s_grp_stride + (uint64_t)tile32 * k_row;
    const uint64_t a_base = group * a_grp_stride + (uint64_t)z0 * a_tok_stride;

    // The lane's rows g and g + 8 of each m16 tile, and (E4M3) the row whose scale it supplies.
    const uint8_t *arow[MT][2];
    bool aok[MT][2];
    const uint8_t *srow[MT];
    bool sok[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t r = (uint32_t)mt * 16u + g + 8u * (uint32_t)h;
            aok[mt][h] = r < live;
            arow[mt][h] = a + (a_base + (uint64_t)r * a_tok_stride) * EB + t * 8u * EB;
        }
        const uint32_t rs = (uint32_t)mt * 16u + g + 8u * (lane & 1u);
        sok[mt] = rs < live;
        srow[mt] = a_scales + (a_base + (uint64_t)rs * a_tok_stride) / 32u;
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][j][c] = 0.0f;

    const uint32_t mine = warp < k_blocks ? (k_blocks - warp + OPT_G_WARPS - 1u) / OPT_G_WARPS : 0u;
    uint32_t wq[OPT_G_DEPTH][2 * NT];
    uint4 wv[P7 ? OPT_G_DEPTH : 1u][3];
    uint32_t wl[P7 ? OPT_G_DEPTH : 1u];
    uint32_t wsc[OPT_G_DEPTH];
    uint32_t aq[OPT_G_DEPTH][MT][2][AW];
    uint32_t asc[OPT_G_DEPTH][MT];
    const uint32_t rec0 = tile32 * k_row;
    auto fetch_w = [&](const uint32_t d, const uint32_t kb) {
        if constexpr (P7) {
            const uint32_t off = __ldg(wdir + rec0 + kb);
            wl[d] = __ldg(wdir + rec0 + kb + 1u) - off;
            og7_stage_load(reinterpret_cast<const uint4 *>(w), off, wl[d], lane, wv[d]);
        } else {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint2 v = opt_gm_ldw(wt + (uint64_t)kb * 1024u + (uint32_t)j * 256u);
                wq[d][2 * j] = v.x;
                wq[d][2 * j + 1] = v.y;
            }
        }
        wsc[d] = __ldg(st + kb);
    };
    auto fetch_a = [&](const uint32_t d, const uint32_t kb) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if constexpr (BF16A) {
                    const uint4 v = aok[mt][h] ? __ldg(reinterpret_cast<const uint4 *>(arow[mt][h] + kb * 64u))
                                               : make_uint4(0u, 0u, 0u, 0u);
                    aq[d][mt][h][0] = v.x;
                    aq[d][mt][h][1] = v.y;
                    aq[d][mt][h][2] = v.z;
                    aq[d][mt][h][3] = v.w;
                } else {
                    const uint2 v = aok[mt][h] ? __ldg(reinterpret_cast<const uint2 *>(arow[mt][h] + kb * 32u))
                                               : make_uint2(0u, 0u);
                    aq[d][mt][h][0] = v.x;
                    aq[d][mt][h][1] = v.y;
                }
            }
            if constexpr (!BF16A) asc[d][mt] = sok[mt] ? (uint32_t)__ldg(srow[mt] + kb) : 127u;
        }
    };
    auto fetch = [&](const uint32_t d, const uint32_t kb) {
        fetch_w(d, kb);
        fetch_a(d, kb);
    };
    if constexpr (SPLIT_PDL) {
        // Constant weight+scale loads run concurrently with the predecessor grid before OPT_PDL_WAIT().
#pragma unroll
        for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
            if (d < mine) fetch_w(d, warp + d * OPT_G_WARPS);
        }
        pdl_wait();
#pragma unroll
        for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
            if (d < mine) fetch_a(d, warp + d * OPT_G_WARPS);
        }
    } else {
#pragma unroll
        for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
            if (d < mine) fetch(d, warp + d * OPT_G_WARPS);
        }
    }

    for (uint32_t i0 = 0; i0 < mine; i0 += OPT_G_DEPTH) {
#pragma unroll
        for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
            const uint32_t i = i0 + d;
            if (i < mine) {
                uint32_t b[2 * NT];
                if constexpr (P7) {
                    __syncwarp();
                    og7_stage_store(og7_st[warp], wl[d], lane, wv[d]);
                    __syncwarp();
                } else {
#pragma unroll
                    for (int q = 0; q < 2 * NT; ++q) b[q] = wq[d][q];
                }
                const uint32_t sfb = wsc[d];
                uint32_t av[MT][2][AW];
                uint32_t sfa[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int q = 0; q < AW; ++q) av[mt][h][q] = aq[d][mt][h][q];
                    sfa[mt] = asc[d][mt];
                }
                // Refill this slot DEPTH blocks ahead before the arithmetic.
                const uint32_t nx = i + OPT_G_DEPTH;
                if (nx < mine) fetch(d, warp + nx * OPT_G_WARPS);
                if constexpr (P7) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const uint2 v = og7_group(og7_st[warp], 32u * ((col_in_32 >> 3) + (uint32_t)j) + lane);
                        b[2 * j] = v.x;
                        b[2 * j + 1] = v.y;
                    }
                }
                if constexpr (BF16A) {
                    const float wscale = opt_ue8m0_f32((uint8_t)sfb);
                    uint32_t bb[NT][4];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        bb[j][0] = ob_e4m3x2(b[2 * j], wscale);
                        bb[j][1] = ob_e4m3x2(b[2 * j] >> 16, wscale);
                        bb[j][2] = ob_e4m3x2(b[2 * j + 1], wscale);
                        bb[j][3] = ob_e4m3x2(b[2 * j + 1] >> 16, wscale);
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const uint32_t a0[4] = {av[mt][0][0], av[mt][1][0], av[mt][0][1], av[mt][1][1]};
                        const uint32_t a1[4] = {av[mt][0][2], av[mt][1][2], av[mt][0][3], av[mt][1][3]};
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            ob_mma(acc[mt][j], a0, bb[j][0], bb[j][1]);
                            ob_mma(acc[mt][j], a1, bb[j][2], bb[j][3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const uint32_t af[4] = {av[mt][0][0], av[mt][1][0], av[mt][0][1], av[mt][1][1]};
#pragma unroll
                        for (int j = 0; j < NT; ++j) om_mma_e4m3(acc[mt][j], af, b[2 * j], b[2 * j + 1], sfa[mt], sfb);
                    }
                }
            }
        }
    }

    // Accumulator c of n8 tile j holds row g + 8 (c / 2), column col0 + 8j + 2t + c % 2.
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if ((uint32_t)mt * 16u >= live) break;
        if (mt > 0) __syncthreads();
#pragma unroll
        for (int r = 0; r < NT * 4; ++r) red[warp][r][lane] = acc[mt][r >> 2][r & 3];
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < (uint32_t)NT * 4u * 32u; idx += OPT_G_THREADS) {
            const uint32_t r = idx >> 5;
            const uint32_t l = idx & 31u;
            const uint32_t row = (uint32_t)mt * 16u + (l >> 2) + 8u * ((r & 3u) >> 1);
            const uint32_t col = col0 + 8u * (r >> 2) + 2u * (l & 3u) + (r & 1u);
            if (row >= live || col >= cols) continue;
            float s = 0.0f;
#pragma unroll
            for (uint32_t q = 0; q < OPT_G_WARPS; ++q) s += red[q][r][l];
            const uint64_t oidx = group * out_grp_stride + ((uint64_t)row + z0) * out_tok_stride + col;
            if constexpr (OUT_F32) {
                reinterpret_cast<float *>(out)[oidx] = s;
            } else {
                reinterpret_cast<__nv_bfloat16 *>(out)[oidx] = __float2bfloat16_rn(s);
            }
        }
    }
}

__device__ __forceinline__ uint32_t og_fp8x2_to_bf16x2(uint16_t pk, float sc) {
    const uint32_t h = opt_g_e4m3x2(pk);
    const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    // The bit pattern of the packed BF16x2, read through a union so the host clang CUDA probe
    // (which compiles without the C++ headers that declare memcpy here) parses it too.
    union {
        __nv_bfloat162 b;
        uint32_t u;
    } pack;
    pack.b = b;
    return pack.u;
}

// Shared BF16xMXFP8 MMA body for wo_a decode: NCOLS=16 (MT=1,2) writes BF16 rows, and NCOLS=32
// quantises the 32-column MX block directly into E4M3 codes + ue8m0 scale in the epilogue.
template <uint32_t MT, uint32_t NCOLS = 16u, bool QUANT = false, bool SPLIT_PDL = false,
          typename WaitFn = OptPdlNoop>
__device__ void opt_gemv_mma_bf16_n16_body(
    const __nv_bfloat16 *__restrict__ a, const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws,
    __nv_bfloat16 *__restrict__ out, const uint32_t cols, const uint32_t inner, const uint32_t tokens,
    const uint64_t a_tok_stride, const uint64_t out_tok_stride, const uint64_t a_grp_stride,
    const uint64_t w_grp_stride, const uint64_t s_grp_stride, const uint64_t out_grp_stride,
    const uint32_t k_stride_blocks, uint8_t *__restrict__ q_scales = nullptr,
    WaitFn pdl_wait = OptPdlNoop{}) {
    constexpr uint32_t WARPS = OPT_G_WARPS;
    constexpr uint32_t NT = NCOLS / 8u;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t lin = blockIdx.z * gridDim.x + blockIdx.x;
    const uint32_t n_tile = lin / gridDim.z;
    const uint32_t z_idx = lin - n_tile * gridDim.z;
    const uint32_t grp = blockIdx.y, n0 = n_tile * NCOLS, m0 = z_idx * (MT * 16u);
    const uint32_t m_cnt = tokens > m0 ? min(MT * 16u, tokens - m0) : 0u;
    if (m_cnt == 0u || n0 >= cols) return;

    const uint32_t kb_total = inner >> 5, col_in_32 = n0 & 31u;
    const uint32_t k_row = k_stride_blocks != 0u ? k_stride_blocks : kb_total;
    const uint8_t *wg = w + (uint64_t)grp * w_grp_stride + (uint64_t)(n0 >> 5) * k_row * 1024u;
    const uint8_t *wsg = ws + (uint64_t)grp * s_grp_stride + (uint64_t)(n0 >> 5) * k_row;
    const __nv_bfloat16 *ag = a + (uint64_t)grp * a_grp_stride;
    const uint32_t g = lane >> 2, q = lane & 3u;

    float sc_cur = 0.0f, sc_nxt = 0.0f;
    uint2 wpk_cur[NT], wpk_nxt[NT];
    auto fetch_wo_w = [&](float &sc_out, uint2 (&wpk_out)[NT], const uint32_t kb_idx) {
        if (kb_idx < kb_total) {
            const uint8_t *tp = wg + (uint64_t)kb_idx * 1024u;
            sc_out = opt_g_ue8m0(__ldg(wsg + kb_idx));
#pragma unroll
            for (uint32_t nt = 0; nt < NT; ++nt) {
                wpk_out[nt] = __ldcs(
                    reinterpret_cast<const uint2 *>(tp + (col_in_32 + nt * 8u + g) * 32u + q * 8u));
            }
        }
    };
    fetch_wo_w(sc_cur, wpk_cur, warp);
    if constexpr (SPLIT_PDL) {
        pdl_wait();
    }

    float acc[MT][NT][4];
#pragma unroll
    for (uint32_t mt = 0; mt < MT; ++mt)
#pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

    for (uint32_t kb = warp; kb < kb_total; kb += WARPS) {
        // Prefetch the next K-block's weights + scale before shuffles, FP8->BF16 converts, and MMAs.
        fetch_wo_w(sc_nxt, wpk_nxt, kb + WARPS);
        const float sc = sc_cur;
        uint32_t b0_0[NT], b1_0[NT], b0_1[NT], b1_1[NT];
        const uint32_t sh = (q & 1u) * 16u;
#pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
            const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].x, (lane & ~3u) | 0u);
            const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].y, (lane & ~3u) | 0u);
            const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].x, (lane & ~3u) | 1u);
            const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].y, (lane & ~3u) | 1u);
            const uint32_t x2 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].x, (lane & ~3u) | 2u);
            const uint32_t y2 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].y, (lane & ~3u) | 2u);
            const uint32_t x3 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].x, (lane & ~3u) | 3u);
            const uint32_t y3 = __shfl_sync(0xFFFFFFFFu, wpk_cur[nt].y, (lane & ~3u) | 3u);
            const uint32_t w0 = (q & 2u) ? y0 : x0;
            const uint32_t w1 = (q & 2u) ? y1 : x1;
            const uint32_t w2 = (q & 2u) ? y2 : x2;
            const uint32_t w3 = (q & 2u) ? y3 : x3;
            b0_0[nt] = og_fp8x2_to_bf16x2((w0 >> sh) & 0xFFFFu, sc);
            b1_0[nt] = og_fp8x2_to_bf16x2((w1 >> sh) & 0xFFFFu, sc);
            b0_1[nt] = og_fp8x2_to_bf16x2((w2 >> sh) & 0xFFFFu, sc);
            b1_1[nt] = og_fp8x2_to_bf16x2((w3 >> sh) & 0xFFFFu, sc);
        }
        sc_cur = sc_nxt;
#pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) wpk_cur[nt] = wpk_nxt[nt];
#pragma unroll
        for (uint32_t mt = 0; mt < MT; ++mt) {
            const uint32_t rb = mt * 16u;
            if (rb >= m_cnt) continue;
            const uint32_t *ap0 = reinterpret_cast<const uint32_t *>(
                ag + (uint64_t)(m0 + rb + (rb + g < m_cnt ? g : 0u)) * a_tok_stride + kb * 32u);
            const uint32_t *ap1 = reinterpret_cast<const uint32_t *>(
                ag + (uint64_t)(m0 + rb + (rb + g + 8u < m_cnt ? g + 8u : 0u)) * a_tok_stride + kb * 32u);
            const uint32_t a0_0 = (rb + g < m_cnt) ? __ldg(&ap0[q]) : 0u;
            const uint32_t a1_0 = (rb + g + 8u < m_cnt) ? __ldg(&ap1[q]) : 0u;
            const uint32_t a2_0 = (rb + g < m_cnt) ? __ldg(&ap0[q + 4u]) : 0u;
            const uint32_t a3_0 = (rb + g + 8u < m_cnt) ? __ldg(&ap1[q + 4u]) : 0u;
            const uint32_t a0_1 = (rb + g < m_cnt) ? __ldg(&ap0[8u + q]) : 0u;
            const uint32_t a1_1 = (rb + g + 8u < m_cnt) ? __ldg(&ap1[8u + q]) : 0u;
            const uint32_t a2_1 = (rb + g < m_cnt) ? __ldg(&ap0[12u + q]) : 0u;
            const uint32_t a3_1 = (rb + g + 8u < m_cnt) ? __ldg(&ap1[12u + q]) : 0u;
#pragma unroll
            for (uint32_t nt = 0; nt < NT; ++nt) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                    : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(b0_0[nt]), "r"(b1_0[nt]));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                    : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(b0_1[nt]), "r"(b1_1[nt]));
            }
        }
    }

    __shared__ float red[WARPS][MT * 16u][NCOLS];
#pragma unroll
    for (uint32_t mt = 0; mt < MT; ++mt)
#pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                red[warp][mt * 16u + g + 8u * (e >> 1)][nt * 8u + 2u * q + (e & 1)] = acc[mt][nt][e];
    __syncthreads();
    if constexpr (QUANT) {
        static_assert(NCOLS == 32u, "MXFP8 epilogue requires a 32-column MX block");
        uint8_t *q_codes = reinterpret_cast<uint8_t *>(out);
        for (uint32_t r = warp; r < m_cnt; r += WARPS) {
            float s = 0.0f;
#pragma unroll
            for (uint32_t wi = 0; wi < WARPS; ++wi) s += red[wi][r][lane];
            const float val = __bfloat162float(__float2bfloat16_rn(s));
            float amax = val < 0.0f ? -val : val;
            amax = amax > 0.0f ? amax : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, o);
                amax = other > amax ? other : amax;
            }
            const uint8_t scale = spark_act_quant_scale_code(amax);
            const float inv_s = __fdiv_rn(1.0f, spark_ue8m0_decode(scale));
            const uint64_t code_at =
                (uint64_t)grp * out_grp_stride + (uint64_t)(m0 + r) * out_tok_stride + n0 + lane;
            q_codes[code_at] = spark_fp8_e4m3_encode(__fmul_rn(val, inv_s));
            if (lane == 0u) {
                const uint64_t blk =
                    ((uint64_t)grp * out_grp_stride + (uint64_t)(m0 + r) * out_tok_stride + n0) >> 5;
                q_scales[blk] = scale;
            }
        }
    } else {
        for (uint32_t i = tid; i < m_cnt * NCOLS; i += WARPS * 32u) {
            const uint32_t r = i / NCOLS, c = i % NCOLS;
            float s = 0.0f;
#pragma unroll
            for (uint32_t wi = 0; wi < WARPS; ++wi) s += red[wi][r][c];
            out[(uint64_t)grp * out_grp_stride + (uint64_t)(m0 + r) * out_tok_stride + n0 + c] =
                __float2bfloat16_rn(s);
        }
    }
}

template <bool BF16A, int MT, bool OUT_F32 = false, int NCOLS = 32, bool SPLIT_PDL = false,
          typename WaitFn = OptPdlNoop, bool P7 = false>
__device__ __forceinline__ void opt_gemv_mma_body(
    const uint8_t *__restrict__ a, const uint8_t *__restrict__ a_scales,
    const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,
    const uint32_t cols, const uint32_t inner, const uint32_t tokens,
    const uint64_t a_tok_stride, const uint64_t out_tok_stride,
    const uint64_t a_grp_stride, const uint64_t w_grp_stride, const uint64_t s_grp_stride,
    const uint64_t out_grp_stride, const uint32_t k_stride_blocks,
    WaitFn pdl_wait = OptPdlNoop{}, const uint32_t *__restrict__ wdir = nullptr) {
    const uint32_t lin = blockIdx.z * gridDim.x + blockIdx.x;
    const uint32_t tile = lin / gridDim.z;
    const uint32_t z0 = (lin - tile * gridDim.z) * (16u * (uint32_t)MT);
    opt_gemv_mma_tile<BF16A, MT, OUT_F32, NCOLS, SPLIT_PDL, WaitFn, P7>(
        a, a_scales, w, ws, out, cols, inner, tokens, a_tok_stride, out_tok_stride, a_grp_stride,
        w_grp_stride, s_grp_stride, out_grp_stride, k_stride_blocks, tile, blockIdx.y, z0,
        pdl_wait, wdir);
}

#define OPT_GEMV_MMA_ENTRY(name, BF16A, MT, NCOLS)                                                 \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS) name(                              \
        const void *__restrict__ a, const uint8_t *__restrict__ a_scales,                            \
        const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,     \
        const uint32_t cols, const uint32_t inner, const uint32_t tokens,                          \
        const uint64_t a_tok_stride, const uint64_t out_tok_stride, const uint64_t a_grp_stride,   \
        const uint64_t w_grp_stride, const uint64_t s_grp_stride, const uint64_t out_grp_stride,  \
        const uint32_t k_stride_blocks) {                                                          \
        OPT_PDL_LAUNCH();                                                                          \
        auto pdl_wait = []() { OPT_PDL_WAIT(); };                                                  \
        if constexpr (BF16A) {                                                                     \
            opt_gemv_mma_bf16_n16_body<MT, NCOLS, false, true>(                                    \
                reinterpret_cast<const __nv_bfloat16 *>(a), w, ws,                                 \
                reinterpret_cast<__nv_bfloat16 *>(out), cols, inner, tokens,                       \
                a_tok_stride, out_tok_stride, a_grp_stride, w_grp_stride, s_grp_stride,            \
                out_grp_stride, k_stride_blocks, nullptr, pdl_wait);                               \
        } else {                                                                                   \
            opt_gemv_mma_body<BF16A, MT, false, NCOLS, true>(                                      \
                reinterpret_cast<const uint8_t *>(a), a_scales, w, ws, out, cols, inner, tokens,   \
                a_tok_stride, out_tok_stride, a_grp_stride, w_grp_stride, s_grp_stride,            \
                out_grp_stride, k_stride_blocks, pdl_wait);                                        \
        }                                                                                          \
    }

#define OPT_GEMV_MMA_F32O_ENTRY(name, MT, NCOLS)                                                   \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS) name(                              \
        const void *__restrict__ a, const uint8_t *__restrict__ a_scales,                            \
        const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,     \
        const uint32_t cols, const uint32_t inner, const uint32_t tokens,                          \
        const uint64_t a_tok_stride, const uint64_t out_tok_stride, const uint64_t a_grp_stride,   \
        const uint64_t w_grp_stride, const uint64_t s_grp_stride, const uint64_t out_grp_stride,  \
        const uint32_t k_stride_blocks) {                                                          \
        OPT_PDL_LAUNCH();                                                                          \
        auto pdl_wait = []() { OPT_PDL_WAIT(); };                                                  \
        opt_gemv_mma_body<false, MT, true, NCOLS, true>(                                           \
            reinterpret_cast<const uint8_t *>(a), a_scales, w, ws, out, cols, inner, tokens,       \
            a_tok_stride, out_tok_stride, a_grp_stride, w_grp_stride, s_grp_stride,                \
            out_grp_stride, k_stride_blocks, pdl_wait);                                            \
    }

#define OPT_GEMV_MMA_FP8Q_ENTRY(name, MT)                                                          \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS) name(                              \
        const void *__restrict__ a, uint8_t *__restrict__ q_scales,                                \
        const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ q_codes, \
        const uint32_t cols, const uint32_t inner, const uint32_t tokens,                          \
        const uint64_t a_tok_stride, const uint64_t out_tok_stride, const uint64_t a_grp_stride,   \
        const uint64_t w_grp_stride, const uint64_t s_grp_stride, const uint64_t out_grp_stride,  \
        const uint32_t k_stride_blocks) {                                                          \
        OPT_PDL_LAUNCH();                                                                          \
        auto pdl_wait = []() { OPT_PDL_WAIT(); };                                                  \
        opt_gemv_mma_bf16_n16_body<MT, 32u, true, true>(                                           \
            reinterpret_cast<const __nv_bfloat16 *>(a), w, ws,                                     \
            reinterpret_cast<__nv_bfloat16 *>(q_codes), cols, inner, tokens,                       \
            a_tok_stride, out_tok_stride, a_grp_stride, w_grp_stride, s_grp_stride,                \
            out_grp_stride, k_stride_blocks, q_scales, pdl_wait);                                  \
    }

template <int NCOLS, typename WaitFn, bool P7 = false>
__device__ __forceinline__ void opt_gemv_mma_dual_fp8a_bf16o_body(
    const void *__restrict__ a, const uint8_t *__restrict__ a_scales,
    const uint8_t *__restrict__ w0, const uint8_t *__restrict__ ws0, void *__restrict__ out0,
    const uint8_t *__restrict__ w1, const uint8_t *__restrict__ ws1, void *__restrict__ out1,
    const uint32_t cols0, const uint32_t cols1, const uint32_t inner, const uint32_t tokens,
    const uint64_t a_tok_stride, WaitFn pdl_wait, const uint32_t *__restrict__ wdir0 = nullptr,
    const uint32_t *__restrict__ wdir1 = nullptr) {
    const uint32_t lin = blockIdx.z * gridDim.x + blockIdx.x;
    const uint32_t tile_all = lin / gridDim.z;
    const uint32_t z0 = (lin - tile_all * gridDim.z) * 16u;
    const uint32_t t0 = cols0 / (uint32_t)NCOLS;
    const bool second = tile_all >= t0;
    const uint32_t tile = second ? (tile_all - t0) : tile_all;
    const uint8_t *w = second ? w1 : w0;
    const uint8_t *ws = second ? ws1 : ws0;
    void *out = second ? out1 : out0;
    const uint32_t cols = second ? cols1 : cols0;
    opt_gemv_mma_tile<false, 1, false, NCOLS, true, WaitFn, P7>(
        reinterpret_cast<const uint8_t *>(a), a_scales, w, ws, out, cols, inner, tokens,
        a_tok_stride, (uint64_t)cols, 0ull, 0ull, 0ull, 0ull, 0u, tile, 0u, z0, pdl_wait,
        second ? wdir1 : wdir0);
}

#define OPT_GEMV_MMA_DUAL_ENTRY(name, NCOLS)                                                       \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS) name(                              \
        const void *__restrict__ a, const uint8_t *__restrict__ a_scales,                            \
        const uint8_t *__restrict__ w0, const uint8_t *__restrict__ ws0, void *__restrict__ out0,  \
        const uint8_t *__restrict__ w1, const uint8_t *__restrict__ ws1, void *__restrict__ out1,  \
        const uint32_t cols0, const uint32_t cols1, const uint32_t inner, const uint32_t tokens,   \
        const uint64_t a_tok_stride) {                                                             \
        OPT_PDL_LAUNCH();                                                                          \
        auto pdl_wait = []() { OPT_PDL_WAIT(); };                                                  \
        opt_gemv_mma_dual_fp8a_bf16o_body<NCOLS>(                                                  \
            a, a_scales, w0, ws0, out0, w1, ws1, out1, cols0, cols1, inner, tokens, a_tok_stride,  \
            pdl_wait);                                                                             \
    }

// By sweep over the decode projections at 1 to 64 rows: E4M3 rows use 32-col single-row tiles
// (`m1`, reading activations fewer times without register pressure); narrow projections (`n8` = 144
// CTAs on 576x2 shared_gate_up, `n16` = 112 CTAs on [wq_a; wkv]) wave-balance 48 SMs cleanly;
// bf16 rows (`wo_a`) use 16-col tiles (`n16`, doubling block count to fill 48 SMs cleanly),
// single-row (`m1`) up to 16 tokens and double-row (`m2`) above; and `fp8q` fuses 32-col
// epilogue quantisation.
OPT_GEMV_MMA_ENTRY(opt_gemv_mma_fp8a_bf16o_m1, false, 1, 32)
OPT_GEMV_MMA_ENTRY(opt_gemv_mma_fp8a_bf16o_m1_n16, false, 1, 16)
OPT_GEMV_MMA_ENTRY(opt_gemv_mma_fp8a_bf16o_m1_n8, false, 1, 8)
OPT_GEMV_MMA_F32O_ENTRY(opt_gemv_mma_fp8a_f32o_m1, 1, 32)
OPT_GEMV_MMA_F32O_ENTRY(opt_gemv_mma_fp8a_f32o_m1_n16, 1, 16)
OPT_GEMV_MMA_F32O_ENTRY(opt_gemv_mma_fp8a_f32o_m1_n8, 1, 8)
OPT_GEMV_MMA_ENTRY(opt_gemv_mma_bf16a_bf16o_m1, true, 1, 16)
OPT_GEMV_MMA_ENTRY(opt_gemv_mma_bf16a_bf16o_m2, true, 2, 16)
OPT_GEMV_MMA_FP8Q_ENTRY(opt_gemv_mma_bf16a_fp8q_m1, 1)
OPT_GEMV_MMA_FP8Q_ENTRY(opt_gemv_mma_bf16a_fp8q_m2, 2)
OPT_GEMV_MMA_DUAL_ENTRY(opt_gemv_mma_dual_fp8a_bf16o_m1, 32)
OPT_GEMV_MMA_DUAL_ENTRY(opt_gemv_mma_dual_fp8a_bf16o_m1_n16, 16)

// Fused MXFP8 gate+up + SwiGLU + MXFP8 quantisation for decode shared expert (tokens <= 8):
// Grid (cols / 16, 4, 1) = 144 CTAs for cols = 576 (3.00 exact waves on 48 SMs), 128 threads
// (4 warps: warps 0..1 compute gate K-warps 2*ks+0..1, warps 2..3 compute up K-warps 2*ks+0..1).
// Stores exact 8-warp partials to L2-resident scratch (`shared_gate`); the last of the 8 CTAs per
// 32-col MX tile sums warps 0..7 in exact ascending order, rounds to BF16, applies SwiGLU + BF16
// round + MXFP8 quantisation, and resets its ticket. 0-ULP bit-identical to
// opt_gemv_mma_fp8a_bf16o_m1_n8 + opt_rows_shared_swiglu_fp8 while removing 40+ launches/step.
extern "C" __global__ void __launch_bounds__(128) opt_gemv_mma_fp8a_swiglu_fp8o_m1(
    const uint8_t *__restrict__ a, const uint8_t *__restrict__ a_scales,
    const uint8_t *__restrict__ w1, const uint8_t *__restrict__ ws1,
    const uint8_t *__restrict__ w3, const uint8_t *__restrict__ ws3,
    float *__restrict__ scratch, uint32_t *__restrict__ ticket,
    uint8_t *__restrict__ codes_out, uint8_t *__restrict__ scales_out,
    const uint32_t cols, const uint32_t inner, const uint32_t tokens,
    const uint64_t a_tok_stride, const uint32_t k_stride_blocks,
    const uint32_t limit_bits) {
    OPT_PDL_LAUNCH();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tile32 = blockIdx.x >> 1;
    const uint32_t half = blockIdx.x & 1u;
    const uint32_t ks = blockIdx.y;
    const uint32_t col_in_32 = half * 16u;
    const uint32_t is_up = warp >> 1;
    const uint32_t gw = ks * 2u + (warp & 1u);
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t k_blocks = inner >> 5;
    const uint32_t k_row = k_stride_blocks != 0u ? k_stride_blocks : k_blocks;
    if (tokens == 0u || tokens > 8u || tile32 * 32u >= cols) {
        OPT_PDL_WAIT();
        return;
    }

    const uint8_t *w = is_up != 0u ? w3 : w1;
    const uint8_t *ws = is_up != 0u ? ws3 : ws1;
    const uint8_t *wt = w + (uint64_t)tile32 * k_row * 1024u + (col_in_32 + g) * 32u + t * 8u;
    const uint8_t *st = ws + (uint64_t)tile32 * k_row;

    const uint32_t mine = gw < k_blocks ? (k_blocks - gw + OPT_G_WARPS - 1u) / OPT_G_WARPS : 0u;
    uint32_t wq[OPT_G_DEPTH][4];
    uint32_t wsc[OPT_G_DEPTH];
    auto fetch_w = [&](const uint32_t d, const uint32_t kb) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint2 v = opt_gm_ldw(wt + (uint64_t)kb * 1024u + (uint32_t)j * 256u);
            wq[d][2 * j] = v.x;
            wq[d][2 * j + 1] = v.y;
        }
        wsc[d] = __ldg(st + kb);
    };
#pragma unroll
    for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
        if (d < mine) fetch_w(d, gw + d * OPT_G_WARPS);
    }
    OPT_PDL_WAIT();

    const bool aok = g < tokens;
    const uint8_t *arow = a + (uint64_t)(aok ? g : 0u) * a_tok_stride + t * 8u;
    const bool sok = (lane & 1u) == 0u && g < tokens;
    const uint8_t *srow = a_scales + ((uint64_t)(sok ? g : 0u) * a_tok_stride) / 32u;

    uint32_t aq[OPT_G_DEPTH][2];
    uint32_t asc[OPT_G_DEPTH];
    auto fetch_a = [&](const uint32_t d, const uint32_t kb) {
        const uint2 v = aok ? __ldg(reinterpret_cast<const uint2 *>(arow + kb * 32u))
                            : make_uint2(0u, 0u);
        aq[d][0] = v.x;
        aq[d][1] = v.y;
        asc[d] = sok ? (uint32_t)__ldg(srow + kb) : 127u;
    };
#pragma unroll
    for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
        if (d < mine) fetch_a(d, gw + d * OPT_G_WARPS);
    }

    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;

    for (uint32_t i0 = 0; i0 < mine; i0 += OPT_G_DEPTH) {
#pragma unroll
        for (uint32_t d = 0; d < OPT_G_DEPTH; ++d) {
            const uint32_t i = i0 + d;
            if (i < mine) {
                uint32_t b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = wq[d][q];
                const uint32_t sfb = wsc[d];
                const uint32_t af[4] = {aq[d][0], 0u, aq[d][1], 0u};
                const uint32_t sfa = asc[d];
                const uint32_t nx = i + OPT_G_DEPTH;
                if (nx < mine) {
                    const uint32_t nkb = gw + nx * OPT_G_WARPS;
                    fetch_w(d, nkb);
                    fetch_a(d, nkb);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) om_mma_e4m3(acc[j], af, b[2 * j], b[2 * j + 1], sfa, sfb);
            }
        }
    }

    const uint64_t tile_base = (uint64_t)tile32 * 16u * tokens * 32u;
    if (aok) {
        const uint64_t row_base = tile_base + (((uint64_t)is_up * 8u + gw) * tokens + g) * 32u + col_in_32;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            scratch[row_base + 8u * (uint32_t)j + 2u * t] = acc[j][0];
            scratch[row_base + 8u * (uint32_t)j + 2u * t + 1u] = acc[j][1];
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ uint32_t s_last;
    if (tid == 0u) {
        s_last = (atomicAdd(ticket + tile32, 1u) == 7u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) return;
    __threadfence();

    const float limit = __uint_as_float(limit_bits);
    for (uint32_t row = warp; row < tokens; row += 4u) {
        float sg = 0.0f;
        float su = 0.0f;
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
            sg += __ldcg(scratch + tile_base + ((uint64_t)q * tokens + row) * 32u + lane);
            su += __ldcg(scratch + tile_base + ((uint64_t)(8u + q) * tokens + row) * 32u + lane);
        }
        float gv = __bfloat162float(__float2bfloat16_rn(sg));
        float uv = __bfloat162float(__float2bfloat16_rn(su));
        if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
        }
        const float silu = __fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv)));
        const float value = __fmul_rn(silu, uv);
        const float h = __bfloat162float(__float2bfloat16_rn(value));
        float amax = h < 0.0f ? -h : h;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, offset);
            amax = other > amax ? other : amax;
        }
        const uint8_t scale_code = spark_act_quant_scale_code(amax);
        const float scale = spark_ue8m0_decode(scale_code);
        float scaled = __fdiv_rn(h, scale);
        scaled = scaled > SPARK_M4_ACT_E4M3_MAX ? SPARK_M4_ACT_E4M3_MAX : scaled;
        scaled = scaled < -SPARK_M4_ACT_E4M3_MAX ? -SPARK_M4_ACT_E4M3_MAX : scaled;
        const uint8_t code = spark_fp8_e4m3_encode(scaled);
        const uint64_t out_idx = (uint64_t)row * cols + tile32 * 32u + lane;
        codes_out[out_idx] = code;
        if (lane == 0u) scales_out[out_idx >> 5] = scale_code;
    }
    __syncthreads();
    if (tid == 0u) ticket[tile32] = 0u;
}

// The seven-bit forms of the E4M3-activation entries (layout B above): the same words, then the
// records' directory (two for the dual forms), with w (w0, w1) the records instead of the tiles.
#define OPT_GEMV_MMA_P7_ENTRY(name, OUTF32, NCOLS)                                                 \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS) name(                              \
        const void *__restrict__ a, const uint8_t *__restrict__ a_scales,                            \
        const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, void *__restrict__ out,     \
        const uint32_t cols, const uint32_t inner, const uint32_t tokens,                          \
        const uint64_t a_tok_stride, const uint64_t out_tok_stride, const uint64_t a_grp_stride,   \
        const uint64_t w_grp_stride, const uint64_t s_grp_stride, const uint64_t out_grp_stride,  \
        const uint32_t k_stride_blocks, const uint32_t *__restrict__ wdir) {                       \
        OPT_PDL_LAUNCH();                                                                          \
        auto pdl_wait = []() { OPT_PDL_WAIT(); };                                                  \
        opt_gemv_mma_body<false, 1, OUTF32, NCOLS, true, decltype(pdl_wait), true>(               \
            reinterpret_cast<const uint8_t *>(a), a_scales, w, ws, out, cols, inner, tokens,       \
            a_tok_stride, out_tok_stride, a_grp_stride, w_grp_stride, s_grp_stride,                \
            out_grp_stride, k_stride_blocks, pdl_wait, wdir);                                      \
    }
#define OPT_GEMV_MMA_DUAL_P7_ENTRY(name, NCOLS)                                                    \
    extern "C" __global__ void __launch_bounds__(OPT_G_THREADS) name(                              \
        const void *__restrict__ a, const uint8_t *__restrict__ a_scales,                            \
        const uint8_t *__restrict__ w0, const uint8_t *__restrict__ ws0, void *__restrict__ out0,  \
        const uint8_t *__restrict__ w1, const uint8_t *__restrict__ ws1, void *__restrict__ out1,  \
        const uint32_t cols0, const uint32_t cols1, const uint32_t inner, const uint32_t tokens,   \
        const uint64_t a_tok_stride, const uint32_t *__restrict__ wdir0,                           \
        const uint32_t *__restrict__ wdir1) {                                                      \
        OPT_PDL_LAUNCH();                                                                          \
        auto pdl_wait = []() { OPT_PDL_WAIT(); };                                                  \
        opt_gemv_mma_dual_fp8a_bf16o_body<NCOLS, decltype(pdl_wait), true>(                       \
            a, a_scales, w0, ws0, out0, w1, ws1, out1, cols0, cols1, inner, tokens, a_tok_stride,  \
            pdl_wait, wdir0, wdir1);                                                               \
    }
// Only the 32-column forms: a 16- or 8-column block would stage a whole record to use half or a
// quarter of it.
OPT_GEMV_MMA_P7_ENTRY(opt_gemv_mma_fp8a_bf16o_m1_p7, false, 32)
OPT_GEMV_MMA_P7_ENTRY(opt_gemv_mma_fp8a_f32o_m1_p7, true, 32)
OPT_GEMV_MMA_DUAL_P7_ENTRY(opt_gemv_mma_dual_fp8a_bf16o_m1_p7, 32)

// The records of a plane of `records` 32x32 tiles, built at load in three launches, each a warp a
// record (grid ceil(records / 8), 256 threads):
//   opt_gemv_p7_flags  - each group's flag word and each record's length in 16-byte units (len16);
//   opt_gemv_p7_write  - after the host's prefix sum of len16 into dir, the records themselves;
//   opt_gemv_p7_check  - every group read back through og7_group, the kernels' reader, against the
//                        tile; counts[0] += the groups that differ.
extern "C" __global__ void __launch_bounds__(256) opt_gemv_p7_flags(const uint8_t *__restrict__ w,
                                                                    const uint32_t records,
                                                                    uint32_t *__restrict__ flags,
                                                                    uint32_t *__restrict__ len16) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rec = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (rec >= records) return;
    const uint8_t *src = w + (uint64_t)rec * 1024u;
    uint32_t raws = 0u;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint2 v = *reinterpret_cast<const uint2 *>(src + (8u * j + (lane >> 2)) * 32u + (lane & 3u) * 8u);
        const bool regular = (v.x & 0x40404040u) == 0x40404040u && (v.y & 0x40404040u) == 0x40404040u;
        const uint32_t raw = __ballot_sync(0xFFFFFFFFu, !regular);
        if (lane == 0u) flags[rec * 4u + j] = raw;
        raws += __popc(raw);
    }
    if (lane == 0u) len16[rec] = (16u + 7u * 128u + raws + 15u) / 16u;
}

extern "C" __global__ void __launch_bounds__(256) opt_gemv_p7_write(const uint8_t *__restrict__ w,
                                                                    const uint32_t records,
                                                                    const uint32_t *__restrict__ flags,
                                                                    const uint32_t *__restrict__ dir,
                                                                    uint8_t *__restrict__ packed) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rec = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (rec >= records) return;
    const uint8_t *src = w + (uint64_t)rec * 1024u;
    uint8_t *dst = packed + (uint64_t)dir[rec] * 16u;
    const uint32_t end = (dir[rec + 1u] - dir[rec]) * 16u;
    const uint32_t f[4] = {flags[rec * 4u], flags[rec * 4u + 1u], flags[rec * 4u + 2u], flags[rec * 4u + 3u]};
    if (lane < 4u) reinterpret_cast<uint32_t *>(dst)[lane] = f[lane];
    uint32_t before = 0u;
    uint32_t used = 16u;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t idx = 32u * j + lane;
        const uint32_t pos = 16u + 7u * idx + before + __popc(f[j] & ((1u << lane) - 1u));
        const uint8_t *grp = src + (8u * j + (lane >> 2)) * 32u + (lane & 3u) * 8u;
        if ((f[j] >> lane) & 1u) {
            for (uint32_t i = 0; i < 8u; ++i) dst[pos + i] = grp[i];
        } else {
            uint64_t v = 0u;
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t c = grp[i];
                v |= (uint64_t)(((c >> 1) & 0x40u) | (c & 0x3Fu)) << (7u * i);
            }
            for (uint32_t i = 0; i < 7u; ++i) dst[pos + i] = (uint8_t)(v >> (8u * i));
        }
        before += __popc(f[j]);
    }
    used += 7u * 128u + before;
    for (uint32_t i = used + lane; i < end; i += 32u) dst[i] = 0u;
}

extern "C" __global__ void __launch_bounds__(256) opt_gemv_p7_check(const uint8_t *__restrict__ w,
                                                                    const uint32_t records,
                                                                    const uint32_t *__restrict__ dir,
                                                                    const uint8_t *__restrict__ packed,
                                                                    unsigned long long *__restrict__ counts) {
    __shared__ __align__(16) uint32_t stage[8][OG7_STAGE_WORDS];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t rec = blockIdx.x * 8u + warp;
    if (rec >= records) return;
    uint4 v[3];
    const uint32_t off = dir[rec];
    const uint32_t len = dir[rec + 1u] - off;
    og7_stage_load(reinterpret_cast<const uint4 *>(packed), off, len, lane, v);
    og7_stage_store(stage[warp], len, lane, v);
    __syncwarp();
    const uint8_t *src = w + (uint64_t)rec * 1024u;
    uint32_t differ = 0u;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint2 want = *reinterpret_cast<const uint2 *>(src + (8u * j + (lane >> 2)) * 32u + (lane & 3u) * 8u);
        const uint2 got = og7_group(stage[warp], 32u * j + lane);
        differ += (got.x != want.x || got.y != want.y) ? 1u : 0u;
    }
    if (differ != 0u) atomicAdd(counts, (unsigned long long)differ);
}
