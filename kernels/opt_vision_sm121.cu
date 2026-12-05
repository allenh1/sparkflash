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

// kernels/opt_vision_sm121.cu
//
// The vision tower (DECISIONS.md D59): the checkpoint's vision.py ViT and aligner over one image,
// and the copy of an image span's rows into the embedding gather. Rank 3 runs all of it; the image
// placeholder's embedding row is in its vocabulary slice, so the span rows go into its own gather
// slot and the exchange that follows hands them to the other ranks.
//
// Every tensor is bf16 with f32 arithmetic, rounded where the reference's torch ops round: a
// linear layer adds its bias to the f32 accumulator and rounds once; a residual adds the rounded
// projection to the rounded stream and rounds again; SiLU, GELU, RoPE and RMSNorm compute in f32
// and round their outputs. The GEMMs and the attention sum in their own order, so the tower
// matches torch to accumulation-order rounding, not bit for bit.
//
// opt_vision_patchify: the canvas (u8 RGB, rows top to bottom) to the ViT patches, bf16
//   [patches][608]: feature (c, py, px) at c * 196 + py * 14 + px is load_image's
//   (v / 255 - 0.5) / 0.5, and features 588.. are zero (K padded to a multiple of 32). Patches are
//   in row-major (vh, vw) order. One thread per element.
// opt_vision_gemm: out[m][n] = A[m][:k] . W[n][:k] (+ bias[n]), W row-major bf16 [n][k], with
//   mma.sync m16n8k16 bf16 into f32. flags: 1 adds the result to out (the residual), 2 applies the
//   erf GELU to the rounded result, 4 the tanh GELU (gelu_pytorch_tanh) instead. k is a multiple of 32, n of 8, lda and ldo of 8. Grid
//   (ceil(n / 128), ceil(m / 128)), 256 threads: a block owns 128 rows x 128 columns and walks K 32
//   at a time through a double-buffered cp.async pipeline; warp (wm, wn) computes 64 rows x 32
//   columns.
// opt_vision_rmsnorm: out = bf16(w * (x * rsqrt(mean(x^2) + 1e-6))) over rows of 1024, one warp
//   per row, grid ceil(m / 8), 256 threads.
// opt_vision_rope: the 2D rotary embedding on the q and k thirds of the qkv rows, in place. With
//   P = head_dim / 2 pairs, pair (i, i + P) of a head turns by hpos * f_i for i < P / 2 and
//   wpos * f_(i - P / 2) after, f_j = 1 / 10000^(2j / P) (64: 32 pairs; Qwen's 72: 36). One
//   thread per pair, 256 threads.
// opt_vision_attn: bidirectional attention over the image's patches, scale 1/sqrt(head_dim), one
//   head per blockIdx.y. Grid (ceil(n / 64), heads), 128 threads: a block owns 64 queries (16 per
//   warp) and walks the keys 64 at a time with an online softmax, K and V double-buffered through
//   cp.async. A head that is not a whole number of 16-wide MMA steps (Qwen's 72) is staged
//   zero-padded to the next one (80); a head whose tiles pass the 48 KiB static limit takes them as
//   dynamic shared memory, which the host reserves at load (OV_ATTN_SHARED_BYTES).
// opt_vision_swiglu: out[m][j] = bf16(bf16(silu(g[m][j])) * g[m][2816 + j]), one thread per two
//   outputs.
// opt_vision_unfold: the aligner's 3 x 3 unfold of the ViT rows, [rows][9216] with feature
//   c * 9 + ky * 3 + kx, zero past the patch grid's right and bottom edges. One thread per element.
// opt_vision_span_rows: copies one bf16 row, as wide as the instance's aligner, into the gather
// slot (the released tower's 5,120, the 4,096 proof instance's own): pair i of the table is
//   (destination row, source address). Grid count, 256 threads.
// opt_vision_route: the image tokens' expert choice. The reference's gate picks an image-span
//   token's experts with bias_vl instead of bias (model.py Gate); the router kernels have already
//   routed every row with bias, so this re-routes the listed rows: the same stage two as
//   opt_mma_router_topk (biased picks, ties to the lower id, unbiased scores normalised in selection
//   order + 1e-20, x 1.5) with bias_vl, over the row's 384 values in src. raw = 1: src holds the
//   raw gate dots (the bulk router's) and the score is sqrt(softplus(dot)) as there; raw = 0: src
//   holds the scores (the rows router's). One warp per listed row, grid ceil(count / 8), 256
//   threads.

// opt_vision_patchify_padded: a single-frame canvas (u8 RGB) to patches in 2 x 2 merge-block
//   order, bf16 [patches][KP]: patch p is cell p / 4 of a cells_w-wide raster, then row and column
//   in the cell; feature f < 3 * patch^2 at (py, px, c) = (f / (3 patch), f / 3 % patch, f % 3)
//   is (x - 127.5) / 127.5 in f32 rounded once, a sample past the right or bottom edge the -1 pad;
//   features past it zero (K padded to a multiple of 32). One thread an element. (Inkling-2's
//   processor: it pads rather than resizes.)
// opt_vision_layernorm_bias: LayerNorm with a weight and a bias over rows of the instance width,
//   the statistics in f32 in two passes (mean, then the squared deviations); out may be x. One warp
//   a row, grid ceil(m / 8), 256 threads.
// opt_vision_rope_axial: the axial rope on the q and k thirds of rows 1..m, in place; row 0 (a class
//   token at (0, 0)) is left alone. Interleaved pair (2i, 2i + 1) of a head turns by the patch's
//   column (counted from one) for i < head_dim / 4 and by its row after, through the host's f32
//   tables cos / sin [position][head_dim / 4]: (x0 c - x1 s, x1 c + x0 s) in f32, rounded once.
//   One thread a pair, 256 threads.
// opt_vision_layer_scale_add: the layer scale's residual over rows of the instance width,
//   x = bf16(x + bf16(gamma * h)). One thread two values, 256 threads.

#pragma once  // kernels/relative_stack_sm121.cu includes this file with its tower's instances

#include "opt_pdl_sm121.cuh"
#include "opt_common_sm121.cuh"
#include "opt_mma_bf16_sm121.cuh"

// The shared ldmatrix and MMA, under the names this image used.
#define ov_ldsm4_t opt_ldsm4_t
#define ov_ldsm4 om_ldsm4
#define ov_mma ob_mma

// The shared header's helpers, under the names this image used.
#define ov_ldsm4_t opt_ldsm4_t
#include <cuda_bf16.h>
#include <stdint.h>

// The model shapes are instance arguments (kernels/instances.toml): this source has no default
// width, head count, patch side, MLP/aligner width or expert count, and a build that does not
// name an instance does not compile. Each entry below is gated on its own instance's macros, so
// the released cubin keeps exactly the symbols the forward loads and a second shape can be built
// into a cubin of its own. The patch side is a template parameter of the patchify body (D85): 14
// for DeepSeek's and GLM's towers, 16 for Qwen's; its feature count and the GEMM K stride follow
// from it.
#if !defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_16_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_GEMM_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_ROPE_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_ATTN_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_4096_SM121_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_SWIGLU_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_UNFOLD_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_ROUTE_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_EPS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_HEAD_RMSNORM_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_SWIGLU_CLAMPED_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_CENTRED_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_MERGE_2X2_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_LAYERNORM_GELU_OUT_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_SWIGLU_MERGER_INTERMEDIATE) && \
    !defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_PADDED_PATCH) && \
    !defined(SPARK_INSTANCE_OPT_VISION_LAYERNORM_BIAS_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HEADS) && \
    !defined(SPARK_INSTANCE_OPT_VISION_LAYER_SCALE_ADD_HIDDEN)
#error "opt_vision_sm121.cu: no instance macros; every shape is an argument from kernels/instances.toml"
#endif

#define OV_GEMM_RESIDUAL 1u
#define OV_GEMM_GELU 2u
#define OV_GEMM_GELU_TANH 4u

#define OV_BM 128u
#define OV_BN 128u
#define OV_BK 32u
#define OV_LD 40u    // bf16 per shared GEMM row: 32 + 8 padding (80 B), so ldmatrix phases do not conflict

#define OV_AQ 64u    // queries per attention block
#define OV_AK 64u    // keys per attention tile
#define OV_ALD 72u   // bf16 per shared attention row: 64 + 8 padding (144 B)

__device__ __forceinline__ uint32_t ov_smem(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

// 16 bytes global -> shared, zero-filled when !valid (the source is then not read).
__device__ __forceinline__ void ov_cp16(uint32_t dst, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void ov_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void ov_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}




__device__ __forceinline__ uint32_t ov_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&v);
}

// F.gelu (erf) on a bf16 value, in f32.
__device__ __forceinline__ float ov_gelu(float x) {
    return x * 0.5f * (1.0f + erff(x * 0.7071067811865476f));
}

// The tanh GELU (gelu_pytorch_tanh) on a bf16 value, in f32, in the order torch's opmath body
// writes it: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
__device__ __forceinline__ float ov_gelu_tanh(float x) {
    const float cube = x * x * x;
    const float inner = 0.7978845608028654f * (x + 0.044715f * cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// F.silu on a bf16 value, in f32.
__device__ __forceinline__ float ov_silu(float x) {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

template <uint32_t PATCH>
__device__ __forceinline__ void opt_vision_patchify_body(
    const uint8_t *__restrict__ canvas, __nv_bfloat16 *__restrict__ out, const uint32_t n_vit_w,
    const uint32_t width, const uint32_t patches) {
    static_assert(PATCH > 0u, "the instance names a positive patch side");
    constexpr uint32_t kFeatures = 3u * PATCH * PATCH;
    constexpr uint32_t kStride = (kFeatures + 31u) / 32u * 32u;
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t patch = t / kStride;
    const uint32_t f = (uint32_t)(t % kStride);
    if (patch >= patches) return;
    float v = 0.0f;
    if (f < kFeatures) {
        const uint32_t c = f / (PATCH * PATCH);
        const uint32_t r = f % (PATCH * PATCH);
        const uint64_t y = (patch / n_vit_w) * PATCH + r / PATCH;
        const uint64_t x = (patch % n_vit_w) * PATCH + r % PATCH;
        const float byte = (float)canvas[(y * width + x) * 3u + c];
        v = __fdiv_rn(__fsub_rn(__fdiv_rn(byte, 255.0f), 0.5f), 0.5f);
    }
    out[t] = __float2bfloat16_rn(v);
}

// The 14-pixel patch DeepSeek's and GLM's towers declare.
#if defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_vision_patchify(
    const uint8_t *__restrict__ canvas, __nv_bfloat16 *__restrict__ out, const uint32_t n_vit_w,
    const uint32_t width, const uint32_t patches) {
    OPT_PDL_ENTRY();
    opt_vision_patchify_body<SPARK_INSTANCE_OPT_VISION_PATCHIFY_PATCH>(
        canvas, out, n_vit_w, width, patches);
}
#endif

// The 16-pixel patch Qwen's tower declares (D85): the same body, its own instantiation.
#if defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_16_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_vision_patchify_16(
    const uint8_t *__restrict__ canvas, __nv_bfloat16 *__restrict__ out, const uint32_t n_vit_w,
    const uint32_t width, const uint32_t patches) {
    OPT_PDL_ENTRY();
    opt_vision_patchify_body<SPARK_INSTANCE_OPT_VISION_PATCHIFY_16_PATCH>(
        canvas, out, n_vit_w, width, patches);
}
#endif

// The projection takes rows, columns and the reduction extent at run time; only the tile shape is
// compiled. The instance gates the symbol, not a width.
#if defined(SPARK_INSTANCE_OPT_VISION_GEMM_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_vision_gemm(
    const __nv_bfloat16 *__restrict__ a, const __nv_bfloat16 *__restrict__ w,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *out, const uint32_t m, const uint32_t n,
    const uint32_t k, const uint64_t lda, const uint64_t ldo, const uint32_t flags) {
    OPT_PDL_ENTRY();
    __shared__ __align__(16) __nv_bfloat16 s_a[2][OV_BM * OV_LD];
    __shared__ __align__(16) __nv_bfloat16 s_w[2][OV_BN * OV_LD];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n0 = blockIdx.x * OV_BN;
    const uint32_t m0 = blockIdx.y * OV_BM;
    const uint32_t k_steps = k / OV_BK;

    // Each thread moves two 16-byte chunks of the A tile and two of the W tile per stage.
    auto load = [&](uint32_t stage, uint32_t ks) {
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t idx = tid + i * 256u;
            const uint32_t row = idx >> 2;
            const uint32_t chunk = idx & 3u;
            const uint64_t col = (uint64_t)ks * OV_BK + chunk * 8u;
            const bool a_live = m0 + row < m;
            ov_cp16(ov_smem(&s_a[stage][row * OV_LD + chunk * 8u]),
                    a + (a_live ? (uint64_t)(m0 + row) * lda + col : 0u), a_live);
            const bool w_live = n0 + row < n;
            ov_cp16(ov_smem(&s_w[stage][row * OV_LD + chunk * 8u]),
                    w + (w_live ? (uint64_t)(n0 + row) * k + col : 0u), w_live);
        }
    };

    const uint32_t wm = warp & 1u;   // rows 64 wm .. 64 wm + 63
    const uint32_t wn = warp >> 1;   // columns 32 wn .. 32 wn + 31
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    load(0u, 0u);
    ov_commit();
    for (uint32_t ks = 0; ks < k_steps; ++ks) {
        const uint32_t stage = ks & 1u;
        if (ks + 1u < k_steps) {
            load(stage ^ 1u, ks + 1u);
            ov_commit();
            ov_wait<1>();
        } else {
            ov_wait<0>();
        }
        __syncthreads();
        const __nv_bfloat16 *sa = s_a[stage];
        const __nv_bfloat16 *sw = s_w[stage];
#pragma unroll
        for (uint32_t kk = 0; kk < 2u; ++kk) {
            const uint32_t k0 = kk * 16u;
            uint32_t b[4][2];
#pragma unroll
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t col = wn * 32u + p * 16u + (lane & 7u) + 8u * (lane >> 4);
                const uint32_t at = k0 + 8u * ((lane >> 3) & 1u);
                ov_ldsm4(ov_smem(&sw[col * OV_LD + at]), b[2 * p][0], b[2 * p][1], b[2 * p + 1][0], b[2 * p + 1][1]);
            }
#pragma unroll
            for (uint32_t mt = 0; mt < 4u; ++mt) {
                const uint32_t row = wm * 64u + mt * 16u + (lane & 15u);
                const uint32_t at = k0 + 8u * (lane >> 4);
                uint32_t af[4];
                ov_ldsm4(ov_smem(&sa[row * OV_LD + at]), af[0], af[1], af[2], af[3]);
#pragma unroll
                for (uint32_t nt = 0; nt < 4u; ++nt) ov_mma(acc[mt][nt], af, b[nt][0], b[nt][1]);
            }
        }
        __syncthreads();
    }

    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
#pragma unroll
    for (uint32_t mt = 0; mt < 4u; ++mt) {
#pragma unroll
        for (uint32_t half = 0; half < 2u; ++half) {
            const uint32_t row = m0 + wm * 64u + mt * 16u + g + 8u * half;
            if (row >= m) continue;
#pragma unroll
            for (uint32_t nt = 0; nt < 4u; ++nt) {
                const uint32_t col = n0 + wn * 32u + nt * 8u + 2u * q;
                if (col >= n) continue;
                float v0 = acc[mt][nt][2u * half];
                float v1 = acc[mt][nt][2u * half + 1u];
                if (bias != nullptr) {
                    v0 += __bfloat162float(bias[col]);
                    v1 += __bfloat162float(bias[col + 1u]);
                }
                __nv_bfloat162 t = __floats2bfloat162_rn(v0, v1);
                if ((flags & OV_GEMM_GELU) != 0u) {
                    const float2 f = __bfloat1622float2(t);
                    t = __floats2bfloat162_rn(ov_gelu(f.x), ov_gelu(f.y));
                } else if ((flags & OV_GEMM_GELU_TANH) != 0u) {
                    const float2 f = __bfloat1622float2(t);
                    t = __floats2bfloat162_rn(ov_gelu_tanh(f.x), ov_gelu_tanh(f.y));
                }
                __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(out + (uint64_t)row * ldo + col);
                if ((flags & OV_GEMM_RESIDUAL) != 0u) {
                    const float2 x = __bfloat1622float2(*dst);
                    const float2 y = __bfloat1622float2(t);
                    t = __floats2bfloat162_rn(x.x + y.x, x.y + y.y);
                }
                *dst = t;
            }
        }
    }
}
#endif

// Either norm entry may be the only one an instance names: the released one for DeepSeek's tower,
// the epsilon-taking one for a description that states another (GLM's 1e-5). They share this body,
// so a build that names both must name the same width.
#if defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_HIDDEN) && defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_EPS_HIDDEN)
static_assert(SPARK_INSTANCE_OPT_VISION_RMSNORM_HIDDEN == SPARK_INSTANCE_OPT_VISION_RMSNORM_EPS_HIDDEN,
              "the two norm entries share one body, so they share one width");
#endif
#if defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_HIDDEN)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_RMSNORM_HIDDEN
#elif defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_EPS_HIDDEN)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_RMSNORM_EPS_HIDDEN
#endif
#if defined(OV_DIM)
static_assert(OV_DIM % 256u == 0u, "a lane's share of the row is whole uint4 words");
// The body, with the epsilon as an argument: DeepSeek's tower keeps the single-round body
// (RoundBeforeWeight = false, matching DeepSeek's reference); GLM's Glm5NextRMSNorm casts
// hidden_states * rsqrt(...) back to bf16 before multiplying by self.weight, so
// opt_vision_rmsnorm_eps instantiates RoundBeforeWeight = true to match that boundary.
template <bool RoundBeforeWeight>
__device__ __forceinline__ void ov_rmsnorm_body(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out, const uint32_t m, const float eps) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= m) return;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + (uint64_t)row * OV_DIM);
    float v[OV_DIM / 32u];
    float squares = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < OV_DIM / 256u; ++i) {
        const uint4 u = src[lane + 32u * i];
        const uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&words[j]));
            v[8u * i + 2u * j] = f.x;
            v[8u * i + 2u * j + 1u] = f.y;
            squares = __fadd_rn(squares, __fmul_rn(f.x, f.x));
            squares = __fadd_rn(squares, __fmul_rn(f.y, f.y));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) squares += __shfl_xor_sync(0xffffffffu, squares, offset);
    const float r = rsqrtf(squares / (float)OV_DIM + eps);
    const uint4 *wsrc = reinterpret_cast<const uint4 *>(weight);
    uint4 *dst = reinterpret_cast<uint4 *>(out + (uint64_t)row * OV_DIM);
#pragma unroll
    for (uint32_t i = 0; i < OV_DIM / 256u; ++i) {
        const uint4 wu = wsrc[lane + 32u * i];
        const uint32_t words[4] = {wu.x, wu.y, wu.z, wu.w};
        uint32_t packed[4];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&words[j]));
            float n0 = __fmul_rn(v[8u * i + 2u * j], r);
            float n1 = __fmul_rn(v[8u * i + 2u * j + 1u], r);
            if constexpr (RoundBeforeWeight) {
                const float2 nf = __bfloat1622float2(__floats2bfloat162_rn(n0, n1));
                n0 = nf.x;
                n1 = nf.y;
            }
            packed[j] = ov_pack(__fmul_rn(wf.x, n0), __fmul_rn(wf.y, n1));
        }
        dst[lane + 32u * i] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
}

// The released entry: DeepSeek's tower words, whose epsilon the body keeps.
#if defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_vision_rmsnorm(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out, const uint32_t m) {
    ov_rmsnorm_body<false>(x, weight, out, m, 1e-6f);
}
#endif

// The same body with the epsilon the caller states and the producer's pre-weight bf16 boundary
// (Glm5NextRMSNorm rounds hidden_states * rsqrt(...) to bf16 before multiplying by self.weight).
#if defined(SPARK_INSTANCE_OPT_VISION_RMSNORM_EPS_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_vision_rmsnorm_eps(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out, const uint32_t m, const float eps) {
    ov_rmsnorm_body<true>(x, weight, out, m, eps);
}
#endif

#undef OV_DIM
#endif

// GLM's image patch embedding: the canvas to the two-frame patches its reference's torch
// processor makes (Glm5NextImageProcessor.patchify over an image expanded across the temporal
// axis). Three differences from the released patchify above, each of which is why this is its own
// entry rather than a flag:
//   * a token carries channel, frame, patch row, patch column — 3 * 2 * 14 * 14 = 1,176 values,
//     where the released body carries channel, patch row, patch column (588);
//   * a sample is normalised with the processor's CLIP mean and std (`(v / 255 - mean[c]) /
//     std[c]`), not the released body's `(v / 255 - 0.5) / 0.5`;
//   * tokens are in the reference's block-major order: the merge block's column varies outside its
//     row, so a block's four tokens are not consecutive patches.
// A sample past the right or bottom edge is zero, which is the processor's `fill=0` pad after its
// normalisation. Both temporal slots of an image token carry the same frame.
// Qwen's processor (Qwen2VLImageProcessorFast) cuts the same two-frame, block-major tokens, and
// normalises with mean and std 0.5, which its fused rescale makes (v - 127.5) / 127.5 in f32:
// opt_vision_patchify_temporal_centred is that entry, the same body with the other normalisation.
#if defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_HIDDEN) || \
    defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_CENTRED_HIDDEN)
__device__ __forceinline__ float ov_clip_normalise(uint32_t v, uint32_t c) {
    // OPENAI_CLIP_MEAN / OPENAI_CLIP_STD, per channel, as the processor carries them.
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float std[3] = {0.26862954f, 0.2613026f, 0.2757771f};
    return __fdiv_rn(__fsub_rn(__fmul_rn((float)v, 0.00392156862745098f), mean[c]), std[c]);
}
template <uint32_t PATCH, bool kClip>
__device__ __forceinline__ void ov_patchify_temporal_body(
    const uint8_t *__restrict__ canvas, __nv_bfloat16 *__restrict__ out, const uint32_t height,
    const uint32_t width, const uint32_t cells_w, const uint32_t patches) {
    constexpr uint32_t kCh = 3u;
    constexpr uint32_t kTf = 2u;
    constexpr uint32_t kP2 = PATCH * PATCH;
    constexpr uint32_t kKp = kTf * kCh * kP2;
    // The gemm that consumes a token's features walks K in whole 32-value steps and refuses a
    // width that is not one, so the patch row is written at its features rounded up to that step
    // (1,176 to 1,184 at patch 14; 1,536 at 16 is already whole) and the padding is zero. The
    // released tower's patchify does the same, which is why its stride is not its feature count.
    constexpr uint32_t kKpad = (kKp + 31u) & ~31u;
    // Threads cover the padded row, so a token's stride is kKpad and the tail a launched feature
    // count leaves is zero rather than another token's data.
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t token = t / kKpad;
    const uint32_t f = (uint32_t)(t % kKpad);
    if (token >= patches) return;
    float value = 0.0f;
    if (f < kKp) {
        const uint32_t px = f % PATCH;
        const uint32_t py = (f / PATCH) % PATCH;
        // A token's features are the weight's own trailing axes `[c, temporal, py, px]` (sizes
        // [3, 2, 14, 14] for GLM), so `c` is the outermost axis at stride `kTf * kP2` (392 at
        // patch 14): `f / 392` (whereas `(f / 196) % 3` swaps the temporal and channel axes, and
        // `f / 588` divides at half the feature vector). One image frame fills both temporal
        // slots, so `t` is unused.
        const uint32_t channel = f / (kTf * kP2);
        const uint32_t block = (uint32_t)(token / 4u);
        const uint32_t inner = (uint32_t)(token % 4u);
        const uint32_t patch_h = (block / cells_w) * 2u + (inner >> 1);
        const uint32_t patch_w = (block % cells_w) * 2u + (inner & 1u);
        const uint32_t row = patch_h * PATCH + py;
        const uint32_t col = patch_w * PATCH + px;
        if (row < height && col < width) {
            const uint32_t sample = canvas[((uint64_t)row * width + col) * kCh + channel];
            if constexpr (kClip) {
                value = ov_clip_normalise(sample, channel);
            } else {
                value = __fdiv_rn(__fsub_rn((float)sample, 127.5f), 127.5f);
            }
        }
    }
    out[token * kKpad + f] = __float2bfloat16_rn(value);
}
#endif
#if defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_vision_patchify_temporal(
    const uint8_t *__restrict__ canvas, __nv_bfloat16 *__restrict__ out, const uint32_t height,
    const uint32_t width, const uint32_t cells_w, const uint32_t patches) {
    OPT_PDL_ENTRY();
    ov_patchify_temporal_body<SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_PATCH, true>(
        canvas, out, height, width, cells_w, patches);
}
#endif
#if defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_CENTRED_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_vision_patchify_temporal_centred(
    const uint8_t *__restrict__ canvas, __nv_bfloat16 *__restrict__ out, const uint32_t height,
    const uint32_t width, const uint32_t cells_w, const uint32_t patches) {
    OPT_PDL_ENTRY();
    ov_patchify_temporal_body<SPARK_INSTANCE_OPT_VISION_PATCHIFY_TEMPORAL_CENTRED_PATCH, false>(
        canvas, out, height, width, cells_w, patches);
}
#endif

// GLM's 2 x 2 spatial merge: the ViT rows to the aligner's input, [groups][4 * hidden] with a
// group's feature at (c, ky, kx) = c * 4 + ky * 2 + kx holding token 4 * group + ky * 2 + kx. The
// released unfold above is the same idea at 3 x 3 for another family's merge; this one is 2 x 2 and
// has no edge padding, because the merge grid divides the token grid exactly.
// The macro is the instance list's, derived from the entry's own name: `opt_vision_merge_2x2`
// and its `hidden` key make SPARK_INSTANCE_OPT_VISION_MERGE_2X2_HIDDEN. A guard written without
// the `_2X2` compiles the body to nothing, and the cubin then exports no such symbol — which is
// exactly what the first window that looked found, after the instance validator had accepted the
// row (it checks that the entry's name appears in the source, and it does).
#if defined(SPARK_INSTANCE_OPT_VISION_MERGE_2X2_HIDDEN)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_MERGE_2X2_HIDDEN
extern "C" __global__ void __launch_bounds__(256) opt_vision_merge_2x2(
    const __nv_bfloat16 *__restrict__ x, __nv_bfloat16 *__restrict__ out, const uint32_t groups) {
    OPT_PDL_ENTRY();
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t group = t / (4u * OV_DIM);
    const uint32_t f = (uint32_t)(t % (4u * OV_DIM));
    if (group >= groups) return;
    const uint32_t c = f >> 2;
    const uint32_t inner = f & 3u;
    out[group * (4u * OV_DIM) + f] = x[(4u * group + inner) * OV_DIM + c];
}
#undef OV_DIM
#endif

// The per-head norm a vision tower applies to q and k before its rotary embedding (GLM's
// reference: Glm5NextRMSNorm(head_dim, eps=rms_norm_eps) on each head's slice). One warp a row of
// head_dim, the row being one head of one patch; the statistics are a warp sum in f32, and the
// normalized value is rounded to bf16 before multiplying by the weight, matching Glm5NextRMSNorm.
#if defined(SPARK_INSTANCE_OPT_VISION_HEAD_RMSNORM_HIDDEN) && \
    defined(SPARK_INSTANCE_OPT_VISION_HEAD_RMSNORM_HEADS)
#define OV_HEADS SPARK_INSTANCE_OPT_VISION_HEAD_RMSNORM_HEADS
#define OV_QK_DIM (SPARK_INSTANCE_OPT_VISION_HEAD_RMSNORM_HIDDEN / OV_HEADS)
static_assert(OV_QK_DIM == 64u, "a lane holds two values of a 64-wide head");
// `row_stride` and `heads` are the layout the heads live in: the tower's q and k are 1,024-wide
// stretches of a 3,072-wide fused qkv row, so a head is not at row * 64 but at
// (token * 3,072) + (head * 64). Both arguments carry that: a contiguous tensor passes its own
// width and one head a row, and the caller offsets `x`/`out` to the q or the k third.
extern "C" __global__ void __launch_bounds__(256) opt_vision_head_rmsnorm(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out, const uint32_t m, const float eps,
    const uint32_t row_stride, const uint32_t heads) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= m || heads == 0u) return;
    const uint32_t token = row / heads;
    const uint32_t head = row - token * heads;
    const uint64_t at =
        (uint64_t)token * row_stride + (uint64_t)head * OV_QK_DIM + 2u * lane;
    const float2 f = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(x + at));
    float squares = __fadd_rn(__fmul_rn(f.x, f.x), __fmul_rn(f.y, f.y));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        squares = __fadd_rn(squares, __shfl_xor_sync(0xffffffffu, squares, offset));
    }
    const float r = rsqrtf(__fdiv_rn(squares, (float)OV_QK_DIM) + eps);
    const float2 wf = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(weight + 2u * lane));
    const float2 nf = __bfloat1622float2(
        __floats2bfloat162_rn(__fmul_rn(f.x, r), __fmul_rn(f.y, r)));
    *reinterpret_cast<uint32_t *>(out + at) =
        ov_pack(__fmul_rn(wf.x, nf.x), __fmul_rn(wf.y, nf.y));
}
#undef OV_QK_DIM
#undef OV_HEADS
#endif

// The same SwiGLU with the reference's clamps (GLM's vision MLP: gate clamped above at the
// description's swiglu limit, up clamped to its two sides, then silu(gate) * up). The released
// entry keeps no clamps, so a model that states a limit names this one.
#if defined(SPARK_INSTANCE_OPT_VISION_SWIGLU_CLAMPED_HIDDEN)
#define OV_INTER SPARK_INSTANCE_OPT_VISION_SWIGLU_CLAMPED_INTERMEDIATE
static_assert(OV_INTER % 2u == 0u, "the gate and up halves are whole pairs");
extern "C" __global__ void __launch_bounds__(256) opt_vision_swiglu_clamped(
    const __nv_bfloat16 *__restrict__ g, __nv_bfloat16 *__restrict__ out, const uint32_t m,
    const float limit) {
    OPT_PDL_ENTRY();
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t row = t / (OV_INTER / 2u);
    if (row >= m) return;
    const uint32_t j = (uint32_t)(t % (OV_INTER / 2u)) * 2u;
    const __nv_bfloat16 *src = g + row * (2u * OV_INTER) + j;
    const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src));
    const float2 up = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + OV_INTER));
    const float gx = fminf(gate.x, limit);
    const float gy = fminf(gate.y, limit);
    const float2 act = __bfloat1622float2(__floats2bfloat162_rn(ov_silu(gx), ov_silu(gy)));
    const float ux = fminf(fmaxf(up.x, -limit), limit);
    const float uy = fminf(fmaxf(up.y, -limit), limit);
    *reinterpret_cast<__nv_bfloat162 *>(out + row * OV_INTER + j) =
        __floats2bfloat162_rn(__fmul_rn(act.x, ux), __fmul_rn(act.y, uy));
}
#undef OV_INTER
#endif

// The merger's gated SwiGLU, the same body at the merger's own intermediate width. A second entry
// rather than a second instance: the width is a compile-time define that drives the thread map, and
// one cubin may hold one instance of an entry, so the wider gated half gets its own name.
#if defined(SPARK_INSTANCE_OPT_VISION_SWIGLU_MERGER_INTERMEDIATE)
#define OV_INTER SPARK_INSTANCE_OPT_VISION_SWIGLU_MERGER_INTERMEDIATE
static_assert(OV_INTER % 2u == 0u, "the gate and up halves are whole pairs");
extern "C" __global__ void __launch_bounds__(256) opt_vision_swiglu_merger(
    const __nv_bfloat16 *__restrict__ g, __nv_bfloat16 *__restrict__ out, const uint32_t m,
    const float limit) {
    OPT_PDL_ENTRY();
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t row = t / (OV_INTER / 2u);
    if (row >= m) return;
    const uint32_t j = (uint32_t)(t % (OV_INTER / 2u)) * 2u;
    const __nv_bfloat16 *src = g + row * (2u * OV_INTER) + j;
    const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src));
    const float2 up = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + OV_INTER));
    const float gx = fminf(gate.x, limit);
    const float gy = fminf(gate.y, limit);
    const float2 act = __bfloat1622float2(__floats2bfloat162_rn(ov_silu(gx), ov_silu(gy)));
    const float ux = fminf(fmaxf(up.x, -limit), limit);
    const float uy = fminf(fmaxf(up.y, -limit), limit);
    *reinterpret_cast<__nv_bfloat162 *>(out + row * OV_INTER + j) =
        __floats2bfloat162_rn(__fmul_rn(act.x, ux), __fmul_rn(act.y, uy));
}
#undef OV_INTER
#endif

// The merger's norm and activation: LayerNorm over a merged row (a weight *and* a bias, so it is
// not the tower's RMSNorm), then the reference's erf GELU, one warp a row. GLM's vision merger is
// a projection, this, then a gated SwiGLU; the projection and the gate/up/down matrices are
// opt_vision_gemm launches, so this body is the only arithmetic the image was missing for it.
#if defined(SPARK_INSTANCE_OPT_VISION_LAYERNORM_GELU_OUT_HIDDEN)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_LAYERNORM_GELU_OUT_HIDDEN
static_assert(OV_DIM % 64u == 0u, "a row is a whole number of 64-value passes");
extern "C" __global__ void __launch_bounds__(256) opt_vision_layernorm_gelu(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ out, const uint32_t m,
    const float eps) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= m) return;
    const __nv_bfloat16 *src = x + (uint64_t)row * OV_DIM;
    // The mean and the variance in f32, a warp sum over the row: two values a lane a pass.
    float sum = 0.0f;
    float squares = 0.0f;
    for (uint32_t at = lane * 2u; at < OV_DIM; at += 64u) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + at));
        sum = __fadd_rn(sum, __fadd_rn(f.x, f.y));
        squares = __fadd_rn(squares, __fadd_rn(__fmul_rn(f.x, f.x), __fmul_rn(f.y, f.y)));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, offset));
        squares = __fadd_rn(squares, __shfl_xor_sync(0xffffffffu, squares, offset));
    }
    const float n = (float)OV_DIM;
    const float mean = __fdiv_rn(sum, n);
    const float var = fmaxf(0.0f, __fsub_rn(__fdiv_rn(squares, n), __fmul_rn(mean, mean)));
    const float r = rsqrtf(__fadd_rn(var, eps));
    for (uint32_t at = lane * 2u; at < OV_DIM; at += 64u) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + at));
        const float2 w =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(weight + at));
        const float2 b =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(bias + at));
        const float y0 = __fadd_rn(__fmul_rn(w.x, __fmul_rn(__fsub_rn(f.x, mean), r)), b.x);
        const float y1 = __fadd_rn(__fmul_rn(w.y, __fmul_rn(__fsub_rn(f.y, mean), r)), b.y);
        const float2 yn = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
        *reinterpret_cast<__nv_bfloat162 *>(out + (uint64_t)row * OV_DIM + at) =
            __floats2bfloat162_rn(ov_gelu(yn.x), ov_gelu(yn.y));
    }
}
#undef OV_DIM
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_ROPE_HIDDEN) && defined(SPARK_INSTANCE_OPT_VISION_ROPE_HEADS)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_ROPE_HIDDEN
#define OV_HEADS SPARK_INSTANCE_OPT_VISION_ROPE_HEADS
#define OV_QKV (3u * OV_DIM)
#define OV_HEAD_DIM (OV_DIM / OV_HEADS)
#define OV_PAIRS (OV_HEAD_DIM / 2u)
#define OV_HALF (OV_HEAD_DIM / 4u)
static_assert(OV_HEADS > 0u, "the instance names a head count");
static_assert(OV_DIM % OV_HEADS == 0u, "the width divides into whole heads");
static_assert(OV_HEAD_DIM % 4u == 0u, "a head's rotary pairs split into whole row and column halves");
extern "C" __global__ void __launch_bounds__(256) opt_vision_rope(
    __nv_bfloat16 *__restrict__ qkv, const uint32_t m, const uint32_t n_w,
    const uint32_t merge) {
    OPT_PDL_ENTRY();
    // Thread t is pair i of head slot s of row r: t = (r * 2 * heads + s) * pairs + i; slots
    // 0..heads-1 are the q heads and the rest the k heads, so slot s starts at column head_dim * s
    // (64 s for the released 16 heads of 64).
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t row = t / OV_DIM;
    if (row >= m) return;
    const uint32_t slot = (uint32_t)(t / OV_PAIRS) % (2u * OV_HEADS);
    const uint32_t i = (uint32_t)t % OV_PAIRS;
    const uint32_t j = i % OV_HALF;
    const float freq = __fdiv_rn(1.0f, powf(10000.0f, __fdiv_rn((float)(2u * j), (float)OV_PAIRS)));
    // The token order is a merge cell's `merge * merge` patches, cell-major: a token's patch row
    // is (cell row) * merge + (inner / merge) and its column (cell column) * merge + (inner %
    // merge). A tower whose tokens are a plain grid passes merge = 1, which reduces to row / n_w
    // and row % n_w.
    const uint32_t per_cell = merge * merge;
    const uint32_t cell = per_cell == 0u ? row : row / per_cell;
    const uint32_t inner = per_cell == 0u ? 0u : row - cell * per_cell;
    const float pos = (float)(i < OV_HALF ? (cell / n_w) * merge + inner / merge
                                       : (cell % n_w) * merge + (inner % merge));
    const float angle = __fmul_rn(pos, freq);
    const float c = cosf(angle);
    const float s = sinf(angle);
    __nv_bfloat16 *head = qkv + row * OV_QKV + slot * OV_HEAD_DIM;
    const float x1 = __bfloat162float(head[i]);
    const float x2 = __bfloat162float(head[i + OV_PAIRS]);
    head[i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
    head[i + OV_PAIRS] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
}

#undef OV_HALF
#undef OV_PAIRS
#undef OV_HEAD_DIM
#undef OV_QKV
#undef OV_HEADS
#undef OV_DIM
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_ATTN_HIDDEN) && defined(SPARK_INSTANCE_OPT_VISION_ATTN_HEADS)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_ATTN_HIDDEN
#define OV_HEADS SPARK_INSTANCE_OPT_VISION_ATTN_HEADS
#define OV_QKV (3u * OV_DIM)
#define OV_HEAD_DIM (OV_DIM / OV_HEADS)
// A head is staged in whole 16-wide MMA steps: 64 is four, Qwen's 72 is five with the last eight
// values zero (they add nothing to a score, and the output columns past the head are not written).
#define OV_STEPS ((OV_HEAD_DIM + 15u) / 16u)
#define OV_PADDED (OV_STEPS * 16u)
#define OV_CHUNKS (OV_PADDED / 8u)
// A staged row's pitch: the padded head and 8 more (144 B at 64, as OV_ALD), so the ldmatrix
// phases do not conflict.
#define OV_LDA (OV_PADDED + 8u)
// The query tile and the double-buffered key and value tiles.
#define OV_ATTN_SHARED_BYTES ((OV_AQ + 4u * OV_AK) * OV_LDA * 2u)
static_assert(OV_HEADS > 0u, "the instance names a head count");
static_assert(OV_DIM % OV_HEADS == 0u, "the width divides into whole heads");
static_assert(OV_HEAD_DIM % 8u == 0u, "a head is whole 16-byte chunks");
static_assert((OV_AQ * OV_CHUNKS) % 128u == 0u, "the 128 threads move the tile in whole rounds");
static_assert(OV_LDA == OV_ALD || OV_HEAD_DIM != 64u, "a 64-wide head keeps the released pitch");
extern "C" __global__ void __launch_bounds__(128) opt_vision_attn(
    const __nv_bfloat16 *__restrict__ qkv, __nv_bfloat16 *__restrict__ out, const uint32_t n) {
    OPT_PDL_ENTRY();
#if OV_ATTN_SHARED_BYTES <= 49152
    __shared__ __align__(16) __nv_bfloat16 s_q[OV_AQ * OV_LDA];
    __shared__ __align__(16) __nv_bfloat16 s_k[2][OV_AK * OV_LDA];
    __shared__ __align__(16) __nv_bfloat16 s_v[2][OV_AK * OV_LDA];
#else
    // Past the static limit the tiles are the launch's dynamic shared memory, which the host
    // reserves at load (cuda_driver's load_named_shared at OV_ATTN_SHARED_BYTES).
    extern __shared__ __align__(16) __nv_bfloat16 ov_attn_tiles[];
    __nv_bfloat16 *s_q = ov_attn_tiles;
    __nv_bfloat16(*s_k)[OV_AK * OV_LDA] =
        reinterpret_cast<__nv_bfloat16(*)[OV_AK * OV_LDA]>(ov_attn_tiles + OV_AQ * OV_LDA);
    __nv_bfloat16(*s_v)[OV_AK * OV_LDA] =
        reinterpret_cast<__nv_bfloat16(*)[OV_AK * OV_LDA]>(ov_attn_tiles + (OV_AQ + 2u * OV_AK) * OV_LDA);
#endif

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t head = blockIdx.y;
    const uint32_t q0 = blockIdx.x * OV_AQ;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;

    // 64 rows x OV_CHUNKS chunks of 16 bytes; a chunk past the head is zero-filled.
#pragma unroll
    for (uint32_t i = 0; i < OV_AQ * OV_CHUNKS / 128u; ++i) {
        const uint32_t idx = tid + i * 128u;
        const uint32_t row = idx / OV_CHUNKS;
        const uint32_t chunk = idx % OV_CHUNKS;
        const bool live = q0 + row < n && chunk * 8u < OV_HEAD_DIM;
        ov_cp16(ov_smem(&s_q[row * OV_LDA + chunk * 8u]),
                qkv + (live ? (uint64_t)(q0 + row) * OV_QKV + head * OV_HEAD_DIM + chunk * 8u : 0u), live);
    }
    auto load_kv = [&](uint32_t stage, uint32_t tile) {
#pragma unroll
        for (uint32_t i = 0; i < OV_AK * OV_CHUNKS / 128u; ++i) {
            const uint32_t idx = tid + i * 128u;
            const uint32_t row = idx / OV_CHUNKS;
            const uint32_t chunk = idx % OV_CHUNKS;
            const uint32_t key = tile * OV_AK + row;
            const bool live = key < n && chunk * 8u < OV_HEAD_DIM;
            const uint64_t at = live ? (uint64_t)key * OV_QKV + head * OV_HEAD_DIM + chunk * 8u : 0u;
            ov_cp16(ov_smem(&s_k[stage][row * OV_LDA + chunk * 8u]), qkv + (live ? at + OV_DIM : 0u), live);
            ov_cp16(ov_smem(&s_v[stage][row * OV_LDA + chunk * 8u]), qkv + (live ? at + 2u * OV_DIM : 0u), live);
        }
    };
    load_kv(0u, 0u);
    ov_commit();

    const uint32_t tiles = (n + OV_AK - 1u) / OV_AK;
    // softmax(s / sqrt(head_dim)) through exp2: the scores are scaled by log2(e) / sqrt(head_dim).
    // The 64-wide head keeps its exact 1/8; another takes the correctly rounded f32 reciprocal
    // root, the f32 the reference's head_dim ** -0.5 rounds to.
#if OV_HEAD_DIM == 64
    const float scale = 0.125f * 1.4426950408889634f;
#else
    const float scale = __frsqrt_rn((float)OV_HEAD_DIM) * 1.4426950408889634f;
#endif
    uint32_t qf[OV_STEPS][4];
    float o[2u * OV_STEPS][4];
#pragma unroll
    for (int i = 0; i < (int)(2u * OV_STEPS); ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = 0.0f;
    // Rows g and g + 8 of the warp's 16: running max (scaled) and this thread's share of the sum.
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_sum[2] = {0.0f, 0.0f};

    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const uint32_t stage = tile & 1u;
        if (tile + 1u < tiles) {
            load_kv(stage ^ 1u, tile + 1u);
            ov_commit();
            ov_wait<1>();
        } else {
            ov_wait<0>();
        }
        __syncthreads();
        if (tile == 0u) {
#pragma unroll
            for (uint32_t ks = 0; ks < OV_STEPS; ++ks) {
                const uint32_t row = warp * 16u + (lane & 15u);
                ov_ldsm4(ov_smem(&s_q[row * OV_LDA + ks * 16u + 8u * (lane >> 4)]), qf[ks][0], qf[ks][1], qf[ks][2],
                         qf[ks][3]);
            }
        }
        const __nv_bfloat16 *sk = s_k[stage];
        const __nv_bfloat16 *sv = s_v[stage];
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[i][e] = 0.0f;
#pragma unroll
        for (uint32_t ks = 0; ks < OV_STEPS; ++ks) {
#pragma unroll
            for (uint32_t p = 0; p < 4u; ++p) {
                const uint32_t key = p * 16u + (lane & 7u) + 8u * (lane >> 4);
                const uint32_t dim = ks * 16u + 8u * ((lane >> 3) & 1u);
                uint32_t b0, b1, b2, b3;
                ov_ldsm4(ov_smem(&sk[key * OV_LDA + dim]), b0, b1, b2, b3);
                ov_mma(s[2u * p], qf[ks], b0, b1);
                ov_mma(s[2u * p + 1u], qf[ks], b2, b3);
            }
        }
        if ((tile + 1u) * OV_AK > n) {
#pragma unroll
            for (uint32_t nt = 0; nt < 8u; ++nt)
#pragma unroll
                for (uint32_t e = 0; e < 4u; ++e)
                    if (tile * OV_AK + nt * 8u + 2u * q + (e & 1u) >= n) s[nt][e] = -INFINITY;
        }
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            float top = -INFINITY;
#pragma unroll
            for (uint32_t nt = 0; nt < 8u; ++nt) top = fmaxf(top, fmaxf(s[nt][2u * r], s[nt][2u * r + 1u]));
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            const float next = fmaxf(row_max[r], top * scale);
            const float alpha = exp2f(row_max[r] - next);
            row_max[r] = next;
            float sum = 0.0f;
#pragma unroll
            for (uint32_t nt = 0; nt < 8u; ++nt) {
                s[nt][2u * r] = exp2f(s[nt][2u * r] * scale - next);
                s[nt][2u * r + 1u] = exp2f(s[nt][2u * r + 1u] * scale - next);
                sum += s[nt][2u * r] + s[nt][2u * r + 1u];
            }
#pragma unroll
            for (uint32_t nt = 0; nt < 2u * OV_STEPS; ++nt) {
                o[nt][2u * r] *= alpha;
                o[nt][2u * r + 1u] *= alpha;
            }
            row_sum[r] = row_sum[r] * alpha + sum;
        }
#pragma unroll
        for (uint32_t kk = 0; kk < 4u; ++kk) {
            const uint32_t pa[4] = {ov_pack(s[2u * kk][0], s[2u * kk][1]), ov_pack(s[2u * kk][2], s[2u * kk][3]),
                                    ov_pack(s[2u * kk + 1u][0], s[2u * kk + 1u][1]),
                                    ov_pack(s[2u * kk + 1u][2], s[2u * kk + 1u][3])};
#pragma unroll
            for (uint32_t dp = 0; dp < OV_STEPS; ++dp) {
                const uint32_t key = kk * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                const uint32_t dim = dp * 16u + 8u * (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ov_ldsm4_t(ov_smem(&sv[key * OV_LDA + dim]), b0, b1, b2, b3);
                ov_mma(o[2u * dp], pa, b0, b1);
                ov_mma(o[2u * dp + 1u], pa, b2, b3);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0; r < 2u; ++r) {
        float sum = row_sum[r];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const float inv = 1.0f / sum;
        const uint32_t row = q0 + warp * 16u + g + 8u * r;
        if (row >= n) continue;
        __nv_bfloat16 *dst = out + (uint64_t)row * OV_DIM + head * OV_HEAD_DIM + 2u * q;
        // The head's own columns: a padded step's last tile is the zero padding and is not written.
#pragma unroll
        for (uint32_t nt = 0; nt < OV_HEAD_DIM / 8u; ++nt)
            *reinterpret_cast<__nv_bfloat162 *>(dst + nt * 8u) =
                __floats2bfloat162_rn(o[nt][2u * r] * inv, o[nt][2u * r + 1u] * inv);
    }
}

#undef OV_ATTN_SHARED_BYTES
#undef OV_LDA
#undef OV_CHUNKS
#undef OV_PADDED
#undef OV_STEPS
#undef OV_HEAD_DIM
#undef OV_QKV
#undef OV_HEADS
#undef OV_DIM
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_SWIGLU_HIDDEN)
#define OV_INTER SPARK_INSTANCE_OPT_VISION_SWIGLU_INTERMEDIATE
static_assert(OV_INTER % 2u == 0u, "the gate and up halves are whole pairs");
extern "C" __global__ void __launch_bounds__(256) opt_vision_swiglu(
    const __nv_bfloat16 *__restrict__ g, __nv_bfloat16 *__restrict__ out, const uint32_t m) {
    OPT_PDL_ENTRY();
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t row = t / (OV_INTER / 2u);
    if (row >= m) return;
    const uint32_t j = (uint32_t)(t % (OV_INTER / 2u)) * 2u;
    const __nv_bfloat16 *src = g + row * (2u * OV_INTER) + j;
    const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src));
    const float2 up = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + OV_INTER));
    const float2 act = __bfloat1622float2(__floats2bfloat162_rn(ov_silu(gate.x), ov_silu(gate.y)));
    *reinterpret_cast<__nv_bfloat162 *>(out + row * OV_INTER + j) =
        __floats2bfloat162_rn(__fmul_rn(act.x, up.x), __fmul_rn(act.y, up.y));
}

#undef OV_INTER
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_UNFOLD_HIDDEN)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_UNFOLD_HIDDEN
#define OV_UNFOLD (9u * OV_DIM)
static_assert(OV_DIM > 0u, "the instance names a width");
extern "C" __global__ void __launch_bounds__(256) opt_vision_unfold(
    const __nv_bfloat16 *__restrict__ x, __nv_bfloat16 *__restrict__ out, const uint32_t n_vit_h,
    const uint32_t n_vit_w, const uint32_t n_llm_w, const uint32_t rows) {
    OPT_PDL_ENTRY();
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t row = t / OV_UNFOLD;
    if (row >= rows) return;
    const uint32_t f = (uint32_t)(t % OV_UNFOLD);
    const uint32_t c = f / 9u;
    const uint32_t k = f % 9u;
    const uint64_t y = (row / n_llm_w) * 3u + k / 3u;
    const uint64_t xx = (row % n_llm_w) * 3u + k % 3u;
    out[t] = y < n_vit_h && xx < n_vit_w ? x[(y * n_vit_w + xx) * OV_DIM + c] : __float2bfloat16_rn(0.0f);
}

#undef OV_UNFOLD
#undef OV_DIM
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_HIDDEN)
#define OV_ROW SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_OUT_HIDDEN
static_assert(OV_ROW % 8u == 0u, "a copied row is whole 16-byte words");
extern "C" __global__ void __launch_bounds__(256) opt_vision_span_rows(
    const uint64_t *__restrict__ table, __nv_bfloat16 *__restrict__ dst) {
    OPT_PDL_ENTRY();
    const uint64_t row = table[2u * blockIdx.x];
    const uint4 *src = reinterpret_cast<const uint4 *>(table[2u * blockIdx.x + 1u]);
    uint4 *to = reinterpret_cast<uint4 *>(dst + row * OV_ROW);
    for (uint32_t i = threadIdx.x; i < OV_ROW / 8u; i += 256u) to[i] = src[i];
}

#undef OV_ROW
#endif

// The second-shape proof instance: the same row copy at a 4,096-wide aligner, built into its own
// cubin so the released image's bytes and symbols do not move.
#if defined(SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_4096_SM121_HIDDEN)
#define OV_ROW SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_4096_SM121_OUT_HIDDEN
static_assert(OV_ROW % 8u == 0u, "a copied row is whole 16-byte words");
extern "C" __global__ void __launch_bounds__(256) opt_vision_span_rows_4096_sm121(
    const uint64_t *__restrict__ table, __nv_bfloat16 *__restrict__ dst) {
    OPT_PDL_ENTRY();
    const uint64_t row = table[2u * blockIdx.x];
    const uint4 *src = reinterpret_cast<const uint4 *>(table[2u * blockIdx.x + 1u]);
    uint4 *to = reinterpret_cast<uint4 *>(dst + row * OV_ROW);
    for (uint32_t i = threadIdx.x; i < OV_ROW / 8u; i += 256u) to[i] = src[i];
}

#undef OV_ROW
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_ROUTE_HIDDEN)
#define OV_EXPERTS SPARK_INSTANCE_OPT_VISION_ROUTE_EXPERTS
#define OV_TOPK SPARK_INSTANCE_OPT_VISION_ROUTE_TOP_K
static_assert(OV_EXPERTS % 32u == 0u, "the warp covers whole 32-expert lanes");
static_assert(OV_TOPK > 0u && OV_TOPK <= OV_EXPERTS, "one warp picks a non-empty top-k of the experts");
extern "C" __global__ void __launch_bounds__(256) opt_vision_route(
    const float *__restrict__ src, const uint32_t raw, const float *__restrict__ bias,
    const uint32_t *__restrict__ rows, const uint32_t count, uint32_t *__restrict__ ids,
    float *__restrict__ weights) {
    OPT_PDL_ENTRY();
    constexpr uint32_t PER_LANE = OV_EXPERTS / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (i >= count) return;
    const uint64_t t = rows[i];
    float sc[PER_LANE], sig[PER_LANE];
#pragma unroll
    for (uint32_t j = 0; j < PER_LANE; ++j) {
        const uint32_t e = lane + 32u * j;
        const float value = src[t * OV_EXPERTS + e];
        if (raw) {
            const float sp = value > 20.0f ? value : log1pf(expf(value));
            sc[j] = sqrtf(sp);
        } else {
            sc[j] = value;
        }
        sig[j] = __fadd_rn(sc[j], bias[e]);
    }
    uint32_t chosen[OV_TOPK];
    float picked[OV_TOPK];
#pragma unroll
    for (uint32_t k = 0; k < OV_TOPK; ++k) {
        float bv = sig[0];
        uint32_t bi = lane;
#pragma unroll
        for (uint32_t j = 1; j < PER_LANE; ++j) {
            if (sig[j] > bv) { bv = sig[j]; bi = lane + 32u * j; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float own = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < PER_LANE; ++j) {
            if (lane + 32u * j == bi) { own = sc[j]; sig[j] = -INFINITY; }
        }
        chosen[k] = bi;
        picked[k] = __shfl_sync(0xffffffffu, own, bi & 31u);
    }
    if (lane == 0u) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < OV_TOPK; ++s) sum = __fadd_rn(sum, picked[s]);
        const float den = __fadd_rn(sum, 1e-20f);
#pragma unroll
        for (uint32_t s = 0; s < OV_TOPK; ++s) {
            ids[t * OV_TOPK + s] = chosen[s];
            weights[t * OV_TOPK + s] = __fmul_rn(picked[s] / den, 1.5f);
        }
    }
}
#undef OV_TOPK
#undef OV_EXPERTS
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_PADDED_PATCH) || \
    defined(SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HEADS)
// The 2 x 2 merge-block order: where patch `patch` of a grid of cells_w cells across sits. Only an
// image that builds one of its two readers compiles it, so the released cubin's bytes are unchanged.
__device__ __forceinline__ void ov_patch_position_2x2(const uint32_t patch, const uint32_t cells_w,
                                                      uint32_t &row, uint32_t &col) {
    const uint32_t cell = patch >> 2;
    const uint32_t inner = patch & 3u;
    row = (cell / cells_w) * 2u + (inner >> 1);
    col = (cell % cells_w) * 2u + (inner & 1u);
}
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_PATCHIFY_PADDED_PATCH)
#define OV_PATCH SPARK_INSTANCE_OPT_VISION_PATCHIFY_PADDED_PATCH
#define OV_K (3u * OV_PATCH * OV_PATCH)
#define OV_KP ((OV_K + 31u) / 32u * 32u)
extern "C" __global__ void __launch_bounds__(256) opt_vision_patchify_padded(
    const uint8_t *__restrict__ canvas, __nv_bfloat16 *__restrict__ out, const uint32_t height,
    const uint32_t width, const uint32_t cells_w, const uint32_t patches) {
    OPT_PDL_ENTRY();
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t patch = t / OV_KP;
    const uint32_t f = (uint32_t)(t % OV_KP);
    if (patch >= patches) return;
    float v = 0.0f;
    if (f < OV_K) {
        uint32_t row, col;
        ov_patch_position_2x2((uint32_t)patch, cells_w, row, col);
        const uint64_t y = (uint64_t)row * OV_PATCH + f / (3u * OV_PATCH);
        const uint64_t x = (uint64_t)col * OV_PATCH + (f / 3u) % OV_PATCH;
        const float sample = y < height && x < width ? (float)canvas[(y * width + x) * 3u + f % 3u] : -1.0f;
        v = __fdiv_rn(__fsub_rn(sample, 127.5f), 127.5f);
    }
    out[t] = __float2bfloat16_rn(v);
}
#undef OV_KP
#undef OV_K
#undef OV_PATCH
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_LAYERNORM_BIAS_HIDDEN)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_LAYERNORM_BIAS_HIDDEN
// A lane reads 8-value words lane, lane + 32, ...: a row of 1,024 is four words a lane, and one of
// 1,152 (Qwen's tower) is 144 words, so lanes 0..15 take a fifth.
#define OV_WORDS (OV_DIM / 8u)
#define OV_ROUNDS ((OV_WORDS + 31u) / 32u)
static_assert(OV_DIM % 8u == 0u, "a row is whole 8-value words");
extern "C" __global__ void __launch_bounds__(256) opt_vision_layernorm_bias(
    const __nv_bfloat16 *x, const __nv_bfloat16 *__restrict__ weight,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *out, const uint32_t m, const float eps) {
    OPT_PDL_ENTRY();
    const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= m) return;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + (uint64_t)row * OV_DIM);
    float v[8u * OV_ROUNDS];
    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < OV_ROUNDS; ++i) {
        if (lane + 32u * i >= OV_WORDS) break;
        const uint4 u = src[lane + 32u * i];
        const uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&words[j]));
            v[8u * i + 2u * j] = f.x;
            v[8u * i + 2u * j + 1u] = f.y;
            sum += f.x + f.y;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    const float mean = sum / (float)OV_DIM;
    float squares = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < OV_ROUNDS; ++i) {
        if (lane + 32u * i >= OV_WORDS) break;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const float d = v[8u * i + j] - mean;
            squares += d * d;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) squares += __shfl_xor_sync(0xffffffffu, squares, offset);
    const float r = rsqrtf(squares / (float)OV_DIM + eps);
    const uint4 *wsrc = reinterpret_cast<const uint4 *>(weight);
    const uint4 *bsrc = reinterpret_cast<const uint4 *>(bias);
    uint4 *dst = reinterpret_cast<uint4 *>(out + (uint64_t)row * OV_DIM);
#pragma unroll
    for (uint32_t i = 0; i < OV_ROUNDS; ++i) {
        if (lane + 32u * i >= OV_WORDS) break;
        const uint4 wu = wsrc[lane + 32u * i];
        const uint4 bu = bsrc[lane + 32u * i];
        const uint32_t wwords[4] = {wu.x, wu.y, wu.z, wu.w};
        const uint32_t bwords[4] = {bu.x, bu.y, bu.z, bu.w};
        uint32_t packed[4];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wwords[j]));
            const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bwords[j]));
            packed[j] = ov_pack((v[8u * i + 2u * j] - mean) * r * wf.x + bf.x,
                                (v[8u * i + 2u * j + 1u] - mean) * r * wf.y + bf.y);
        }
        dst[lane + 32u * i] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
}
#undef OV_ROUNDS
#undef OV_WORDS
#undef OV_DIM
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HIDDEN) && defined(SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HEADS)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HIDDEN
#define OV_HEADS SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HEADS
#define OV_QKV (3u * OV_DIM)
#define OV_HEAD_DIM (OV_DIM / OV_HEADS)
#define OV_PAIRS (OV_HEAD_DIM / 2u)
#define OV_QUARTER (OV_HEAD_DIM / 4u)
static_assert(OV_DIM % OV_HEADS == 0u && OV_HEAD_DIM % 4u == 0u, "whole heads of whole pairs");
extern "C" __global__ void __launch_bounds__(256) opt_vision_rope_axial(
    __nv_bfloat16 *__restrict__ qkv, const float *__restrict__ cos_table,
    const float *__restrict__ sin_table, const uint32_t m, const uint32_t cells_w) {
    OPT_PDL_ENTRY();
    // Thread t is pair i of head slot s of row r: t = (r * 2 heads + s) * pairs + i; slots below
    // the head count are the q heads and the rest the k heads, so slot s starts at column
    // s * head_dim.
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t row = t / (2u * OV_HEADS * OV_PAIRS);
    if (row >= m || row == 0u) return;
    const uint32_t slot = (uint32_t)(t / OV_PAIRS) % (2u * OV_HEADS);
    const uint32_t i = (uint32_t)(t % OV_PAIRS);
    uint32_t grid_row, grid_col;
    ov_patch_position_2x2((uint32_t)(row - 1u), cells_w, grid_row, grid_col);
    const uint32_t position = i < OV_QUARTER ? grid_col + 1u : grid_row + 1u;
    const uint32_t at = position * OV_QUARTER + (i % OV_QUARTER);
    const float c = cos_table[at];
    const float s = sin_table[at];
    __nv_bfloat16 *pair = qkv + row * OV_QKV + slot * OV_HEAD_DIM + 2u * i;
    const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(pair));
    *reinterpret_cast<__nv_bfloat162 *>(pair) =
        __floats2bfloat162_rn(__fadd_rn(__fmul_rn(x.x, c), __fmul_rn(-x.y, s)),
                              __fadd_rn(__fmul_rn(x.y, c), __fmul_rn(x.x, s)));
}
#undef OV_QUARTER
#undef OV_PAIRS
#undef OV_HEAD_DIM
#undef OV_QKV
#undef OV_HEADS
#undef OV_DIM
#endif

#if defined(SPARK_INSTANCE_OPT_VISION_LAYER_SCALE_ADD_HIDDEN)
#define OV_DIM SPARK_INSTANCE_OPT_VISION_LAYER_SCALE_ADD_HIDDEN
extern "C" __global__ void __launch_bounds__(256) opt_vision_layer_scale_add(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gamma,
    const __nv_bfloat16 *__restrict__ h, const uint32_t m) {
    OPT_PDL_ENTRY();
    const uint64_t t = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    const uint64_t row = t / (OV_DIM / 2u);
    if (row >= m) return;
    const uint32_t j = (uint32_t)(t % (OV_DIM / 2u)) * 2u;
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + j));
    const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(h + row * OV_DIM + j));
    __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(x + row * OV_DIM + j);
    const float2 xv = __bfloat1622float2(*dst);
    const float2 scaled = __bfloat1622float2(__floats2bfloat162_rn(__fmul_rn(g.x, hv.x), __fmul_rn(g.y, hv.y)));
    *dst = __floats2bfloat162_rn(__fadd_rn(xv.x, scaled.x), __fadd_rn(xv.y, scaled.y));
}
#undef OV_DIM
#endif
