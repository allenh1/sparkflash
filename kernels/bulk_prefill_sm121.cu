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

// Qwen3.8-Flash-Next (Qwen4-Exp) tensor-core prefill kernels, TP=1.
//
// A prefill chunk is wide enough that the token kernels in token_sm121.cu - CUDA-core f32
// dot products, one block per expert run - leave the tensor cores idle: at a 128-token chunk the
// routed experts alone were two thirds of the chunk. This image holds the chunk-wide forms:
//
//   - bulk_dense_mma: a BF16 projection over the whole chunk, the workspace's shared
//     opt_mma_bf16_body with the f32 activations split into a bf16 head and remainder.
//   - bulk_moe_gate_up / bulk_moe_down: the routed experts as grouped W4A16 MMA. The shared plan
//     (kernels/moe_plan_sm121.cu) sorts the chunk's (token, slot) pairs by expert into items of
//     up to 32 rows ([MOE_ROWS]); each
//     CTA multiplies one item by one panel of an expert's NVFP4 weights, decoding E2M1 x E4M3 to
//     bf16 in registers (the product is exact in bf16) and applying weight_scale_2 in f32. The
//     activations - the expert input and the SwiGLU rows between the passes - are a bf16 head and
//     remainder, two MMAs a fragment, as the dense projections. The _mx8 forms are the same body
//     over MXFP8 weights (E4M3 bytes, a ue8m0 power of two a 32 columns): Inkling-2-Small's
//     layers 40-47.
//   - bulk_moe_gate_up_bf16 / bulk_moe_down_bf16 (Laguna's held BF16 experts) and their few-row
//     form bulk_moe_*_bf16_rows16 / _rows32: the shared tile's chain a warp eight columns, a
//     decode or verify step's bits equal to the tile's for the same rows (doc 12 L5).
//   - bulk_gdn_conv / bulk_gdn_conv_state, bulk_gdn_prep / bulk_gdn_scan / bulk_gdn_gate and
//     bulk_kda_prep / bulk_kda_scan (Gated DeltaNet and Kimi Delta Attention) live in their own
//     image, kernels/bulk_scan_sm121.cu, not in this cubin.
//
// The token kernels remain the f32 reference these are tested against. The MMA forms carry each
// activation as a bf16 head and remainder (16 significant bits) and accumulate in f32, so a chunk
// through this image matches the reference to a tolerance, not bit for bit. A decode step and a
// speculative verify run here too (SPARKFLASH_DECODE_MMA, on by default): every form computes a
// row from that row alone, in an order fixed by the matrix, so a row gets the same bits at every
// row count, and a continued conversation resumes on the state a cold prefill of it leaves.
//
// Attribution:
//   - Model architecture (Qwen4ExpForConditionalGeneration: Gated DeltaNet linear attention,
//     512-expert top-10 MoE) originates from Qwen/Qwen3.8-Flash-Next by the Qwen team at Alibaba
//     Cloud and the vLLM reference implementation (https://github.com/vllm-project/vllm,
//     Apache-2.0). The Gated DeltaNet recurrence is that of Yang, Kautz and Hatamizadeh, "Gated
//     Delta Networks: Improving Mamba2 with Delta Rule" (ICLR 2025), computed here as a
//     sequential scan in the same order as this crate's host oracle (src/forward.rs).
//   - NVFP4 block-scaled weight layout (packed E2M1 nibbles, per-16-column FP8 E4M3 block
//     scales, FP32 weight_scale_2) originates from nvidia/Qwen3.8-Flash-Next-NVFP4 (NVIDIA
//     TensorRT ModelOpt 0.46).
//   - SM120/SM121 (DGX Spark GB10) mma.sync / cp.async tiling patterns draw on prior art from
//     b12x (https://github.com/local-inference-lab/b12x, flashinfer/experimental/b12x,
//     Apache-2.0; Luke Alonso @lukealonso, @original-el8, and contributors) and NVIDIA Flare
//     (https://github.com/NVIDIA/flare-local-inference, Apache-2.0), through the shared
//     kernels/opt_mma_*_sm121.cuh headers. See the root NOTICE file for full provenance details.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

// opt_mma_bf16_body, ob_mma and the cp.async helpers, shared with the DeepSeek prefill.
#include "opt_mma_bf16_sm121.cuh"
// The E4M3 / E2M1 decoders (kernels/quant_decode_sm121.cuh).
#include "quant_decode_sm121.cuh"
// Every bulk kernel opens with OPT_PDL_ENTRY, or splits it around its first weight loads: the host
// launches them with programmatic stream serialization, as it does the token cubin's.
#include "opt_pdl_sm121.cuh"
#include "token_common_sm121.cuh"
// The 128 x 128 bulk-prefill tile body GLM's dense and routed-expert images launch: Qwen's
// block-scaled FP8 experts run their grouped prefill MMA on the same body (D95).
#include "shared_prefill_mma_sm121.cuh"
// Inkling-2-Small's softcapped SwiGLU, the activation bulk_moe_gate_up_capped applies.
#include "softcap_swiglu_sm121.cuh"
// The packed BF16 form, which bulk_dense_rows reads where the launch names a packed copy.
#include "bf16_packed_sm121.cuh"

// The shared header's gate, under the name this image used.
#define bulk_silu token_silu


// ---------------------------------------------------------------------------------------------
// Dense projections.
// ---------------------------------------------------------------------------------------------

// out[t][c] = sum_i a[t][i] * w[c][i] for a row-major BF16 [cols][inner] matrix and f32
// activations. The grid is (cols / 128, tokens / 128, segments) rounded up, 256 threads; `cols` and
// `inner / segments` must be multiples of 32 and both operands 16-byte aligned (the host checks).
//
// A narrow matrix is one 128-column tile wide - the router's 512 rows are four - so a 512-token
// chunk is sixteen CTAs on forty-eight SMs. `segments` > 1 splits the inner dimension over
// blockIdx.z instead: slice s sums its inner / segments columns into out[s][t][c], and
// token_gemm_reduce adds the slices in order, as it does for the token GEMM's split.
extern "C" __global__ __launch_bounds__(256) void bulk_dense_mma(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ a, float* __restrict__ out,
    unsigned int cols, unsigned int inner, unsigned int tokens, unsigned int segments) {
    OPT_PDL_ENTRY();
    const unsigned int slice = inner / segments;
    opt_mma_bf16_body<OB_A_F32, OB_W_ROWK, true>(
        a, reinterpret_cast<const uint8_t*>(w), nullptr, out, cols, slice, tokens, inner, cols,
        slice, (unsigned long long)slice * 2ull, 0, (unsigned long long)tokens * cols, inner >> 5);
}

// out[t][c] = sum_i a[t][i] * w[c][i] for the Qwen3.5/3.6 FP8 release's dense projections: an
// E4M3 [cols][inner] matrix with one BF16 inverse scale a 128 x 128 tile ([cols / 128][inner /
// 128]), on the shared bulk-prefill tile GLM's FP8 projections run (the scale typed, D88). The
// grid is (cols / 128, tokens / 128) rounded up, 256 threads; cols must be a multiple of 32, inner
// of 128, and the operands 16-byte aligned (the host checks). A row's sum is that row's alone, in
// an order fixed by the matrix, so it has the same bits at any row count.
extern "C" __global__ __launch_bounds__(OM_THREADS) void bulk_dense_fp8(
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ ws,
    const float* __restrict__ a, float* __restrict__ out, unsigned int cols, unsigned int inner,
    unsigned int tokens) {
    OPT_PDL_ENTRY();
    shared_prefill_mma_body<SPM_W_FP8, false, true, __nv_bfloat16>(
        a, w, ws, nullptr, nullptr, out, cols, inner, tokens, inner, cols, 0, 0);
}

// The FP8 body's few-row form (a decode step, a speculative verify, a short chunk): one CTA 32
// output columns by up to SPM_ROWS_MAX token rows, on the shared tile's MMA chain
// (shared_prefill_mma_rows_body). A row is the tile's: the same E4M3 -> bf16 words, the same
// head-then-remainder chain over K, the same 128 x 128 block scale folded in ascending block
// order, so a row gets the tile's bits at every row count. The grid is (cols / 32, 1, 1)
// rounded up, 128 threads; cols must be a multiple of 8, inner of 32 (of 128 for the scale
// grid), and the operands 16-byte aligned.
extern "C" __global__ __launch_bounds__(128) void bulk_dense_fp8_rows(
    const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ ws,
    const float* __restrict__ a, float* __restrict__ out, unsigned int cols, unsigned int inner,
    unsigned int tokens) {
    OPT_PDL_ENTRY();
    SpmRowsFp8<__nv_bfloat16> stage{w, ws, inner};
    shared_prefill_mma_rows_body<true>(stage, a, out, cols, inner, tokens);
}

// A weight load for a stream read once: no L1 line, and the L2 fetches the 256 bytes around it,
// so a lane's 16 bytes and its neighbours' come from DRAM as one burst.
__device__ __forceinline__ uint4 bulk_stream16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

// Word `i` of four, without indexing registers.
__device__ __forceinline__ uint32_t bulk_word(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, unsigned int i) {
    const uint32_t low = (i & 1u) ? w1 : w0;
    const uint32_t high = (i & 1u) ? w3 : w2;
    return (i & 2u) ? high : low;
}

// The B fragments of a 32-column K block from four lanes' 16-byte reads of one weight row. Lane q
// of the quad holds column pairs 4q..4q+3; an m16n8k16 B fragment wants pairs q and q + 4 for the
// first k16 step and q + 8 and q + 12 for the second, the registers ldmatrix gives it. b[i] is
// word q of quad lane i: a 4 x 4 transpose, four shuffles between two lane-dependent selections.
__device__ __forceinline__ void bulk_quad_transpose(const uint4 w, unsigned int q, uint32_t b[4]) {
    uint32_t v[4];
#pragma unroll
    for (unsigned int j = 0; j < 4u; ++j) {
        const uint32_t send = bulk_word(w.x, w.y, w.z, w.w, (q - j) & 3u);
        v[j] = __shfl_sync(0xffffffffu, send, (threadIdx.x & 28u) | ((q + j) & 3u));
    }
#pragma unroll
    for (unsigned int i = 0; i < 4u; ++i) b[i] = bulk_word(v[0], v[1], v[2], v[3], (i - q) & 3u);
}

// The token GEMM's epilogues, as token_gemm_reduce and the tile's own store apply them to a finished
// sum: 1 = silu(v / scale), 2 = sigmoid(v / scale) scaled to two, otherwise the sum itself.
__device__ __forceinline__ float bulk_finish(float value, int epilogue, float scale) {
    if (epilogue == 1) {
        return bulk_silu(value / scale);
    }
    if (epilogue == 2) {
        return 2.0f / (1.0f + __expf(-value / scale));
    }
    return value;
}

// Whether this CTA is the last of a split tile's `segments` to write its slice, the tiled GEMV's
// arrival count (token_gemv_tiled_bf16): one counter a tile, zero between launches, which the last
// CTA resets. The last one then reads the others' slices past L1 (__ldcg) and adds them in order,
// so a sum is token_gemm_reduce's whichever slice lands last.
__device__ __forceinline__ bool bulk_last_slice(unsigned int* ticket, unsigned int segments) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(ticket, 1u) == segments - 1u;
        if (last) {
            *ticket = 0u;
        }
    }
    __syncthreads();
    if (last) {
        __threadfence();
    }
    return last;
}

// Weights a bulk_gemm_rows CTA stages a pass: 16 KB over its rows.
#define BULK_GEMM_ROWS_STAGE 8192

// The token cubin's token_gemm_bf16 for a few rows, to the same bits: the projections whose shape
// the MMA tile does not take (a row count off the 32 grid - the hyper-connection's four-row
// injection, the GDN gates, the shared-expert gate) run there at every row count. An output is
// one f32 FMA chain over its slice of the inner dimension, in order - the slice token_gemm_bf16's
// blockIdx.y owns, `per` columns rounded up to its 32-column stage - so one thread an output
// gives it the bits a thread of the 64 x 128 tile does, without the tile's other 8,191 outputs.
// The CTA's 128 threads first stage the slice of every row its outputs read in shared memory,
// 16 bytes a load, so a chain waits on one round trip rather than one a load; a matrix whose rows
// are not whole 16-byte loads reads its weights directly. The grid is (rows * batch / 128 rounded
// up, segments, runs), 128 threads; the arguments and the partials are token_gemm_bf16's, and a
// split's last CTA adds the slices in order and applies the epilogue as token_gemm_reduce does,
// with `tickets` a zeroed counter for each of the launch's (rows * batch / 128) * runs tiles.
//
// bulk_gemm_rows_cta is one CTA of that grid, (bx, by, bz) of `gx` along x, its weights staged in
// `staged`: bulk_dense_rows runs it for the matrices of its input that its tile does not take.
__device__ __forceinline__ void bulk_gemm_rows_cta(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows,
    int columns, int batch, int epilogue, float scale, int segments, float* __restrict__ partials,
    unsigned int* __restrict__ tickets, unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int gx, __nv_bfloat16* __restrict__ staged) {
    const unsigned long long run = bz;
    x += run * batch * columns;
    y += run * batch * rows;
    const unsigned long long count = (unsigned long long)rows * batch;
    if (segments > 1) {
        partials += run * segments * count;
    }
    const int first = (int)(bx * blockDim.x);
    if (columns <= 0 || first >= rows * batch) {
        return;
    }
    const int index = first + (int)threadIdx.x;
    const bool mine = index < rows * batch;
    const int row = mine ? index / batch : 0;
    const int token = mine ? index - row * batch : 0;
    const int segment = segments > 1 ? (int)by : 0;
    int k_begin = 0;
    int k_end = columns;
    if (segments > 1) {
        // token_gemm_bf16's QG_KB-rounded slice.
        const int per = ((columns + segments - 1) / segments + 31) / 32 * 32;
        k_begin = min(columns, segment * per);
        k_end = min(columns, k_begin + per);
    }
    const float* activations = x + (unsigned long long)token * columns;
    float value = 0.0f;
    if ((columns & 7) == 0 && (reinterpret_cast<unsigned long long>(w) & 15ull) == 0ull) {
        // The CTA's rows, from its first output's to its last's, each staged at a stride of whole
        // 16-byte parts plus one, so the eight lanes of a quarter warp reading a part each of
        // eight rows find their banks apart.
        const int low_row = first / batch;
        const int rows_here = (min(rows * batch, first + (int)blockDim.x) - 1) / batch - low_row + 1;
        const int width = max(8, BULK_GEMM_ROWS_STAGE / rows_here - 8) & ~7;
        for (int k0 = k_begin; k0 < k_end; k0 += width) {
            const int span = min(width, k_end - k0);
            const int parts = span >> 3;
            const int stride = span + 8;
            const int total = rows_here * parts;
            __syncthreads();
            for (int base = (int)threadIdx.x; base < total; base += 4 * (int)blockDim.x) {
                uint4 v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = base + j * (int)blockDim.x;
                    const int r = c / parts;
                    v[j] = c < total ? __ldg(reinterpret_cast<const uint4*>(
                                           w + (unsigned long long)(low_row + r) * columns + k0 +
                                           8 * (c - r * parts)))
                                     : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = base + j * (int)blockDim.x;
                    const int r = c / parts;
                    if (c < total) {
                        *reinterpret_cast<uint4*>(staged + r * stride + 8 * (c - r * parts)) = v[j];
                    }
                }
            }
            __syncthreads();
            if (mine) {
                const __nv_bfloat16* weights = staged + (row - low_row) * stride;
                for (int part = 0; part < parts; ++part) {
                    const uint4 packed = *reinterpret_cast<const uint4*>(weights + 8 * part);
                    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&packed);
                    const float* at = activations + k0 + 8 * part;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        value = fmaf(__bfloat162float(h[j]), at[j], value);
                    }
                }
            }
        }
    } else if (mine) {
        const __nv_bfloat16* weights = w + (unsigned long long)row * columns;
#pragma unroll 8
        for (int k = k_begin; k < k_end; ++k) {
            value = fmaf(__bfloat162float(weights[k]), activations[k], value);
        }
    }
    if (segments == 1) {
        if (mine) {
            y[(unsigned long long)token * rows + row] = bulk_finish(value, epilogue, scale);
        }
        return;
    }
    if (mine) {
        partials[(unsigned long long)segment * count + (unsigned long long)token * rows + row] = value;
    }
    if (!bulk_last_slice(tickets + run * gx + bx, (unsigned int)segments)) {
        return;
    }
    if (mine) {
        const unsigned long long at = (unsigned long long)token * rows + row;
        float total = __ldcg(partials + at);
        for (int other = 1; other < segments; ++other) {
            total += __ldcg(partials + (unsigned long long)other * count + at);
        }
        y[at] = bulk_finish(total, epilogue, scale);
    }
}

extern "C" __global__ __launch_bounds__(128) void bulk_gemm_rows(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows,
    int columns, int batch, int epilogue, float scale, int segments, float* __restrict__ partials,
    unsigned int* __restrict__ tickets) {
    __shared__ __align__(16) __nv_bfloat16 staged[BULK_GEMM_ROWS_STAGE];
    OPT_PDL_ENTRY();
    bulk_gemm_rows_cta(w, x, y, rows, columns, batch, epilogue, scale, segments, partials, tickets,
                      blockIdx.x, blockIdx.y, blockIdx.z, gridDim.x, staged);
}

// K blocks a bulk_dense_rows round reads: one 512-byte load of each of a warp's eight rows.
#define BULK_ROWS_ROUND 8u
// A staged row's bytes: the round's 512 and 16 more, so ldmatrix's eight rows of a K block start
// in different banks.
#define BULK_ROWS_STRIDE (BULK_ROWS_ROUND * 64u + 16u)

// One warp's m16 x n8 tile of bulk_dense_rows (described below) is weight rows n0 to n0 + 7 of `w`
// against activation rows m0 to m0 + 15 of `a`, over the `k_blocks` 32-column K blocks from column
// `k_at`. A kernel that runs one starts the warp's weight stream at bulk_rows_row, requests the
// first round with bulk_rows_fetch, waits for the previous grid (OPT_PDL_WAIT: the weights are
// constant, the activations are not), and then runs bulk_rows_tile. Every kernel that takes a tile
// runs this one chain, so a tile has the same bits in each.
//
// Lane l's 16 bytes of a row's 512 a round are part l % 4 of the round's K block l / 4; a warp that
// is not `live` reads nothing and computes zeros.
__device__ __forceinline__ const __nv_bfloat16* bulk_rows_row(const __nv_bfloat16* w,
                                                            unsigned int inner, unsigned int n0,
                                                            bool live, unsigned long long k_at) {
    return w + (unsigned long long)(live ? n0 : 0u) * inner + k_at + 8u * (threadIdx.x & 31u);
}

// The round of K blocks from kb0: 512 bytes of each of the warp's eight rows, zeros past the slice.
__device__ __forceinline__ void bulk_rows_fetch(const __nv_bfloat16* row, unsigned int inner,
                                               unsigned int kb0, unsigned int k_blocks, bool live,
                                               uint4 next[8]) {
    const unsigned int lane = threadIdx.x & 31u;
#pragma unroll
    for (unsigned int i = 0; i < 8u; ++i) {
        next[i] = live && kb0 + (lane >> 2) < k_blocks
                      ? bulk_stream16(row + (unsigned long long)i * inner + kb0 * 32u)
                      : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Where a tile's weight rows come from. A source fetches a round's loads into `next` and gives
// back the 16 bytes of BF16 words each load stands for when the round is staged, so every source
// stages the same words and the MMA chain after the stage is one chain, with one set of bits.
//
// BulkRowsBf16: the BF16 rows themselves, one 16-byte streamed load a row a lane.
struct BulkRowsBf16 {
    const __nv_bfloat16* row;
    unsigned int inner;
    __device__ __forceinline__ void fetch(unsigned int kb0, unsigned int k_blocks, bool live,
                                          uint4 next[8]) const {
        bulk_rows_fetch(row, inner, kb0, k_blocks, live, next);
    }
    __device__ __forceinline__ uint4 words(unsigned int, unsigned int, unsigned int, bool,
                                           uint4 loaded) const {
        return loaded;
    }
};

// BulkRowsPacked: a packed copy of the rows in the tiled layout (bf16_packed_sm121.cuh), whose
// chunk a lane loads as TokenTgPacked::load does - plane-A bytes, plane-B word, the step's top -
// and rebuilds and patches as TokenTgPacked::decode does when the round is staged: the same eight
// words, from three quarters of the bytes. Lane l's chunk of a round is chunk k_at / 8 + 4 kb0 +
// l of the full row; a round's 32 chunks are contiguous plane bytes when k_at / 8 is a whole
// number of 32-chunk rounds.
struct BulkRowsPacked {
    const unsigned char* base;  // the warp's first packed row
    unsigned long long row_bytes;
    const unsigned int* entries;
    unsigned int begin[9];  // the warp's rows' runs of the escape list, offsets[n0..n0 + 8]
    unsigned int columns;   // the full row's, which the layout follows
    unsigned int chunk0;    // this lane's chunk of the slice's first round
    __device__ __forceinline__ void fetch(unsigned int kb0, unsigned int k_blocks, bool live,
                                          uint4 next[8]) const {
        const unsigned int lane = threadIdx.x & 31u;
        const bool here = live && kb0 + (lane >> 2) < k_blocks;
        const int chunk = (int)(chunk0 + 4u * kb0);
        const TokenPackedAt at = token_packed_at(chunk, (int)(columns >> 3));
        const unsigned int a_at = (unsigned int)token_packed_tiled_a(at, chunk & 31);
        const unsigned int b_at = (unsigned int)token_packed_tiled_b(at, chunk & 31);
        const unsigned int c_at = columns + columns / 2 + at.step * 32 + (chunk & 31);
#pragma unroll
        for (unsigned int i = 0; i < 8u; ++i) {
            if (here) {
                const unsigned char* a = base + (unsigned long long)i * row_bytes;
                const uint2 mant = __ldg(reinterpret_cast<const uint2*>(a + a_at));
                const unsigned int nib =
                    __ldg(reinterpret_cast<const unsigned int*>(a + columns + b_at));
                next[i] = make_uint4(mant.x, mant.y, nib, (unsigned int)__ldg(a + c_at));
            } else {
                next[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    // Row i's words of round kb0's load `loaded`: zeros past the slice, as the BF16 fetch gives.
    __device__ __forceinline__ uint4 words(unsigned int i, unsigned int kb0, unsigned int k_blocks,
                                           bool live, uint4 loaded) const {
        const unsigned int lane = threadIdx.x & 31u;
        uint4 value[1] = {
            token_packed_chunk(make_uint2(loaded.x, loaded.y), loaded.z, loaded.w * 0x01010101u)};
        if (live && kb0 + (lane >> 2) < k_blocks && begin[i] != begin[i + 1]) {
            TokenPackedRow escapes;
            escapes.entries = entries;
            escapes.begin = begin[i];
            escapes.end = begin[i + 1];
            token_packed_patch<1>(value, (int)(chunk0 + 4u * kb0), escapes);
        }
        return value[0];
    }
};

// A tile's packed source over rows n0 to n0 + 7 of a packed matrix of `columns` columns.
__device__ __forceinline__ BulkRowsPacked bulk_rows_packed(const unsigned char* packed,
                                                         const unsigned int* offsets,
                                                         const unsigned int* entries,
                                                         unsigned long long row_bytes,
                                                         unsigned int columns, unsigned int n0,
                                                         bool live, unsigned long long k_at) {
    BulkRowsPacked source;
    const unsigned int first = live ? n0 : 0u;
    source.base = packed + (unsigned long long)first * row_bytes;
    source.row_bytes = row_bytes;
    source.entries = entries;
#pragma unroll
    for (unsigned int i = 0; i < 9u; ++i) {
        source.begin[i] = live ? __ldg(offsets + first + i) : 0u;
    }
    source.columns = columns;
    source.chunk0 = (unsigned int)(k_at >> 3) + (threadIdx.x & 31u);
    return source;
}

// The tile's MMA chain from the first round in `next`, into the C fragment `acc` - rows g and
// g + 8, columns 2q and 2q + 1. `tile` is the warp's own 8 x BULK_ROWS_STRIDE shared stage.
template <typename Source>
__device__ __forceinline__ void bulk_rows_tile(const Source& source, const float* __restrict__ a,
                                              unsigned int inner, unsigned int tokens, bool live,
                                              unsigned int m0, unsigned long long k_at,
                                              unsigned int k_blocks, unsigned char* tile,
                                              uint4 next[8], float acc[4]) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int q = lane & 3u;
    const bool low = m0 + g < tokens;
    const bool high = m0 + g + 8u < tokens;
    const float* a_low = a + (unsigned long long)(m0 + g) * inner + k_at + 2u * q;
    const float* a_high = a_low + 8ull * inner;
    // ldmatrix's row addresses: lane l points its matrix l / 8 - the 16-byte part j of a K block,
    // columns 8j to 8j + 7 - at staged row l % 8, so b[j] is word q of row g's part j.
    const uint32_t parts = om_smem(tile + (lane & 7u) * BULK_ROWS_STRIDE + 16u * (lane >> 3));
#pragma unroll
    for (unsigned int r = 0; r < 4u; ++r) acc[r] = 0.0f;
    for (unsigned int kb0 = 0; kb0 < k_blocks; kb0 += BULK_ROWS_ROUND) {
        __syncwarp();
#pragma unroll
        for (unsigned int i = 0; i < 8u; ++i) {
            *reinterpret_cast<uint4*>(tile + i * BULK_ROWS_STRIDE + 16u * lane) =
                source.words(i, kb0, k_blocks, live, next[i]);
        }
        __syncwarp();
        if (kb0 + BULK_ROWS_ROUND < k_blocks) {
            source.fetch(kb0 + BULK_ROWS_ROUND, k_blocks, live, next);
        }
#pragma unroll
        for (unsigned int u = 0; u < BULK_ROWS_ROUND; ++u) {
            if (kb0 + u >= k_blocks) break;
            uint32_t b[4];
            om_ldsm4(parts + u * 64u, b[0], b[1], b[2], b[3]);
#pragma unroll
            for (unsigned int ks = 0; ks < 2u; ++ks) {
                // The m16n8k16 A fragment, rows g and g + 8, columns 2q and 2q + 8 of the step,
                // split as opt_mma_bf16_body's store() splits it.
                const unsigned int k = (kb0 + u) * 32u + ks * 16u;
                const float2 zero = make_float2(0.0f, 0.0f);
                const float2 v[4] = {
                    low ? __ldg(reinterpret_cast<const float2*>(a_low + k)) : zero,
                    high ? __ldg(reinterpret_cast<const float2*>(a_high + k)) : zero,
                    low ? __ldg(reinterpret_cast<const float2*>(a_low + k + 8u)) : zero,
                    high ? __ldg(reinterpret_cast<const float2*>(a_high + k + 8u)) : zero,
                };
                uint32_t head[4];
                uint32_t rest[4];
#pragma unroll
                for (unsigned int r = 0; r < 4u; ++r) {
                    const __nv_bfloat16 h0 = __float2bfloat16_rn(v[r].x);
                    const __nv_bfloat16 h1 = __float2bfloat16_rn(v[r].y);
                    head[r] = ob_pack(h0, h1);
                    rest[r] = ob_pack(__float2bfloat16_rn(v[r].x - __bfloat162float(h0)),
                                      __float2bfloat16_rn(v[r].y - __bfloat162float(h1)));
                }
                ob_mma(acc, head, b[2u * ks], b[2u * ks + 1u]);
                ob_mma(acc, rest, b[2u * ks], b[2u * ks + 1u]);
            }
        }
    }
}

// The packed form's tiled layout (bf16_packed_sm121.cuh) as the few-row tile's stage: lane
// (row, part) rebuilds its eight words of the row's chunk - plane-A bytes, plane-B word and the
// step's top - patches the escapes that fall in it, and stages them as SpmRowsBf16 stages a BF16
// row, so the MMA chain after the stage is the same chain with the same words.
struct BulkRowsPackedStage {
    const unsigned char* base;  // the matrix's first packed row
    const unsigned int* offsets;
    const unsigned int* entries;
    unsigned long long row_bytes;
    unsigned int columns;
    __device__ __forceinline__ float operator()(unsigned int kb, unsigned int n0,
                                                unsigned char* tile, bool live) const {
        const unsigned int lane = threadIdx.x & 31u;
        const unsigned int r = lane >> 2;
        const unsigned int part = lane & 3u;
        const int chunk = (int)(4u * kb + part);
        const TokenPackedAt at = token_packed_at(chunk, (int)(columns >> 3));
        const unsigned int a_at = (unsigned int)token_packed_tiled_a(at, chunk & 31);
        const unsigned int b_at = (unsigned int)token_packed_tiled_b(at, chunk & 31);
        const unsigned int c_at = columns + columns / 2u + at.step * 32u + (chunk & 31);
        uint4 value[1] = {make_uint4(0u, 0u, 0u, 0u)};
        if (live) {
            const unsigned char* row = base + (unsigned long long)(n0 + r) * row_bytes;
            const uint2 mant = __ldg(reinterpret_cast<const uint2*>(row + a_at));
            const unsigned int nib =
                __ldg(reinterpret_cast<const unsigned int*>(row + columns + b_at));
            const unsigned int top = (unsigned int)__ldg(row + c_at);
            value[0] = token_packed_chunk(mant, nib, top * 0x01010101u);
            const unsigned int begin = __ldg(offsets + n0 + r);
            const unsigned int end = __ldg(offsets + n0 + r + 1u);
            if (begin != end) {
                TokenPackedRow escapes;
                escapes.entries = entries;
                escapes.begin = begin;
                escapes.end = end;
                token_packed_patch<1>(value, chunk, escapes);
            }
        }
        *reinterpret_cast<uint4*>(tile + r * SPM_ROWS_STRIDE + 16u * part) = value[0];
        return 1.0f;
    }
};

// The packed form's few-row form: one CTA 32 output columns by up to SPM_ROWS_MAX token rows over
// a packed copy in the tiled layout, the shared tile's MMA chain and words
// (shared_prefill_mma_rows_body). The output is the BF16 prompt body's bits for the same row -
// the packed walk rebuilds the checkpoint's words, escapes and offsets included - so a decode
// step reads three quarters of the weight bytes for the tile's arithmetic. The grid is
// (cols / 32, 1, 1) rounded up, 128 threads; cols must be a multiple of 8, inner of 256 (the
// form's packing rule), and the packed rows 16-byte aligned.
extern "C" __global__ __launch_bounds__(128) void bulk_dense_packed_rows(
    const float* __restrict__ a, const unsigned char* __restrict__ packed,
    const unsigned int* __restrict__ offsets, const unsigned int* __restrict__ entries,
    unsigned long long row_bytes, float* __restrict__ out, unsigned int cols,
    unsigned int inner, unsigned int tokens) {
    OPT_PDL_ENTRY();
    BulkRowsPackedStage stage{packed, offsets, entries, row_bytes, inner};
    shared_prefill_mma_rows_body<false>(stage, a, out, cols, inner, tokens);
}

// bulk_dense_mma for a few rows - a decode step, a speculative verify, a short chunk - to the same
// bits. An output is the same chain of MMAs in both: its slice's 32-column K blocks in order, each
// two 16-column steps of a head MMA and then a remainder MMA, into an f32 accumulator that starts
// at zero, with the head and remainder rounded as opt_mma_bf16_body rounds them, and every weight
// and activation in the MMA slot it has there. Only the tile differs. The 128-row tile computes
// 127 zero rows for one and keeps one K block in flight; here a warp is one m16 tile of rows by 8
// columns, and a round is one 512-byte load of each of its eight weight rows - a lane 16 bytes,
// eight K blocks, the stream a plain GEMV reads - staged in the warp's own shared tile and taken
// back out with ldmatrix into the B fragments the 128-row tile's ldmatrix fills. The next round
// streams while this one computes, and the activations come from L1.
//
// One launch takes up to four matrices of the same inner dimension over the same rows - a layer's
// projections of one input - laid end to end along x, `count` of them: matrix m is `w[m]`, its
// `cols[m]` columns split `segments[m]` ways, its slices `out[m]` and its finished outputs `y[m]`,
// and a CTA computes one K slice of 32 columns of one of them exactly as a launch of that matrix
// alone would. Matrix m takes (cols[m] / 32 rounded up) * segments[m] CTAs along x, a tile's
// slices next to each other, so matrices of different splits (the attention's wide query beside
// its narrow keys, values and indexer) share a launch. The grid is (sum of those, tokens / 16, 1)
// rounded up, 128 threads, under bulk_dense_mma's constraints.
//
// One slice (`segments[m]` 1) stores finish(sum) to `out[m]`. A split stores slice s's sums to
// out[m][s] as bulk_dense_mma does, and the tile's last CTA to land adds the slices in order into
// `y[m]` and finishes them, as token_gemm_reduce would: `tickets` holds a zeroed counter for each of
// the launch's split tiles, matrix by matrix, each split matrix's (cols[m] / 32) * (tokens / 16)
// of them; an unsplit matrix takes none.
//
// The matrices of the same input whose shape the tile does not take - the GDN gates beside the
// in-projections, the injection beside the hyper-connection's down projection, the shared-expert
// gate beside the router - ride along instead of taking a launch each: up to two `riders`, each
// bulk_gemm_rows's arguments over `a` (`inner` its columns, `tokens` its batch, its own split,
// epilogue, partials and tickets). The CTAs past the `dense_x` along x of every y are numbered in
// order and run rider 0's grid (rows * tokens / 128 rounded up, split, 1), then rider 1's, each
// CTA exactly as bulk_gemm_rows runs it.
extern "C" __global__ __launch_bounds__(128) void bulk_dense_rows(
    const float* __restrict__ a, unsigned int inner, unsigned int tokens,
    unsigned int* __restrict__ tickets, int epilogue, float scale, unsigned int count,
    const __nv_bfloat16* w0, float* out0, float* y0, unsigned int cols0, unsigned int segments0,
    const __nv_bfloat16* w1, float* out1, float* y1, unsigned int cols1, unsigned int segments1,
    const __nv_bfloat16* w2, float* out2, float* y2, unsigned int cols2, unsigned int segments2,
    const __nv_bfloat16* w3, float* out3, float* y3, unsigned int cols3, unsigned int segments3,
    unsigned int dense_x, unsigned int riders, const __nv_bfloat16* rw0, float* ry0, int rows0,
    int epilogue0, float scale0, int split0, float* partials0, unsigned int* tickets0,
    const __nv_bfloat16* rw1, float* ry1, int rows1, int epilogue1, float scale1, int split1,
    float* partials1, unsigned int* tickets1, const unsigned char* packed0,
    const unsigned int* offsets0, const unsigned int* entries0, unsigned long long row_bytes0,
    const unsigned char* packed1, const unsigned int* offsets1, const unsigned int* entries1,
    unsigned long long row_bytes1, const unsigned char* packed2, const unsigned int* offsets2,
    const unsigned int* entries2, unsigned long long row_bytes2, const unsigned char* packed3,
    const unsigned int* offsets3, const unsigned int* entries3, unsigned long long row_bytes3) {
    __shared__ __align__(16) unsigned char stage[4][8u * BULK_ROWS_STRIDE];
    static_assert(sizeof(stage) >= BULK_GEMM_ROWS_STAGE * sizeof(__nv_bfloat16),
                  "a rider stages its weights in the dense tile's stage");
    if (blockIdx.x >= dense_x) {
        unsigned int cta = blockIdx.x - dense_x + (gridDim.x - dense_x) * blockIdx.y;
        OPT_PDL_ENTRY();
        const auto ride = [&](const __nv_bfloat16* rw, float* ry, int rows, int rider_epilogue,
                              float rider_scale, int split, float* partials,
                              unsigned int* rider_tickets) {
            const unsigned int blocks = ((unsigned int)rows * tokens + 127u) / 128u;
            if (cta >= blocks * (unsigned int)split) {
                cta -= blocks * (unsigned int)split;
                return false;
            }
            bulk_gemm_rows_cta(rw, a, ry, rows, (int)inner, (int)tokens, rider_epilogue,
                              rider_scale, split, partials, rider_tickets, cta % blocks,
                              cta / blocks, 0u, blocks, reinterpret_cast<__nv_bfloat16*>(stage));
            return true;
        };
        if (riders > 0u && !ride(rw0, ry0, rows0, epilogue0, scale0, split0, partials0, tickets0) &&
            riders > 1u) {
            ride(rw1, ry1, rows1, epilogue1, scale1, split1, partials1, tickets1);
        }
        return;
    }
    // This CTA's matrix: the one whose run of CTAs along x holds blockIdx.x. `first` counts the
    // CTAs before it, `counted` the split tiles before it along one y (its tickets' offset).
    const __nv_bfloat16* w = w0;
    float* out = out0;
    float* y = y0;
    unsigned int cols = cols0;
    unsigned int segments = segments0;
    unsigned int first = 0;
    unsigned int counted = 0;
    unsigned int across = (cols0 + 31u) / 32u;
    // The matrix's packed copy, when the launch names one (null: its BF16 rows).
    const unsigned char* packed = packed0;
    const unsigned int* offsets = offsets0;
    const unsigned int* entries = entries0;
    unsigned long long row_bytes = row_bytes0;
    const auto pick = [&](unsigned int m, const __nv_bfloat16* wm, float* om, float* ym,
                          unsigned int cm, unsigned int sm, const unsigned char* pm,
                          const unsigned int* fm, const unsigned int* em, unsigned long long bm) {
        if (count > m && blockIdx.x >= first + across * segments) {
            first += across * segments;
            counted += segments > 1u ? across : 0u;
            w = wm;
            out = om;
            y = ym;
            cols = cm;
            segments = sm;
            across = (cm + 31u) / 32u;
            packed = pm;
            offsets = fm;
            entries = em;
            row_bytes = bm;
        }
    };
    pick(1u, w1, out1, y1, cols1, segments1, packed1, offsets1, entries1, row_bytes1);
    pick(2u, w2, out2, y2, cols2, segments2, packed2, offsets2, entries2, row_bytes2);
    pick(3u, w3, out3, y3, cols3, segments3, packed3, offsets3, entries3, row_bytes3);
    const unsigned int bx = (blockIdx.x - first) / segments;
    const unsigned int z = blockIdx.x - first - bx * segments;
    // The weights are constant: the first round streams while the previous kernel finishes.
    OPT_PDL_LAUNCH();
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int g = lane >> 2;
    const unsigned int q = lane & 3u;
    const unsigned int n0 = (bx * 4u + warp) * 8u;
    const bool live = n0 < cols;
    const unsigned int m0 = blockIdx.y * 16u;
    const unsigned int slice = inner / segments;
    const unsigned int k_blocks = slice >> 5;
    const unsigned long long k_at = (unsigned long long)z * slice;
    uint4 next[8];
    float acc[4];
    if (packed != nullptr) {
        const BulkRowsPacked source =
            bulk_rows_packed(packed, offsets, entries, row_bytes, inner, n0, live, k_at);
        source.fetch(0u, k_blocks, live, next);
        OPT_PDL_WAIT();
        bulk_rows_tile(source, a, inner, tokens, live, m0, k_at, k_blocks, stage[warp], next, acc);
    } else {
        const BulkRowsBf16 source{bulk_rows_row(w, inner, n0, live, k_at), inner};
        source.fetch(0u, k_blocks, live, next);
        OPT_PDL_WAIT();
        bulk_rows_tile(source, a, inner, tokens, live, m0, k_at, k_blocks, stage[warp], next, acc);
    }
    const unsigned long long plane = (unsigned long long)tokens * cols;
#pragma unroll
    for (unsigned int half = 0; half < 2u; ++half) {
        const unsigned int token = m0 + g + 8u * half;
        if (!live || token >= tokens) continue;
        float2 pair = make_float2(acc[2u * half], acc[2u * half + 1u]);
        if (segments == 1u) {
            pair = make_float2(bulk_finish(pair.x, epilogue, scale), bulk_finish(pair.y, epilogue, scale));
        }
        *reinterpret_cast<float2*>(out + z * plane + (unsigned long long)token * cols + n0 + 2u * q) =
            pair;
    }
    if (segments == 1u ||
        !bulk_last_slice(tickets + counted * gridDim.y + blockIdx.y * across + bx, segments)) {
        return;
    }
    // The tile's 32 columns of its tokens, four outputs a thread.
    for (unsigned int e = threadIdx.x; e < 16u * 32u; e += blockDim.x) {
        const unsigned int token = m0 + e / 32u;
        const unsigned int column = bx * 32u + e % 32u;
        if (token >= tokens || column >= cols) continue;
        const unsigned long long at = (unsigned long long)token * cols + column;
        float value = __ldcg(out + at);
        for (unsigned int segment = 1; segment < segments; ++segment) {
            value += __ldcg(out + segment * plane + at);
        }
        y[at] = bulk_finish(value, epilogue, scale);
    }
}

// The hyper-connection's up projection and stream mix for a few rows, in one launch: the raw sums
// a bulk_dense_rows launch of the up projection gives (one slice, no epilogue), mixed as
// token_hyper_mix mixes them, to the same bits. Warp s of CTA b takes the n8 tile of stream s's rows
// s * hidden + 8b to 8b + 7 - one of the tiles the plain launch runs, the same MMA chain - and the
// CTA then mixes its eight columns of every stream: summed from zero a stream at a time,
// sigmoid(raw) * normed, over hc. The grid is (hidden / 8, tokens / 16, 1) rounded up, 128
// threads, hc at most 4, `lowrank` whole 32-column K blocks; `low` is the down projection's
// [tokens][lowrank] and `normed` the [tokens][hc][hidden] streams.
extern "C" __global__ __launch_bounds__(128) void bulk_hyper_up_rows(
    const float* __restrict__ low, const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ normed, float* __restrict__ mixed, unsigned int lowrank,
    unsigned int hidden, unsigned int hc, unsigned int tokens) {
    __shared__ __align__(16) unsigned char stage[4][8u * BULK_ROWS_STRIDE];
    __shared__ float raw[4][16][8];
    OPT_PDL_LAUNCH();
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int g = lane >> 2;
    const unsigned int q = lane & 3u;
    const unsigned int column0 = blockIdx.x * 8u;
    const unsigned int m0 = blockIdx.y * 16u;
    const bool live = warp < hc && column0 < hidden;
    const unsigned int k_blocks = lowrank >> 5;
    const BulkRowsBf16 source{bulk_rows_row(up, lowrank, warp * hidden + column0, live, 0ull),
                             lowrank};
    uint4 next[8];
    source.fetch(0u, k_blocks, live, next);
    OPT_PDL_WAIT();
    float acc[4];
    bulk_rows_tile(source, low, lowrank, tokens, live, m0, 0ull, k_blocks, stage[warp], next, acc);
    raw[warp][g][2u * q] = acc[0];
    raw[warp][g][2u * q + 1u] = acc[1];
    raw[warp][g + 8u][2u * q] = acc[2];
    raw[warp][g + 8u][2u * q + 1u] = acc[3];
    __syncthreads();
    const unsigned int t = threadIdx.x >> 3;
    const unsigned int c = threadIdx.x & 7u;
    const unsigned int token = m0 + t;
    const unsigned int column = column0 + c;
    if (token >= tokens || column >= hidden) return;
    const unsigned long long base = (unsigned long long)token * hc * hidden + column;
    float accumulator = 0.0f;
    for (unsigned int stream = 0; stream < hc; ++stream) {
        const unsigned long long at = base + (unsigned long long)stream * hidden;
        accumulator += (1.0f / (1.0f + __expf(-raw[stream][t][c]))) * normed[at];
    }
    mixed[(unsigned long long)token * hidden + column] = accumulator / (float)hc;
}

// The token GEMM's two epilogues, applied in place after the MMA has written the raw dot
// products: 1 = silu(v / scale), 2 = sigmoid(v / scale) scaled to two.
extern "C" __global__ void bulk_epilogue(float* __restrict__ y, unsigned long long count,
                                        int epilogue, float scale) {
    OPT_PDL_ENTRY();
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < count; index += (unsigned long long)gridDim.x * blockDim.x) {
        y[index] = bulk_finish(y[index], epilogue, scale);
    }
}

// The bf16 head of a pair of f32 values and what is left of them, both round to nearest even.
__device__ __forceinline__ void bulk_split2(float a, float b, __nv_bfloat162& head,
                                           __nv_bfloat162& rest) {
    head = __floats2bfloat162_rn(a, b);
    rest = __floats2bfloat162_rn(a - __low2float(head), b - __high2float(head));
}

// f32 -> two bf16 planes: y[i] the head of x[i], y[count + i] the remainder. The routed experts'
// activation operand.
extern "C" __global__ void bulk_split_bf16(const float* __restrict__ x,
                                          __nv_bfloat16* __restrict__ y,
                                          unsigned long long count) {
    OPT_PDL_ENTRY();
    const unsigned long long pairs = count >> 1;
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < pairs; index += (unsigned long long)gridDim.x * blockDim.x) {
        const float2 v = reinterpret_cast<const float2*>(x)[index];
        __nv_bfloat162 head;
        __nv_bfloat162 rest;
        bulk_split2(v.x, v.y, head, rest);
        reinterpret_cast<__nv_bfloat162*>(y)[index] = head;
        reinterpret_cast<__nv_bfloat162*>(y + count)[index] = rest;
    }
    if ((count & 1ull) != 0ull && blockIdx.x == 0 && threadIdx.x == 0) {
        const float v = x[count - 1];
        const __nv_bfloat16 head = __float2bfloat16_rn(v);
        y[count - 1] = head;
        y[2 * count - 1] = __float2bfloat16_rn(v - __bfloat162float(head));
    }
}

// ---------------------------------------------------------------------------------------------
// Routed experts.
// ---------------------------------------------------------------------------------------------

// Routed (token, slot) rows per item: two m16 tiles. At a 512-token chunk an expert averages ten
// rows, so most experts are one item and their weights are read once per chunk.
#define BULK_MOE_ROWS 32
#define BULK_MAX_EXPERTS 512
// K per pipeline stage: four 16-column E4M3 scale groups.
#define BULK_BK 64
// Weight rows (output columns) per CTA: 64 gate + 64 up, or 128 down.
#define BULK_BN 128
#define BULK_STAGES 3

// One pipeline stage of an expert CTA.
//
// a: the item's 32 activation rows x 64 bf16, head plane then remainder plane, each 128-byte row
//    as eight 16-byte chunks with the chunk index XOR 4 on odd rows, so the eight rows a
//    quarter-warp's LDS.128 touches land on distinct banks.
// b: NVFP4, 128 weight rows x 32 packed bytes (64 E2M1 codes), the two 16-byte halves swapped on
//    rows with bit 2 set, so a warp's 32 word loads (8 rows x 4 words) are conflict-free.
//    MXFP8 (MX8), 128 weight rows x 64 E4M3 bytes, the four 16-byte chunks XOR 2 on rows with
//    bit 1 set, so each half-warp's 16 eight-byte loads (4 rows x 4 lanes) cover the 32 banks once.
// s: NVFP4, the four E4M3 block scales of each weight row for this stage, one word a row. MXFP8,
//    the word holding the row's ue8m0 codes for this stage's two 32-column blocks and the other
//    stage of its pair (stages 2p and 2p + 1 share a word, so the four-byte copy stays aligned).
// PLANES 1 (the head-only form) stages the head plane alone.
template <bool MX8, int PLANES = 2>
struct BulkStageOf {
    __nv_bfloat16 a[PLANES][BULK_MOE_ROWS * BULK_BK];
    uint32_t b[BULK_BN * (MX8 ? 16 : 8)];
    uint32_t s[BULK_BN];
};
using BulkStage = BulkStageOf<false>;
// An MXFP8 stage is 16.5 KB, so three of them pass the 48 KB a block may hold statically; two keep
// the two blocks an SM the NVFP4 form runs. Its head-only stage is 12.5 KB, so that form keeps
// three.
#define BULK_STAGES_MX8 2

// A ue8m0 code as the f32 power of two the pair walk multiplies by (expert_ue8m0): the code is
// the biased exponent itself.
__device__ __forceinline__ float bulk_ue8m0(unsigned int code) {
    return __uint_as_float((code & 0xffu) << 23);
}

// Two E4M3 codes (the low 16 bits of `pair`, the even column low) times their block's power of
// two, as a bf16x2: the f32 product the pair walk forms (its E4M3 value times expert_ue8m0),
// then rounded to bf16, which is exact under every scale code the host admits (all but 1 and 2,
// where the smallest E4M3 step times 2^(code - 127) falls under bf16's subnormal step; code 0
// scales to zero and an f32 overflow is infinite in both walks).
__device__ __forceinline__ uint32_t bulk_e4m3x2_scaled(uint32_t pair, float scale) {
    const __half2_raw raw =
        __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xffffu), __NV_E4M3);
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&raw));
    const __nv_bfloat162 r = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void bulk_cp4(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
}

// bf16x2 of one packed byte's two E2M1 codes: low nibble (the even column) in the low half.
__device__ __forceinline__ uint32_t bulk_e2m1x2_bf16(unsigned int code) {
    const __nv_bfloat16 lo = __float2bfloat16_rn(spark_fp4_e2m1_decode((unsigned char)(code & 15u)));
    const __nv_bfloat16 hi = __float2bfloat16_rn(spark_fp4_e2m1_decode((unsigned char)(code >> 4)));
    return ob_pack(lo, hi);
}

__device__ __forceinline__ uint32_t bulk_bf16x2_mul(uint32_t x, uint32_t y) {
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&x),
                                     *reinterpret_cast<const __nv_bfloat162*>(&y));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// The E4M3 block scale in byte `which` of `word`, as a bf16 pair (exact: three mantissa bits).
__device__ __forceinline__ uint32_t bulk_scale_pair(uint32_t word, unsigned int which) {
    const __nv_bfloat16 s =
        __float2bfloat16_rn(spark_fp8_e4m3_decode((unsigned char)((word >> (8u * which)) & 0xffu)));
    return ob_pack(s, s);
}

// The two passes' outputs from their accumulators, shared by both MoE forms so a row is the same
// expression in each: gate_up's SwiGLU of the gate and up sums under their weight_scale_2, and
// down's sum under its weight_scale_2 and the slot's routing weight.
__device__ __forceinline__ float bulk_swiglu(float gate, float up, float g2, float u2) {
    return bulk_silu(gate * g2) * (up * u2);
}
__device__ __forceinline__ float bulk_routed(float sum, float route, float d2) {
    return route * (sum * d2);
}

// The gate_up pass's weight layout and activation. Qwen's checkpoint stores gate and up as two
// matrices (table entries 0/1 and 2/3, an intermediate column a row) under a SiLU SwiGLU.
struct BulkSiluSwiglu {
    static constexpr int kGateUpRows = 1;
    __device__ __forceinline__ float activate(float gate, float up, float g2, float u2) const {
        return bulk_swiglu(gate, up, g2, u2);
    }
};
// Inkling-2-Small's w13 interleaves them, row 2c the gate of column c and 2c + 1 its up: the
// host points entries 2/3 one row past 0/1 and a column is two rows on. The activation is the
// softcapped SwiGLU (kernels/softcap_swiglu_sm121.cuh) of the scaled sums.
struct BulkSoftcapSwiglu {
    static constexpr int kGateUpRows = 2;
    float gate_cap;
    float up_cap;
    __device__ __forceinline__ float activate(float gate, float up, float g2, float u2) const {
        return softcapped_swiglu_value(gate * g2, up * u2, gate_cap, up_cap);
    }
};

// BulkSoftcapSwiglu typed: the gate and up sums are rounded to BF16 before the activation and the
// activation to BF16 after it, as a producer whose projections and activation return BF16 rounds
// them. A BF16 value's remainder plane is zero, so the down pass reads it unchanged.
struct BulkSoftcapSwigluTyped {
    static constexpr int kGateUpRows = 2;
    float gate_cap;
    float up_cap;
    __device__ __forceinline__ float activate(float gate, float up, float g2, float u2) const {
        const float typed_gate = __bfloat162float(__float2bfloat16_rn(gate * g2));
        const float typed_up = __bfloat162float(__float2bfloat16_rn(up * u2));
        return __bfloat162float(__float2bfloat16_rn(
            softcapped_swiglu_value(typed_gate, typed_up, gate_cap, up_cap)));
    }
};

// BulkSiluSwiglu in a BF16 producer's types (token_expert_gate_up_held's form): the gate and up
// projections each return BF16, the SiLU (the accurate sigmoid) is rounded, and so is its product
// with the up, bf16(bf16(g * sigmoid(g)) * u). The value is a BF16 value, so the head plane holds
// it whole.
struct BulkSiluSwigluHeld {
    static constexpr int kGateUpRows = 1;
    __device__ __forceinline__ float activate(float gate, float up, float g2, float u2) const {
        const float g = __bfloat162float(__float2bfloat16_rn(__fmul_rn(gate, g2)));
        const float u = __bfloat162float(__float2bfloat16_rn(__fmul_rn(up, u2)));
        const float silu = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g, token_sigmoid_ref(g))));
        return __bfloat162float(__float2bfloat16_rn(__fmul_rn(silu, u)));
    }
};

// One CTA: an item's rows (up to 32) times one 128-row panel of NVFP4 weights, K in stages of 64.
//
// Warp w owns panel rows 8w..8w+7 and 64+8w..64+8w+7 - for gate_up the same 8 intermediate
// columns of the gate and the up matrix, so SwiGLU pairs them in registers; for down 16 output
// columns. Each lane decodes exactly its own m16n8k16 B fragments from the packed stage: lane
// (g, t) takes words t and t+4 of row g, i.e. packed columns 8t..8t+7 and 32+8t..32+8t+7, and the
// MMA's k index is permuted to match (block kb, k 2t+e <-> column 8t+2kb+e, k 2t+8+e <-> column
// 32+8t+2kb+e). The A fragments use the same permutation, read straight from the staged rows as
// 16-byte chunks, so the dot product is over the same pairs and no shuffle of either operand is
// needed. The head and remainder planes of A run through the same B fragments into one
// accumulator.
//
// `a_plane` is the element offset of a_src's remainder plane; `out_plane` that of the SwiGLU
// rows' remainder plane gate_up writes. `Epi` is gate_up's row layout and activation
// (BulkSiluSwiglu or BulkSoftcapSwiglu); down ignores it.
//
// MX8 reads MXFP8 weights instead (Inkling-2-Small's layers 40-47): an E4M3 byte a column and a
// ue8m0 power of two a 32 columns, with no per-tensor scale (the table's outer scales are ones).
// A lane's B fragments cover the same columns as the NVFP4 form's - packed columns 8t..8t+7 and
// 32+8t..32+8t+7 of the stage - so the A fragments, the MMA chain and the epilogue are the NVFP4
// form's; each weight is the pair walk's f32 product rounded to bf16 (bulk_e4m3x2_scaled), exact
// under the scale codes the host admits. A stage's two codes are the half of the aligned word that
// holds them: a row's codes start on a two-byte boundary, since a row is a whole number of 64-column
// stages, so the pair never straddles two words. A row whose codes start on a four-byte boundary
// (a whole number of 128-column runs, as every row of the released split) takes half ks & 1 of the
// word stages 2p and 2p + 1 share; one that starts two bytes in (the intermediate split's 576-column
// down rows, every other row) the other half. Two stages, not three (BULK_STAGES_MX8).
//
// RUNS (down only) reads an A that is still in runs of `a_piece` columns: columns
// r * a_piece .. (r + 1) * a_piece of every slot sit at a_src + r * a_piece_stride, a slot's row
// a_piece wide, the remainder plane a_plane on. `a_piece` is a whole number of stages, so a stage
// never straddles two runs and each stage copies the elements the joined row holds there.
//
// PLANES 1 is the head-only form, an opt-in no served walk launches today: A is
// its bf16 head plane alone, a_plane unread, and gate_up writes only the head of its SwiGLU rows
// (out_plane unwritten). Half the MMAs and half the activation bytes, and a different sum: the
// activation keeps 8 significant bits where the two planes keep 16.
//
// TAIL takes an intermediate width that is whole 32-column halves of a stage rather than whole
// stages and CTAs (a rank's share of a 640-wide expert over four ranks is 160): gate_up's panel
// rows past `intermediate` are zero-filled and its columns there unwritten, and down's last K
// stage copies only the half the row holds, the other half's codes, scales and activations zero
// (so its products are zeros, never a stray scale's NaN). A down scale row is then
// `intermediate / 16` bytes, two-byte aligned, so its stage word is read as two halves and stored
// rather than copied. The arithmetic of every column it computes is the untailed form's.
template <bool GATE_UP, class Epi = BulkSiluSwiglu, bool MX8 = false, bool RUNS = false,
          int PLANES = 2, bool TAIL = false>
__device__ __forceinline__ void bulk_moe_body(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ a_src,
    unsigned long long a_plane, const float* __restrict__ route_weights, void* __restrict__ out,
    unsigned long long out_plane, int topk, int hidden, int intermediate, int weight_stride,
    const Epi epi = Epi(), int a_piece = 0, unsigned long long a_piece_stride = 0) {
    static_assert(!(RUNS && GATE_UP), "only the down pass reads runs");
    static_assert(PLANES == 1 || PLANES == 2, "an activation is its head or head and remainder");
    static_assert(!(TAIL && (MX8 || RUNS)), "the tail form reads NVFP4 rows whole");
    constexpr int kStages = MX8 && PLANES == 2 ? BULK_STAGES_MX8 : BULK_STAGES;
    // The words of one staged weight row: 64 E2M1 nibbles or 64 E4M3 bytes.
    constexpr int kRowWords = MX8 ? 16 : 8;
    using Stage = BulkStageOf<MX8, PLANES>;
    __shared__ __align__(16) Stage stages[kStages];
    __shared__ uint32_t lut[MX8 ? 1 : 256];
    __shared__ int s_slot[BULK_MOE_ROWS];
    if ((int)blockIdx.y >= *item_count) {
        return;
    }
    const int4 item = items[blockIdx.y];
    const int expert = item.x;
    const int first = item.y;
    const int count = item.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // K and the output width of this pass.
    const int inner = GATE_UP ? hidden : intermediate;
    const int n0 = blockIdx.x * (GATE_UP ? BULK_BN / 2 : BULK_BN);
    // A stored row's code bytes and scale bytes.
    const int packed_row = MX8 ? inner : inner >> 1;
    const int scale_row = MX8 ? inner >> 5 : inner >> 4;
    if constexpr (!MX8) {
        for (int code = tid; code < 256; code += blockDim.x) {
            lut[code] = bulk_e2m1x2_bf16((unsigned int)code);
        }
    }
    if (tid < BULK_MOE_ROWS) {
        s_slot[tid] = tid < count ? sorted[first + tid] : -1;
    }
    __syncthreads();

    // The rows this thread copies every stage.
    const int a_row = tid >> 3;
    const int a_chunk = tid & 7;
    const int a_slot = s_slot[a_row];
    const __nv_bfloat16* a_base = a_src;
    if (a_slot >= 0) {
        if constexpr (RUNS) {
            a_base = a_src + (unsigned long long)a_slot * a_piece;
        } else {
            a_base = GATE_UP ? a_src + (unsigned long long)(a_slot / topk) * hidden
                             : a_src + (unsigned long long)a_slot * intermediate;
        }
    }
    const uint32_t a_dst = (uint32_t)(a_row * BULK_BK + ((a_chunk ^ ((a_row & 1) << 2)) * 8));
    const int b_row = tid >> 1;
    const int b_half = tid & 1;
    const unsigned char* b_base;
    // TAIL: whether this thread's gate_up panel row is one of the expert's.
    [[maybe_unused]] bool b_live = true;
    if (GATE_UP) {
        const int which = b_row < BULK_BN / 2 ? 0 : 2;
        const unsigned long long row = (unsigned long long)(n0 + (b_row & (BULK_BN / 2 - 1)));
        if constexpr (TAIL) {
            b_live = row < (unsigned long long)intermediate;
        }
        b_base = (const unsigned char*)table[expert * 6 + which] +
                 row * (Epi::kGateUpRows * packed_row);
    } else {
        b_base = (const unsigned char*)table[expert * 6 + 4] +
                 (unsigned long long)(n0 + b_row) * packed_row;
    }
    const uint32_t b_dst = (uint32_t)(b_row * 8 + ((b_half ^ ((b_row >> 2) & 1)) * 4));
    // MXFP8: a thread copies chunks 2 b_half and 2 b_half + 1 of its row, each at its swizzled place.
    const int mx_swizzle = ((b_row >> 1) & 1) << 1;
    const uint32_t mx_dst0 = (uint32_t)(b_row * 16 + (((2 * b_half) ^ mx_swizzle) * 4));
    const uint32_t mx_dst1 = (uint32_t)(b_row * 16 + (((2 * b_half + 1) ^ mx_swizzle) * 4));
    // Scale rows: threads 0..127 each own one weight row's word.
    auto scale_base = [&](int row) -> const unsigned char* {
        if (GATE_UP) {
            const int which = row < BULK_BN / 2 ? 1 : 3;
            const unsigned long long at = (unsigned long long)(n0 + (row & (BULK_BN / 2 - 1)));
            return (const unsigned char*)table[expert * 6 + which] +
                   at * (Epi::kGateUpRows * scale_row);
        }
        return (const unsigned char*)table[expert * 6 + 5] +
               (unsigned long long)(n0 + row) * scale_row;
    };
    const unsigned char* sc_base = tid < BULK_BN ? scale_base(tid) : nullptr;
    // TAIL: whether this thread's scale row is one of the expert's (gate_up's panel rows).
    [[maybe_unused]] const bool sc_live =
        !TAIL || !GATE_UP || n0 + (tid & (BULK_BN / 2 - 1)) < intermediate;
    auto load = [&](int buffer, int ks) {
        Stage& st = stages[buffer];
        const __nv_bfloat16* at;
        if constexpr (RUNS) {
            const int k0 = ks * BULK_BK;
            const int run = k0 / a_piece;
            at = a_base + (unsigned long long)run * a_piece_stride + (k0 - run * a_piece) +
                 a_chunk * 8;
        } else {
            at = a_base + ks * BULK_BK + a_chunk * 8;
        }
        // TAIL: down's last stage holds only the row's first half.
        const bool a_live = a_slot >= 0 && (!TAIL || GATE_UP || ks * BULK_BK + a_chunk * 8 < inner);
        om_cp16(om_smem(&st.a[0][a_dst]), at, a_live);
        if constexpr (PLANES == 2) {
            om_cp16(om_smem(&st.a[1][a_dst]), at + a_plane, a_live);
        }
        if constexpr (MX8) {
            const unsigned char* src = b_base + ks * BULK_BK + b_half * 32;
            om_cp16(om_smem(&st.b[mx_dst0]), src, true);
            om_cp16(om_smem(&st.b[mx_dst1]), src + 16, true);
            if (sc_base != nullptr) {
                // The aligned word holding this stage's two codes.
                bulk_cp4(om_smem(&st.s[tid]),
                        (const void*)((uintptr_t)(sc_base + 2 * ks) & ~(uintptr_t)3));
            }
        } else if constexpr (TAIL) {
            const int k_half = ks * BULK_BK + b_half * 32;
            om_cp16(om_smem(&st.b[b_dst]), b_base + ks * (BULK_BK / 2) + b_half * 16,
                    b_live && (GATE_UP || k_half < inner));
            if (sc_base != nullptr) {
                if constexpr (GATE_UP) {
                    om_cp4(om_smem(&st.s[tid]), sc_base + ks * (BULK_BK / 16), sc_live);
                } else {
                    const unsigned short* half =
                        reinterpret_cast<const unsigned short*>(sc_base + ks * (BULK_BK / 16));
                    const uint32_t lo = ks * BULK_BK < inner ? half[0] : 0u;
                    const uint32_t hi = ks * BULK_BK + 32 < inner ? half[1] : 0u;
                    st.s[tid] = lo | (hi << 16);
                }
            }
        } else {
            om_cp16(om_smem(&st.b[b_dst]), b_base + ks * (BULK_BK / 2) + b_half * 16, true);
            if (sc_base != nullptr) {
                bulk_cp4(om_smem(&st.s[tid]), sc_base + ks * (BULK_BK / 16));
            }
        }
    };

    const int g = lane >> 2;
    const int t = lane & 3;
    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int ksteps = TAIL ? (inner + BULK_BK - 1) / BULK_BK : inner / BULK_BK;
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < ksteps) {
            load(s, s);
        }
        om_commit();
    }
    // Both m16 tiles' rows have the parity of g, so one swizzle serves all four row reads.
    const int a_sw = (g & 1) << 2;
    const int b_sw = ((g >> 2) & 1) << 2;
    // MXFP8: the chunk swizzle of the lane's rows (64 j + 8 warp + g share bit 1 with g), and
    // whether each row's codes start two bytes into a word.
    const int mx_sw = ((g >> 1) & 1) << 1;
    int mx_half[2] = {0, 0};
    if constexpr (MX8) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            mx_half[j] = (int)(((uintptr_t)scale_base(64 * j + 8 * warp + g) >> 1) & 1);
        }
    }
    for (int ks = 0; ks < ksteps; ++ks) {
        om_wait<kStages - 2>();
        __syncthreads();
        const int next = ks + kStages - 1;
        if (next < ksteps) {
            load(next % kStages, next);
        }
        om_commit();
        const Stage& st = stages[ks % kStages];
        uint32_t bf[2][4][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = 64 * j + 8 * warp + g;
            if constexpr (MX8) {
                // Columns 8t..8t+7 are chunk t / 2's bytes 8 (t & 1) on, columns 32+8t.. chunk
                // 2 + t / 2's; their blocks are this stage's two, the stage's half of the word.
                const uint32_t* b_row_words = &st.b[row * kRowWords];
                const uint2 lo = *reinterpret_cast<const uint2*>(
                    &b_row_words[(((t >> 1) ^ mx_sw) * 4) + (t & 1) * 2]);
                const uint2 hi = *reinterpret_cast<const uint2*>(
                    &b_row_words[(((2 + (t >> 1)) ^ mx_sw) * 4) + (t & 1) * 2]);
                const uint32_t sw = st.s[row] >> (16 * ((mx_half[j] + ks) & 1));
                const float s_lo = bulk_ue8m0(sw);
                const float s_hi = bulk_ue8m0(sw >> 8);
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const uint32_t wl = kb < 2 ? lo.x : lo.y;
                    const uint32_t wh = kb < 2 ? hi.x : hi.y;
                    bf[j][kb][0] = bulk_e4m3x2_scaled(wl >> (16 * (kb & 1)), s_lo);
                    bf[j][kb][1] = bulk_e4m3x2_scaled(wh >> (16 * (kb & 1)), s_hi);
                }
            } else {
                const uint32_t w0 = st.b[row * kRowWords + (t ^ b_sw)];
                const uint32_t w1 = st.b[row * kRowWords + ((t + 4) ^ b_sw)];
                const uint32_t sw = st.s[row];
                const uint32_t s_lo = bulk_scale_pair(sw, (unsigned int)(t >> 1));
                const uint32_t s_hi = bulk_scale_pair(sw, 2u + (unsigned int)(t >> 1));
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    bf[j][kb][0] = bulk_bf16x2_mul(lut[(w0 >> (8 * kb)) & 0xffu], s_lo);
                    bf[j][kb][1] = bulk_bf16x2_mul(lut[(w1 >> (8 * kb)) & 0xffu], s_hi);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = mt * 16 + g;
#pragma unroll
            for (int plane = 0; plane < PLANES; ++plane) {
                const __nv_bfloat16* a = st.a[plane];
                const uint4 lo0 = *reinterpret_cast<const uint4*>(&a[r0 * BULK_BK + ((t ^ a_sw) * 8)]);
                const uint4 hi0 =
                    *reinterpret_cast<const uint4*>(&a[r0 * BULK_BK + (((t + 4) ^ a_sw) * 8)]);
                const uint4 lo8 =
                    *reinterpret_cast<const uint4*>(&a[(r0 + 8) * BULK_BK + ((t ^ a_sw) * 8)]);
                const uint4 hi8 = *reinterpret_cast<const uint4*>(
                    &a[(r0 + 8) * BULK_BK + (((t + 4) ^ a_sw) * 8)]);
                const uint32_t l0[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
                const uint32_t h0[4] = {hi0.x, hi0.y, hi0.z, hi0.w};
                const uint32_t l8[4] = {lo8.x, lo8.y, lo8.z, lo8.w};
                const uint32_t h8[4] = {hi8.x, hi8.y, hi8.z, hi8.w};
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const uint32_t af[4] = {l0[kb], l8[kb], h0[kb], h8[kb]};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        ob_mma(acc[mt][j], af, bf[j][kb][0], bf[j][kb][1]);
                    }
                }
            }
        }
    }
    om_wait<0>();

    // Epilogue. Accumulator (mt, j) element 2h + e is item row mt*16 + g + 8h, panel row
    // 64j + 8w + 2t + e.
    if (GATE_UP) {
        const float g2 = scales[expert * 3 + 0];
        const float u2 = scales[expert * 3 + 1];
        __nv_bfloat16* activated = reinterpret_cast<__nv_bfloat16*>(out);
        const int column = n0 + 8 * warp + 2 * t;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = mt * 16 + g + 8 * h;
                if (r >= count) {
                    continue;
                }
                const int slot = s_slot[r];
                if (TAIL && column >= intermediate) {
                    continue;
                }
                const float a0 = epi.activate(acc[mt][0][2 * h], acc[mt][1][2 * h], g2, u2);
                const float a1 = epi.activate(acc[mt][0][2 * h + 1], acc[mt][1][2 * h + 1], g2, u2);
                __nv_bfloat162 head;
                __nv_bfloat162 rest;
                bulk_split2(a0, a1, head, rest);
                const unsigned long long at = (unsigned long long)slot * intermediate + column;
                *reinterpret_cast<__nv_bfloat162*>(&activated[at]) = head;
                if constexpr (PLANES == 2) {
                    *reinterpret_cast<__nv_bfloat162*>(&activated[out_plane + at]) = rest;
                }
            }
        }
    } else {
        const float d2 = scales[expert * 3 + 2];
        float* partials = reinterpret_cast<float*>(out);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = mt * 16 + g + 8 * h;
                if (r >= count) {
                    continue;
                }
                const int slot = s_slot[r];
                const float route =
                    route_weights[(unsigned long long)(slot / topk) * weight_stride + slot % topk];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int column = n0 + 64 * j + 8 * warp + 2 * t;
                    *reinterpret_cast<float2*>(&partials[(unsigned long long)slot * hidden + column]) =
                        make_float2(bulk_routed(acc[mt][j][2 * h], route, d2),
                                    bulk_routed(acc[mt][j][2 * h + 1], route, d2));
                }
            }
        }
    }
}

// Pass one: gate and up for 64 intermediate columns of one item, SwiGLU'd into the two bf16
// planes of activated[slot][intermediate], the remainder `activated_plane` elements on. `x` is
// bulk_split_bf16's pair of [token][hidden] planes, `x_plane` apart. Grid (intermediate / 64, max
// items), 256 threads.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true>(table, scales, sorted, items, item_count, x, x_plane, nullptr, activated,
                       activated_plane, topk, hidden, intermediate, 0);
}

// Pass one for a w13 that interleaves gate and up rows under the softcapped SwiGLU
// (Inkling-2-Small): bulk_moe_gate_up's tile, stages and MMA chain, with table entries 2 and 3 one
// row past 0 and 1 and an intermediate column two rows on (BulkSoftcapSwiglu). A cap that is not
// positive leaves its branch uncapped. bulk_moe_down is the second pass unchanged. Grid
// (intermediate / 64, max items), 256 threads.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate, float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true>(table, scales, sorted, items, item_count, x, x_plane, nullptr, activated,
                       activated_plane, topk, hidden, intermediate, 0,
                       BulkSoftcapSwiglu{gate_cap, up_cap});
}

// bulk_moe_gate_up_capped typed (BulkSoftcapSwigluTyped): the same tile, its sums and activation
// each rounded to BF16. Same arguments and grid.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_typed(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate, float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true, BulkSoftcapSwigluTyped>(table, scales, sorted, items, item_count, x,
                                                x_plane, nullptr, activated, activated_plane, topk,
                                                hidden, intermediate, 0,
                                                BulkSoftcapSwigluTyped{gate_cap, up_cap});
}

// bulk_moe_gate_up_capped_mx8 typed, as bulk_moe_gate_up_capped_typed rounds.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_mx8_typed(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate, float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true, BulkSoftcapSwigluTyped, true>(table, scales, sorted, items, item_count, x,
                                                      x_plane, nullptr, activated, activated_plane,
                                                      topk, hidden, intermediate, 0,
                                                      BulkSoftcapSwigluTyped{gate_cap, up_cap});
}

// Pass two: down for 128 output columns of one item, scaled by the routing weight into f32
// partials[slot][hidden] for token_moe_combine. Grid (hidden / 128, max items), 256 threads.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false>(table, scales, sorted, items, item_count, activated, activated_plane,
                        route_weights, partials, 0, topk, hidden, intermediate, weight_stride);
}

// bulk_moe_gate_up_capped over MXFP8 weights (Inkling-2-Small's layers 40-47): the table's codes
// are E4M3 bytes and its block scales ue8m0 codes a 32 columns, its outer scales ones. The
// stored row widths (hidden, and down's intermediate) are whole 128-column runs, so a stage
// pair's scale word stays in its row. Grid (intermediate / 64, max items), 256 threads.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_mx8(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate, float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true, BulkSoftcapSwiglu, true>(table, scales, sorted, items, item_count, x,
                                               x_plane, nullptr, activated, activated_plane, topk,
                                               hidden, intermediate, 0,
                                               BulkSoftcapSwiglu{gate_cap, up_cap});
}

// bulk_moe_down over MXFP8 weights, as bulk_moe_gate_up_capped_mx8 reads them. Grid (hidden / 128,
// max items), 256 threads.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_mx8(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, true>(table, scales, sorted, items, item_count, activated,
                                             activated_plane, route_weights, partials, 0, topk,
                                             hidden, intermediate, weight_stride);
}

// bulk_moe_down over an activation the row expert split has gathered but not joined
// (Inkling-2-Small): rank r's run holds columns r * a_piece .. (r + 1) * a_piece of every slot,
// both planes, at activated + r * a_piece_stride (bulk_moe_body's RUNS). Each stage copies the
// elements the joined row holds at its columns, so the partials are bulk_moe_down's bit for bit
// and the join's copy of the whole activation is gone. Grid (hidden / 128, max items), 256 threads.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_runs(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride,
    int a_piece, unsigned long long a_piece_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, false, true>(
        table, scales, sorted, items, item_count, activated, activated_plane, route_weights,
        partials, 0, topk, hidden, intermediate, weight_stride, BulkSiluSwiglu(), a_piece,
        a_piece_stride);
}

// bulk_moe_down_runs over MXFP8 weights, as bulk_moe_down_mx8 reads them.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_runs_mx8(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride,
    int a_piece, unsigned long long a_piece_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, true, true>(
        table, scales, sorted, items, item_count, activated, activated_plane, route_weights,
        partials, 0, topk, hidden, intermediate, weight_stride, BulkSiluSwiglu(), a_piece,
        a_piece_stride);
}

// The head-only forms of the six capped passes (bulk_moe_body's PLANES 1, an opt-in no served
// walk launches today): the same arguments, the activation's head plane alone. Each
// gate_up writes the head of its SwiGLU rows and leaves `activated_plane` unwritten; each down
// pass reads the head and leaves `activated_plane` unread.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_head(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate, float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true, BulkSoftcapSwiglu, false, false, 1>(
        table, scales, sorted, items, item_count, x, x_plane, nullptr, activated, activated_plane,
        topk, hidden, intermediate, 0, BulkSoftcapSwiglu{gate_cap, up_cap});
}

extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_mx8_head(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate, float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true, BulkSoftcapSwiglu, true, false, 1>(
        table, scales, sorted, items, item_count, x, x_plane, nullptr, activated, activated_plane,
        topk, hidden, intermediate, 0, BulkSoftcapSwiglu{gate_cap, up_cap});
}

extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_head(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, false, false, 1>(
        table, scales, sorted, items, item_count, activated, activated_plane, route_weights,
        partials, 0, topk, hidden, intermediate, weight_stride);
}

extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_mx8_head(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, true, false, 1>(
        table, scales, sorted, items, item_count, activated, activated_plane, route_weights,
        partials, 0, topk, hidden, intermediate, weight_stride);
}

extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_runs_head(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride,
    int a_piece, unsigned long long a_piece_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, false, true, 1>(
        table, scales, sorted, items, item_count, activated, activated_plane, route_weights,
        partials, 0, topk, hidden, intermediate, weight_stride, BulkSiluSwiglu(), a_piece,
        a_piece_stride);
}

extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_runs_mx8_head(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride,
    int a_piece, unsigned long long a_piece_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, true, true, 1>(
        table, scales, sorted, items, item_count, activated, activated_plane, route_weights,
        partials, 0, topk, hidden, intermediate, weight_stride, BulkSiluSwiglu(), a_piece,
        a_piece_stride);
}

// The held pair (a BF16 producer's types, doc 09 N3) over BF16 activations, whose remainder plane
// is zero, so the head-only body reads them whole: bulk_moe_gate_up's arguments under
// BulkSiluSwigluHeld, and bulk_moe_down_head's. Both are the TAIL form, so an intermediate of
// whole 32-column halves runs (a 640-wide expert's quarter); the grid's x is then rounded up
// (gate_up ceil(intermediate / 64)). down writes route * (sum * weight_scale_2) unrounded, which
// token_combine_held rounds on the read as it rounds token_expert_down_held's rows.
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_held_head(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate) {
    OPT_PDL_ENTRY();
    bulk_moe_body<true, BulkSiluSwigluHeld, false, false, 1, true>(
        table, scales, sorted, items, item_count, x, x_plane, nullptr, activated, activated_plane,
        topk, hidden, intermediate, 0);
}

extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_head_tail(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_body<false, BulkSiluSwiglu, false, false, 1, true>(
        table, scales, sorted, items, item_count, activated, activated_plane, route_weights,
        partials, 0, topk, hidden, intermediate, weight_stride);
}

// ---------------------------------------------------------------------------------------------
// The release's own expert arithmetic on the block-scaled tensor cores (doc 09 D156).
//
// The passes above read the release's quantized activation (D127) as its decoded f32 value in two
// BF16 planes. These read the quantized form itself: an NVFP4 activation row as packed E2M1
// codes, one E4M3 scale a 16 columns and the row's outer scale (epilogue_pack_nvfp4_rows), an
// MXFP8 row as E4M3 codes and one ue8m0 a 32 columns (epilogue_pack_mxfp8_rows), and multiply
// them with the weights' own codes and scales on mma.sync kind::mxf4nvf4 (m16n8k64,
// scale_vec::4X, ue4m3) and kind::mxf8f6f4 (m16n8k32, scale_vec::1X, ue8m0). Every product is
// the codes times their block scales, as the release's NVFP4 and MXFP8 GEMMs form it; the outer
// scales (the activation row's, the weight's weight_scale_2) apply to the f32 sum in the
// epilogue. Against the planes' walk the sum is the same terms in another order and the
// activation is its exact quantized value rather than that value's 16 leading bits.
//
// The tile is bulk_moe_body's with BULK_NATIVE_ROWS item rows: an item's rows by a 128-row weight panel, K in stages of 64,
// the weight stage staged exactly as there (its NVFP4 words are already the MMA's B fragments:
// lane (g, t) word t and t + 4 of row g are columns 8t..8t+7 and 32+8t..32+8t+7, and the stage's
// scale word is the four E4M3 scales of its four 16-column blocks in K order, the 4X operand).
// The activation stage holds the item rows' codes in the weight rows' layout and swizzle, so lane
// (g, t) reads its A fragments as it reads its B fragments. MXFP8 permutes K inside each 32-column
// block the same way for both operands (lane t's k 4t..4t+3 and 16+4t..16+4t+3 are the block's
// bytes 8t..8t+7), which leaves every block's dot product unchanged.
//
// Scale operands: lane (g, t) with t = 0 supplies A row g's scales, t = 1 row g + 8's (thread
// selector 0); lane (g, 0) supplies B column g's.
//
// Activation operand layout ([rows] of the pass's K, `codes` / `scales` / `outer` pointers):
//   codes   [rows][K / 2] bytes (NVFP4, the even column in the low nibble) or [rows][K] (MXFP8)
//   scales  [rows][scale_stride] bytes: NVFP4 one E4M3 a 16 columns, MXFP8 one ue8m0 a 32;
//           scale_stride is a multiple of four
//   outer   [rows] f32, each row's outer scale (NVFP4; MXFP8 has none and passes null)
// ---------------------------------------------------------------------------------------------

// The native passes' item rows (the plan's item_rows, grouped::NATIVE_ITEM_ROWS) and K stages in
// flight. An item's 64 rows share each staged weight panel; every output is still its K stages'
// MMAs in order, so the tile changes no bits.
#ifndef BULK_NATIVE_ROWS
#define BULK_NATIVE_ROWS 64
#endif
#ifndef BULK_NATIVE_STAGES
#define BULK_NATIVE_STAGES 3
#endif
#ifndef BULK_NATIVE_STAGES_MX8
#define BULK_NATIVE_STAGES_MX8 3
#endif

// The native passes' 16- and 4-byte copies with an L2 prefetch of the 256 bytes around the
// source: a stage reads 32 (NVFP4) or 64 (MXFP8) bytes of each weight and activation row, and
// the next stages read the rest of the line, so DRAM sees whole bursts.
__device__ __forceinline__ void bulk_native_cp16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
                 "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void bulk_native_cp4(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 4, %2;" ::"r"(dst), "l"(src),
                 "r"(valid ? 4 : 0));
}

// A stage holds 64 bytes of every row: 64 MXFP8 columns, or 128 NVFP4 columns (two k64 steps,
// each with its own scale word).
template <bool MX8>
struct BulkNativeStage {
    uint32_t a[BULK_NATIVE_ROWS * 16];
    uint32_t as[BULK_NATIVE_ROWS * (MX8 ? 1 : 2)];
    uint32_t b[BULK_BN * 16];
    uint32_t s[BULK_BN * (MX8 ? 1 : 2)];
};

__device__ __forceinline__ void bulk_mma_nvf4(float d[4], const uint32_t a[4], uint32_t b0,
                                              uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),
          "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

template <bool GATE_UP, class Epi = BulkSiluSwiglu, bool MX8 = false, bool NARROW = false>
__device__ __forceinline__ void bulk_moe_native_body(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales, const float* __restrict__ a_outer, int a_scale_stride,
    const float* __restrict__ route_weights, float* __restrict__ out, int topk, int hidden,
    int intermediate, int weight_stride, const Epi epi = Epi(), int column_base = 0,
    int band = 0) {
    constexpr int kStages = MX8 ? BULK_NATIVE_STAGES_MX8 : BULK_NATIVE_STAGES;
    constexpr int kRows = BULK_NATIVE_ROWS;
    constexpr int kTiles = kRows / 16;
    constexpr int kRowWords = 16;
    using Stage = BulkNativeStage<MX8>;
    __shared__ __align__(16) Stage stages[kStages];
    __shared__ int s_slot[kRows];
    __shared__ float s_outer[kRows];
    if ((int)blockIdx.y >= *item_count) {
        return;
    }
    const int4 item = items[blockIdx.y];
    const int expert = item.x;
    const int first = item.y;
    const int count = item.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int inner = GATE_UP ? hidden : intermediate;
    // The down pass's panels start at column_base: a band of `band` output columns, each slot's
    // row of them at out[slot * band]. The gate/up pass walks every column (column_base 0).
    const int n0 = column_base + blockIdx.x * (GATE_UP ? BULK_BN / 2 : BULK_BN);
    const int packed_row = MX8 ? inner : inner >> 1;
    const int scale_row = MX8 ? inner >> 5 : inner >> 4;
    if (tid < kRows) {
        const int slot = tid < count ? sorted[first + tid] : -1;
        s_slot[tid] = slot;
        const int a_index = slot < 0 ? -1 : (GATE_UP ? slot / topk : slot);
        s_outer[tid] = a_outer != nullptr && a_index >= 0 ? a_outer[a_index] : 1.0f;
    }
    __syncthreads();

    // The activation rows: a stage row is 64 code bytes, four 16-byte chunks; threads
    // 0..4 * kRows - 1 copy one chunk each. MXFP8: threads 128..128 + kRows - 1 a row's scale
    // word; NVFP4: threads 0..2 * kRows - 1 one of a row's two (one a k64 step).
    // An NVFP4 K of an odd number of k64 steps leaves its last stage's second step unread.
    const int k64_steps = inner / 64;
    constexpr int kAChunks = 4;
    const int a_row = tid / kAChunks;
    const int a_chunk = tid % kAChunks;
    const bool a_copier = tid < kRows * kAChunks;
    const int a_slot = a_copier ? s_slot[a_row] : -1;
    const int a_index = a_slot < 0 ? -1 : (GATE_UP ? a_slot / topk : a_slot);
    const uint8_t* a_row_codes =
        a_index >= 0 ? a_codes + (unsigned long long)a_index * packed_row : a_codes;
    // MXFP8 rows XOR their four chunks with 2 on rows with bit 1 set; NVFP4 rows with bits 1
    // and 2 of the row: the weight stage's swizzles.
    const uint32_t a_dst =
        MX8 ? (uint32_t)(a_row * 16 + ((a_chunk ^ (((a_row >> 1) & 1) << 1)) * 4))
            : (uint32_t)(a_row * 16 + ((a_chunk ^ ((a_row >> 1) & 3)) * 4));
    const int as_row = MX8 ? tid - 128 : tid >> 1;
    const int as_word = MX8 ? 0 : tid & 1;
    const bool as_copier = as_row >= 0 && as_row < kRows;
    const int as_slot = as_copier ? s_slot[as_row] : -1;
    const int as_index = as_slot < 0 ? -1 : (GATE_UP ? as_slot / topk : as_slot);
    const uint8_t* as_base =
        as_index >= 0 ? a_scales + (unsigned long long)as_index * a_scale_stride : a_scales;

    const int b_row = tid >> 1;
    const int b_half = tid & 1;
    const unsigned char* b_base;
    if (GATE_UP) {
        const int which = b_row < BULK_BN / 2 ? 0 : 2;
        const unsigned long long row = (unsigned long long)(n0 + (b_row & (BULK_BN / 2 - 1)));
        b_base = (const unsigned char*)table[expert * 6 + which] +
                 row * (Epi::kGateUpRows * packed_row);
    } else {
        b_base = (const unsigned char*)table[expert * 6 + 4] +
                 (unsigned long long)(n0 + b_row) * packed_row;
    }
    const int nv_swizzle = (b_row >> 1) & 3;
    const uint32_t nv_dst0 = (uint32_t)(b_row * 16 + (((2 * b_half) ^ nv_swizzle) * 4));
    const uint32_t nv_dst1 = (uint32_t)(b_row * 16 + (((2 * b_half + 1) ^ nv_swizzle) * 4));
    const int mx_swizzle = ((b_row >> 1) & 1) << 1;
    const uint32_t mx_dst0 = (uint32_t)(b_row * 16 + (((2 * b_half) ^ mx_swizzle) * 4));
    const uint32_t mx_dst1 = (uint32_t)(b_row * 16 + (((2 * b_half + 1) ^ mx_swizzle) * 4));
    auto scale_base = [&](int row) -> const unsigned char* {
        if (GATE_UP) {
            const int which = row < BULK_BN / 2 ? 1 : 3;
            const unsigned long long at = (unsigned long long)(n0 + (row & (BULK_BN / 2 - 1)));
            return (const unsigned char*)table[expert * 6 + which] +
                   at * (Epi::kGateUpRows * scale_row);
        }
        return (const unsigned char*)table[expert * 6 + 5] +
               (unsigned long long)(n0 + row) * scale_row;
    };
    // MXFP8: thread r < 128 copies row r's scale word; NVFP4: thread t row t / 2's word t % 2.
    const unsigned char* sc_base =
        MX8 ? (tid < BULK_BN ? scale_base(tid) : nullptr) : scale_base(tid >> 1) + 4 * (tid & 1);
    auto load = [&](int buffer, int ks) {
        Stage& st = stages[buffer];
        if (a_copier) {
            const bool live = MX8 || 2 * ks + (a_chunk >> 1) < k64_steps;
            bulk_native_cp16(om_smem(&st.a[a_dst]), a_row_codes + ks * 64 + a_chunk * 16,
                             a_slot >= 0 && live);
        }
        if (as_copier) {
            // NVFP4: each k64 step's four scales are one aligned word (the stride is whole
            // words). MXFP8: the aligned word holding its two (stages 2p and 2p + 1 share it).
            const uint8_t* at = MX8 ? as_base + ((2 * ks) & ~3) : as_base + 8 * ks + 4 * as_word;
            const bool live = MX8 || 2 * ks + as_word < k64_steps;
            bulk_native_cp4(om_smem(&st.as[MX8 ? as_row : 2 * as_row + as_word]), at,
                            as_slot >= 0 && live);
        }
        if constexpr (MX8) {
            const unsigned char* src = b_base + ks * BULK_BK + b_half * 32;
            bulk_native_cp16(om_smem(&st.b[mx_dst0]), src, true);
            bulk_native_cp16(om_smem(&st.b[mx_dst1]), src + 16, true);
            if (sc_base != nullptr) {
                bulk_native_cp4(om_smem(&st.s[tid]),
                         (const void*)((uintptr_t)(sc_base + 2 * ks) & ~(uintptr_t)3), true);
            }
        } else {
            const bool live = 2 * ks + b_half < k64_steps;
            const unsigned char* src = b_base + ks * 64 + b_half * 32;
            bulk_native_cp16(om_smem(&st.b[nv_dst0]), src, live);
            bulk_native_cp16(om_smem(&st.b[nv_dst1]), src + 16, live);
            bulk_native_cp4(om_smem(&st.s[tid]), sc_base + 8 * ks, 2 * ks + (tid & 1) < k64_steps);
        }
    };

    const int g = lane >> 2;
    const int t = lane & 3;
    float acc[kTiles][2][4];
#pragma unroll
    for (int i = 0; i < kTiles; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int ksteps = MX8 ? inner / BULK_BK : (k64_steps + 1) / 2;
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < ksteps) {
            load(s, s);
        }
        om_commit();
    }
    // Rows g, g + 8, 16 + g and 24 + g share bits 1 and 2 with g, so one swizzle serves every
    // A and B row a lane reads.
    const int nv_sw = (g >> 1) & 3;
    const int mx_sw = ((g >> 1) & 1) << 1;
    int mx_half[2] = {0, 0};
    if constexpr (MX8) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            mx_half[j] = (int)(((uintptr_t)scale_base(64 * j + 8 * warp + g) >> 1) & 1);
        }
    }
    // The A scale word of the lane's row (t = 0: row g, t = 1: row g + 8; the others unread).
    const int sa_row = g + 8 * (t & 1);
    for (int ks = 0; ks < ksteps; ++ks) {
        om_wait<kStages - 2>();
        __syncthreads();
        const int next = ks + kStages - 1;
        if (next < ksteps) {
            load(next % kStages, next);
        }
        om_commit();
        const Stage& st = stages[ks % kStages];
        if constexpr (MX8) {
            // Per 32-column block kb of the stage: lane t's 8 bytes 8t..8t+7 of each row.
            uint2 bw[2][2];
            uint32_t sb[2][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = 64 * j + 8 * warp + g;
                const uint32_t* words = &st.b[row * kRowWords];
                bw[j][0] = *reinterpret_cast<const uint2*>(&words[(((t >> 1) ^ mx_sw) * 4) + (t & 1) * 2]);
                bw[j][1] =
                    *reinterpret_cast<const uint2*>(&words[(((2 + (t >> 1)) ^ mx_sw) * 4) + (t & 1) * 2]);
                const uint32_t sw = st.s[row] >> (16 * ((mx_half[j] + ks) & 1));
                sb[j][0] = sw & 0xffu;
                sb[j][1] = (sw >> 8) & 0xffu;
            }
#pragma unroll
            for (int mt = 0; mt < kTiles; ++mt) {
                const int r0 = mt * 16 + g;
                const uint32_t* w0 = &st.a[r0 * kRowWords];
                const uint32_t* w8 = &st.a[(r0 + 8) * kRowWords];
                const uint32_t aw = st.as[mt * 16 + sa_row] >> (16 * (ks & 1));
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    const int chunk = (2 * kb + (t >> 1)) ^ mx_sw;
                    const uint2 lo = *reinterpret_cast<const uint2*>(&w0[chunk * 4 + (t & 1) * 2]);
                    const uint2 hi = *reinterpret_cast<const uint2*>(&w8[chunk * 4 + (t & 1) * 2]);
                    const uint32_t af[4] = {lo.x, hi.x, lo.y, hi.y};
                    const uint32_t sfa = (aw >> (8 * kb)) & 0xffu;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        om_mma_e4m3(acc[mt][j], af, bw[j][kb].x, bw[j][kb].y, sfa, sb[j][kb]);
                    }
                }
            }
        } else {
            // Each k64 step of the stage in order: lane (g, t) word t of the step's two chunks.
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                if (kb == 1 && 2 * ks + 1 >= k64_steps) {
                    break;
                }
                const int c0 = ((2 * kb) ^ nv_sw) * 4 + t;
                const int c1 = ((2 * kb + 1) ^ nv_sw) * 4 + t;
                uint32_t bf[2][2];
                uint32_t sb[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int row = 64 * j + 8 * warp + g;
                    bf[j][0] = st.b[row * kRowWords + c0];
                    bf[j][1] = st.b[row * kRowWords + c1];
                    sb[j] = st.s[2 * row + kb];
                }
#pragma unroll
                for (int mt = 0; mt < kTiles; ++mt) {
                    const int r0 = mt * 16 + g;
                    const uint32_t af[4] = {st.a[r0 * kRowWords + c0],
                                            st.a[(r0 + 8) * kRowWords + c0],
                                            st.a[r0 * kRowWords + c1],
                                            st.a[(r0 + 8) * kRowWords + c1]};
                    const uint32_t sfa = st.as[2 * (mt * 16 + sa_row) + kb];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        bulk_mma_nvf4(acc[mt][j], af, bf[j][0], bf[j][1], sfa, sb[j]);
                    }
                }
            }
        }
    }
    om_wait<0>();

    // Epilogue, as bulk_moe_body's with each sum first taken to the activation row's outer scale.
    // Accumulator (mt, j) element 2h + e is item row mt*16 + g + 8h, panel row 64j + 8w + 2t + e.
    if (GATE_UP) {
        const float g2 = scales[expert * 3 + 0];
        const float u2 = scales[expert * 3 + 1];
        const int column = n0 + 8 * warp + 2 * t;
#pragma unroll
        for (int mt = 0; mt < kTiles; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = mt * 16 + g + 8 * h;
                if (r >= count) {
                    continue;
                }
                const int slot = s_slot[r];
                const float o = s_outer[r];
                const float a0 = epi.activate(__fmul_rn(acc[mt][0][2 * h], o),
                                              __fmul_rn(acc[mt][1][2 * h], o), g2, u2);
                const float a1 = epi.activate(__fmul_rn(acc[mt][0][2 * h + 1], o),
                                              __fmul_rn(acc[mt][1][2 * h + 1], o), g2, u2);
                const unsigned long long at = (unsigned long long)slot * intermediate + column;
                if constexpr (NARROW) {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + at) =
                        __floats2bfloat162_rn(a0, a1);
                } else {
                    *reinterpret_cast<float2*>(&out[at]) = make_float2(a0, a1);
                }
            }
        }
    } else {
        const float d2 = scales[expert * 3 + 2];
#pragma unroll
        for (int mt = 0; mt < kTiles; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = mt * 16 + g + 8 * h;
                if (r >= count) {
                    continue;
                }
                const int slot = s_slot[r];
                const float o = s_outer[r];
                const float route =
                    route_weights[(unsigned long long)(slot / topk) * weight_stride + slot % topk];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int column = n0 - column_base + 64 * j + 8 * warp + 2 * t;
                    const unsigned long long at = (unsigned long long)slot * band + column;
                    const float d0 = bulk_routed(__fmul_rn(acc[mt][j][2 * h], o), route, d2);
                    const float d1 = bulk_routed(__fmul_rn(acc[mt][j][2 * h + 1], o), route, d2);
                    if constexpr (NARROW) {
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) +
                                                           at) = __floats2bfloat162_rn(d0, d1);
                    } else {
                        *reinterpret_cast<float2*>(&out[at]) = make_float2(d0, d1);
                    }
                }
            }
        }
    }
}

// The native passes Inkling-2-Small's prompt walk launches: gate/up under the softcapped SwiGLU,
// plain or typed (f32 rows into out[slot][intermediate]), and down at a routing weight per
// slot over the output columns [column_base, column_base + band) (f32 partials[slot][band]; the
// whole row is column_base 0, band hidden), over NVFP4 and over MXFP8 weights. Grids as
// bulk_moe_gate_up_capped's and bulk_moe_down's (the down grid over band / BULK_BN panels);
// 256 threads.
#define BULK_NATIVE_ARGS                                                                        \
    const unsigned long long *__restrict__ table, const float *__restrict__ scales,             \
        const int *__restrict__ sorted, const int4 *__restrict__ items,                         \
        const int *__restrict__ item_count, const uint8_t *__restrict__ a_codes,                \
        const uint8_t *__restrict__ a_scales, const float *__restrict__ a_outer,                \
        int a_scale_stride
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_typed_nvf4(
    BULK_NATIVE_ARGS, float* __restrict__ activated, int topk, int hidden, int intermediate,
    float gate_cap, float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<true, BulkSoftcapSwigluTyped, false>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        nullptr, activated, topk, hidden, intermediate, 0,
        BulkSoftcapSwigluTyped{gate_cap, up_cap});
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_typed_mxf8(
    BULK_NATIVE_ARGS, float* __restrict__ activated, int topk, int hidden, int intermediate,
    float gate_cap, float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<true, BulkSoftcapSwigluTyped, true>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        nullptr, activated, topk, hidden, intermediate, 0,
        BulkSoftcapSwigluTyped{gate_cap, up_cap});
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_nvf4(
    BULK_NATIVE_ARGS, float* __restrict__ activated, int topk, int hidden, int intermediate,
    float gate_cap, float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<true, BulkSoftcapSwiglu, false>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        nullptr, activated, topk, hidden, intermediate, 0, BulkSoftcapSwiglu{gate_cap, up_cap});
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_mxf8(
    BULK_NATIVE_ARGS, float* __restrict__ activated, int topk, int hidden, int intermediate,
    float gate_cap, float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<true, BulkSoftcapSwiglu, true>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        nullptr, activated, topk, hidden, intermediate, 0, BulkSoftcapSwiglu{gate_cap, up_cap});
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_nvf4(
    BULK_NATIVE_ARGS, const float* __restrict__ route_weights, float* __restrict__ partials,
    int topk, int hidden, int intermediate, int weight_stride, int column_base, int band) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<false, BulkSiluSwiglu, false>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        route_weights, partials, topk, hidden, intermediate, weight_stride, BulkSiluSwiglu(),
        column_base, band);
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_mxf8(
    BULK_NATIVE_ARGS, const float* __restrict__ route_weights, float* __restrict__ partials,
    int topk, int hidden, int intermediate, int weight_stride, int column_base, int band) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<false, BulkSiluSwiglu, true>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        route_weights, partials, topk, hidden, intermediate, weight_stride, BulkSiluSwiglu(),
        column_base, band);
}
// The passes with their per-slot rows as BF16 (`_narrow`), half the bytes the pass writes and
// the next reads. The typed gate/up's activation is a BF16 value already, so its narrow rows are
// the f32 rows' values; the down pass rounds each slot's row once (RN) where the f32 rows carry
// the sum to the mix, a bit change a stack takes by its profile (D160).
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_typed_nvf4_narrow(
    BULK_NATIVE_ARGS, __nv_bfloat16* __restrict__ activated, int topk, int hidden,
    int intermediate, float gate_cap, float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<true, BulkSoftcapSwigluTyped, false, true>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        nullptr, reinterpret_cast<float*>(activated), topk, hidden, intermediate, 0,
        BulkSoftcapSwigluTyped{gate_cap, up_cap});
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_gate_up_capped_typed_mxf8_narrow(
    BULK_NATIVE_ARGS, __nv_bfloat16* __restrict__ activated, int topk, int hidden,
    int intermediate, float gate_cap, float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<true, BulkSoftcapSwigluTyped, true, true>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        nullptr, reinterpret_cast<float*>(activated), topk, hidden, intermediate, 0,
        BulkSoftcapSwigluTyped{gate_cap, up_cap});
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_nvf4_narrow(
    BULK_NATIVE_ARGS, const float* __restrict__ route_weights,
    __nv_bfloat16* __restrict__ partials, int topk, int hidden, int intermediate,
    int weight_stride, int column_base, int band) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<false, BulkSiluSwiglu, false, true>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        route_weights, reinterpret_cast<float*>(partials), topk, hidden, intermediate,
        weight_stride, BulkSiluSwiglu(), column_base, band);
}
extern "C" __global__ __launch_bounds__(256, 2) void bulk_moe_down_mxf8_narrow(
    BULK_NATIVE_ARGS, const float* __restrict__ route_weights,
    __nv_bfloat16* __restrict__ partials, int topk, int hidden, int intermediate,
    int weight_stride, int column_base, int band) {
    OPT_PDL_ENTRY();
    bulk_moe_native_body<false, BulkSiluSwiglu, true, true>(
        table, scales, sorted, items, item_count, a_codes, a_scales, a_outer, a_scale_stride,
        route_weights, reinterpret_cast<float*>(partials), topk, hidden, intermediate,
        weight_stride, BulkSiluSwiglu(), column_base, band);
}
#undef BULK_NATIVE_ARGS

// K-stage pairs a bulk_moe_rows lane has in flight: 16 bytes of a packed row each (128 columns).
#define BULK_MOE_ROWS_UNROLL 4

// bulk_moe_body for a few rows - a decode step, a speculative verify - to the same bits. An output
// is the same chain of MMAs in both: its K stages of 64 columns in order, each four k16 steps of
// the head plane and then four of the remainder, with the same permuted k order, the same B
// fragments (E2M1 pairs from the same table times their E4M3 block scale in bf16) and the same
// epilogue. Only the tile differs. The 128-row panel stages 32 bytes of every weight row a K stage
// through shared memory; here a warp is two groups of 8 weight rows - for gate_up its 8
// intermediate columns of the gate and the up matrix, for down 16 output columns - read straight
// into the B fragments: lane (g, t) reads 16 bytes of row g, two K stages, a quad transpose gives
// it words t and t + 4 of each stage as the panel's layout does, and the activations come from L1.
// An item of 16 rows or fewer skips the second m16 tile. Grid (intermediate / 32, max items) for
// gate_up and (hidden / 64, max items) for down, 128 threads; both K dimensions are multiples of
// 128.
template <bool GATE_UP, class Epi = BulkSiluSwiglu>
__device__ __forceinline__ void bulk_moe_rows_body(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ a_src,
    unsigned long long a_plane, const float* __restrict__ route_weights, void* __restrict__ out,
    unsigned long long out_plane, int topk, int hidden, int intermediate, int weight_stride,
    const Epi epi = Epi()) {
    __shared__ uint32_t lut[256];
    __shared__ int s_slot[BULK_MOE_ROWS];
    if ((int)blockIdx.y >= *item_count) {
        return;
    }
    const int4 item = items[blockIdx.y];
    const int expert = item.x;
    const int first = item.y;
    const int count = item.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int inner = GATE_UP ? hidden : intermediate;
    const int n0 = GATE_UP ? blockIdx.x * 32 + 8 * warp : blockIdx.x * 64 + 16 * warp;
    const int packed_row = inner >> 1;
    const int scale_row = inner >> 4;
    for (int code = tid; code < 256; code += blockDim.x) {
        lut[code] = bulk_e2m1x2_bf16((unsigned int)code);
    }
    if (tid < BULK_MOE_ROWS) {
        s_slot[tid] = tid < count ? sorted[first + tid] : -1;
    }
    __syncthreads();
    // Weight row g of each 8-row group, and its scale row.
    const unsigned char* w_row[2];
    const unsigned char* s_row[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const unsigned long long row = GATE_UP ? (unsigned long long)(n0 + g) : (unsigned long long)(n0 + 8 * j + g);
        const int packed = GATE_UP ? (j == 0 ? 0 : 2) : 4;
        // Inkling's w13 interleaves the gate and up rows, so a column is `Epi::kGateUpRows`
        // stored rows on; Qwen's separate matrices are one.
        w_row[j] = (const unsigned char*)table[expert * 6 + packed] +
                   row * (Epi::kGateUpRows * packed_row) + 16 * t;
        s_row[j] = (const unsigned char*)table[expert * 6 + packed + 1] +
                   row * (Epi::kGateUpRows * scale_row);
    }
    // The item rows this lane's A fragments read: g, g + 8, 16 + g, 24 + g.
    const __nv_bfloat16* a_row[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int slot = s_slot[g + 8 * r];
        a_row[r] = slot < 0 ? nullptr
                            : GATE_UP ? a_src + (unsigned long long)(slot / topk) * hidden + 8 * t
                                      : a_src + (unsigned long long)slot * intermediate + 8 * t;
    }
    const int tiles = count > 16 ? 2 : 1;
    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    const int pairs = inner >> 7;
    uint4 next[BULK_MOE_ROWS_UNROLL][2];
    auto fetch = [&](int p0) {
#pragma unroll
        for (int u = 0; u < BULK_MOE_ROWS_UNROLL; ++u)
#pragma unroll
            for (int j = 0; j < 2; ++j)
                next[u][j] = p0 + u < pairs ? bulk_stream16(w_row[j] + (p0 + u) * 64) : make_uint4(0u, 0u, 0u, 0u);
    };
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    fetch(0);
    for (int p0 = 0; p0 < pairs; p0 += BULK_MOE_ROWS_UNROLL) {
        uint4 round[BULK_MOE_ROWS_UNROLL][2];
#pragma unroll
        for (int u = 0; u < BULK_MOE_ROWS_UNROLL; ++u)
#pragma unroll
            for (int j = 0; j < 2; ++j) round[u][j] = next[u][j];
        if (p0 + BULK_MOE_ROWS_UNROLL < pairs) fetch(p0 + BULK_MOE_ROWS_UNROLL);
#pragma unroll
        for (int u = 0; u < BULK_MOE_ROWS_UNROLL; ++u) {
            if (p0 + u >= pairs) break;
            uint32_t words[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) bulk_quad_transpose(round[u][j], (unsigned int)t, words[j]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int ks = 2 * (p0 + u) + half;
                uint32_t bf[2][4][2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t w0 = words[j][2 * half];
                    const uint32_t w1 = words[j][2 * half + 1];
                    const uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(s_row[j] + ks * (BULK_BK / 16)));
                    const uint32_t s_lo = bulk_scale_pair(sw, (unsigned int)(t >> 1));
                    const uint32_t s_hi = bulk_scale_pair(sw, 2u + (unsigned int)(t >> 1));
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        bf[j][kb][0] = bulk_bf16x2_mul(lut[(w0 >> (8 * kb)) & 0xffu], s_lo);
                        bf[j][kb][1] = bulk_bf16x2_mul(lut[(w1 >> (8 * kb)) & 0xffu], s_hi);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (mt >= tiles) break;
#pragma unroll
                    for (int plane = 0; plane < 2; ++plane) {
                        const unsigned long long at = plane * a_plane + ks * BULK_BK;
                        const __nv_bfloat16* r0 = a_row[2 * mt];
                        const __nv_bfloat16* r8 = a_row[2 * mt + 1];
                        const uint4 lo0 = r0 ? __ldg(reinterpret_cast<const uint4*>(r0 + at)) : zero;
                        const uint4 hi0 = r0 ? __ldg(reinterpret_cast<const uint4*>(r0 + at + 32)) : zero;
                        const uint4 lo8 = r8 ? __ldg(reinterpret_cast<const uint4*>(r8 + at)) : zero;
                        const uint4 hi8 = r8 ? __ldg(reinterpret_cast<const uint4*>(r8 + at + 32)) : zero;
                        const uint32_t l0[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
                        const uint32_t h0[4] = {hi0.x, hi0.y, hi0.z, hi0.w};
                        const uint32_t l8[4] = {lo8.x, lo8.y, lo8.z, lo8.w};
                        const uint32_t h8[4] = {hi8.x, hi8.y, hi8.z, hi8.w};
#pragma unroll
                        for (int kb = 0; kb < 4; ++kb) {
                            const uint32_t af[4] = {l0[kb], l8[kb], h0[kb], h8[kb]};
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                ob_mma(acc[mt][j], af, bf[j][kb][0], bf[j][kb][1]);
                            }
                        }
                    }
                }
            }
        }
    }
    // Epilogue, as bulk_moe_body's. Accumulator (mt, j) element 2h + e is item row
    // mt*16 + g + 8h and column 2t + e of the warp's group j.
    if (GATE_UP) {
        const float g2 = scales[expert * 3 + 0];
        const float u2 = scales[expert * 3 + 1];
        __nv_bfloat16* activated = reinterpret_cast<__nv_bfloat16*>(out);
        const int column = n0 + 2 * t;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = mt * 16 + g + 8 * h;
                if (r >= count) {
                    continue;
                }
                const int slot = s_slot[r];
                const float a0 = epi.activate(acc[mt][0][2 * h], acc[mt][1][2 * h], g2, u2);
                const float a1 =
                    epi.activate(acc[mt][0][2 * h + 1], acc[mt][1][2 * h + 1], g2, u2);
                __nv_bfloat162 head;
                __nv_bfloat162 rest;
                bulk_split2(a0, a1, head, rest);
                const unsigned long long at = (unsigned long long)slot * intermediate + column;
                *reinterpret_cast<__nv_bfloat162*>(&activated[at]) = head;
                *reinterpret_cast<__nv_bfloat162*>(&activated[out_plane + at]) = rest;
            }
        }
    } else {
        const float d2 = scales[expert * 3 + 2];
        float* partials = reinterpret_cast<float*>(out);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = mt * 16 + g + 8 * h;
                if (r >= count) {
                    continue;
                }
                const int slot = s_slot[r];
                const float route =
                    route_weights[(unsigned long long)(slot / topk) * weight_stride + slot % topk];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int column = n0 + 8 * j + 2 * t;
                    *reinterpret_cast<float2*>(&partials[(unsigned long long)slot * hidden + column]) =
                        make_float2(bulk_routed(acc[mt][j][2 * h], route, d2),
                                    bulk_routed(acc[mt][j][2 * h + 1], route, d2));
                }
            }
        }
    }
}

// bulk_moe_gate_up and bulk_moe_down for a few rows: the same arguments, bulk_moe_rows_body's grid.
extern "C" __global__ __launch_bounds__(128) void bulk_moe_rows_gate_up(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate) {
    OPT_PDL_ENTRY();
    bulk_moe_rows_body<true>(table, scales, sorted, items, item_count, x, x_plane, nullptr, activated,
                            activated_plane, topk, hidden, intermediate, 0);
}

extern "C" __global__ __launch_bounds__(128) void bulk_moe_rows_down(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, const float* __restrict__ route_weights,
    float* __restrict__ partials, int topk, int hidden, int intermediate, int weight_stride) {
    OPT_PDL_ENTRY();
    bulk_moe_rows_body<false>(table, scales, sorted, items, item_count, activated, activated_plane,
                             route_weights, partials, 0, topk, hidden, intermediate, weight_stride);
}

// bulk_moe_gate_up_capped for a few rows: Inkling-2-Small's interleaved w13 and softcapped
// SwiGLU through bulk_moe_rows_body, so a decode row is bulk_moe_gate_up_capped's row.
extern "C" __global__ __launch_bounds__(128) void bulk_moe_rows_gate_up_capped(
    const unsigned long long* __restrict__ table, const float* __restrict__ scales,
    const int* __restrict__ sorted, const int4* __restrict__ items,
    const int* __restrict__ item_count, const __nv_bfloat16* __restrict__ x,
    unsigned long long x_plane, __nv_bfloat16* __restrict__ activated,
    unsigned long long activated_plane, int topk, int hidden, int intermediate, float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    bulk_moe_rows_body<true>(table, scales, sorted, items, item_count, x, x_plane, nullptr,
                            activated, activated_plane, topk, hidden, intermediate, 0,
                            BulkSoftcapSwiglu{gate_cap, up_cap});
}

// ---------------------------------------------------------------------------------------------
// Block-scaled FP8 routed experts on the shared 128 x 128 tile (D95).
//
// Qwen's FP8 release stores each expert as an E4M3 gate, up and down matrix with one BF16
// inverse scale a 128 x 128 tile. The token path reads them one expert run at a time on CUDA
// cores; a prefill chunk runs the grouped plan's items through the shared bulk-prefill tile,
// exactly as GLM's FP8 experts do, so a prefill multiplies 128 rows x 128 columns a block on the
// tensor cores. The weight/scale pointer pairs come from the expert table
// [gate w, gate s, up w, up s, down w, down s], typed: a BF16 scale is read as a BF16 (D88).
//
// The activation stays f32. Gate and up each read an item's token rows and write its slots' rows
// (sorted[first + token], so a plan permutation follows the row it names) of their own
// [slots][intermediate] f32 buffer, `out_stride` floats a slot; the SwiGLU kernel maps them one to
// one into [slots][intermediate], and the down pass applies the routing weight -
// probabilities[(slot / topk) * topk + slot % topk] - on the way to token_moe_combine's
// [slot][hidden] partials. This is a grouped accumulation order, so it is a D67 numerics note
// against the scalar token path, not a bit-identity claim.
extern "C" __global__ __launch_bounds__(OM_THREADS) void bulk_moe_gate_up_fp8(
    const unsigned long long* __restrict__ table, const int4* __restrict__ items,
    const float* __restrict__ a, float* __restrict__ out, unsigned int cols,
    unsigned int inner, const int* __restrict__ sorted, unsigned int topk, int matrix,
    unsigned int out_stride) {
    OPT_PDL_ENTRY();
    if (matrix == 0) {
        shared_prefill_mma_body<SPM_W_FP8, true, true, __nv_bfloat16, 6, 0, false, true>(
            a, nullptr, nullptr, table, items, out, cols, inner, BULK_MOE_ROWS, inner,
            out_stride, 0ull, (unsigned long long)BULK_MOE_ROWS * out_stride, 0, 0, sorted,
            topk);
    } else {
        shared_prefill_mma_body<SPM_W_FP8, true, true, __nv_bfloat16, 6, 2, false, true>(
            a, nullptr, nullptr, table, items, out, cols, inner, BULK_MOE_ROWS, inner,
            out_stride, 0ull, (unsigned long long)BULK_MOE_ROWS * out_stride, 0, 0, sorted,
            topk);
    }
}

// gate's and up's [slots][intermediate] f32 rows -> the SwiGLU'd [slots][intermediate] f32 rows
// the down pass takes. One slot row per blockIdx.y.
extern "C" __global__ void bulk_moe_swiglu_fp8(const float* __restrict__ gate,
                                               const float* __restrict__ up,
                                               float* __restrict__ activated, int slots,
                                               int intermediate) {
    OPT_PDL_ENTRY();
    const int slot = blockIdx.y;
    if (slot >= slots) return;
    const unsigned long long row = (unsigned long long)slot * intermediate;
    for (int column = blockIdx.x * blockDim.x + threadIdx.x; column < intermediate;
         column += blockDim.x * gridDim.x) {
        activated[row + column] = bulk_silu(gate[row + column]) * up[row + column];
    }
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void bulk_moe_down_fp8(
    const unsigned long long* __restrict__ table, const int4* __restrict__ items,
    const float* __restrict__ a, const float* __restrict__ route, float* __restrict__ out,
    unsigned int cols, unsigned int inner, const int* __restrict__ sorted, unsigned int topk,
    unsigned int weight_stride) {
    OPT_PDL_ENTRY();
    shared_prefill_mma_body<SPM_W_FP8, true, true, __nv_bfloat16, 6, 4, true>(
        a, nullptr, nullptr, table, items, out, cols, inner, BULK_MOE_ROWS, inner, cols, 0ull,
        0ull, 0, 0, sorted, topk, route, weight_stride);
}

// ---------------------------------------------------------------------------------------------
// BF16 routed experts in a BF16 producer's types on the shared 128 x 128 tile (doc 12 L4, D243).
//
// Laguna stores its experts as BF16 matrices and its token route's table is the FP8 walk's
// [gate w, gate s, up w, up s, down w, down s] with zero scale words. The token passes
// (token_expert_*_bf16_held) read an expert one run of slots at a time on CUDA cores; these run
// the shared plan's items through the tile, so every row count multiplies on the tensor cores:
// a prompt chunk's slots in items of BLOCK_MOE_ROWS (the plan cuts them so, and each expert's
// weights are read once an item), and a decode or verify step's few, whose rows the tile
// computes each from its own activation alone (a lane's row does not change with the rows beside
// it).
//
// Gate and up run in one launch, grid (width / 128, 2 x slices, items): block y is matrix
// y / slices (gate, then up) and K slice y % slices. Each reads its slots' token rows as the
// tile's two BF16 planes (head and remainder, as the f32 input stands) over its slice of the
// hidden width and writes the slots' unrounded f32 partial rows to its slice's [slots][width]
// plane of its matrix, `plane` floats a plane. The slices are the layer's, fixed by its shape
// and not by the rows, so every row count sums a value the same way and a lane's rows stay its
// own; they put more blocks on a decode step's few items, which alone leave most of the GPU
// idle while the weights stream. token_swiglu_held_parts, their one reader, adds the slices in
// order, holds both sums on the read, clamps them where the release does, and rounds the
// activation as the token pass does. Down reads each slot's held
// activation row (BF16 values, so the head plane is all of it) and writes the slot's [hidden]
// row rounded to BF16 and unweighted, as token_expert_down_bf16_held writes it for the held
// combine. Each sum runs in the tile's K order, a different order from the token passes' (the
// numerics note D243 records).
extern "C" __global__ __launch_bounds__(OM_THREADS) void bulk_moe_gate_up_bf16(
    const unsigned long long* __restrict__ table, const int4* __restrict__ items,
    const float* __restrict__ a, float* __restrict__ gate, float* __restrict__ up,
    unsigned int cols, unsigned int inner, const int* __restrict__ sorted, unsigned int topk,
    unsigned int slices, unsigned long long plane) {
    OPT_PDL_ENTRY();
    const unsigned int slice = blockIdx.y % slices;
    if (blockIdx.y < slices) {
        shared_prefill_mma_body<SPM_W_BF16, true, true, float, 6, 0, false, true>(
            a, nullptr, nullptr, table, items, gate, cols, inner, BLOCK_MOE_ROWS, inner, cols,
            0ull, 0ull, 0, 0, sorted, topk, nullptr, 0, 1.0f, slice, slices, plane);
    } else {
        shared_prefill_mma_body<SPM_W_BF16, true, true, float, 6, 2, false, true>(
            a, nullptr, nullptr, table, items, up, cols, inner, BLOCK_MOE_ROWS, inner, cols,
            0ull, 0ull, 0, 0, sorted, topk, nullptr, 0, 1.0f, slice, slices, plane);
    }
}

extern "C" __global__ __launch_bounds__(OM_THREADS) void bulk_moe_down_bf16(
    const unsigned long long* __restrict__ table, const int4* __restrict__ items,
    const float* __restrict__ a, float* __restrict__ out, unsigned int cols, unsigned int inner,
    const int* __restrict__ sorted, unsigned int topk) {
    OPT_PDL_ENTRY();
    shared_prefill_mma_body<SPM_W_BF16, true, false, float, 6, 4, true, false, 0, float, float,
                            true>(a, nullptr, nullptr, table, items, out, cols, inner,
                                  BLOCK_MOE_ROWS, inner, cols, 0ull, 0ull, 0, 0, sorted, topk);
}

// The held BF16 experts' few-row form (doc 12 L5): a decode or verify step's items, each at most
// 16 x MT rows, on the shared tile's MMA chain (shared_prefill_mma_rows_walk) - the same staged
// BF16 words, the same head-then-remainder chain over the same K slice - so a slot's partial
// rows are bulk_moe_gate_up_bf16's and bulk_moe_down_bf16's bits for the same slot, and the
// grouped walk keeps one arithmetic at every row count. A warp is eight output columns of one
// item's rows, so a step's few items spread over every SM while the weights stream (the tile's
// 128 x 128 blocks leave a decode step's grid a few waves with a ragged last one). Gate and up:
// grid (width / 32, 2 x slices, items), block y as bulk_moe_gate_up_bf16's; down: grid
// (hidden / 32, 1, items). 128 threads; an item with more rows than the form holds traps, as the
// host never launches one.
struct BulkMoeRowsBf16 {
    const __nv_bfloat16 *w;
    uint32_t inner;
    __device__ __forceinline__ float operator()(uint32_t kb, uint32_t n0, unsigned char *tile,
                                                bool live) const {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t r = lane >> 2;
        const uint32_t part = lane & 3u;
        const uint4 value =
            live ? bulk_stream16(w + (unsigned long long)(n0 + r) * inner + kb * 32u + 8u * part)
                 : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(tile + r * SPM_ROWS_STRIDE + 16u * part) = value;
        return 1.0f;
    }
    // The ring's form: the same 16 bytes a lane stages, by cp.async into `slot`.
    __device__ __forceinline__ void issue(uint32_t kb, uint32_t n0, unsigned char *slot,
                                          bool live) const {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t r = lane >> 2;
        const uint32_t part = lane & 3u;
        om_cp16(om_smem(slot + r * SPM_ROWS_STRIDE + 16u * part),
                w + (unsigned long long)(n0 + r) * inner + kb * 32u + 8u * part, live);
    }
};

// The blocks a few-row warp keeps in flight (shared_prefill_mma_rows_walk's ring): a decode
// step's grid is about one and a third waves, and a warp that waits on one 512-byte block at a
// time leaves the last wave far under the memory's bandwidth.
#define SPM_ROWS_RING 4u

// One item's rows of one matrix over K slice `slice` of `slices`: kSlotIn reads each slot's own
// row (down's activation), else the slot's token row; kHeld rounds the sums to BF16 on the store
// (down's held rows). `out` takes slot rows of `cols`, slice `slice`'s plane `plane` floats on.
template <uint32_t MT, bool kLow, bool kSlotIn, bool kHeld>
__device__ __forceinline__ void bulk_moe_rows_bf16(
    const unsigned long long *__restrict__ table, int offset, const int4 *__restrict__ items,
    const float *__restrict__ a, unsigned long long a_stride, float *__restrict__ out,
    uint32_t cols, uint32_t inner, const int *__restrict__ sorted, uint32_t topk,
    uint32_t slice, uint32_t slices, unsigned long long plane) {
    __shared__ __align__(16) unsigned char tile[4][SPM_ROWS_RING * 8u * SPM_ROWS_STRIDE];
    const int4 item = items[blockIdx.z];
    if (item.z <= 0) return;
    if ((uint32_t)item.z > 16u * MT) __trap();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const int *slots = sorted + item.y;
    int slot[2 * MT];
    const float *rows[2 * MT];
#pragma unroll
    for (uint32_t r = 0; r < 2u * MT; ++r) {
        const uint32_t row = g + 8u * r;
        slot[r] = row < (uint32_t)item.z ? slots[row] : -1;
        rows[r] = slot[r] < 0 ? nullptr
                              : a + (unsigned long long)(kSlotIn ? slot[r] : slot[r] / (int)topk) *
                                        a_stride +
                                    2u * q;
    }
    const uint32_t n0 = (blockIdx.x * 4u + warp) * 8u;
    const bool live = n0 < cols;
    const uint32_t k_blocks = inner >> 5;
    BulkMoeRowsBf16 stage{
        reinterpret_cast<const __nv_bfloat16 *>(table[(unsigned long long)item.x * 6u + offset]),
        inner};
    float acc[MT][4];
    shared_prefill_mma_rows_walk<false, kLow, MT, BulkMoeRowsBf16, SPM_ROWS_RING>(
        stage, rows, slice * k_blocks / slices, (slice + 1u) * k_blocks / slices, live, n0,
        tile[warp], acc);
    if (!live) return;
#pragma unroll
    for (uint32_t r = 0; r < 2u * MT; ++r) {
        if (slot[r] < 0) continue;
        float2 v = make_float2(acc[r >> 1][2u * (r & 1u)], acc[r >> 1][2u * (r & 1u) + 1u]);
        if constexpr (kHeld) v = make_float2(spm_held(v.x), spm_held(v.y));
        *reinterpret_cast<float2 *>(out + (unsigned long long)slot[r] * cols +
                                    (unsigned long long)slice * plane + n0 + 2u * q) = v;
    }
}

#define BULK_MOE_ROWS_BF16(MT, NAME)                                                              \
    extern "C" __global__ __launch_bounds__(128) void bulk_moe_gate_up_bf16_rows##NAME(          \
        const unsigned long long *__restrict__ table, const int4 *__restrict__ items,           \
        const float *__restrict__ a, float *__restrict__ gate, float *__restrict__ up,          \
        unsigned int cols, unsigned int inner, const int *__restrict__ sorted,                  \
        unsigned int topk, unsigned int slices, unsigned long long plane) {                     \
        OPT_PDL_ENTRY();                                                                        \
        const unsigned int up_half = blockIdx.y >= slices;                                      \
        bulk_moe_rows_bf16<MT, true, false, false>(                                             \
            table, up_half ? 2 : 0, items, a, inner, up_half ? up : gate, cols, inner, sorted,  \
            topk, blockIdx.y % slices, slices, plane);                                          \
    }                                                                                           \
    extern "C" __global__ __launch_bounds__(128) void bulk_moe_down_bf16_rows##NAME(             \
        const unsigned long long *__restrict__ table, const int4 *__restrict__ items,           \
        const float *__restrict__ a, float *__restrict__ out, unsigned int cols,                \
        unsigned int inner, const int *__restrict__ sorted, unsigned int topk) {                \
        OPT_PDL_ENTRY();                                                                        \
        bulk_moe_rows_bf16<MT, false, true, true>(table, 4, items, a, inner, out, cols, inner,  \
                                                  sorted, topk, 0u, 1u, 0ull);                  \
    }

BULK_MOE_ROWS_BF16(1, 16)
BULK_MOE_ROWS_BF16(2, 32)

