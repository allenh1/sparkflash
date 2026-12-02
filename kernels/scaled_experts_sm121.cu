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

// kernels/scaled_experts_sm121.cu
//
// Inkling-2-Small's routed-experts arithmetic: the two weight formats the release uses and its
// sigmoid router. The shared plan, grouped GEMM and combine kernels stay in their own images.
//
// The formats differ from DeepSeek's by what rides on a scale:
//   * layers 0-39 are NVFP4 (ModelOpt): packed E2M1 nibbles, one E4M3 multiplier a 16 columns,
//     and a per-expert scale_2 = amax / (6 * outer_scale_denominator);
//   * layers 40-47 are MXFP8: an E4M3 byte a column, one ue8m0 power of two a 32 columns, and
//     no per-expert factor.
// Because both scale factors are per row (or per block) and the product is linear, an expert's
// scale_2 is applied to that expert's output: out = scale_2 * (W x). That is what lets one GEMM
// body serve every expert instead of a kernel per amax.
//
// The decoders are copies of quant_decode_sm121.cuh under this pack's names. Including that
// header here would collide in the combined probe, which already pulls it in through
// m4_common_sm121.cuh, and m4_common is sha256-pinned by the baseline so it cannot grow a guard.
// The bodies are identical: E4M3FN (bias 7, no infinity, NaN at 0x7F/0xFF) and the sixteen-code
// E2M1 table.

#include <cstdint>

#include <cuda_runtime.h>

#include "opt_pdl_sm121.cuh"

#ifndef EXPERT_BLOCK
#define EXPERT_BLOCK 256
#endif

__device__ __forceinline__ float expert_e4m3(unsigned char bits) {
    const unsigned int b = (unsigned int)bits;
    const unsigned int sign = (b & 0x80u) << 24;
    const unsigned int exponent = (b >> 3) & 0x0Fu;
    const unsigned int mantissa = b & 0x07u;
    const float power = __uint_as_float((exponent + 120u) << 23);
    const float normal = power * (1.0f + (float)mantissa * 0.125f);
    const float subnormal = (float)mantissa * 0.001953125f;
    const float magnitude = exponent == 0u ? subnormal : normal;
    const unsigned int finite = __float_as_uint(magnitude) | sign;
    return __uint_as_float((b & 0x7Fu) == 0x7Fu ? (sign | 0x7FC00000u) : finite);
}

__device__ __forceinline__ float expert_e2m1(unsigned char nibble) {
    const unsigned int b = (unsigned int)nibble;
    const unsigned int sign = (b & 0x8u) << 28;
    const unsigned int shift = (b << 2) & 0x1Cu;
    const float magnitude = (float)((0xC8643210u >> shift) & 0xFu) * 0.5f;
    return __uint_as_float(__float_as_uint(magnitude) | sign);
}

// A ue8m0 code is the power of two 2^(code - 127), so the biased exponent is the code itself.
__device__ __forceinline__ float expert_ue8m0(unsigned char code) {
    return __uint_as_float((unsigned int)code << 23);
}

// Warp-wide sum of one value a lane, then a block-wide reduction through shared memory.
__device__ __forceinline__ float expert_row_sum(float value, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = __fadd_rn(value, __shfl_down_sync(0xFFFFFFFFu, value, offset));
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    float total = threadIdx.x < (unsigned int)warps ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            total = __fadd_rn(total, __shfl_down_sync(0xFFFFFFFFu, total, offset));
        }
    }
    return total;
}

// One NVFP4 row's dot product with x, before the expert's scale_2: every thread walks the columns
// congruent to its index in order, and the block sums the threads' partials. Both NVFP4 entries
// below call this one body, so a row's bits do not depend on which entry computed it.
__device__ __forceinline__ float expert_nvfp4_row(
    const unsigned char* __restrict__ row_codes,
    const unsigned char* __restrict__ row_scales,
    const float* __restrict__ x,
    int columns,
    float* scratch) {
    float sum = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const unsigned char byte = row_codes[column >> 1];
        const unsigned char nibble = (column & 1) ? (byte >> 4) : (byte & 0x0F);
        const float weight = expert_e2m1(nibble);
        const float block = expert_e4m3(row_scales[column >> 4]);
        sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(weight, block), x[column]));
    }
    return expert_row_sum(sum, scratch);
}

// One MXFP8 row's dot product with x, the MXFP8 entries' shared body.
__device__ __forceinline__ float expert_mxfp8_row(
    const unsigned char* __restrict__ row_codes,
    const unsigned char* __restrict__ row_scales,
    const float* __restrict__ x,
    int columns,
    int block,
    float* scratch) {
    float sum = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const float weight = expert_e4m3(row_codes[column]);
        const float scale = expert_ue8m0(row_scales[column / block]);
        sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(weight, scale), x[column]));
    }
    return expert_row_sum(sum, scratch);
}

// One expert's NVFP4 matrix-vector product: one block a row, out[row] = scale_2 * (W x).
extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_nvfp4_matvec(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    float scale_2,
    const int* __restrict__ plan) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || columns <= 0) {
        return;
    }
    // A chunk selects its own experts a (row, band slot) pair, so one launch carries every pair
    // that picked this expert: `plan` holds those pairs and blockIdx.y indexes it.
    //
    // The two offsets are not the same index and this is where they part: the *input* row of the
    // gate/up projection is the token's own row of the stream, while the *output* goes to the
    // pair's band slot. The down projection's input is that band slot instead, which is why the
    // plan carries both numbers rather than one. A decode step passes no plan, which leaves one
    // pair and the launch's own buffer - the shape this entry had before a chunk existed.
    const int entry = blockIdx.y;
    const int input_row = plan != nullptr ? plan[2 * entry] : entry;
    const int output_slot = plan != nullptr ? plan[2 * entry + 1] : entry;
    x += (uint64_t)input_row * columns;
    out += (uint64_t)output_slot * rows;
    const int packed = (columns + 1) / 2;
    const int scale_columns = (columns + 15) / 16;
    __shared__ float scratch[EXPERT_BLOCK / 32 + 1];
    const float total = expert_nvfp4_row(
        codes + (uint64_t)row * packed, scales + (uint64_t)row * scale_columns, x, columns, scratch);
    if (threadIdx.x == 0) {
        out[row] = __fmul_rn(total, scale_2);
    }
}

// The decode band's grouped walk. The row-a-block body above spends ~30 instructions a weight on
// byte loads and bit-twiddled decodes, so it is issue-bound at a third of the DRAM rate. Here one
// physical thread carries sixteen of that body's threads: logical thread t = 16 q + i (i < 16)
// of a row's 256 lives in physical lane q of a half-warp, so its columns t + 256 k form one run
// of sixteen adjacent columns a step - one 8-byte (NVFP4) or 16-byte (MXFP8) load of codes, one
// scale code, and the hardware's pair converts for the codes.
//
// The arithmetic is still expert_nvfp4_row's / expert_mxfp8_row's, term for term: logical
// thread t sums its columns in ascending k, each term __fmul_rn(__fmul_rn(weight, scale), x),
// and the row's 256 partials meet in expert_row_sum's tree. That tree is replayed exactly:
// a logical warp's 32 lanes are two physical lanes (q even: lanes 0-15, q odd: 16-31), so its
// shuffle-down offsets 16, 8, 4, 2, 1 become one exchange between the pair and then additions in
// registers in the same pairing; the eight warp sums then go through the block tree's 32-lane
// pass, whose first two levels add the +0.0 of the lanes past the eighth warp, replayed here as
// the same two additions. The codes decode to the same floats: E2M1 and E4M3 values are exact
// in f16, so cvt to f16 and then to f32 is the table's value, and the E4M3 *scale* still comes
// through expert_e4m3 (a table the block fills with it), so a NaN scale keeps its bits too.
// A row a half-warp, so a block of EXPERT_BLOCK physical threads computes 16 rows of a slot.
#define EXPERT_GROUP 16
#define EXPERT_GROUP_ROWS (EXPERT_BLOCK / EXPERT_GROUP)

// Eight E2M1 codes (one 32-bit word, low nibble first) as eight floats, exact.
__device__ __forceinline__ void expert_e2m1x8(unsigned int word, float (&out)[8]) {
    unsigned int pairs[4];
    asm("{\n\t.reg .b8 c0, c1, c2, c3;\n\t"
        "mov.b32 {c0, c1, c2, c3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, c0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, c1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, c2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, c3;\n\t}"
        : "=r"(pairs[0]), "=r"(pairs[1]), "=r"(pairs[2]), "=r"(pairs[3])
        : "r"(word));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const unsigned short lo = (unsigned short)(pairs[p] & 0xFFFFu);
        const unsigned short hi = (unsigned short)(pairs[p] >> 16);
        float a, b;
        asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
        asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
        out[2 * p] = a;
        out[2 * p + 1] = b;
    }
}

// Four E4M3 codes (one 32-bit word, low byte first) as four floats: the pair convert, exact for
// every finite code, with a code of 0x7F/0xFF given expert_e4m3's NaN bits.
__device__ __forceinline__ void expert_e4m3x4(unsigned int word, float (&out)[4]) {
    unsigned int pairs[2];
    asm("{\n\t.reg .b16 lo, hi;\n\t"
        "mov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, lo;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, hi;\n\t}"
        : "=r"(pairs[0]), "=r"(pairs[1])
        : "r"(word));
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const unsigned short lo = (unsigned short)(pairs[p] & 0xFFFFu);
        const unsigned short hi = (unsigned short)(pairs[p] >> 16);
        float a, b;
        asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
        asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
        out[2 * p] = a;
        out[2 * p + 1] = b;
    }
    // A byte whose low seven bits are all set is the format's NaN.
    const unsigned int marked = (word & 0x7F7F7F7Fu) ^ 0x7F7F7F7Fu;
    if (((marked - 0x01010101u) & ~marked & 0x80808080u) != 0u) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = expert_e4m3((unsigned char)(word >> (8 * j)));
        }
    }
}

// One row's sixteen partials of a physical lane through expert_row_sum's tree; the row's
// total lands in physical lane 0 of the half-warp (the other lanes return garbage).
__device__ __forceinline__ float expert_group_row_sum(float (&v)[EXPERT_GROUP]) {
    const int q = threadIdx.x & (EXPERT_GROUP - 1);
    // Offset 16 of the logical warp: lane l (< 16) adds lane l + 16, which is the odd partner's
    // partial i = l. The even lane keeps the sums; the odd lane's become don't-cares.
    float a[EXPERT_GROUP];
#pragma unroll
    for (int i = 0; i < EXPERT_GROUP; ++i) {
        a[i] = __fadd_rn(v[i], __shfl_down_sync(0xFFFFFFFFu, v[i], 1));
    }
    // Offsets 8, 4, 2, 1, lane l adding lane l + offset, all inside the even lane.
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int i = 0; i < offset; ++i) {
            a[i] = __fadd_rn(a[i], a[i + offset]);
        }
    }
    // a[0] of even lane q is warp q/2's sum. The block tree: lanes 0..7 hold the warp sums and
    // lanes 8..31 zero; offsets 16 and 8 add those zeros, then 4, 2, 1 pair lane l with l + offset.
    float w[8];
#pragma unroll
    for (int warp = 0; warp < 8; ++warp) {
        w[warp] = __shfl_sync(0xFFFFFFFFu, a[0], (threadIdx.x & ~(EXPERT_GROUP - 1)) + 2 * warp);
    }
#pragma unroll
    for (int warp = 0; warp < 8; ++warp) {
        w[warp] = __fadd_rn(__fadd_rn(w[warp], 0.0f), 0.0f);
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
#pragma unroll
        for (int i = 0; i < offset; ++i) {
            w[i] = __fadd_rn(w[i], w[i + offset]);
        }
    }
    (void)q;
    return w[0];
}

// An expert's first byte in a codes or scales plane: `stride` bytes apart when the caller states
// one (each expert its own aligned tensor, as an arena holds them), else `dense` bytes apart (one
// stacked [experts][rows][...] tensor, stride 0).
__device__ __forceinline__ uint64_t expert_base(int local, uint64_t stride, uint64_t dense) {
    return (uint64_t)local * (stride != 0 ? stride : dense);
}

// A decode band's NVFP4 projection with the router's choice read on the device, so no host ever
// waits for it: blockIdx.x is a group of EXPERT_GROUP_ROWS rows and blockIdx.y the band slot.
// indices[slot] is the global expert; this rank holds the contiguous run [first, first + owned)
// of them, indexed from zero, and a block whose slot names an expert outside the run exits (the
// mix gives that slot no share). Slot s reads input row s / row_slots: a token's top-k slots
// share its row of the stream (the gate/up projection, row_slots = top-k, which covers a verify's
// or a few lanes' rows in one launch), and the down projection's slots each read their own
// activation (row_slots = 1). columns is a multiple of 16 (the arm refuses any other width).
// grid (ceil(rows / EXPERT_GROUP_ROWS), slots), block EXPERT_BLOCK.
extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_nvfp4_band(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    const float* __restrict__ scale_2,
    const int* __restrict__ indices,
    int first,
    int owned,
    int row_slots,
    uint64_t code_stride,
    uint64_t scale_stride) {
    OPT_PDL_ENTRY();
    const int slot = blockIdx.y;
    const int local = indices[slot] - first;
    if (local < 0 || local >= owned || columns <= 0) {
        return;
    }
    __shared__ float e4m3[256];
    for (int code = threadIdx.x; code < 256; code += blockDim.x) {
        e4m3[code] = expert_e4m3((unsigned char)code);
    }
    __syncthreads();
    const int row = blockIdx.x * EXPERT_GROUP_ROWS + (threadIdx.x / EXPERT_GROUP);
    const int q = threadIdx.x & (EXPERT_GROUP - 1);
    const int packed = (columns + 1) / 2;
    const int scale_columns = (columns + 15) / 16;
    const int live = row < rows ? row : rows - 1;
    const unsigned char* __restrict__ row_codes =
        codes + expert_base(local, code_stride, (uint64_t)rows * packed) + (uint64_t)live * packed;
    const unsigned char* __restrict__ row_scales =
        scales + expert_base(local, scale_stride, (uint64_t)rows * scale_columns) +
        (uint64_t)live * scale_columns;
    x += (uint64_t)(slot / (row_slots > 0 ? row_slots : 1)) * columns;
    float v[EXPERT_GROUP];
#pragma unroll
    for (int i = 0; i < EXPERT_GROUP; ++i) {
        v[i] = 0.0f;
    }
#pragma unroll 2
    for (int base = EXPERT_GROUP * q; base < columns; base += EXPERT_BLOCK) {
        const uint2 word = *reinterpret_cast<const uint2*>(row_codes + (base >> 1));
        const float block = e4m3[row_scales[base >> 4]];
        const float4* __restrict__ in = reinterpret_cast<const float4*>(x + base);
        float weight[EXPERT_GROUP];
        float half_weights[8];
        expert_e2m1x8(word.x, half_weights);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            weight[j] = half_weights[j];
        }
        expert_e2m1x8(word.y, half_weights);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            weight[8 + j] = half_weights[j];
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float4 x4 = in[f];
            v[4 * f + 0] = __fadd_rn(v[4 * f + 0], __fmul_rn(__fmul_rn(weight[4 * f + 0], block), x4.x));
            v[4 * f + 1] = __fadd_rn(v[4 * f + 1], __fmul_rn(__fmul_rn(weight[4 * f + 1], block), x4.y));
            v[4 * f + 2] = __fadd_rn(v[4 * f + 2], __fmul_rn(__fmul_rn(weight[4 * f + 2], block), x4.z));
            v[4 * f + 3] = __fadd_rn(v[4 * f + 3], __fmul_rn(__fmul_rn(weight[4 * f + 3], block), x4.w));
        }
    }
    const float total = expert_group_row_sum(v);
    if (q == 0 && row < rows) {
        out[(uint64_t)slot * rows + row] = __fmul_rn(total, scale_2[local]);
    }
}

// One expert's MXFP8 matrix-vector product.
extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_mxfp8_matvec(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    int block,
    const int* __restrict__ plan) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || columns <= 0 || block <= 0) {
        return;
    }
    // The input row of a pair is not always its band slot: the gate/up projection reads the
    // token's row of the stream and writes the pair's slot, while the down projection reads the
    // slot it was activated in. Both numbers travel in the plan, in this order.
    const int entry = blockIdx.y;
    const int input_row = plan != nullptr ? plan[2 * entry] : entry;
    const int output_slot = plan != nullptr ? plan[2 * entry + 1] : entry;
    x += (uint64_t)input_row * columns;
    out += (uint64_t)output_slot * rows;
    const int scale_columns = (columns + block - 1) / block;
    __shared__ float scratch[EXPERT_BLOCK / 32 + 1];
    const float total = expert_mxfp8_row(
        codes + (uint64_t)row * columns, scales + (uint64_t)row * scale_columns, x, columns, block,
        scratch);
    if (threadIdx.x == 0) {
        out[row] = total;
    }
}

// expert_nvfp4_band for the MXFP8 layers: no per-expert factor, one ue8m0 code a block
// of `block` columns (a multiple of 16, so a run of sixteen never straddles two), and
// expert_mxfp8_row's arithmetic for every row.
extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_mxfp8_band(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    int block,
    const int* __restrict__ indices,
    int first,
    int owned,
    int row_slots,
    uint64_t code_stride,
    uint64_t scale_stride) {
    OPT_PDL_ENTRY();
    const int slot = blockIdx.y;
    const int local = indices[slot] - first;
    if (local < 0 || local >= owned || columns <= 0 || block <= 0) {
        return;
    }
    const int row = blockIdx.x * EXPERT_GROUP_ROWS + (threadIdx.x / EXPERT_GROUP);
    const int q = threadIdx.x & (EXPERT_GROUP - 1);
    const int scale_columns = (columns + block - 1) / block;
    const int live = row < rows ? row : rows - 1;
    const unsigned char* __restrict__ row_codes =
        codes + expert_base(local, code_stride, (uint64_t)rows * columns) + (uint64_t)live * columns;
    const unsigned char* __restrict__ row_scales =
        scales + expert_base(local, scale_stride, (uint64_t)rows * scale_columns) +
        (uint64_t)live * scale_columns;
    x += (uint64_t)(slot / (row_slots > 0 ? row_slots : 1)) * columns;
    float v[EXPERT_GROUP];
#pragma unroll
    for (int i = 0; i < EXPERT_GROUP; ++i) {
        v[i] = 0.0f;
    }
#pragma unroll 2
    for (int base = EXPERT_GROUP * q; base < columns; base += EXPERT_BLOCK) {
        const uint4 word = *reinterpret_cast<const uint4*>(row_codes + base);
        const float scale = expert_ue8m0(row_scales[base / block]);
        const float4* __restrict__ in = reinterpret_cast<const float4*>(x + base);
        const unsigned int words[4] = {word.x, word.y, word.z, word.w};
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            float weight[4];
            expert_e4m3x4(words[f], weight);
            const float4 x4 = in[f];
            v[4 * f + 0] = __fadd_rn(v[4 * f + 0], __fmul_rn(__fmul_rn(weight[0], scale), x4.x));
            v[4 * f + 1] = __fadd_rn(v[4 * f + 1], __fmul_rn(__fmul_rn(weight[1], scale), x4.y));
            v[4 * f + 2] = __fadd_rn(v[4 * f + 2], __fmul_rn(__fmul_rn(weight[2], scale), x4.z));
            v[4 * f + 3] = __fadd_rn(v[4 * f + 3], __fmul_rn(__fmul_rn(weight[3], scale), x4.w));
        }
    }
    const float total = expert_group_row_sum(v);
    if (q == 0 && row < rows) {
        out[(uint64_t)slot * rows + row] = total;
    }
}

// A chunk's expert projection over the (input row, output slot) pairs that chose one expert:
// the prefill twin of the band kernels above. expert_*_matvec computes a pair a block
// row, so every pair re-reads the expert's weights; here a block owns EXPERT_GROUP_ROWS rows and
// walks every pair of the expert EXPERT_PAIRS at a time, so a weight run is loaded and decoded
// once a group and its product with the scale feeds each pair's term. A (row, pair) sum is still
// the band kernels' - and so expert_*_row's - term for term and tree for tree, which keeps the
// chunked prefill's bits the row-at-a-time walk's. grid (ceil(rows / EXPERT_GROUP_ROWS)), block
// EXPERT_BLOCK; plan holds `count` pairs, [input row, output slot] each.
#ifndef EXPERT_PAIRS
#define EXPERT_PAIRS 4
#endif
#ifndef EXPERT_PAIRS_UNROLL
#define EXPERT_PAIRS_UNROLL 2
#endif
// The column steps a pair walk keeps in flight together (an unroll pragma takes a constant).
constexpr int kExpertPairsUnroll = EXPERT_PAIRS_UNROLL;

// The sixteen weight-times-scale products of one run of an NVFP4 row, expert_nvfp4_row's
// __fmul_rn(weight, block) for each.
__device__ __forceinline__ void expert_nvfp4_run(const unsigned char* __restrict__ row_codes,
                                                  const unsigned char* __restrict__ row_scales,
                                                  const float* __restrict__ e4m3, int base,
                                                  float (&scaled)[EXPERT_GROUP]) {
    const uint2 word = *reinterpret_cast<const uint2*>(row_codes + (base >> 1));
    const float block = e4m3[row_scales[base >> 4]];
    float weight[8];
    expert_e2m1x8(word.x, weight);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        scaled[j] = __fmul_rn(weight[j], block);
    }
    expert_e2m1x8(word.y, weight);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        scaled[8 + j] = __fmul_rn(weight[j], block);
    }
}

// The same sixteen products for an MXFP8 row, expert_mxfp8_row's __fmul_rn(weight, scale).
__device__ __forceinline__ void expert_mxfp8_run(const unsigned char* __restrict__ row_codes,
                                                  const unsigned char* __restrict__ row_scales,
                                                  int block, int base,
                                                  float (&scaled)[EXPERT_GROUP]) {
    const uint4 word = *reinterpret_cast<const uint4*>(row_codes + base);
    const float scale = expert_ue8m0(row_scales[base / block]);
    const unsigned int words[4] = {word.x, word.y, word.z, word.w};
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        float weight[4];
        expert_e4m3x4(words[f], weight);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            scaled[4 * f + j] = __fmul_rn(weight[j], scale);
        }
    }
}

// A step's inputs for a pair group, staged in shared memory: the 256 columns of a step for each
// pair, as sixteen runs of sixteen floats padded to twenty, so the sixteen lanes reading their
// runs with 128-bit loads land on distinct banks (a quarter-warp's runs start at banks 20 q mod
// 32: 0, 20, 8, 28, 16, 4, 24, 12). Read straight from global memory the same loads sit 64 bytes
// apart and cost eight L1 wavefronts each, which is what held the walk to a third of its rate.
#define EXPERT_STAGE_RUN 20
#define EXPERT_STAGE (EXPERT_BLOCK / EXPERT_GROUP * EXPERT_STAGE_RUN)

// The pairs a verify's item walk takes together. Its items hold one to a few slots, and four
// pairs' accumulators held the walk to two blocks an SM: the down projection's 576-column rows
// then ran at 120-160 GB/s. One pair a group reads an item's weights once a slot (from L2 after
// the first) and keeps twice the blocks resident. Every pair's sum is its own chain in either
// grouping, so the bits are the same.
#define EXPERT_ITEM_PAIRS 1

// kSlots picks how `plan` names a pair: false, interleaved (input row, output slot) entries (the
// host's grouping); true, a list of band slots, slot s reading input row s / row_slots (moe_plan's
// sorted slots, see expert_nvfp4_items). kPairs is how many pairs a group walks together.
template <bool kNvfp4, bool kSlots, int kPairs = EXPERT_PAIRS>
__device__ __forceinline__ void expert_pairs(const unsigned char* __restrict__ codes,
                                                     const unsigned char* __restrict__ scales,
                                                     const float* __restrict__ x,
                                                     float* __restrict__ out, int rows,
                                                     int columns, int block, float scale_2,
                                                     const int* __restrict__ plan, int count,
                                                     const float* __restrict__ e4m3,
                                                     int row_slots) {
    auto input_row = [&](int pair) { return kSlots ? plan[pair] / row_slots : plan[2 * pair]; };
    auto output_slot = [&](int pair) { return kSlots ? plan[pair] : plan[2 * pair + 1]; };
    // The 128-bit pieces one stage holds, and how many a thread loads.
    constexpr int kStagePieces = kPairs * EXPERT_BLOCK / 4;
    constexpr int kStageLoads = (kStagePieces + EXPERT_BLOCK - 1) / EXPERT_BLOCK;
    __shared__ __align__(16) float staged[2][kPairs * EXPERT_STAGE];
    const int row = blockIdx.x * EXPERT_GROUP_ROWS + (threadIdx.x / EXPERT_GROUP);
    const int q = threadIdx.x & (EXPERT_GROUP - 1);
    const int live = row < rows ? row : rows - 1;
    const int code_row = kNvfp4 ? (columns + 1) / 2 : columns;
    const int scale_row = kNvfp4 ? (columns + 15) / 16 : (columns + block - 1) / block;
    const unsigned char* __restrict__ row_codes = codes + (uint64_t)live * code_row;
    const unsigned char* __restrict__ row_scales = scales + (uint64_t)live * scale_row;
    const int steps = (columns + EXPERT_BLOCK - 1) / EXPERT_BLOCK;
    for (int group = 0; group < count; group += kPairs) {
        const int here = count - group < kPairs ? count - group : kPairs;
        // This thread's pieces of every stage: piece = pair * 64 + run * 4 + quarter.
        const float* source[kStageLoads];
        int offset[kStageLoads];
        int target[kStageLoads];
        bool loads[kStageLoads];
#pragma unroll
        for (int l = 0; l < kStageLoads; ++l) {
            const int piece = threadIdx.x + l * EXPERT_BLOCK;
            const int pair = piece / (EXPERT_BLOCK / 4);
            offset[l] = 4 * (piece % (EXPERT_BLOCK / 4));
            loads[l] = piece < kStagePieces && pair < here;
            source[l] = x + (uint64_t)(loads[l] ? input_row(group + pair) : 0) * columns;
            target[l] = pair * EXPERT_STAGE + (offset[l] / EXPERT_GROUP) * EXPERT_STAGE_RUN +
                        offset[l] % EXPERT_GROUP;
        }
        auto fetch = [&](int step, float4 (&value)[kStageLoads]) {
#pragma unroll
            for (int l = 0; l < kStageLoads; ++l) {
                const int column = step * EXPERT_BLOCK + offset[l];
                value[l] = loads[l] && column < columns
                               ? *reinterpret_cast<const float4*>(source[l] + column)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        };
        auto stage = [&](int buffer, const float4 (&value)[kStageLoads]) {
#pragma unroll
            for (int l = 0; l < kStageLoads; ++l) {
                if (threadIdx.x + l * EXPERT_BLOCK < kStagePieces) {
                    *reinterpret_cast<float4*>(&staged[buffer][target[l]]) = value[l];
                }
            }
        };
        float4 pending[kStageLoads];
        fetch(0, pending);
        stage(0, pending);
        __syncthreads();
        float v[kPairs][EXPERT_GROUP];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
#pragma unroll
            for (int i = 0; i < EXPERT_GROUP; ++i) {
                v[p][i] = 0.0f;
            }
        }
        for (int step = 0; step < steps; ++step) {
            const int current = step & 1;
            if (step + 1 < steps) {
                fetch(step + 1, pending);
            }
            const int base = step * EXPERT_BLOCK + EXPERT_GROUP * q;
            if (base < columns) {
                float scaled[EXPERT_GROUP];
                if (kNvfp4) {
                    expert_nvfp4_run(row_codes, row_scales, e4m3, base, scaled);
                } else {
                    expert_mxfp8_run(row_codes, row_scales, block, base, scaled);
                }
#pragma unroll
                for (int p = 0; p < kPairs; ++p) {
                    if (p < here) {
                        const float* in = &staged[current][p * EXPERT_STAGE + q * EXPERT_STAGE_RUN];
#pragma unroll
                        for (int f = 0; f < 4; ++f) {
                            const float4 x4 = *reinterpret_cast<const float4*>(in + 4 * f);
                            v[p][4 * f + 0] = __fadd_rn(v[p][4 * f + 0], __fmul_rn(scaled[4 * f + 0], x4.x));
                            v[p][4 * f + 1] = __fadd_rn(v[p][4 * f + 1], __fmul_rn(scaled[4 * f + 1], x4.y));
                            v[p][4 * f + 2] = __fadd_rn(v[p][4 * f + 2], __fmul_rn(scaled[4 * f + 2], x4.z));
                            v[p][4 * f + 3] = __fadd_rn(v[p][4 * f + 3], __fmul_rn(scaled[4 * f + 3], x4.w));
                        }
                    }
                }
            }
            if (step + 1 < steps) {
                stage(current ^ 1, pending);
            }
            __syncthreads();
        }
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const float total = expert_group_row_sum(v[p]);
            if (q == 0 && row < rows && p < here) {
                const int slot = output_slot(group + p);
                out[(uint64_t)slot * rows + row] = kNvfp4 ? __fmul_rn(total, scale_2) : total;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_nvfp4_pairs(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    float scale_2,
    const int* __restrict__ plan,
    int count) {
    OPT_PDL_ENTRY();
    if (columns <= 0 || count <= 0) {
        return;
    }
    __shared__ float e4m3[256];
    for (int code = threadIdx.x; code < 256; code += blockDim.x) {
        e4m3[code] = expert_e4m3((unsigned char)code);
    }
    __syncthreads();
    expert_pairs<true, false>(codes, scales, x, out, rows, columns, 16, scale_2, plan, count,
                                      e4m3, 1);
}

extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_mxfp8_pairs(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    int block,
    const int* __restrict__ plan,
    int count) {
    OPT_PDL_ENTRY();
    if (columns <= 0 || count <= 0 || block <= 0) {
        return;
    }
    expert_pairs<false, false>(codes, scales, x, out, rows, columns, block, 1.0f, plan,
                                       count, nullptr, 1);
}

// The pair walk over moe_plan's items, for a band of a few rows (a verify, a few fused lanes) with
// the router's choice left on the device: blockIdx.y is an item, one an expert this rank holds
// with every slot that picked it, so an expert two rows picked is read once for both rather than
// once a slot as the band reads it. Item n is (local expert, first, count, n) and its slots are
// sorted[first .. first + count); slot s reads input row s / row_slots (the token's row of the
// stream for gate/up, row_slots = top-k; the slot's own activation for down, row_slots = 1) and
// lands in out[s][rows]. A block past *item_count exits. Every output is expert_pairs'
// arithmetic, so a slot's bits are the band's and the host-grouped walk's. scale_2 is the layer's
// per-expert vector on the device.
// grid (ceil(rows / EXPERT_GROUP_ROWS), the plan's most items), block EXPERT_BLOCK.
extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_nvfp4_items(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    const float* __restrict__ scale_2,
    const int* __restrict__ sorted,
    const int* __restrict__ items,
    const int* __restrict__ item_count,
    int row_slots,
    uint64_t code_stride,
    uint64_t scale_stride) {
    OPT_PDL_ENTRY();
    const int n = blockIdx.y;
    if (columns <= 0 || row_slots <= 0 || n >= *item_count) {
        return;
    }
    const int local = items[4 * n];
    const int first = items[4 * n + 1];
    const int count = items[4 * n + 2];
    if (local < 0 || count <= 0) {
        return;
    }
    __shared__ float e4m3[256];
    for (int code = threadIdx.x; code < 256; code += blockDim.x) {
        e4m3[code] = expert_e4m3((unsigned char)code);
    }
    __syncthreads();
    const uint64_t packed = (uint64_t)(columns + 1) / 2;
    const uint64_t scale_columns = (uint64_t)(columns + 15) / 16;
    expert_pairs<true, true, EXPERT_ITEM_PAIRS>(
        codes + expert_base(local, code_stride, (uint64_t)rows * packed),
        scales + expert_base(local, scale_stride, (uint64_t)rows * scale_columns), x,
        out, rows, columns, 16, scale_2[local], sorted + first, count, e4m3, row_slots);
}

// expert_nvfp4_items for the MXFP8 layers: one ue8m0 code a block of `block` columns.
extern "C" __global__ void __launch_bounds__(EXPERT_BLOCK) expert_mxfp8_items(
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int columns,
    int block,
    const int* __restrict__ sorted,
    const int* __restrict__ items,
    const int* __restrict__ item_count,
    int row_slots,
    uint64_t code_stride,
    uint64_t scale_stride) {
    OPT_PDL_ENTRY();
    const int n = blockIdx.y;
    if (columns <= 0 || block <= 0 || row_slots <= 0 || n >= *item_count) {
        return;
    }
    const int local = items[4 * n];
    const int first = items[4 * n + 1];
    const int count = items[4 * n + 2];
    if (local < 0 || count <= 0) {
        return;
    }
    const uint64_t scale_columns = (uint64_t)(columns + block - 1) / block;
    expert_pairs<false, true, EXPERT_ITEM_PAIRS>(
        codes + expert_base(local, code_stride, (uint64_t)rows * columns),
        scales + expert_base(local, scale_stride, (uint64_t)rows * scale_columns), x,
        out, rows, columns, block, 1.0f, sorted + first, count, nullptr, row_slots);
}

// The mix's share a band slot: the router's weight for a slot this rank computed, zero for one it
// did not (its partial is another rank's, and the all-reduce after the mix brings it in). One
// thread a slot, the grid striding over the slots; the band's replacement for the host's copy of
// the shares. `local`, when not null, gets the slot's expert as this rank numbers its experts,
// -1 for another rank's: the ids the shared plan (moe_plan, MOE_PLAN_DROP) sorts.
extern "C" __global__ void __launch_bounds__(64) expert_band_shares(
    const int* __restrict__ indices,
    const float* __restrict__ shares,
    float* __restrict__ out,
    int slots,
    int first,
    int owned,
    int* __restrict__ local) {
    OPT_PDL_ENTRY();
    for (int slot = blockIdx.x * blockDim.x + threadIdx.x; slot < slots;
         slot += gridDim.x * blockDim.x) {
        const int expert = indices[slot] - first;
        const bool mine = expert >= 0 && expert < owned;
        out[slot] = mine ? shares[slot] : 0.0f;
        if (local != nullptr) {
            local[slot] = mine ? expert : -1;
        }
    }
}

// The sigmoid router: a score an expert, the learned bias on the selection, and the selected
// experts' shares. The block shares the walk: each thread scans the experts congruent to its index
// in ascending order and keeps the first best it meets, and the block then keeps the best of those,
// the lower index on a tie. That is the sequential scan's answer exactly (the first index holding
// the greatest biased score, NaN and -inf never chosen), so the schedule is still a function of the
// scores alone, and the shares are summed by one thread in slot order as before.
//
// A thread holds its experts' biased scores in registers and marks the ones already chosen in a
// mask, so a pick rescans nothing in shared memory; every thread then takes the block's best from
// the warps' bests itself, one barrier a pick (the warps' bests alternate between two buffers, so
// a pick's writes never meet the previous pick's reads). The bias is a weight and is loaded before
// the previous kernel ends.
#define EXPERT_ROUTER_THREADS 128
// The experts a thread holds: the capacity over the block, one bit of the chosen mask each.
#define EXPERT_ROUTER_HELD 32
extern "C" __global__ void __launch_bounds__(EXPERT_ROUTER_THREADS) expert_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ indices,
    float* __restrict__ weights,
    int experts,
    int top_k,
    float route_scale) {
    OPT_PDL_LAUNCH();
    const int stride = blockDim.x;
    if (experts <= 0 || top_k <= 0 || top_k > experts || top_k > 64 ||
        experts > EXPERT_ROUTER_HELD * stride) {
        return;
    }
    // One block a row: a prefill chunk routes every row of the chunk, a decode step its one row
    // (grid 1, which leaves the three offsets below at zero).
    const int row = blockIdx.x;
    logits += (uint64_t)row * experts;
    indices += (uint64_t)row * top_k;
    weights += (uint64_t)row * top_k;
    const int capacity = 4096;
    if (experts > capacity) {
        return;
    }
    __shared__ float scores[capacity];
    __shared__ float best_scores[2][EXPERT_ROUTER_THREADS / 32];
    __shared__ int best_experts[2][EXPERT_ROUTER_THREADS / 32];
    __shared__ int chosen[64];
    float ranked[EXPERT_ROUTER_HELD];
#pragma unroll
    for (int k = 0; k < EXPERT_ROUTER_HELD; ++k) {
        const int expert = threadIdx.x + k * stride;
        if (expert >= experts) {
            break;
        }
        ranked[k] = bias != nullptr ? bias[expert] : 0.0f;
    }
    OPT_PDL_WAIT();
#pragma unroll
    for (int k = 0; k < EXPERT_ROUTER_HELD; ++k) {
        const int expert = threadIdx.x + k * stride;
        if (expert >= experts) {
            break;
        }
        const float score = 1.0f / (1.0f + expf(-logits[expert]));
        scores[expert] = score;
        ranked[k] = __fadd_rn(score, ranked[k]);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (stride + 31) >> 5;
    unsigned int taken = 0;
    for (int slot = 0; slot < top_k; ++slot) {
        int best = -1;
        float best_score = -INFINITY;
#pragma unroll
        for (int k = 0; k < EXPERT_ROUTER_HELD; ++k) {
            const int expert = threadIdx.x + k * stride;
            if (expert >= experts) {
                break;
            }
            if (!((taken >> k) & 1u) && ranked[k] > best_score) {
                best_score = ranked[k];
                best = expert;
            }
        }
        // A candidate beats another on a greater score, or on an equal score at a lower index;
        // "none" is index -1 at -inf, which no real candidate loses to.
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_score = __shfl_down_sync(0xFFFFFFFFu, best_score, offset);
            const int other = __shfl_down_sync(0xFFFFFFFFu, best, offset);
            if (other >= 0 && (best < 0 || other_score > best_score ||
                               (other_score == best_score && other < best))) {
                best_score = other_score;
                best = other;
            }
        }
        const int buffer = slot & 1;
        if (lane == 0) {
            best_scores[buffer][warp] = best_score;
            best_experts[buffer][warp] = best;
        }
        __syncthreads();
        int winner = -1;
        float winner_score = -INFINITY;
        for (int index = 0; index < warps; ++index) {
            const int other = best_experts[buffer][index];
            const float other_score = best_scores[buffer][index];
            if (other >= 0 && (winner < 0 || other_score > winner_score ||
                               (other_score == winner_score && other < winner))) {
                winner_score = other_score;
                winner = other;
            }
        }
        if (winner < 0) {
            return;
        }
        if (threadIdx.x == 0) {
            chosen[slot] = winner;
        }
        if (winner % stride == (int)threadIdx.x) {
            taken |= 1u << (winner / stride);
        }
    }
    if (threadIdx.x != 0) {
        return;
    }
    // Thread 0 wrote every chosen slot and every score it reads below is behind the last barrier.
    float sum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        sum = __fadd_rn(sum, scores[chosen[slot]]);
    }
    const float denominator = __fadd_rn(sum, 1e-20f);
    for (int slot = 0; slot < top_k; ++slot) {
        indices[slot] = chosen[slot];
        weights[slot] = __fmul_rn(__fdiv_rn(scores[chosen[slot]], denominator), route_scale);
    }
}
