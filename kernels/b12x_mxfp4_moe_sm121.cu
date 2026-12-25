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

// kernels/b12x_mxfp4_moe_sm121.cu
//
// Attribution: The "b12x" naming prefix and SM120/SM121 block-scaled MXFP8/MXFP4 micro-tile
// layout concepts originate from b12x (https://github.com/local-inference-lab/b12x, now in
// FlashInfer under flashinfer/experimental/b12x, Apache-2.0; Luke Alonso @lukealonso,
// @original-el8, and contributors) and NVIDIA Flare
// (https://github.com/NVIDIA/flare-local-inference, Apache-2.0). See the root NOTICE file.
//
// The W4A8 mixture-of-experts down-projection partial of specification 2.1/6.2: 384 routed experts
// with top-6 routing and one shared expert, whose width is 576 per rank padded to 640, FP4 E2M1
// weights with one ue8m0 scale per 32 values along the reduction dimension, against FP8 E4M3
// activations with per-32 ue8m0 scales. The activation format is decision D14 (W4A8)
// (docs/DECISIONS.md), and the three artefacts that settle it are:
//
//   * the checkpoint declares it - config.json:12-21 is quant_method "fp8", activation_scheme
//     "dynamic", weight_block_size [32, 32], scale_fmt "ue8m0", expert_dtype "fp4" - and
//     expert_dtype names the routed WEIGHT format only, since no activation tensor is stored;
//   * the reference is typed W4A8: model.py:181-183 says "Quantized weights need a quantized
//     activation, and both fp4 and fp8 weights take an fp8 one", and the fp4 branch (186-195)
//     makes the same act_quant(x, 32, "ue8m0", e8m0fnu) call as the fp8 branch (196-205);
//   * its fp4 GEMM is the FP8xFP8 path: "FP8 act x FP4 weight GEMM ... cast FP4 to FP8 via float,
//     then do FP8xFP8 GEMM. Apply activation and weight scales to the accumulator"
//     (kernel.py:486-499), with A: [M, K] FP8 and B: [N, K] FP4 (kernel.py:511-515).
//
// The spec's only word on this is the MOE_MXFP4 telemetry row's "W4A4" (spec line 1130), and that
// row is the spec's error: the spec contradicts it first at line 86, where the fused mHC kernel
// emits this block input as dynamic FP8 on a 32x32 ue8m0 grid. "MXFP4" in this filename and in the
// milestone list names the weight format. An earlier version of this file took packed E2M1
// activations and justified it with specification 6.2, which makes no activation claim at all.
//
// What it computes, exactly (D39: native arithmetic, numeric acceptance, docs/DECISIONS.md; audit F7): ONE TENSOR-PARALLEL
// RANK'S PARTIALS, in f32, into a per-(token, slot) accumulator. The released model splits one
// expert's 2304-value intermediate width across four ranks (576 values each, padded to 640 here),
// so an expert's w2 output is the f32 sum of four rank partials, and the released model rounds it
// to bf16 exactly once, after that sum (model.py:899-903: y[idx] += expert(...), with the bf16
// expert output added in ascending expert-id order into a f32 row; the rank sum is f32 at
// model.py:902). Rounding a rank partial would be a different arithmetic: it is neither more nor
// less precise than the reference, it is simply not the reference's. This kernel therefore rounds
// NOTHING. Each (token, slot, column) thread computes that rank's FP8xFP8 block sums, in f32, in
// ascending 32-value K block order, with both ue8m0 scales applied to each block's PARTIAL PRODUCT
// exactly as kernel.py:552-553 applies them to the accumulator, and ADDS the slot's rank partial
// into slot_acc[token * top_k + slot]. The native epilogue - round each expert's f32 sum to bf16,
// add the top-k bf16 values in ascending expert-id order, add the shared expert's bf16 output, round
// the MoE output to bf16 once - runs after every rank has contributed and is NOT part of this
// kernel; src/mxfp4_ref.rs::moe_combine_finalize is its definition and src/mxfp4_ref.rs is the
// host twin for both halves. The residual is not added here either: the released model adds it
// later, in f32, inside hc_post (model.py:962-966).
//
// The routing weight is deliberately NOT folded in here: the reference multiplies it into the
// SwiGLU activation before the bf16 cast that the activation quantiser reads (model.py:849-851), so
// it is part of the A operand, and folding it into this GEMM would quantise an unrouted tensor
// instead - a different arithmetic, which src/mxfp4_ref.rs pins with a mutation. This kernel is the
// down projection: the up/gate projections that produce the activation are the same MXFP4 GEMM and
// are not duplicated here.
//
// The A operand is one E4M3 byte per value, [tokens * top_k][width_padded], with per-32 ue8m0
// scales [tokens * top_k][width_padded / 32]. The per-slot rows are the consequence of the routing
// rule above. SPARK_M4_MOE_ACT_BYTES_PER_VALUE states that byte width and a static_assert pins it,
// so a packed E2M1 activation operand (half a byte per value, which is what this kernel read before
// D14) cannot come back quietly. The FP4 weight keeps the checkpoint's [out, in/32] grid, one ue8m0
// scale per output row per 32 values along K, addressed by the spark_b12x_row_scale_* helpers
// (docs/architecture/03-moe.md:118-134).
//
// The 576 -> 640 padding is real work, not a comment: the kernel MASKS the padded region of the
// activation row to exactly zero (see the index test in the inner loop), so the 64 extra MACs per
// output cannot change a result even if a caller leaves garbage in the padding. The mask is what
// makes the invariant a property of this kernel rather than a precondition on its caller; the CPU
// reference masks identically, and it still COUNTS the wasted MACs so the cost of the padding is
// visible rather than assumed away.
//
// Verification status: the native-arithmetic change (task-4, audit M2/F7) replaced the old bf16
// rank chain (a bf16 seed in, one bf16 rounding per rank launch, one bf16 output) with this f32
// per-slot accumulator, so the PREVIOUS device evidence - stage 3 of examples/m7_layer0.rs on
// 2026-10-17 was 20,480/20,480 bit-exact against the bf16 rounding of the old chain - does NOT
// carry over to this ABI and is not claimed here. This default header compiles for sm_121a under
// nvcc 13.0.3, src/m4_abi.rs pins the signature and the geometry, and src/mxfp4_ref.rs defines and
// tests the numerics on the CPU (device-vs-twin bit-exactness of the f32 partials is measured when
// the chain is re-run, N9). The router is still the host seam and the shared expert is still host
// arithmetic; no latency, no expert-parallel transport and no tensor-core path is claimed. The
// dispatch handshake that feeds this kernel is not in this file and does not poll any peer-written
// word.

#include "m4_common_sm121.cuh"

// The model geometry is an argument from kernels/instances.toml, with no default: a build that
// names no instance does not compile. Every value below is a shape the body's arithmetic walks;
// the tile width, the K groups, the thread count and the two byte ratios stay the body's own
// constants.
#if !defined(SPARK_INSTANCE_B12X_MXFP4_MOE_SM121_HIDDEN)
#error "b12x_mxfp4_moe_sm121.cu: no instance macros; the model geometry is an argument from kernels/instances.toml"
#endif

#define SPARK_MOE_HIDDEN SPARK_INSTANCE_B12X_MXFP4_MOE_SM121_HIDDEN
#define SPARK_MOE_TOP_K SPARK_INSTANCE_B12X_MXFP4_MOE_SM121_TOP_K
#define SPARK_MOE_WIDTH SPARK_INSTANCE_B12X_MXFP4_MOE_SM121_INTERMEDIATE
#define SPARK_MOE_WIDTH_PADDED SPARK_INSTANCE_B12X_MXFP4_MOE_SM121_PADDED

// ---------------------------------------------------------------------------------------
// Loader ABI (A8): the pre-padded row layout this kernel reads
// ---------------------------------------------------------------------------------------
// D14 (docs/DECISIONS.md) fixes the activation operand as FP8 E4M3 with per-32 ue8m0 scales and
// makes the PADDED width part of the kernel ABI. This kernel reads the pre-padded layout and never
// the reference's whole-expert grid: the released K = SPARK_MOE_WIDTH_PADDED = 640, not the
// 576-wide per-rank slice and not the reference's moe_inter_dim = 2304. A loader must emit, per routed (token, slot)
// row:
//   * act_fp8     [tokens * top_k][640] E4M3 bytes     (activation row stride = 640);
//   * act_scales  [tokens * top_k][20]  ue8m0 bytes    (activation scale row stride = 20);
// and per output row (expert, hidden index):
//   * w_fp4       [experts][d][320] packed E2M1 bytes  (weight row stride = 320);
//   * w_scales    [experts][d][20]  ue8m0 bytes        (weight scale row stride = 20).
// Index >= SPARK_MOE_WIDTH (576) is masked to zero on the activation side, so the 64 padded
// values cannot change a result; the kernel still ADDRESSES them, which is why the strides are a
// contract and not an optimisation. A loader that produced the reference's [out, 72] grid
// (2304 / 32) or a 576-wide [out, 18] grid (576 / 32) would misindex every row after the first.
// Producing this layout is the checkpoint loader's job, which is NOT in milestone 4; it lands with
// the milestone-5 integration that loads real weights and prefetches them.
// src/mxfp4_ref.rs::check_moe_layout is the Rust-side rejection of any other layout.

// One block per (token, 32-value d-tile): 32 output columns x 8 parallel K groups. The eight
// groups split the 20 ascending block partials the reference folds serially; the reducer re-adds
// them in ascending block order, so the split is a schedule change and not an arithmetic one.
#define SPARK_M4_MOE_TILE_D 32u
#define SPARK_M4_MOE_K_GROUPS 8u
#define SPARK_M4_MOE_THREADS (SPARK_M4_MOE_TILE_D * SPARK_M4_MOE_K_GROUPS)
// The reduction walks the padded width in whole MX blocks.
#define SPARK_M4_MOE_K_BLOCKS (SPARK_MOE_WIDTH_PADDED / SPARK_M4_QUANT_BLOCK)
// The A operand is FP8 E4M3, one byte per value (D14: W4A8 expert GEMMs). This is the pin that keeps a packed E2M1
// activation operand - half a byte per value, which is what this kernel read before D14 - from
// returning quietly: the row stride below is derived from it, and the static_asserts fail the build
// if it changes. m4_abi.rs pins the same text against a mutation, and src/mxfp4_ref.rs rejects an
// E2M1-sized operand with an assertion of its own.
#define SPARK_M4_MOE_ACT_BYTES_PER_VALUE 1u
#define SPARK_M4_MOE_ACT_BYTES_PER_ROW (SPARK_MOE_WIDTH_PADDED * SPARK_M4_MOE_ACT_BYTES_PER_VALUE)
// FP4 packs two values per byte, low nibble first. It now describes the WEIGHTS only: the weight
// still costs half a byte per value while the activation costs a whole one.
#define SPARK_M4_FP4_PER_BYTE 2u

static_assert(SPARK_MOE_WIDTH_PADDED % SPARK_M4_QUANT_BLOCK == 0u, "the padded width tiles by 32");
static_assert(SPARK_M4_MOE_K_BLOCKS >= 1u, "the padded width is at least one MX block");
static_assert(SPARK_MOE_WIDTH % SPARK_M4_QUANT_BLOCK == 0u, "the real width tiles by 32");
static_assert(SPARK_MOE_WIDTH <= SPARK_MOE_WIDTH_PADDED, "the pad cannot shrink the row");
static_assert(SPARK_MOE_HIDDEN % SPARK_M4_MOE_TILE_D == 0u, "the hidden dimension tiles evenly");
static_assert(SPARK_M4_MOE_THREADS == 256u, "the block is 32 columns x 8 parallel K groups");
static_assert(SPARK_M4_MOE_TILE_D * SPARK_M4_MOE_K_GROUPS == SPARK_M4_MOE_THREADS,
              "one thread per (column, K group)");
static_assert(SPARK_MOE_TOP_K * SPARK_M4_MOE_TILE_D <= SPARK_M4_MOE_THREADS,
              "one reducer thread per (slot, column)");
// The fp4 expert scale grid is the checkpoint's [out, in/32]: one scale per output row per 32
// values along K, which is SPARK_B12X_KTILE values per scale, so the row stride must be exactly
// width_padded / 32 or every row after the first would read the previous row's scales.
static_assert(SPARK_B12X_KTILE == SPARK_M4_QUANT_BLOCK, "an MX scale covers one 32-value block");
static_assert(SPARK_M4_MOE_K_BLOCKS * SPARK_M4_QUANT_BLOCK == SPARK_MOE_WIDTH_PADDED,
              "the expert scale row is one ue8m0 byte per padded 32-value block");
// The activation operand's format, in the build itself: one E4M3 byte per padded width value, with
// the ue8m0 scales as a separate per-32 grid. A packed E2M1 activation would halve the first of
// these and fail here.
static_assert(SPARK_M4_MOE_ACT_BYTES_PER_VALUE == 1u,
              "the A operand is one E4M3 byte per value; packed E2M1 half-bytes are D14's defect");
static_assert(SPARK_M4_MOE_ACT_BYTES_PER_ROW == SPARK_MOE_WIDTH_PADDED,
              "an activation row is one byte per padded width value, scales aside");
static_assert(SPARK_M4_MOE_ACT_BYTES_PER_VALUE * SPARK_M4_FP4_PER_BYTE == 2u,
              "an E4M3 activation costs twice the bytes of a packed E2M1 weight");

// The E2M1 value stored in the low nibble of byte (index / 2) at even indices, high nibble at odd.
__device__ __forceinline__ uint8_t spark_fp4_low_nibble(uint8_t packed) { return (uint8_t)(packed & 0x0Fu); }
__device__ __forceinline__ uint8_t spark_fp4_high_nibble(uint8_t packed) { return (uint8_t)(packed >> 4); }

__device__ __forceinline__ float spark_fp4_load(const uint8_t *row, uint32_t index) {
    const uint8_t packed = row[index / 2u];
    const uint8_t nibble = (index % 2u) == 0u ? spark_fp4_low_nibble(packed) : spark_fp4_high_nibble(packed);
    return spark_fp4_e2m1_decode(nibble);
}

extern "C" __global__ void b12x_mxfp4_moe_sm121(
    const uint8_t *__restrict__ act_fp8,        // [tokens * top_k][width_padded] E4M3, one byte per value
    const uint8_t *__restrict__ act_scales,     // [tokens * top_k][width_padded / 32] ue8m0
    const uint8_t *__restrict__ w_fp4,          // [experts][d][width_padded / 2] packed E2M1
    const uint8_t *__restrict__ w_scales,       // [experts][d][width_padded / 32] ue8m0
    const uint32_t *__restrict__ expert_ids,    // [tokens][top_k] expert index per slot
    float *__restrict__ slot_acc,               // [tokens][top_k][d] f32 IN/OUT: this rank's partials, added
    const uint32_t tokens,
    GpuTraceRing *__restrict__ trace_ring,
    const uint32_t layer_id,
    const uint64_t step_seq) {
    const uint32_t token = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t col_local = tid % SPARK_M4_MOE_TILE_D;
    const uint32_t group = tid / SPARK_M4_MOE_TILE_D;
    const uint32_t column = blockIdx.y * SPARK_M4_MOE_TILE_D + col_local;
    const uint32_t packed_width = SPARK_MOE_WIDTH_PADDED / SPARK_M4_FP4_PER_BYTE;
    const uint32_t scale_width = SPARK_MOE_WIDTH_PADDED / SPARK_M4_QUANT_BLOCK;
    const uint64_t act_row_bytes = SPARK_M4_MOE_ACT_BYTES_PER_ROW;
    const bool live = token < tokens;

    uint64_t t_enter = 0u;
    SPARK_GPU_TRACE_ENTER(trace_ring, TRACE_SCOPE_MOE_MXFP4, t_enter);

    // This K group's scaled block partials: [slot][block][column-within-tile]. A 32-value block
    // partial product is independent of every other block's, so splitting the 20 ascending blocks
    // of the K chain across the eight groups removes the per-thread serial chain without moving a
    // rounding: the reducer below still folds the 20 scaled partials in strictly ascending block
    // order, with the same two exact power-of-two multiplies and one rounded add per block.
    __shared__ float terms[SPARK_MOE_TOP_K][SPARK_M4_MOE_K_BLOCKS][SPARK_M4_MOE_TILE_D];

    if (live) {
        const uint64_t routed_row = ((uint64_t)token * SPARK_MOE_TOP_K);
        for (uint32_t slot = 0; slot < (uint32_t)SPARK_MOE_TOP_K; ++slot) {
            const uint32_t expert = expert_ids[routed_row + slot];
            // The slot's own activation row: the routing weight was multiplied into the activation
            // before this operand was quantised (model.py:849-851), so each slot reads its own E4M3
            // row and its own ue8m0 scales. Nothing here multiplies by routing, which is what makes
            // this GEMM the reference's FP8xFP8 GEMM rather than a different arithmetic.
            const uint8_t *act_row = act_fp8 + (routed_row + slot) * act_row_bytes;
            const uint8_t *act_scale_row = act_scales + (routed_row + slot) * scale_width;
            const uint8_t *w_row = w_fp4 + ((uint64_t)expert * SPARK_MOE_HIDDEN + column) * packed_width;
            const uint8_t *w_scale_row = w_scales + spark_b12x_row_scale_index(
                                                       expert * SPARK_MOE_HIDDEN + column, 0u,
                                                       SPARK_MOE_WIDTH_PADDED);
            for (uint32_t block = group; block < (uint32_t)SPARK_M4_MOE_K_BLOCKS;
                 block += (uint32_t)SPARK_M4_MOE_K_GROUPS) {
                const uint32_t base = block * SPARK_M4_QUANT_BLOCK;
                const float act_scale = spark_ue8m0_decode(act_scale_row[block]);
                const float w_scale = spark_ue8m0_decode(w_scale_row[block]);
                // The FP8xFP8 block partial over this 32-value K block, which is the reference's MMA
                // (kernel.py:550): the FP4 weight is cast to FP8 through float first
                // (kernel.py:538-540), and the two scales are applied to the PARTIAL PRODUCT rather
                // than to the operands (kernel.py:552-553).
                float partial = 0.0f;
#pragma unroll
                for (uint32_t b = 0u; b < SPARK_M4_QUANT_BLOCK / 2u; ++b) {
                    // The padded region of the activation contributes zero by construction: the
                    // mask below, not the caller, is what enforces it.
                    uint32_t index = base + 2u * b;
                    const uint8_t packed = w_row[index / 2u];
                    const float act_value = index < (uint32_t)SPARK_MOE_WIDTH
                                                ? spark_fp8_e4m3_decode(act_row[index])
                                                : 0.0f;
                    const float w0 = spark_fp4_e2m1_decode(spark_fp4_low_nibble(packed));
                    partial += act_value * w0;
                    index += 1u;
                    const float a1 = index < (uint32_t)SPARK_MOE_WIDTH
                                         ? spark_fp8_e4m3_decode(act_row[index])
                                         : 0.0f;
                    const float w1 = spark_fp4_e2m1_decode(spark_fp4_high_nibble(packed));
                    partial += a1 * w1;
                }
                // The reference's block term: both scales are powers of two, so these two multiplies
                // are exact and this is the same value the serial kernel's block term had. The
                // explicit intrinsics pin the twin's separate-rounding contract (src/mxfp4_ref.rs
                // multiplies, multiplies, then adds) independently of nvcc's -fmad default.
                terms[slot][block][col_local] =
                    __fmul_rn(__fmul_rn(partial, act_scale), w_scale);
            }
        }
    }
    __syncthreads();

    // One reducer thread per (slot, output element) folds the slot's 20 scaled block partials in
    // strictly ascending block order - the reference's only ordered arithmetic - and adds the rank
    // partial into the f32 slot accumulator, unrounded, exactly as the serial kernel did. One
    // reducer owns each (slot, column), so the accumulator is still written by exactly one thread.
    const uint32_t reducers = (uint32_t)SPARK_MOE_TOP_K * SPARK_M4_MOE_TILE_D;
    if (tid < reducers) {
        const uint32_t slot = tid / SPARK_M4_MOE_TILE_D;
        const uint32_t col = tid % SPARK_M4_MOE_TILE_D;
        const uint32_t out_column = blockIdx.y * SPARK_M4_MOE_TILE_D + col;
        if (live && out_column < (uint32_t)SPARK_MOE_HIDDEN) {
            float acc = 0.0f;
            for (uint32_t block = 0; block < (uint32_t)SPARK_M4_MOE_K_BLOCKS; ++block) {
                acc = __fadd_rn(acc, terms[slot][block][col]);
            }
            slot_acc[((uint64_t)token * SPARK_MOE_TOP_K + slot) * SPARK_MOE_HIDDEN + out_column] += acc;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        // payload_meta: one f32 per (slot, output element) of this block's tile.
        const uint32_t meta = SPARK_M4_MOE_TILE_D * SPARK_MOE_TOP_K * 4u;
        SPARK_GPU_TRACE_EXIT(trace_ring, TRACE_SCOPE_MOE_MXFP4, layer_id, meta, t_enter);
        (void)step_seq;
    }
    (void)t_enter;
}
