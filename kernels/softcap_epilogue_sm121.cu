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

// kernels/softcap_epilogue_sm121.cu
//
// The two Inkling-2-Small epilogues the shared stack does not have, and the release's expert
// activation rules (four-over-six NVFP4 and MXFP8) beside the shared MX quantisers.
//
// The routed experts' gate/up pair is the shared grouped MMA; only the activation differs.
// The released model caps the gate at tanh(g / 4) and the up projection at tanh(u / 25),
// so the epilogue is
//
//     out = tanh(gate / gate_cap) * sigmoid(gate) * tanh(up / up_cap)
//
// with gate_cap = 4 and up_cap = 25. Unlike a plain SwiGLU the gate's first factor is the
// softcap itself, not silu's g * sigmoid(g); the sigmoid is the same. A non-positive or
// non-finite cap disables the corresponding tanh, which is how the arm passes a layer that
// declares no cap.
//
// The final head reduces as usual; this image only applies the logit softcap
// tanh(logit / 30) * 30 and copies the real 200,058 entries out of the padded 201,024-row
// vocabulary, in BF16, so the sampler never sees a padded row.
//
// The activation rules are the release's `required_activation_quantization` for its experts'
// inputs (D127: activations follow the release's recipe): on an NVFP4 layer a per-row global 1536 / amax and one E4M3 scale a
// 16-element block, chosen between the /6 and /4 candidates by the smaller summed error after
// the E2M1 round trip (ties keep /6); on an MXFP8 layer one ceiled ue8m0 scale a 32-element
// block. They run as fake quantization: each row becomes the value its codes decode to, times
// the row's outer scale, so the expert walks read it unchanged. The ABI is at the kernels.
//
// ABI:
//
//   epilogue_softcapped_swiglu(gate_up, out, width, gate_cap, up_cap)
//     gate_up  [rows][2 * width] f32 in the checkpoint's w13 order: gate and up interleaved,
//              element 2c the gate of column c and 2c + 1 its up
//     out      [rows][width] f32
//
//   epilogue_logit_softcap(logits, out, rows, padded_vocab, unpadded_vocab, cap)
//     grid     (any number of column blocks, rows), block EPILOGUE_BLOCK
//     logits   [rows][padded_vocab] f32
//     out      [rows][unpadded_vocab] BF16
//
//   epilogue_logit_softcap_scores(logits, block_max, block_arg, vocab, chunk_entries, scored, cap,
//                                 inv_t, seed, pos0, id_base, row_params)
//     grid     (rows, chunks), block EPILOGUE_BLOCK
//     logits   [rows][vocab] f32, this rank's shard, capped and cut in place
//     block_max, block_arg  [rows][chunks], each chunk's best score and its shard entry
//     scored   the unpadded vocabulary; ids id_base + entry at or past it are negative infinity
//
//   epilogue_position_taus(taus, rows, position, floor_positions, alpha)
//     taus     [rows] f32, the log-scaled temperature at position + row
//
// The two seam kernels the arm's schedule needs and no shared image has. Both are exact: a
// round-to-nearest-wide conversion and an addition, so their parity is a bit comparison rather
// than a tolerance.
//
//   epilogue_kv_store(key, value, key_cache, value_cache, rows, position, width)
//     key, value        [rows][width] f32, the projected rows
//     key_cache, value_cache  [positions][width] BF16, written at position + row
//     The attention body reads BF16 cache rows because that is what the released model stores;
//     the projection that feeds it is f32, so the narrowing is its own launch and not a silent
//     argument to the attention kernel.
//
//   epilogue_residual_add(residual, delta, out, rows, width)
//     residual, delta, out  [rows][width] f32; out may alias either input
//     The two residual topologies the block-attention stream needs: the additive residual and,
//     at a block boundary, the same expression with the summary stack as the first term.
//
//   epilogue_widen_f32(src, dst, count)
//     src  BF16, dst f32; the widening is a bit insertion, so it rounds nothing
//     The attention body writes BF16 (the released cache and output precision) and the output
//     projection that follows reads f32, so this is the one conversion between them. It is the
//     inverse of what epilogue_kv_store does on the key/value path.
//
//   epilogue_expert_mix(out, partials, scales, rows, slots, width, indices, owner_experts, owners,
//                       out_stride)
//     partials  [rows][slots][width] f32, one selected expert's projection a slot
//     scales    [rows][slots] f32, the expert's share of the mix
//     out       [rows][out_stride] f32, of which each row's first width columns are written (a
//               band of a wider row: the caller offsets out to the band's first column)
//     The three expert formats differ only in where their per-expert factor comes from, so the
//     mix is one body: the arm hands it the router weight times whatever scale the format stores
//     on the expert, and the sum is the layer's MLP output. It is a plain sum of scaled rows, in
//     slot order, so the host's sequential f32 sum and this kernel agree to the last bit. A slot
//     with a zero share (another rank's expert) is skipped rather than multiplied by zero.
//     With owners > 0 (the row expert split, where one rank holds every slot's rows), each of the
//     `owners` expert-parallel ranks' mixes - the slots whose expert indices[row][slot] /
//     owner_experts names it - is that sum, and they are folded in ascending rank order from 0.0:
//     an expert-parallel rank's local mix and its exchange's sum, term for term.
//
//   epilogue_expert_mix_wire(out, ...) is the same mix with out [rows][width] bf16: each sum
//     rounded once (RN), the bits token_narrow_bf16 makes of the f32 row.
//   epilogue_expert_mix_wire_narrow(out, partials, ...) is that mix over bf16 partials.
//
//   epilogue_join_pieces(dst, src, rows, piece, world)
//     src  [world][rows][piece] 16-byte words, dst [rows][world * piece]
//     The ranks' gathered runs of a row side by side, so a row each rank computed a run of
//     reads as one row. A copy: it rounds nothing.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "opt_pdl_sm121.cuh"

#include "m4_common_sm121.cuh"
// softcap_tanh, softcap_sigmoid and the softcapped SwiGLU expression, shared with the grouped
// MMA's gate_up epilogue (bulk_moe_gate_up_capped).
#include "softcap_swiglu_sm121.cuh"
// opt_sample_gumbel, the rows head's noise, shared so a capped head draws the same.
#include "opt_sample_sm121.cuh"

#define EPILOGUE_BLOCK 256

extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_softcapped_swiglu(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int width,
    float gate_cap,
    float up_cap) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    const int column = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x;
    if (column >= width) {
        return;
    }
    const float* source = gate_up + (uint64_t)row * 2 * width;
    out[(uint64_t)row * width + column] =
        softcapped_swiglu_value(source[2 * column], source[2 * column + 1], gate_cap, up_cap);
}

// The final softcap and the unpadded slice in one pass: grid (column blocks, rows), a block
// striding over its row's entries gridDim.x blocks apart. Each entry is its own value, so the
// grid changes only which thread writes it.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_logit_softcap(
    const float* __restrict__ logits,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int padded_vocab,
    int unpadded_vocab,
    float cap) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= rows || unpadded_vocab > padded_vocab) {
        return;
    }
    const float* source = logits + (uint64_t)row * padded_vocab;
    __nv_bfloat16* target = out + (uint64_t)row * unpadded_vocab;
    for (int entry = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x; entry < unpadded_vocab;
         entry += gridDim.x * EPILOGUE_BLOCK) {
        const float value = source[entry];
        target[entry] = __float2bfloat16_rn(cap > 0.0f ? cap * softcap_tanh(value / cap) : value);
    }
}

// The stated head's finish on the rows head's own buffers: every logit of a chunk capped in place
// (tanh(v / c) * c, so the host paths that read the raw logits see the model's values), the ids at
// or past the unpadded vocabulary set to negative infinity, and the chunk's best score recomputed
// over the capped values. A block a (row, chunk): grid (rows, chunks), block EPILOGUE_BLOCK. The
// score and its noise are the rows head's (opt_rows_lm_head): the logit for a greedy row, or
// fmaf(logit, inv_t, G(seed, position, id_base + entry)) for a sampled one, ties to the lowest
// entry; row_params, when given, holds each row's {inv_t bits, position, seed low, seed high}.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_logit_softcap_scores(
    float* __restrict__ logits,
    float* __restrict__ block_max,
    uint32_t* __restrict__ block_arg,
    uint32_t vocab,
    uint32_t chunk_entries,
    uint32_t scored,
    float cap,
    float inv_t,
    uint64_t seed,
    uint32_t pos0,
    uint32_t id_base,
    const uint32_t* __restrict__ row_params) {
    OPT_PDL_ENTRY();
    __shared__ float s_best[EPILOGUE_BLOCK / 32];
    __shared__ uint32_t s_index[EPILOGUE_BLOCK / 32];
    const uint32_t row = blockIdx.x;
    const uint32_t chunk = blockIdx.y;
    float row_inv_t = inv_t;
    uint32_t position = pos0 + row;
    uint64_t row_seed = seed;
    if (row_params != nullptr) {
        const uint32_t* p = row_params + 4u * row;
        row_inv_t = __uint_as_float(p[0]);
        position = p[1];
        row_seed = (uint64_t)p[2] | ((uint64_t)p[3] << 32);
    }
    float* source = logits + (uint64_t)row * vocab;
    const uint32_t begin = chunk * chunk_entries;
    const uint32_t end = min(begin + chunk_entries, vocab);
    float best = -3.402823466e38f;
    uint32_t best_index = 0xffffffffu;
    for (uint32_t entry = begin + threadIdx.x; entry < end; entry += EPILOGUE_BLOCK) {
        const float raw = source[entry];
        const float value = id_base + entry >= scored
            ? -INFINITY
            : (cap > 0.0f ? cap * softcap_tanh(raw / cap) : raw);
        source[entry] = value;
        const float score = row_inv_t == 0.0f
            ? value
            : fmaf(value, row_inv_t, opt_sample_gumbel(row_seed, position, id_base + entry));
        // Entries rise along a thread, so the strict comparison keeps the lowest on a tie.
        if (best_index == 0xffffffffu || score > best) {
            best = score;
            best_index = entry;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, best, offset);
        const uint32_t other_index = __shfl_xor_sync(0xffffffffu, best_index, offset);
        if (other_index != 0xffffffffu &&
            (best_index == 0xffffffffu || other > best ||
             (other == best && other_index < best_index))) {
            best = other;
            best_index = other_index;
        }
    }
    if (lane == 0u) {
        s_best[warp] = best;
        s_index[warp] = best_index;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t k = 1; k < EPILOGUE_BLOCK / 32; ++k) {
            const uint32_t other_index = s_index[k];
            if (other_index != 0xffffffffu &&
                (best_index == 0xffffffffu || s_best[k] > best ||
                 (s_best[k] == best && other_index < best_index))) {
                best = s_best[k];
                best_index = other_index;
            }
        }
        if (best_index == 0xffffffffu) {
            // An empty chunk (past the shard's last entry) never wins the fold.
            best = -INFINITY;
            best_index = begin;
        }
        block_max[(uint64_t)row * gridDim.y + chunk] = best;
        block_arg[(uint64_t)row * gridDim.y + chunk] = best_index;
    }
}

// The log-scaled attention temperature of each of a pass's rows: row r sits at position + r and
// takes tau = 1 + alpha * ln(max((position + r + 1) / floor, 1)), the host body's expression
// (crate forward/relative.rs), so a full layer's taus follow the pass's own positions.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_position_taus(
    float* __restrict__ taus,
    int rows,
    int position,
    float floor_positions,
    float alpha) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float ratio = fmaxf(__fdiv_rn((float)(position + row + 1), floor_positions), 1.0f);
    taus[row] = __fadd_rn(1.0f, __fmul_rn(alpha, logf(ratio)));
}


// The f32 projections become the BF16 cache rows the attention body reads.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_kv_store(
    const float* __restrict__ key,
    const float* __restrict__ value,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    int rows,
    int position,
    int width,
    int cache_rows) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= rows || width <= 0) {
        return;
    }
    // A sliding layer's cache is a ring, so a chunk that crosses the wrap writes its rows at the
    // wrapped slot rather than past the end. A full layer passes 0 and addresses absolutely.
    const int slot = cache_rows > 0 ? (position + row) % cache_rows : position + row;
    const uint64_t destination = (uint64_t)slot * width;
    const uint64_t source = (uint64_t)row * width;
    for (int column = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x; column < width;
         column += gridDim.x * EPILOGUE_BLOCK) {
        key_cache[destination + column] = __float2bfloat16_rn(key[source + column]);
        value_cache[destination + column] = __float2bfloat16_rn(value[source + column]);
    }
}

// out = residual + delta, elementwise. out may alias residual (the stream is updated in place).
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_residual_add(
    const float* __restrict__ residual,
    const float* __restrict__ delta,
    float* __restrict__ out,
    int rows,
    int width) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= rows || width <= 0) {
        return;
    }
    const uint64_t offset = (uint64_t)row * width;
    for (int column = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x; column < width;
         column += gridDim.x * EPILOGUE_BLOCK) {
        out[offset + column] =
            __fadd_rn(residual[offset + column], delta[offset + column]);
    }
}

// epilogue_residual_add with the sum held to BF16 on its store: a BF16 stream's FFN leave
// (modeling_inkling2.py 792, 855), which a separate rounding pass gave before, bit for bit.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_residual_add_held(
    const float* __restrict__ residual,
    const float* __restrict__ delta,
    float* __restrict__ out,
    int rows,
    int width) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    if (row >= rows || width <= 0) {
        return;
    }
    const uint64_t offset = (uint64_t)row * width;
    for (int column = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x; column < width;
         column += gridDim.x * EPILOGUE_BLOCK) {
        out[offset + column] = __bfloat162float(
            __float2bfloat16_rn(__fadd_rn(residual[offset + column], delta[offset + column])));
    }
}

// Append every row's stream to that row's block-summary stack: a chunk's rows each own a stack,
// and the boundary layer's pre-attention stream is the new entry of it.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_summary_push(
    const float* __restrict__ x,
    float* __restrict__ summaries,
    int hidden,
    int blocks,
    int block_stride) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.y;
    if (hidden <= 0) {
        return;
    }
    float* target = summaries + (uint64_t)row * block_stride + (uint64_t)blocks * hidden;
    const float* source = x + (uint64_t)row * hidden;
    for (int index = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x; index < hidden;
         index += gridDim.x * EPILOGUE_BLOCK) {
        target[index] = source[index];
    }
}

// BF16 -> f32: exact, a bit insertion.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_widen_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int count) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x; index < count;
         index += gridDim.x * EPILOGUE_BLOCK) {
        dst[index] = __bfloat162float(src[index]);
    }
}

// The routed experts' mix: out = sum over the selected slots of scales[slot] * partials[slot].
template <typename Out, typename In = float>
__device__ __forceinline__ void epilogue_expert_mix_body(
    Out* __restrict__ out,
    const In* __restrict__ partials,
    const float* __restrict__ scales,
    int rows,
    int slots,
    int width,
    const int* __restrict__ indices,
    int owner_experts,
    int owners,
    int out_stride) {
    const int row = blockIdx.y;
    if (row >= rows || slots <= 0 || width <= 0) {
        return;
    }
    const In* band = partials + (uint64_t)row * slots * width;
    const float* shares = scales + (uint64_t)row * slots;
    const int* picks = indices != nullptr ? indices + (uint64_t)row * slots : nullptr;
    const bool grouped = owners > 0 && owner_experts > 0 && picks != nullptr;
    Out* target = out + (uint64_t)row * out_stride;
    for (int column = blockIdx.x * EPILOGUE_BLOCK + threadIdx.x; column < width;
         column += gridDim.x * EPILOGUE_BLOCK) {
        float total = 0.0f;
        for (int owner = 0; owner < (grouped ? owners : 1); ++owner) {
            float value = 0.0f;
            for (int slot = 0; slot < slots; ++slot) {
                // A zero share is a slot another rank computed, whose partial here is whatever
                // the buffer last held: skipping it is the sum with that term's +-0 for any
                // finite stale value, and keeps a stale non-finite one out of the row.
                const float share = shares[slot];
                if (share != 0.0f && (!grouped || picks[slot] / owner_experts == owner)) {
                    float partial;
                    if constexpr (sizeof(In) == 2) {
                        partial = __bfloat162float(band[(uint64_t)slot * width + column]);
                    } else {
                        partial = band[(uint64_t)slot * width + column];
                    }
                    value = __fadd_rn(value, __fmul_rn(share, partial));
                }
            }
            // Ungrouped, the one mix is the row; grouped, the ranks' mixes fold from 0.0.
            total = grouped ? __fadd_rn(total, value) : value;
        }
        if constexpr (sizeof(Out) == 2) {
            target[column] = __float2bfloat16_rn(total);
        } else {
            target[column] = total;
        }
    }
}


// The mix (epilogue_expert_mix_body) into its f32 row.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_expert_mix(
    float* __restrict__ out,
    const float* __restrict__ partials,
    const float* __restrict__ scales,
    int rows,
    int slots,
    int width,
    const int* __restrict__ indices,
    int owner_experts,
    int owners,
    int out_stride) {
    OPT_PDL_ENTRY();
    epilogue_expert_mix_body(out, partials, scales, rows, slots, width, indices, owner_experts,
                             owners, out_stride);
}

// The same mix rounded once onto the BF16 wire (__float2bfloat16_rn, token_narrow_bf16's
// rounding), in place of the f32 row and its narrow: the same bits on the wire.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_expert_mix_wire(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ partials,
    const float* __restrict__ scales,
    int rows,
    int slots,
    int width,
    const int* __restrict__ indices,
    int owner_experts,
    int owners,
    int out_stride) {
    OPT_PDL_ENTRY();
    epilogue_expert_mix_body(out, partials, scales, rows, slots, width, indices, owner_experts,
                             owners, out_stride);
}

// epilogue_expert_mix_wire over BF16 partials ([rows][slots][width] bf16, the block-scaled
// passes' `_narrow` down rows): the same sum of the shares' products, each partial widened.
extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_expert_mix_wire_narrow(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ partials,
    const float* __restrict__ scales,
    int rows,
    int slots,
    int width,
    const int* __restrict__ indices,
    int owner_experts,
    int owners,
    int out_stride) {
    OPT_PDL_ENTRY();
    epilogue_expert_mix_body<__nv_bfloat16, __nv_bfloat16>(out, partials, scales, rows, slots,
                                                           width, indices, owner_experts, owners,
                                                           out_stride);
}

extern "C" __global__ void __launch_bounds__(EPILOGUE_BLOCK) epilogue_join_pieces(
    uint4* __restrict__ dst,
    const uint4* __restrict__ src,
    long long rows,
    int piece,
    int world) {
    OPT_PDL_ENTRY();
    const long long wide = (long long)world * piece;
    const long long total = rows * wide;
    for (long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x; at < total;
         at += (long long)gridDim.x * blockDim.x) {
        const long long row = at / wide;
        const int within = (int)(at - row * wide);
        const int rank = within / piece;
        dst[at] = src[((long long)rank * rows + row) * piece + (within - rank * piece)];
    }
}

// ---------------------------------------------------------------------------------------------
// The release's expert activation rules (D127: activations follow the release's recipe), as fake quantization in f32: each row is
// replaced by the value its quantized form decodes to, which the expert walks read unchanged.
// sparkflash_weights::quant::{four_over_six_row, mxfp8_activation_row} are the definition; these
// kernels equal them bit for bit. A row is read and written in one of three forms: f32
// (`planes == 1`), the grouped MMA's BF16 head and remainder planes `plane` elements apart
// (`planes == 2`, bulk_split_bf16's split), or its head plane alone (`planes == 3`, the head-only
// passes' BF16 rows: a write rounds to BF16, `plane` unused). One block a row.
// ---------------------------------------------------------------------------------------------

#define EPILOGUE_QUANT_BLOCK 256
#define EPILOGUE_QUANT_WARPS (EPILOGUE_QUANT_BLOCK / 32)

__device__ __forceinline__ float epilogue_quant_read(const void* x, unsigned long long plane,
                                                     int planes, unsigned long long at) {
    if (planes == 2) {
        const __nv_bfloat16* rows = static_cast<const __nv_bfloat16*>(x);
        return __fadd_rn(__bfloat162float(rows[at]), __bfloat162float(rows[plane + at]));
    }
    if (planes == 3) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(x)[at]);
    }
    return static_cast<const float*>(x)[at];
}

__device__ __forceinline__ void epilogue_quant_write(void* y, unsigned long long plane, int planes,
                                                     unsigned long long at, float value) {
    if (planes == 2) {
        __nv_bfloat16* rows = static_cast<__nv_bfloat16*>(y);
        const __nv_bfloat16 head = __float2bfloat16_rn(value);
        rows[at] = head;
        rows[plane + at] = __float2bfloat16_rn(__fadd_rn(value, -__bfloat162float(head)));
        return;
    }
    if (planes == 3) {
        static_cast<__nv_bfloat16*>(y)[at] = __float2bfloat16_rn(value);
        return;
    }
    static_cast<float*>(y)[at] = value;
}

// The largest magnitude of a row, every thread of the block taking the answer.
__device__ __forceinline__ float epilogue_quant_row_amax(const void* x, unsigned long long plane,
                                                         int planes, unsigned long long row_at,
                                                         int width) {
    __shared__ float warp_amax[EPILOGUE_QUANT_WARPS];
    float amax = 0.0f;
    for (int column = threadIdx.x; column < width; column += EPILOGUE_QUANT_BLOCK) {
        amax = fmaxf(amax, fabsf(epilogue_quant_read(x, plane, planes, row_at + column)));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    if ((threadIdx.x & 31u) == 0u) {
        warp_amax[threadIdx.x >> 5] = amax;
    }
    __syncthreads();
    amax = warp_amax[0];
#pragma unroll
    for (int warp = 1; warp < EPILOGUE_QUANT_WARPS; ++warp) {
        amax = fmaxf(amax, warp_amax[warp]);
    }
    // Every thread has read the row before any thread of the block writes it.
    __syncthreads();
    return amax;
}

// One E4M3 candidate scale of the four-over-six rule.
__device__ __forceinline__ float epilogue_four_over_six_scale(float bmax, float enc, float factor) {
    return spark_fp8_e4m3_decode(
        spark_fp8_e4m3_encode(fminf(__fmul_rn(bmax, __fmul_rn(enc, factor)), 448.0f)));
}

// The adjacent pairwise sum over a half-warp's 16 lanes, the order the host's tree takes.
__device__ __forceinline__ float epilogue_half_warp_sum(float value) {
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
        value = __fadd_rn(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// One element's four-over-six choice: its block's /6 and /4 E4M3 candidates (block maximum
// `bmax`), each candidate's E2M1 round trip of the element at the row's encode scale, and the /4
// candidate only when its block's summed |error| is strictly smaller. `output` is the value the
// codes decode to times the row's outer scale; `code` and `scale` are the chosen E2M1 code and
// E4M3 block scale. Every lane of the warp calls it (the error sum is a half-warp shuffle).
struct EpilogueFourOverSix {
    float output;
    uint8_t code;
    float scale;
};
__device__ __forceinline__ EpilogueFourOverSix epilogue_four_over_six(float value, float bmax,
                                                                      float enc, float dec,
                                                                      float outer) {
    const float scales[2] = {epilogue_four_over_six_scale(bmax, enc, 1.0f / 6.0f),
                             epilogue_four_over_six_scale(bmax, enc, 0.25f)};
    float outputs[2];
    float errors[2];
    uint8_t codes[2];
#pragma unroll
    for (int choice = 0; choice < 2; ++choice) {
        const float scale = scales[choice];
        const float inverse = fminf(__fdiv_rn(1.0f, __fmul_rn(scale, dec)), 3.402823466e+38f);
        codes[choice] = spark_fp4_e2m1_encode(__fmul_rn(value, inverse));
        const float reconstructed = __fmul_rn(spark_fp4_e2m1_decode(codes[choice]), scale);
        outputs[choice] = __fmul_rn(reconstructed, outer);
        errors[choice] = epilogue_half_warp_sum(fabsf(__fadd_rn(outputs[choice], -value)));
    }
    const int pick = errors[1] < errors[0] ? 1 : 0;
    return {outputs[pick], codes[pick], scales[pick]};
}

//   epilogue_row_amax(x, x_plane, amax, rows, width, planes)
//     amax  [rows] f32, each row's largest magnitude
extern "C" __global__ void __launch_bounds__(EPILOGUE_QUANT_BLOCK) epilogue_row_amax(
    const void* __restrict__ x,
    unsigned long long x_plane,
    float* __restrict__ amax,
    int rows,
    int width,
    int planes) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float value = epilogue_quant_row_amax(x, x_plane, planes, (uint64_t)row * width, width);
    if (threadIdx.x == 0) {
        amax[row] = value;
    }
}

//   epilogue_amax_fold(local, gather, amax, count, rank, world)
//     local   [count] f32, this rank's maxima
//     gather  [world][count] f32, every other rank's maxima in its rank's slot (this rank's own
//             slot is not read)
//     amax    [count] f32, the group's maxima; may alias local
extern "C" __global__ void __launch_bounds__(EPILOGUE_QUANT_BLOCK) epilogue_amax_fold(
    const float* local,
    const float* __restrict__ gather,
    float* amax,
    int count,
    int rank,
    int world) {
    OPT_PDL_ENTRY();
    for (int index = blockIdx.x * EPILOGUE_QUANT_BLOCK + threadIdx.x; index < count;
         index += gridDim.x * EPILOGUE_QUANT_BLOCK) {
        float value = local[index];
        for (int peer = 0; peer < world; ++peer) {
            if (peer != rank) {
                value = fmaxf(value, gather[(uint64_t)peer * count + index]);
            }
        }
        amax[index] = value;
    }
}

//   epilogue_quantize_nvfp4_rows(x, x_plane, y, y_plane, amax, rows, width, in_planes, out_planes)
//     x, y   [rows][width] in their forms, width a multiple of 16; y may alias x
//     amax   [rows] f32, each row's full maximum, or null to take this row's own
//     The four-over-six rule: the row's encode scale 1536 / amax, per 16-element block the /6 and
//     /4 E4M3 candidates, each element's E2M1 round trip, and the /4 candidate only when its
//     summed |error| is strictly smaller. The written value carries the row's outer scale.
extern "C" __global__ void __launch_bounds__(EPILOGUE_QUANT_BLOCK) epilogue_quantize_nvfp4_rows(
    const void* x,
    unsigned long long x_plane,
    void* y,
    unsigned long long y_plane,
    const float* __restrict__ amax,
    int rows,
    int width,
    int in_planes,
    int out_planes) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || (width & 15) != 0) {
        return;
    }
    const uint64_t row_at = (uint64_t)row * width;
    float row_max = epilogue_quant_row_amax(x, x_plane, in_planes, row_at, width);
    if (amax != nullptr) {
        row_max = amax[row];
    }
    const float enc = fminf(__fdiv_rn(1536.0f, row_max), 3.402823466e+38f);
    const float dec = __fdiv_rn(1.0f, enc);
    const float outer = __fmul_rn(row_max, 1.0f / 1536.0f);
    const unsigned int lane = threadIdx.x & 15u;
    const int half = (int)(threadIdx.x >> 4);
    const int blocks = width >> 4;
    // Every lane of a warp runs every step, so the half-warp shuffles stay converged; a half
    // past the row's blocks computes on zeros and writes nothing.
    for (int first = 0; first < blocks; first += EPILOGUE_QUANT_BLOCK / 16) {
        const int block = first + half;
        const bool live = block < blocks;
        const uint64_t at = row_at + (uint64_t)block * 16 + lane;
        const float value = live ? epilogue_quant_read(x, x_plane, in_planes, at) : 0.0f;
        float bmax = fabsf(value);
#pragma unroll
        for (int offset = 1; offset < 16; offset <<= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, offset));
        }
        const EpilogueFourOverSix chosen = epilogue_four_over_six(value, bmax, enc, dec, outer);
        if (live) {
            epilogue_quant_write(y, y_plane, out_planes, at, chosen.output);
        }
    }
}

//   epilogue_quantize_nvfp4_static_rows(x, x_plane, y, y_plane, input_scale, rows, width,
//                                        in_planes, out_planes, typed)
//     x, y          [rows][width] in their forms, width a multiple of 16; y may alias x
//     input_scale   one f32, the projection's calibrated activation global
//     ModelOpt's static NVFP4 rule (sparkflash_weights::quant::nvfp4_static_row): per 16-element
//     block of maximum amax, the step e4m3(min(amax / (6 * input_scale), 448)) * input_scale and
//     each element's E2M1 round trip of x / step times the step (a zero step reads zero); typed,
//     the value returns its BF16 input's type (rounded to BF16), as the producer's quantizer does.
extern "C" __global__ void __launch_bounds__(EPILOGUE_QUANT_BLOCK) epilogue_quantize_nvfp4_static_rows(
    const void* x,
    unsigned long long x_plane,
    void* y,
    unsigned long long y_plane,
    const float* __restrict__ input_scale,
    int rows,
    int width,
    int in_planes,
    int out_planes,
    int typed) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || (width & 15) != 0) {
        return;
    }
    const uint64_t row_at = (uint64_t)row * width;
    const float scale = input_scale[0];
    const float denominator = __fmul_rn(6.0f, scale);
    const unsigned int lane = threadIdx.x & 15u;
    const int half = (int)(threadIdx.x >> 4);
    const int blocks = width >> 4;
    // As the four-over-six rule: every lane runs every step, so the half-warp maxima stay
    // converged; a half past the row's blocks computes on zeros and writes nothing.
    for (int first = 0; first < blocks; first += EPILOGUE_QUANT_BLOCK / 16) {
        const int block = first + half;
        const bool live = block < blocks;
        const uint64_t at = row_at + (uint64_t)block * 16 + lane;
        const float value = live ? epilogue_quant_read(x, x_plane, in_planes, at) : 0.0f;
        float bmax = fabsf(value);
#pragma unroll
        for (int offset = 1; offset < 16; offset <<= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, offset));
        }
        const float wanted = __fdiv_rn(bmax, denominator);
        const float step =
            __fmul_rn(spark_fp8_e4m3_decode(spark_fp8_e4m3_encode(fminf(wanted, 448.0f))), scale);
        float out = step > 0.0f
                        ? __fmul_rn(spark_fp4_e2m1_decode(
                                        spark_fp4_e2m1_encode(__fdiv_rn(value, step))),
                                    step)
                        : 0.0f;
        if (typed != 0) {
            out = __bfloat162float(__float2bfloat16_rn(out));
        }
        if (live) {
            epilogue_quant_write(y, y_plane, out_planes, at, out);
        }
    }
}

//   epilogue_quantize_mxfp8_rows(x, x_plane, y, y_plane, rows, width, in_planes, out_planes)
//     x, y   [rows][width] in their forms, width a multiple of 32; y may alias x
//     Per 32-element block, the ue8m0 scale at the ceiling of amax / 448's exponent (at most
//     254), each element's E4M3 code of x / scale clamped to +-448, written as code * scale.
extern "C" __global__ void __launch_bounds__(EPILOGUE_QUANT_BLOCK) epilogue_quantize_mxfp8_rows(
    const void* x,
    unsigned long long x_plane,
    void* y,
    unsigned long long y_plane,
    int rows,
    int width,
    int in_planes,
    int out_planes) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || (width & 31) != 0) {
        return;
    }
    const uint64_t row_at = (uint64_t)row * width;
    const unsigned int lane = threadIdx.x & 31u;
    const int warp = (int)(threadIdx.x >> 5);
    const int blocks = width >> 5;
    for (int block = warp; block < blocks; block += EPILOGUE_QUANT_WARPS) {
        const uint64_t at = row_at + (uint64_t)block * 32 + lane;
        const float value = epilogue_quant_read(x, x_plane, in_planes, at);
        float bmax = fabsf(value);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, offset));
        }
        const uint32_t raw = __float_as_uint(__fdiv_rn(bmax, 448.0f));
        const uint32_t exponent = min((uint32_t)(((raw + 0x7FFFFFu) & 0x7F800000u) >> 23), 254u);
        const float scale = __uint_as_float(exponent == 0u ? 0x00400000u : exponent << 23);
        const uint8_t code =
            spark_fp8_e4m3_encode(fminf(fmaxf(__fdiv_rn(value, scale), -448.0f), 448.0f));
        epilogue_quant_write(y, y_plane, out_planes, at,
                             __fmul_rn(spark_fp8_e4m3_decode(code), scale));
    }
}

// ---------------------------------------------------------------------------------------------
// The same two rules written as the quantized form itself, for the block-scaled tensor-core
// passes (bulk_moe_*_nvf4 / _mxf8): the codes, the block scales and (NVFP4) the
// row's outer scale, whose product is the value epilogue_quantize_*_rows writes. One block a row.
//
//   epilogue_pack_nvfp4_rows(x, x_plane, in_planes, amax, codes, scales, outer, rows, width,
//                            scale_stride)
//     x       [rows][width] in its form, width a multiple of 16
//     amax    [rows] f32, each row's full maximum, or null to take this row's own
//     codes   [rows][width / 2] bytes, two E2M1 codes a byte, the even column in the low nibble
//     scales  [rows][scale_stride] bytes, one E4M3 a 16 columns
//     outer   [rows] f32, the row's outer scale amax / 1536
//
//   epilogue_pack_mxfp8_rows(x, x_plane, in_planes, codes, scales, rows, width, scale_stride)
//     x       [rows][width] in its form, width a multiple of 32
//     codes   [rows][width] E4M3 bytes
//     scales  [rows][scale_stride] bytes, one ue8m0 (the scale's biased exponent) a 32 columns
// ---------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(EPILOGUE_QUANT_BLOCK) epilogue_pack_nvfp4_rows(
    const void* __restrict__ x,
    unsigned long long x_plane,
    int in_planes,
    const float* __restrict__ amax,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    float* __restrict__ outer_rows,
    int rows,
    int width,
    int scale_stride) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || (width & 15) != 0) {
        return;
    }
    const uint64_t row_at = (uint64_t)row * width;
    float row_max = epilogue_quant_row_amax(x, x_plane, in_planes, row_at, width);
    if (amax != nullptr) {
        row_max = amax[row];
    }
    const float enc = fminf(__fdiv_rn(1536.0f, row_max), 3.402823466e+38f);
    const float dec = __fdiv_rn(1.0f, enc);
    const float outer = __fmul_rn(row_max, 1.0f / 1536.0f);
    if (threadIdx.x == 0) {
        outer_rows[row] = outer;
    }
    const unsigned int lane = threadIdx.x & 15u;
    const int half = (int)(threadIdx.x >> 4);
    const int blocks = width >> 4;
    for (int first = 0; first < blocks; first += EPILOGUE_QUANT_BLOCK / 16) {
        const int block = first + half;
        const bool live = block < blocks;
        const uint64_t at = row_at + (uint64_t)block * 16 + lane;
        const float value = live ? epilogue_quant_read(x, x_plane, in_planes, at) : 0.0f;
        float bmax = fabsf(value);
#pragma unroll
        for (int offset = 1; offset < 16; offset <<= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, offset));
        }
        const EpilogueFourOverSix chosen = epilogue_four_over_six(value, bmax, enc, dec, outer);
        const unsigned int odd = __shfl_down_sync(0xffffffffu, (unsigned int)chosen.code, 1);
        if (live && (lane & 1u) == 0u) {
            codes[at >> 1] = (uint8_t)((chosen.code & 15u) | ((odd & 15u) << 4));
        }
        if (live && lane == 0u) {
            scales[(uint64_t)row * scale_stride + block] = spark_fp8_e4m3_encode(chosen.scale);
        }
    }
}

extern "C" __global__ void __launch_bounds__(EPILOGUE_QUANT_BLOCK) epilogue_pack_mxfp8_rows(
    const void* __restrict__ x,
    unsigned long long x_plane,
    int in_planes,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    int rows,
    int width,
    int scale_stride) {
    OPT_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= rows || (width & 31) != 0) {
        return;
    }
    const uint64_t row_at = (uint64_t)row * width;
    const unsigned int lane = threadIdx.x & 31u;
    const int warp = (int)(threadIdx.x >> 5);
    const int blocks = width >> 5;
    for (int block = warp; block < blocks; block += EPILOGUE_QUANT_WARPS) {
        const uint64_t at = row_at + (uint64_t)block * 32 + lane;
        const float value = epilogue_quant_read(x, x_plane, in_planes, at);
        float bmax = fabsf(value);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, offset));
        }
        // epilogue_quantize_mxfp8_rows' scale: exponent 0 is 2^-127, ue8m0 code 0.
        const uint32_t raw = __float_as_uint(__fdiv_rn(bmax, 448.0f));
        const uint32_t exponent = min((uint32_t)(((raw + 0x7FFFFFu) & 0x7F800000u) >> 23), 254u);
        const float scale = __uint_as_float(exponent == 0u ? 0x00400000u : exponent << 23);
        codes[at] =
            spark_fp8_e4m3_encode(fminf(fmaxf(__fdiv_rn(value, scale), -448.0f), 448.0f));
        if (lane == 0u) {
            scales[(uint64_t)row * scale_stride + block] = (uint8_t)exponent;
        }
    }
}
