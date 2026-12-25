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

// kernels/opt_router_sm121.cu
//
// The decode router in one launch: scores and top-k for any number of tokens. Grid (experts / 8,
// groups): the tokens are split into gridDim.y groups of at most OPT_R_MAX_TOKENS (the groups' blocks
// re-read the warp's gate row, from L2), so a few dozen tokens spread over more blocks.
//
// Stage one is warp-per-expert with split K: lane l reads 8 bf16 of the gate row at k = 8 * (l + 32 i),
// so a warp reads 512 contiguous bytes per step, and the 32 lane partials are folded with a xor
// butterfly. That changes the summation order against the serial-K reference (a reassociation of an
// f32 dot), not the operation set: score = sqrt(softplus(dot)), the biased signal picks, the
// unbiased score is normalised (sum in selection order + 1e-20) and scaled by 1.5. Split launches
// with groups of more than two tokens take the products on the mixed-precision FMA (bf16 operands, f32
// accumulator), the others on the f32 FMA of the widened values: a bf16 product is exact in f32, so
// both give the same bits, and the first needs no widening per product.
//
// Stage two (top-k, one warp per token) runs in the last block to finish (threadfence + atomic
// ticket), so the router is one launch and the ticket is reset by that block for the next launch
// (graph-replay safe).

#include "opt_pdl_sm121.cuh"
#include <cuda_bf16.h>
#include <stdint.h>

// The model shapes are instance arguments (kernels/instances.toml): the source has no default
// width, expert count or top-k, and a build that does not name a shape does not compile. Each
// entry below is gated on its own instance's macros, so the released cubin keeps exactly the
// symbols the forward loads and a second shape can be built into a cubin of its own.
#if !defined(SPARK_INSTANCE_OPT_ROUTER_SM121_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_ROUTER_E128K3_SM121_HIDDEN) && \
    !defined(SPARK_INSTANCE_OPT_ROUTER_4096E256K8_SM121_HIDDEN)
#error "opt_router_sm121.cu: no instance macros; every shape is an argument from kernels/instances.toml"
#endif

#define OPT_R_WARPS 8u
#define OPT_R_THREADS (OPT_R_WARPS * 32u)
#define OPT_R_MAX_TOKENS 8u
#define OPT_R_ROUTE_SCALE 1.5f
#define OPT_R_NORM_EPS 1e-20f

__device__ __forceinline__ float opt_r_score(float value) {
    const float sp = value > 20.0f ? value : log1pf(expf(value));
    return sqrtf(sp);
}

__device__ __forceinline__ void opt_r_bf16x8(const uint4 v, float out[8]) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = __uint_as_float(w[i] << 16);
        out[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// acc + x[0] * w[0] + ... + x[7] * w[7] over eight bf16 pairs, one rounding FMA each, in order.
__device__ __forceinline__ float opt_r_dot8_bf16(const uint4 x, const uint4 w, float acc) {
    const uint32_t a[4] = {x.x, x.y, x.z, x.w};
    const uint32_t b[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm("fma.rn.f32.bf16 %0, %1, %2, %0;" : "+f"(acc) : "h"((uint16_t)(a[i] & 0xffffu)), "h"((uint16_t)(b[i] & 0xffffu)));
        asm("fma.rn.f32.bf16 %0, %1, %2, %0;" : "+f"(acc) : "h"((uint16_t)(a[i] >> 16)), "h"((uint16_t)(b[i] >> 16)));
    }
    return acc;
}

__device__ __forceinline__ uint4 opt_r_ldw4(const uint4 *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Streaming, 2-stage software-pipelined BF16 dot for Stage 1 (bit-identical to f32-widened FMA
// since every bf16*bf16 product is exact in f32 and accumulated in the exact same order).
template <uint32_t OPT_R_HIDDEN, uint32_t OPT_R_EXPERTS, uint32_t MAX_LIVE>
__device__ __forceinline__ void opt_router_scores_bf16_pipe(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate, float *__restrict__ scores,
    const uint32_t t0, const uint32_t live, const uint32_t lane, const uint32_t expert,
    uint4 gw0, uint4 gw1, const bool have_preloaded) {
    static_assert(OPT_R_HIDDEN % 256u == 0u, "a warp step is 256 values");
    constexpr uint32_t STEPS = OPT_R_HIDDEN / 256u;
    const __nv_bfloat16 *xg = x + (uint64_t)t0 * OPT_R_HIDDEN;
    float *sg = scores + (uint64_t)t0 * OPT_R_EXPERTS;
    float acc[MAX_LIVE];
#pragma unroll
    for (uint32_t t = 0; t < MAX_LIVE; ++t) acc[t] = 0.0f;
    const uint4 *g = reinterpret_cast<const uint4 *>(gate + (uint64_t)expert * OPT_R_HIDDEN);
    if (!have_preloaded) {
        gw0 = opt_r_ldw4(g + lane);
        if constexpr (STEPS > 1u) gw1 = opt_r_ldw4(g + lane + 32u);
    }
#pragma unroll 1
    for (uint32_t i = 0; i < STEPS; ++i) {
        const uint32_t v = lane + 32u * i;
        uint4 gw2;
        if (i + 2u < STEPS) {
            gw2 = opt_r_ldw4(g + v + 64u);
        }
#pragma unroll
        for (uint32_t t = 0; t < MAX_LIVE; ++t) {
            if (t < live) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(xg + (uint64_t)t * OPT_R_HIDDEN) + v);
                acc[t] = opt_r_dot8_bf16(xv, gw0, acc[t]);
            }
        }
        gw0 = gw1;
        gw1 = gw2;
    }
#pragma unroll
    for (uint32_t t = 0; t < MAX_LIVE; ++t) {
        if (t < live) {
            float s = acc[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0u) sg[(uint64_t)t * OPT_R_EXPERTS + expert] = opt_r_score(s);
        }
    }
}

// Stage one for this block's groups of up to `per` tokens: the warp's expert's scores.
template <uint32_t OPT_R_HIDDEN, uint32_t OPT_R_EXPERTS, bool BF>
__device__ __forceinline__ void opt_router_scores(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate, float *__restrict__ scores,
    const uint32_t tokens, const uint32_t per, const uint32_t lane, const uint32_t expert) {
    static_assert(OPT_R_HIDDEN % 256u == 0u, "a warp step is 256 values");
    for (uint32_t t0 = blockIdx.y * per; t0 < tokens; t0 += gridDim.y * per) {
        const uint32_t live = tokens - t0 < per ? tokens - t0 : per;
        const __nv_bfloat16 *xg = x + (uint64_t)t0 * OPT_R_HIDDEN;
        float *sg = scores + (uint64_t)t0 * OPT_R_EXPERTS;
        float acc[OPT_R_MAX_TOKENS];
#pragma unroll
        for (uint32_t t = 0; t < OPT_R_MAX_TOKENS; ++t) acc[t] = 0.0f;
        const uint4 *g = reinterpret_cast<const uint4 *>(gate + (uint64_t)expert * OPT_R_HIDDEN);
#pragma unroll 4
        for (uint32_t i = 0; i < OPT_R_HIDDEN / 256u; ++i) {
            const uint32_t v = lane + 32u * i;
            const uint4 gw = __ldg(g + v);
            if constexpr (BF) {
#pragma unroll
                for (uint32_t t = 0; t < OPT_R_MAX_TOKENS; ++t) {
                    if (t < live) {
                        acc[t] = opt_r_dot8_bf16(__ldg(reinterpret_cast<const uint4 *>(xg + (uint64_t)t * OPT_R_HIDDEN) + v),
                                                 gw, acc[t]);
                    }
                }
            } else {
                float wf[8];
                opt_r_bf16x8(gw, wf);
#pragma unroll
                for (uint32_t t = 0; t < OPT_R_MAX_TOKENS; ++t) {
                    if (t < live) {
                        float xf[8];
                        opt_r_bf16x8(__ldg(reinterpret_cast<const uint4 *>(xg + (uint64_t)t * OPT_R_HIDDEN) + v), xf);
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[t] = __fmaf_rn(xf[j], wf[j], acc[t]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t t = 0; t < OPT_R_MAX_TOKENS; ++t) {
            if (t < live) {
                float s = acc[t];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0u) sg[(uint64_t)t * OPT_R_EXPERTS + expert] = opt_r_score(s);
            }
        }
    }
}

template <uint32_t OPT_R_HIDDEN, uint32_t OPT_R_EXPERTS, uint32_t OPT_R_TOPK>
__device__ __forceinline__ void opt_router_body(
    const __nv_bfloat16 *__restrict__ x,     // [tokens][5120]
    const __nv_bfloat16 *__restrict__ gate,  // [experts][5120]
    const float *__restrict__ bias,          // [experts]
    uint32_t *__restrict__ ids,              // [tokens][topk]
    float *__restrict__ weights,             // [tokens][topk]
    float *__restrict__ scores,              // [tokens][experts]
    const uint32_t tokens,
    uint32_t *__restrict__ ticket) {
    static_assert(OPT_R_EXPERTS % OPT_R_WARPS == 0u, "whole blocks of experts");
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t expert = blockIdx.x * OPT_R_WARPS + warp;

    // Tokens per group: an even split over gridDim.y groups, at most OPT_R_MAX_TOKENS.
    const uint32_t even = (tokens + gridDim.y - 1u) / gridDim.y;
    const uint32_t per = even < OPT_R_MAX_TOKENS ? even : OPT_R_MAX_TOKENS;
    if (gridDim.y > 1u && per > 2u) {
        opt_router_scores<OPT_R_HIDDEN, OPT_R_EXPERTS, true>(x, gate, scores, tokens, per, lane, expert);
    } else {
        opt_router_scores<OPT_R_HIDDEN, OPT_R_EXPERTS, false>(x, gate, scores, tokens, per, lane, expert);
    }

    __shared__ uint32_t s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        s_last = atomicAdd(ticket, 1u) == gridDim.x * gridDim.y - 1u ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) return;
    __threadfence();

    // One warp per token: lane l holds experts l, l + 32, ... in registers, and each pick is a warp
    // argmax (ties keep the lower id, the reference's strict > scan), so tokens finish in parallel
    // and no pick waits on a block barrier.
    static_assert(OPT_R_EXPERTS % 32u == 0u, "whole warps of experts");
    constexpr uint32_t PER_LANE = OPT_R_EXPERTS / 32u;
    for (uint32_t t = warp; t < tokens; t += OPT_R_WARPS) {
        float sc[PER_LANE], sig[PER_LANE];
#pragma unroll
        for (uint32_t j = 0; j < PER_LANE; ++j) {
            const uint32_t e = lane + 32u * j;
            sc[j] = __ldcg(scores + (uint64_t)t * OPT_R_EXPERTS + e);
            sig[j] = __fadd_rn(sc[j], bias[e]);
        }
        uint32_t chosen[OPT_R_TOPK];
        float picked[OPT_R_TOPK];
#pragma unroll
        for (uint32_t k = 0; k < OPT_R_TOPK; ++k) {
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
            for (uint32_t s = 0; s < OPT_R_TOPK; ++s) sum = __fadd_rn(sum, picked[s]);
            const float den = __fadd_rn(sum, OPT_R_NORM_EPS);
#pragma unroll
            for (uint32_t s = 0; s < OPT_R_TOPK; ++s) {
                ids[t * OPT_R_TOPK + s] = chosen[s];
                weights[t * OPT_R_TOPK + s] = __fmul_rn(picked[s] / den, OPT_R_ROUTE_SCALE);
            }
        }
    }
    if (threadIdx.x == 0u) *ticket = 0u;
}

#define OPT_ROUTER_ENTRY(name, HIDDEN, EXPERTS, TOPK)                                             \
    extern "C" __global__ void __launch_bounds__(OPT_R_THREADS) name(                              \
        const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate,              \
        const float *__restrict__ bias, uint32_t *__restrict__ ids, float *__restrict__ weights,  \
        float *__restrict__ scores, const uint32_t tokens, uint32_t *__restrict__ ticket) {       \
        OPT_PDL_ENTRY();                                                                          \
        opt_router_body<HIDDEN, EXPERTS, TOPK>(x, gate, bias, ids, weights, scores, tokens,       \
                                               ticket);                                           \
    }

#if defined(SPARK_INSTANCE_OPT_ROUTER_SM121_HIDDEN)
OPT_ROUTER_ENTRY(opt_router_sm121, SPARK_INSTANCE_OPT_ROUTER_SM121_HIDDEN,
                 SPARK_INSTANCE_OPT_ROUTER_SM121_EXPERTS, SPARK_INSTANCE_OPT_ROUTER_SM121_TOP_K)
#endif
// The DSpark stages: 128 experts, top-3, the backbone's score function and route scale.
#if defined(SPARK_INSTANCE_OPT_ROUTER_E128K3_SM121_HIDDEN)
OPT_ROUTER_ENTRY(opt_router_e128k3_sm121, SPARK_INSTANCE_OPT_ROUTER_E128K3_SM121_HIDDEN,
                 SPARK_INSTANCE_OPT_ROUTER_E128K3_SM121_EXPERTS,
                 SPARK_INSTANCE_OPT_ROUTER_E128K3_SM121_TOP_K)
#endif
// The second-shape build proof (kernels/instances.toml): 4096 wide, 256 experts, top-8. It is
// never in a released cubin and nothing loads it; it exists so a different shape is built from
// this body on every instance build.
#if defined(SPARK_INSTANCE_OPT_ROUTER_4096E256K8_SM121_HIDDEN)
OPT_ROUTER_ENTRY(opt_router_4096e256k8_sm121, SPARK_INSTANCE_OPT_ROUTER_4096E256K8_SM121_HIDDEN,
                 SPARK_INSTANCE_OPT_ROUTER_4096E256K8_SM121_EXPERTS,
                 SPARK_INSTANCE_OPT_ROUTER_4096E256K8_SM121_TOP_K)
#endif

// Split two-stage router (zero ticket atomic / __threadfence): Stage 1 uses 4 warps/block with
// Split-PDL weight prefetch and 2-stage K-pipelining; Stage 2 runs 8 warps/block with Split-PDL
// bias prefetch and optionally fuses opt_moe_plan_sm121's grouping in-CTA when tokens <= 8.
template <uint32_t OPT_R_EXPERTS, uint32_t OPT_R_TOPK>
__device__ __forceinline__ void opt_router_stage2_body(
    const float *__restrict__ scores, const float *__restrict__ bias, uint32_t *__restrict__ ids,
    float *__restrict__ weights, const uint32_t tokens,
    uint32_t *__restrict__ plan_out, const uint32_t plan_max,
    unsigned long long *__restrict__ plan_stats) {
    static_assert(OPT_R_EXPERTS % 32u == 0u, "whole warps of experts");
    constexpr uint32_t PER_LANE = OPT_R_EXPERTS / 32u;
    constexpr uint32_t MAX_ROUTED = OPT_R_WARPS * OPT_R_TOPK;
    __shared__ uint32_t s_id[MAX_ROUTED];
    __shared__ uint32_t s_rank[MAX_ROUTED];
    __shared__ uint32_t s_expert[MAX_ROUTED];
    __shared__ uint32_t s_start[MAX_ROUTED + 1u];
    __shared__ uint32_t s_seen[OPT_R_EXPERTS];
    __shared__ uint32_t s_count;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t t = blockIdx.x * OPT_R_WARPS + warp;
    float b_val[PER_LANE];
    if (t < tokens) {
#pragma unroll
        for (uint32_t j = 0; j < PER_LANE; ++j) {
            b_val[j] = __ldg(bias + lane + 32u * j);
        }
    }
    OPT_PDL_WAIT();
    if (t < tokens) {
        float sc[PER_LANE], sig[PER_LANE];
#pragma unroll
        for (uint32_t j = 0; j < PER_LANE; ++j) {
            const uint32_t e = lane + 32u * j;
            sc[j] = __ldcg(scores + (uint64_t)t * OPT_R_EXPERTS + e);
            sig[j] = __fadd_rn(sc[j], b_val[j]);
        }
        uint32_t chosen[OPT_R_TOPK];
        float picked[OPT_R_TOPK];
#pragma unroll
        for (uint32_t k = 0; k < OPT_R_TOPK; ++k) {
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
            for (uint32_t s = 0; s < OPT_R_TOPK; ++s) sum = __fadd_rn(sum, picked[s]);
            const float den = __fadd_rn(sum, OPT_R_NORM_EPS);
#pragma unroll
            for (uint32_t s = 0; s < OPT_R_TOPK; ++s) {
                const uint32_t slot = t * OPT_R_TOPK + s;
                ids[slot] = chosen[s];
                weights[slot] = __fmul_rn(picked[s] / den, OPT_R_ROUTE_SCALE);
                if (plan_out != nullptr && gridDim.x == 1u) {
                    s_id[slot] = chosen[s];
                }
            }
        }
    }
    if (plan_out != nullptr && gridDim.x == 1u) {
        const uint32_t n = tokens * OPT_R_TOPK;
        if (n <= plan_max) {
            __syncthreads();
            if (tid < n) {
                s_seen[s_id[tid]] = 0u;
            }
            __syncthreads();
            if (tid < 32u) {
                const uint32_t below = (1u << lane) - 1u;
                uint32_t groups = 0u;
                for (uint32_t c = 0u; c < n; c += 32u) {
                    const uint32_t i = c + lane;
                    const bool live = i < n;
                    const uint32_t id = live ? s_id[i] : 0xFFFFFFFFu;
                    const uint32_t peers = __match_any_sync(0xFFFFFFFFu, id);
                    const uint32_t seen = live ? s_seen[id] : 0u;
                    const uint32_t rank = __popc(peers & below);
                    const bool opens = live && (seen & 0xFFFFu) == 0u && rank == 0u;
                    const uint32_t opened = __ballot_sync(0xFFFFFFFFu, opens);
                    __syncwarp();
                    if (live) {
                        s_rank[i] = (seen & 0xFFFFu) + rank;
                    }
                    if (opens) {
                        const uint32_t group = groups + __popc(opened & below);
                        s_expert[group] = id;
                        s_seen[id] = (group << 16) | __popc(peers);
                    } else if (live && rank == 0u) {
                        s_seen[id] = seen + __popc(peers);
                    }
                    groups += __popc(opened);
                    __syncwarp();
                }
                uint32_t base = 0u;
                for (uint32_t g0 = 0u; g0 < groups; g0 += 32u) {
                    const uint32_t g = g0 + lane;
                    const uint32_t size = g < groups ? (s_seen[s_expert[g]] & 0xFFFFu) : 0u;
                    uint32_t sum = size;
#pragma unroll
                    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
                        const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, sum, offset);
                        sum += lane >= offset ? other : 0u;
                    }
                    if (g < groups) {
                        s_start[g] = base + sum - size;
                    }
                    base += __shfl_sync(0xFFFFFFFFu, sum, 31);
                }
                if (lane == 0u) {
                    s_count = groups;
                    s_start[groups] = n;
                }
            }
            __syncthreads();
            const uint32_t count = s_count;
            if (tid == 0u) {
                plan_out[0] = count;
                if (plan_stats != nullptr) {
                    const uint32_t band = n <= 32u ? 0u : n <= 64u ? 1u : n <= 128u ? 2u : 3u;
                    atomicAdd(&plan_stats[2u + 2u * band], static_cast<unsigned long long>(count));
                    atomicAdd(&plan_stats[3u + 2u * band], 1ull);
                }
            }
            if (tid < count) {
                plan_out[1u + tid] = s_expert[tid];
            }
            if (tid <= count) {
                plan_out[1u + plan_max + tid] = s_start[tid];
            }
            if (tid < n) {
                const uint32_t group = s_seen[s_id[tid]] >> 16;
                plan_out[2u + 2u * plan_max + s_start[group] + s_rank[tid]] = tid;
            }
        }
    }
}

template <uint32_t OPT_R_HIDDEN, uint32_t OPT_R_EXPERTS>
__device__ __forceinline__ void opt_router_stage1_body(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate,
    float *__restrict__ scores, const uint32_t tokens) {
    constexpr uint32_t S1_WARPS = 4u;
    constexpr uint32_t STEPS = OPT_R_HIDDEN / 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t expert = blockIdx.x * S1_WARPS + warp;
    if (expert >= OPT_R_EXPERTS) {
        OPT_PDL_WAIT();
        return;
    }
    const uint4 *g = reinterpret_cast<const uint4 *>(gate + (uint64_t)expert * OPT_R_HIDDEN);
    uint4 gw0 = opt_r_ldw4(g + lane);
    uint4 gw1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (STEPS > 1u) gw1 = opt_r_ldw4(g + lane + 32u);
    OPT_PDL_WAIT();
    const uint32_t even = (tokens + gridDim.y - 1u) / gridDim.y;
    const uint32_t per = even < OPT_R_MAX_TOKENS ? even : OPT_R_MAX_TOKENS;
    bool first = true;
    for (uint32_t t0 = blockIdx.y * per; t0 < tokens; t0 += gridDim.y * per) {
        const uint32_t live = tokens - t0 < per ? tokens - t0 : per;
        if (live <= 4u) {
            opt_router_scores_bf16_pipe<OPT_R_HIDDEN, OPT_R_EXPERTS, 4u>(
                x, gate, scores, t0, live, lane, expert, gw0, gw1, first);
        } else {
            opt_router_scores_bf16_pipe<OPT_R_HIDDEN, OPT_R_EXPERTS, OPT_R_MAX_TOKENS>(
                x, gate, scores, t0, live, lane, expert, gw0, gw1, first);
        }
        first = false;
    }
}

// Tensor-core Stage 1 for multi-token steps: 48 CTAs x 8 warps across K, NCOLS = 8 experts per CTA,
// reading gate weights once across up to 16 tokens (MT=1) or 32 tokens (MT=2).
template <uint32_t OPT_R_HIDDEN, uint32_t OPT_R_EXPERTS, uint32_t MT>
__device__ __forceinline__ void opt_router_mma_stage1_body(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate,
    float *__restrict__ scores, const uint32_t tokens) {
    constexpr uint32_t NCOLS = 8u;
    constexpr uint32_t WARPS = 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n0 = blockIdx.x * NCOLS;
    const uint32_t m0 = blockIdx.y * (MT * 16u);
    const uint32_t m_cnt = tokens > m0 ? min(MT * 16u, tokens - m0) : 0u;
    if (n0 >= OPT_R_EXPERTS || m_cnt == 0u) return;
    const uint32_t g = lane >> 2, q = lane & 3u;
    float acc[MT][4];
#pragma unroll
    for (uint32_t mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mt][e] = 0.0f;

    const uint32_t k_tiles = OPT_R_HIDDEN / 16u;
    for (uint32_t kt = warp; kt < k_tiles; kt += WARPS) {
        const uint32_t k0 = kt * 16u;
        const uint32_t *bp = reinterpret_cast<const uint32_t *>(gate + (uint64_t)(n0 + g) * OPT_R_HIDDEN + k0);
        const uint32_t b0 = __ldg(&bp[q]);
        const uint32_t b1 = __ldg(&bp[q + 4u]);
#pragma unroll
        for (uint32_t mt = 0; mt < MT; ++mt) {
            const uint32_t rb = mt * 16u;
            if (rb >= m_cnt) continue;
            const uint32_t *ap0 = reinterpret_cast<const uint32_t *>(
                x + (uint64_t)(m0 + rb + (rb + g < m_cnt ? g : 0u)) * OPT_R_HIDDEN + k0);
            const uint32_t *ap1 = reinterpret_cast<const uint32_t *>(
                x + (uint64_t)(m0 + rb + (rb + g + 8u < m_cnt ? g + 8u : 0u)) * OPT_R_HIDDEN + k0);
            const uint32_t a0 = (rb + g < m_cnt) ? __ldg(&ap0[q]) : 0u;
            const uint32_t a1 = (rb + g + 8u < m_cnt) ? __ldg(&ap1[q]) : 0u;
            const uint32_t a2 = (rb + g < m_cnt) ? __ldg(&ap0[q + 4u]) : 0u;
            const uint32_t a3 = (rb + g + 8u < m_cnt) ? __ldg(&ap1[q + 4u]) : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __shared__ float red[WARPS][MT * 16u][NCOLS];
#pragma unroll
    for (uint32_t mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][mt * 16u + g + 8u * (e >> 1)][2u * q + (e & 1)] = acc[mt][e];
    __syncthreads();
    for (uint32_t i = tid; i < m_cnt * NCOLS; i += WARPS * 32u) {
        const uint32_t r = i / NCOLS, c = i % NCOLS;
        float s = 0.0f;
#pragma unroll
        for (uint32_t wi = 0; wi < WARPS; ++wi) s += red[wi][r][c];
        scores[(uint64_t)(m0 + r) * OPT_R_EXPERTS + n0 + c] = opt_r_score(s);
    }
}

#if defined(SPARK_INSTANCE_OPT_ROUTER_STAGE1_SM121_HIDDEN)
extern "C" __global__ void __launch_bounds__(128) opt_router_stage1_sm121(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate,
    float *__restrict__ scores, const uint32_t tokens) {
    OPT_PDL_LAUNCH();
    opt_router_stage1_body<SPARK_INSTANCE_OPT_ROUTER_STAGE1_SM121_HIDDEN,
                           SPARK_INSTANCE_OPT_ROUTER_STAGE1_SM121_EXPERTS>(x, gate, scores, tokens);
}
#endif
#if defined(SPARK_INSTANCE_OPT_ROUTER_STAGE2_SM121_HIDDEN)
extern "C" __global__ void __launch_bounds__(OPT_R_THREADS) opt_router_stage2_sm121(
    const float *__restrict__ scores, const float *__restrict__ bias, uint32_t *__restrict__ ids,
    float *__restrict__ weights, const uint32_t tokens,
    uint32_t *__restrict__ plan_out, const uint32_t plan_max,
    unsigned long long *__restrict__ plan_stats) {
    OPT_PDL_LAUNCH();
    opt_router_stage2_body<SPARK_INSTANCE_OPT_ROUTER_STAGE2_SM121_EXPERTS,
                           SPARK_INSTANCE_OPT_ROUTER_STAGE2_SM121_TOP_K>(
        scores, bias, ids, weights, tokens, plan_out, plan_max, plan_stats);
}
#endif
#if defined(SPARK_INSTANCE_OPT_ROUTER_STAGE1_E128_SM121_HIDDEN)
extern "C" __global__ void __launch_bounds__(128) opt_router_stage1_e128_sm121(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate,
    float *__restrict__ scores, const uint32_t tokens) {
    OPT_PDL_LAUNCH();
    opt_router_stage1_body<SPARK_INSTANCE_OPT_ROUTER_STAGE1_E128_SM121_HIDDEN,
                           SPARK_INSTANCE_OPT_ROUTER_STAGE1_E128_SM121_EXPERTS>(x, gate, scores, tokens);
}
#endif
#if defined(SPARK_INSTANCE_OPT_ROUTER_STAGE2_E128K3_SM121_HIDDEN)
extern "C" __global__ void __launch_bounds__(OPT_R_THREADS) opt_router_stage2_e128k3_sm121(
    const float *__restrict__ scores, const float *__restrict__ bias, uint32_t *__restrict__ ids,
    float *__restrict__ weights, const uint32_t tokens,
    uint32_t *__restrict__ plan_out, const uint32_t plan_max,
    unsigned long long *__restrict__ plan_stats) {
    OPT_PDL_LAUNCH();
    opt_router_stage2_body<SPARK_INSTANCE_OPT_ROUTER_STAGE2_E128K3_SM121_EXPERTS,
                           SPARK_INSTANCE_OPT_ROUTER_STAGE2_E128K3_SM121_TOP_K>(
        scores, bias, ids, weights, tokens, plan_out, plan_max, plan_stats);
}
#endif
#if defined(SPARK_INSTANCE_OPT_ROUTER_MMA_STAGE1_SM121_HIDDEN)
extern "C" __global__ void __launch_bounds__(256) opt_router_mma_stage1_sm121(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ gate,
    float *__restrict__ scores, const uint32_t tokens) {
    OPT_PDL_ENTRY();
    if (tokens <= 16u) {
        opt_router_mma_stage1_body<SPARK_INSTANCE_OPT_ROUTER_MMA_STAGE1_SM121_HIDDEN,
                                   SPARK_INSTANCE_OPT_ROUTER_MMA_STAGE1_SM121_EXPERTS, 1u>(
            x, gate, scores, tokens);
    } else {
        opt_router_mma_stage1_body<SPARK_INSTANCE_OPT_ROUTER_MMA_STAGE1_SM121_HIDDEN,
                                   SPARK_INSTANCE_OPT_ROUTER_MMA_STAGE1_SM121_EXPERTS, 2u>(
            x, gate, scores, tokens);
    }
}
#endif
