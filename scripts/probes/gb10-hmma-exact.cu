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

// scripts/probes/gb10-hmma-exact.cu: do the tensor-core products return the exact inner product of
// two four-bit-quantised 128-wide vectors whose block exponents spread by at most `spread`? Two
// forms: bf16 (mma.sync m16n8k16, f32 accumulation, eight k steps) and the indexer's E2M1 with
// ue8m0 block scales (kind::mxf4nvf4 m16n8k64, two k steps, as opt_mma_index_scores issues it).
//
// Hypothesis H1 of docs/decode-math.tex, Proposition "exact-sum certificate": with value-derived
// block exponents E (floor log2 of a 32-block's largest magnitude), every value of a block is a
// multiple of 2^(E - 3), so every product and partial sum is a multiple of 2^(min(Eq + Ek) - 6),
// and with a spread (max - min of Eq + Ek over the blocks) of at most 9 every partial sum is below
// 2^24 such units: any binary32 evaluation is exact, provided the instruction keeps 24 bits.
//
// The probe draws E2M1 codes times 2^(s - 1) per block (s per block of the query head and of the
// key, spread chosen), adversarially (all products one sign, magnitudes at the top of the code)
// and at random, computes the dot exactly in 64-bit integers, and compares every tensor-core
// result bit for bit. It prints the mismatches per spread; the certificate needs zero up to 9.
//
// Build: nvcc -gencode arch=compute_121a,code=sm_121a -O2 -o /tmp/hmma-exact scripts/probes/gb10-hmma-exact.cu
// Run:   /tmp/hmma-exact [trials per spread]

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

// One warp a trial: 16 query rows (heads) x 8 keys x 128 dims; out[trial][head][key].
__global__ void probe(const float* __restrict__ q, const float* __restrict__ k, float* __restrict__ out) {
    const uint32_t trial = blockIdx.x;
    const uint32_t lane = threadIdx.x, g = lane >> 2, t = lane & 3u;
    const float* qt = q + (size_t)trial * 16u * 128u;
    const float* kt = k + (size_t)trial * 8u * 128u;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        const uint32_t d = ks * 16u + 2u * t;
        const uint32_t a0 = pack_bf16x2(qt[g * 128u + d], qt[g * 128u + d + 1u]);
        const uint32_t a1 = pack_bf16x2(qt[(g + 8u) * 128u + d], qt[(g + 8u) * 128u + d + 1u]);
        const uint32_t a2 = pack_bf16x2(qt[g * 128u + d + 8u], qt[g * 128u + d + 9u]);
        const uint32_t a3 = pack_bf16x2(qt[(g + 8u) * 128u + d + 8u], qt[(g + 8u) * 128u + d + 9u]);
        const uint32_t b0 = pack_bf16x2(kt[g * 128u + d], kt[g * 128u + d + 1u]);
        const uint32_t b1 = pack_bf16x2(kt[g * 128u + d + 8u], kt[g * 128u + d + 9u]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    float* o = out + (size_t)trial * 128u;
    o[g * 8u + 2u * t] = acc[0];
    o[g * 8u + 2u * t + 1u] = acc[1];
    o[(g + 8u) * 8u + 2u * t] = acc[2];
    o[(g + 8u) * 8u + 2u * t + 1u] = acc[3];
}

// The same trial on kind::mxf4nvf4: codes row-major (64 bytes a head or key, the lower dimension in
// the low nibble), one ue8m0 per 32 (4 bytes a head or key). Fragments as opt_mma_index_scores
// loads them: A rows g and g + 8, B key g, the A scale pair of row g + 8 (lane % 2), B's of key g.
__global__ void probe_nvf4(const uint8_t* __restrict__ qc, const uint32_t* __restrict__ qsc,
                           const uint8_t* __restrict__ kc, const uint32_t* __restrict__ ksc,
                           float* __restrict__ out) {
    const uint32_t trial = blockIdx.x;
    const uint32_t lane = threadIdx.x, g = lane >> 2, t = lane & 3u;
    const uint8_t* qt = qc + (size_t)trial * 16u * 64u;
    const uint8_t* kt = kc + (size_t)trial * 8u * 64u;
    const uint32_t sa = qsc[(size_t)trial * 16u + g + 8u * (lane & 1u)];
    const uint32_t sb = ksc[(size_t)trial * 8u + g];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t kb = 0; kb < 2u; ++kb) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qt + g * 64u + kb * 32u + 4u * t);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qt + (g + 8u) * 64u + kb * 32u + 4u * t);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qt + g * 64u + kb * 32u + 16u + 4u * t);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qt + (g + 8u) * 64u + kb * 32u + 16u + 4u * t);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kt + g * 64u + kb * 32u + 4u * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kt + g * 64u + kb * 32u + 16u + 4u * t);
        const uint32_t sfa = kb == 0u ? (sa & 0xFFFFu) : (sa >> 16);
        const uint32_t sfb = kb == 0u ? (sb & 0xFFFFu) : (sb >> 16);
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),
              "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
    }
    float* o = out + (size_t)trial * 128u;
    o[g * 8u + 2u * t] = acc[0];
    o[g * 8u + 2u * t + 1u] = acc[1];
    o[(g + 8u) * 8u + 2u * t] = acc[2];
    o[(g + 8u) * 8u + 2u * t + 1u] = acc[3];
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t next() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
// Twice an E2M1 magnitude.
static const int kTwice[8] = {0, 1, 2, 3, 4, 6, 8, 12};

// A block of 32 values n * 2^(s - 1) with n twice an E2M1 value; the largest code present so the
// block's scale is the one a quantiser would have chosen. sign: +1/-1 forces every sign, 0 random.
// The E2M1 nibbles land in `codes` (16 bytes, the lower dimension in the low nibble).
static void block(float* v, uint8_t* codes, int s, int sign, bool top) {
    uint8_t nib[32];
    for (int i = 0; i < 32; ++i) {
        int idx = top ? 5 + (int)(next() % 3) : (int)(next() % 8);
        int sg = sign != 0 ? sign : ((next() & 1) ? 1 : -1);
        v[i] = (float)(sg * kTwice[idx]) * std::ldexp(1.0f, s - 1);
        nib[i] = (uint8_t)(idx | (sg < 0 && idx != 0 ? 8 : 0));
    }
    const int at = (int)(next() % 32);
    v[at] = (sign < 0 ? -12.0f : 12.0f) * std::ldexp(1.0f, s - 1);
    nib[at] = (uint8_t)(7 | (sign < 0 ? 8 : 0));
    for (int i = 0; i < 16; ++i) codes[i] = (uint8_t)(nib[2 * i] | (nib[2 * i + 1] << 4));
}

int main(int argc, char** argv) {
    const int trials = argc > 1 ? std::atoi(argv[1]) : 20000;
    const int max_spread = 14;
    std::vector<float> hq((size_t)trials * 16 * 128), hk((size_t)trials * 8 * 128), ho((size_t)trials * 128);
    std::vector<uint8_t> hqc((size_t)trials * 16 * 64), hkc((size_t)trials * 8 * 64);
    std::vector<uint32_t> hqs((size_t)trials * 16), hks((size_t)trials * 8);
    std::vector<float> ho2((size_t)trials * 128);
    float *dq, *dk, *dout, *dout2;
    uint8_t *dqc, *dkc;
    uint32_t *dqs, *dks;
    CHECK(cudaMalloc(&dqc, hqc.size()));
    CHECK(cudaMalloc(&dkc, hkc.size()));
    CHECK(cudaMalloc(&dqs, hqs.size() * 4));
    CHECK(cudaMalloc(&dks, hks.size() * 4));
    CHECK(cudaMalloc(&dout2, ho2.size() * 4));
    CHECK(cudaMalloc(&dq, hq.size() * 4));
    CHECK(cudaMalloc(&dk, hk.size() * 4));
    CHECK(cudaMalloc(&dout, ho.size() * 4));
    std::printf("spread  dots  bf16-miss  nvf4-miss  (adversarial half: one sign, top codes)\n");
    for (int spread = 0; spread <= max_spread; ++spread) {
        // Exponent sums Eq_b + Ek_b over the four blocks span exactly `spread` (split between the
        // two operands at random); the base exponent varies across trials.
        std::vector<int> qs((size_t)trials * 16 * 4), ksx((size_t)trials * 8 * 4);
        for (int tr = 0; tr < trials; ++tr) {
            const bool adv = tr % 2 == 0;
            const int base = (int)(next() % 40) - 30;
            const int qspan = (int)(next() % (spread + 1));
            const int kspan = spread - qspan;
            for (int h = 0; h < 16; ++h) {
                for (int b = 0; b < 4; ++b) {
                    int s = base + (b == 0 ? 0 : b == 3 ? qspan : (int)(next() % (qspan + 1)));
                    if (adv) s = base + (b == 0 ? 0 : qspan);
                    qs[((size_t)tr * 16 + h) * 4 + b] = s;
                    block(&hq[(((size_t)tr * 16 + h) * 128) + b * 32], &hqc[((size_t)tr * 16 + h) * 64 + b * 16], s, adv ? 1 : 0, adv);
                    reinterpret_cast<uint8_t*>(&hqs[(size_t)tr * 16 + h])[b] = (uint8_t)(s + 127);
                }
            }
            for (int j = 0; j < 8; ++j) {
                for (int b = 0; b < 4; ++b) {
                    int s = (b == 0 ? 0 : b == 3 ? kspan : (int)(next() % (kspan + 1)));
                    if (adv) s = b == 0 ? 0 : kspan;
                    ksx[((size_t)tr * 8 + j) * 4 + b] = s;
                    block(&hk[(((size_t)tr * 8 + j) * 128) + b * 32], &hkc[((size_t)tr * 8 + j) * 64 + b * 16], s, adv ? 1 : 0, adv);
                    reinterpret_cast<uint8_t*>(&hks[(size_t)tr * 8 + j])[b] = (uint8_t)(s + 127);
                }
            }
        }
        CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
        probe<<<trials, 32>>>(dq, dk, dout);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(ho.data(), dout, ho.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(dqc, hqc.data(), hqc.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dkc, hkc.data(), hkc.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dqs, hqs.data(), hqs.size() * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice));
        probe_nvf4<<<trials, 32>>>(dqc, dqs, dkc, dks, dout2);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(ho2.data(), dout2, ho2.size() * 4, cudaMemcpyDeviceToHost));
        long long dots = 0, bad = 0, bad2 = 0, inexact_ref = 0;
        for (int tr = 0; tr < trials; ++tr) {
            for (int h = 0; h < 16; ++h) {
                for (int j = 0; j < 8; ++j) {
                    // Exact: every value is an integer times 2^(s-1); scale to the smallest unit.
                    int emin = 1 << 30;
                    for (int b = 0; b < 4; ++b) {
                        int e = qs[((size_t)tr * 16 + h) * 4 + b] + ksx[((size_t)tr * 8 + j) * 4 + b] - 2;
                        if (e < emin) emin = e;
                    }
                    __int128 sum = 0;
                    for (int d = 0; d < 128; ++d) {
                        const float a = hq[((size_t)tr * 16 + h) * 128 + d], c = hk[((size_t)tr * 8 + j) * 128 + d];
                        const double p = (double)a * (double)c;  // exact: 4 + 4 significant bits
                        sum += (__int128)std::ldexp(p, -emin);
                    }
                    const double exact = std::ldexp((double)sum, emin);
                    const float got = ho[(size_t)tr * 128 + h * 8 + j];
                    if ((double)(float)exact != exact) ++inexact_ref;
                    ++dots;
                    if ((double)got != exact) ++bad;
                    if ((double)ho2[(size_t)tr * 128 + h * 8 + j] != exact) ++bad2;
                }
            }
        }
        std::printf("%6d %8lld %10lld %10lld   (exact value not a binary32: %lld)\n", spread, dots, bad, bad2, inexact_ref);
    }
    return 0;
}
