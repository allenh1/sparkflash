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

// scripts/probes/gb10-fp8-seven-bit.cu: the kill check of docs/decode-math.tex Proposal 3.
// P3 kill check: one dense E4M3 decode GEMV launch on a 10.49 MB plane (cols 10240, inner 1024),
// today's 8-bit tiles vs layout B (regular groups of eight codes in 56 bits, others raw).
// Both kernels feed identical bytes to the same block-scaled MMA; outputs must match bit for bit.
// Copies of the plane rotate so no launch reads a plane from L2.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr uint32_t WARPS = 8, THREADS = 256, NT = 4, KMAX = 8;
constexpr uint32_t COLS = 10240, INNER = 1024, KB = INNER / 32, TILES = COLS / 32, TOKENS = 4;
constexpr uint32_t REC_PAD = 16;

__device__ __forceinline__ void mma_e4m3(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),
          "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
__device__ __forceinline__ uint2 ldcs2(const uint8_t *p) {
    uint2 v; asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ldcs4(const uint8_t *p) {
    uint4 v; asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}

// Activations: row r, K block kb: 32 E4M3 bytes at a + r*INNER + kb*32; scale byte a_s[r*KB + kb].
struct Act { const uint8_t *a; const uint8_t *s; };

__device__ __forceinline__ void load_act(const Act &x, uint32_t kb, uint32_t lane, uint32_t af[4], uint32_t &sfa) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    uint2 lo = g < TOKENS ? __ldg(reinterpret_cast<const uint2 *>(x.a + g * INNER + kb * 32u + t * 8u)) : make_uint2(0, 0);
    af[0] = lo.x; af[1] = 0u; af[2] = lo.y; af[3] = 0u;   // rows g + 8 are past TOKENS
    const uint32_t rs = g + 8u * (lane & 1u);
    sfa = rs < TOKENS ? (uint32_t)__ldg(x.s + rs * KB + kb) : 127u;
}

__device__ __forceinline__ void finish(float acc[NT][4], float *out, uint32_t tile) {
    __shared__ float red[WARPS][NT * 4][32];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (int r = 0; r < (int)NT * 4; ++r) red[warp][r][lane] = acc[r >> 2][r & 3];
    __syncthreads();
    for (uint32_t idx = threadIdx.x; idx < NT * 4u * 32u; idx += THREADS) {
        const uint32_t r = idx >> 5, l = idx & 31u;
        const uint32_t row = (l >> 2) + 8u * ((r & 3u) >> 1);
        const uint32_t col = tile * 32u + 8u * (r >> 2) + 2u * (l & 3u) + (r & 1u);
        if (row >= TOKENS) continue;
        float s = 0.0f;
        for (uint32_t q = 0; q < WARPS; ++q) s += red[q][r][l];
        out[row * COLS + col] = s;
    }
}

// Today: tile (tile, kb) is 1024 bytes, row c of the 32-column tile at c*32, lane loads 8 bytes per j.
extern "C" __global__ void __launch_bounds__(THREADS) gemv_raw(Act x, const uint8_t *__restrict__ w, const uint8_t *__restrict__ ws, float *out) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3u, tile = blockIdx.x;
    const uint8_t *wt = w + (uint64_t)tile * KB * 1024u + g * 32u + t * 8u;
    const uint32_t mine = (KB - warp + WARPS - 1u) / WARPS;
    uint32_t wq[KMAX][2 * NT], wsc[KMAX];
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
        const uint32_t kb = warp + d * WARPS;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) { uint2 v = ldcs2(wt + kb * 1024u + j * 256u); wq[d][2 * j] = v.x; wq[d][2 * j + 1] = v.y; }
        wsc[d] = __ldg(ws + tile * KB + kb);
    }
    float acc[NT][4] = {};
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
        uint32_t af[4], sfa; load_act(x, warp + d * WARPS, lane, af, sfa);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) mma_e4m3(acc[j], af, wq[d][2 * j], wq[d][2 * j + 1], sfa, wsc[d]);
    }
    finish(acc, out, tile);
}

// Layout B. Record (tile, kb) at dir[tile*KB + kb]; its 128 flags at flags[tile*KB + kb] (bit 32j + lane
// set = group raw). Group idx = 32 j + lane (row g + 8 j, bytes 8 t..8 t+7) sits at 7 idx + (raw groups before).
__device__ __forceinline__ uint32_t spread4(uint32_t y) {
    return (y & 0x7Fu) | ((y << 1) & 0x7F00u) | ((y << 2) & 0x7F0000u) | ((y << 3) & 0x7F000000u);
}
__device__ __forceinline__ uint32_t dec7x4(uint32_t r) {
    return ((r & 0x40404040u) << 1) | 0x40404040u | (r & 0x3F3F3F3Fu);
}

extern "C" __global__ void __launch_bounds__(THREADS) gemv_b(Act x, const uint8_t *__restrict__ w, const uint32_t *__restrict__ dir,
                                                             const uint4 *__restrict__ flags, const uint8_t *__restrict__ ws, float *out) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, tile = blockIdx.x;
    const uint32_t mine = (KB - warp + WARPS - 1u) / WARPS;
    uint32_t off[KMAX], wsc[KMAX];
    uint4 fl[KMAX];
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
        const uint32_t rec = tile * KB + warp + d * WARPS;
        off[d] = __ldg(dir + rec); fl[d] = __ldg(flags + rec); wsc[d] = __ldg(ws + rec);
    }
    const uint32_t below = (1u << lane) - 1u;
    uint32_t lo[KMAX][NT][2], hi[KMAX][NT][2], sh[KMAX][NT];
    uint32_t raw_mask[KMAX];
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
        const uint32_t f[4] = {fl[d].x, fl[d].y, fl[d].z, fl[d].w};
        uint32_t before = 0u, rm = 0u;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t pos = off[d] + 7u * (32u * j + lane) + before + __popc(f[j] & below);
            rm |= ((f[j] >> lane) & 1u) << j;
            before += __popc(f[j]);
            const uint4 v = ldcs4(w + (pos & ~15u));
            // pos & 15 <= 15, 8 bytes from there may cross into the next 16: take the next 16 too when needed.
            const uint32_t s = pos & 15u;
            uint4 n = make_uint4(0, 0, 0, 0);
            if (s > 8u) n = ldcs4(w + (pos & ~15u) + 16u);
            const uint32_t wd[8] = {v.x, v.y, v.z, v.w, n.x, n.y, n.z, n.w};
            const uint32_t q = s >> 2;
            uint32_t a0 = wd[0], a1 = wd[1], a2 = wd[2];
#pragma unroll
            for (uint32_t k = 1; k < 4; ++k) if (q == k) { a0 = wd[k]; a1 = wd[k + 1]; a2 = wd[k + 2]; }
            lo[d][j][0] = a0; lo[d][j][1] = a1; hi[d][j][0] = a2; hi[d][j][1] = 0u;
            sh[d][j] = (s & 3u) * 8u;
        }
        raw_mask[d] = rm;
    }
    float acc[NT][4] = {};
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
        uint32_t af[4], sfa; load_act(x, warp + d * WARPS, lane, af, sfa);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t b0 = __funnelshift_r(lo[d][j][0], lo[d][j][1], sh[d][j]);
            const uint32_t b1 = __funnelshift_r(lo[d][j][1], hi[d][j][0], sh[d][j]);
            uint32_t w0 = b0, w1 = b1;
            if (((raw_mask[d] >> j) & 1u) == 0u) {
                w0 = dec7x4(spread4(b0 & 0x0FFFFFFFu));
                w1 = dec7x4(spread4(__funnelshift_r(b0, b1, 28) & 0x0FFFFFFFu));
            }
            mma_e4m3(acc[j], af, w0, w1, sfa, wsc[d]);
        }
    }
    finish(acc, out, tile);
}

// Layout B2: record (tile, kb) = 16 B of flags then the groups, padded to 16 B, at dir2[rec] (16-B units).
// A warp loads its whole record coalesced (16 B a lane, at most 65 vectors) into registers, stages it
// in shared memory, and every lane unpacks its four groups from there.
constexpr uint32_t REC_MAX_V = 65;  // (16 + 1024) / 16
extern "C" __global__ void __launch_bounds__(THREADS) gemv_b2(Act x, const uint4 *__restrict__ w, const uint32_t *__restrict__ dir,
                                                              const uint8_t *__restrict__ ws, float *out) {
    __shared__ uint32_t stage[WARPS][REC_MAX_V * 4 + 4];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, tile = blockIdx.x;
    const uint32_t mine = (KB - warp + WARPS - 1u) / WARPS;
    uint32_t off[KMAX], len[KMAX], wsc[KMAX];
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
        const uint32_t rec = tile * KB + warp + d * WARPS;
        off[d] = __ldg(dir + rec); len[d] = __ldg(dir + rec + 1) - off[d]; wsc[d] = __ldg(ws + rec);
    }
    uint4 v[KMAX][3];
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
#pragma unroll
        for (uint32_t r = 0; r < 3; ++r) {
            const uint32_t i = r * 32u + lane;
            v[d][r] = i < len[d] ? ldcs4(reinterpret_cast<const uint8_t *>(w + off[d] + i)) : make_uint4(0, 0, 0, 0);
        }
    }
    const uint32_t below = (1u << lane) - 1u;
    float acc[NT][4] = {};
    uint32_t *st = stage[warp];
#pragma unroll
    for (uint32_t d = 0; d < KMAX; ++d) if (d < mine) {
        __syncwarp();
#pragma unroll
        for (uint32_t r = 0; r < 3; ++r) {
            const uint32_t i = r * 32u + lane;
            if (i < len[d]) reinterpret_cast<uint4 *>(st)[i] = v[d][r];
        }
        __syncwarp();
        uint32_t af[4], sfa; load_act(x, warp + d * WARPS, lane, af, sfa);
        const uint32_t f[4] = {st[0], st[1], st[2], st[3]};
        uint32_t before = 0u;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t pos = 16u + 7u * (32u * j + lane) + before + __popc(f[j] & below);
            const bool raw = (f[j] >> lane) & 1u;
            before += __popc(f[j]);
            const uint32_t q = pos >> 2, sh = (pos & 3u) * 8u;
            const uint32_t a0 = st[q], a1 = st[q + 1], a2 = st[q + 2];
            const uint32_t b0 = __funnelshift_r(a0, a1, sh), b1 = __funnelshift_r(a1, a2, sh);
            uint32_t w0 = b0, w1 = b1;
            if (!raw) {
                w0 = dec7x4(spread4(b0 & 0x0FFFFFFFu));
                w1 = dec7x4(spread4(__funnelshift_r(b0, b1, 28) & 0x0FFFFFFFu));
            }
            mma_e4m3(acc[j], af, w0, w1, sfa, wsc[d]);
        }
    }
    finish(acc, out, tile);
}

static uint8_t rnd_code(std::mt19937 &r) {
    // exponent-field histogram of the doc's Table (15..8, then <=7 spread over 0..7)
    static const double p[9] = {1.1, 19.2, 32.0, 22.6, 12.4, 6.4, 3.2, 1.6, 1.6};
    std::discrete_distribution<int> dd(p, p + 9);
    int k = dd(r); int e = k < 8 ? 15 - k : (int)(r() % 8);
    int m = r() % 8; if (e == 15 && m == 7) m = 6;
    return (uint8_t)(((r() & 1) << 7) | (e << 3) | m);
}

int main() {
    std::mt19937 rng(7);
    const size_t PLANE = (size_t)TILES * KB * 1024;
    std::vector<uint8_t> raw(PLANE);
    for (auto &b : raw) b = rnd_code(rng);
    // Layout B
    std::vector<uint8_t> packed; std::vector<uint32_t> dir(TILES * KB); std::vector<uint32_t> flags(TILES * KB * 4);
    size_t regular = 0, groups = 0;
    for (uint32_t tile = 0; tile < TILES; ++tile) for (uint32_t kb = 0; kb < KB; ++kb) {
        const uint32_t rec = tile * KB + kb; const uint8_t *src = &raw[(size_t)rec * 1024];
        dir[rec] = (uint32_t)packed.size();
        for (uint32_t idx = 0; idx < 128; ++idx) {
            const uint32_t j = idx / 32, lane = idx % 32, g = lane >> 2, t = lane & 3;
            const uint8_t *grp = src + (g + 8 * j) * 32 + t * 8;
            bool reg = true; for (int i = 0; i < 8; ++i) reg &= (grp[i] & 0x40) != 0;
            ++groups;
            if (reg) {
                ++regular; uint64_t v = 0;
                for (int i = 0; i < 8; ++i) { const uint8_t c = grp[i]; const uint64_t c7 = ((c >> 1) & 0x40) | (c & 0x3F); v |= c7 << (7 * i); }
                for (int i = 0; i < 7; ++i) packed.push_back((uint8_t)(v >> (8 * i)));
            } else {
                flags[rec * 4 + j] |= 1u << lane;
                for (int i = 0; i < 8; ++i) packed.push_back(grp[i]);
            }
        }
    }
    for (uint32_t i = 0; i < 32; ++i) packed.push_back(0);
    while (packed.size() % 256) packed.push_back(0);
    printf("regular groups %.2f%%, packed %.3f MB vs %.3f MB (%.2f bits/weight incl dir+flags)\n", 100.0 * regular / groups,
           packed.size() / 1e6, PLANE / 1e6, (packed.size() + dir.size() * 4 + flags.size() * 4) * 8.0 / PLANE);

    // Layout B2: flags inline, records 16-B aligned, dir2 in 16-B units with one entry past the end.
    std::vector<uint8_t> packed2; std::vector<uint32_t> dir2(TILES * KB + 1);
    {
        size_t at = 0;
        for (uint32_t rec = 0; rec < TILES * KB; ++rec) {
            dir2[rec] = (uint32_t)(packed2.size() / 16);
            for (int j = 0; j < 4; ++j) for (int b = 0; b < 4; ++b) packed2.push_back((uint8_t)(flags[rec * 4 + j] >> (8 * b)));
            const size_t len = (rec + 1 < TILES * KB ? dir[rec + 1] : at) - dir[rec];
            (void)len;
        }
        packed2.clear();
        for (uint32_t rec = 0; rec < TILES * KB; ++rec) {
            dir2[rec] = (uint32_t)(packed2.size() / 16);
            for (int j = 0; j < 4; ++j) for (int b = 0; b < 4; ++b) packed2.push_back((uint8_t)(flags[rec * 4 + j] >> (8 * b)));
            uint32_t raws = 0; for (int j = 0; j < 4; ++j) raws += __builtin_popcount(flags[rec * 4 + j]);
            const size_t len = 896 + raws;
            packed2.insert(packed2.end(), packed.begin() + dir[rec], packed.begin() + dir[rec] + len);
            while (packed2.size() % 16) packed2.push_back(0);
        }
        dir2[TILES * KB] = (uint32_t)(packed2.size() / 16);
        for (int i = 0; i < 64; ++i) packed2.push_back(0);
        printf("layout B2: %.3f MB (%.2f bits/weight incl dir)\n", packed2.size() / 1e6, (packed2.size() + dir2.size() * 4) * 8.0 / PLANE);
    }
    std::vector<uint8_t> act(TOKENS * INNER), as(TOKENS * KB), ws(TILES * KB);
    for (auto &b : act) b = rnd_code(rng) & 0xBF ? rnd_code(rng) : 0x38;
    for (auto &b : as) b = 120 + rng() % 8;
    for (auto &b : ws) b = 110 + rng() % 8;

    const int COPIES = 10;  // > L2
    uint8_t *d_raw, *d_pk, *d_act, *d_as, *d_ws; uint32_t *d_dir; uint4 *d_fl; float *o1, *o2;
    CK(cudaMalloc(&d_raw, PLANE * COPIES)); CK(cudaMalloc(&d_pk, packed.size() * COPIES));
    for (int c = 0; c < COPIES; ++c) {
        CK(cudaMemcpy(d_raw + PLANE * c, raw.data(), PLANE, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pk + packed.size() * c, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d_act, act.size())); CK(cudaMemcpy(d_act, act.data(), act.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_as, as.size())); CK(cudaMemcpy(d_as, as.data(), as.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ws, ws.size())); CK(cudaMemcpy(d_ws, ws.data(), ws.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dir, dir.size() * 4)); CK(cudaMemcpy(d_dir, dir.data(), dir.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_fl, flags.size() * 4)); CK(cudaMemcpy(d_fl, flags.data(), flags.size() * 4, cudaMemcpyHostToDevice));
    uint8_t *d_pk2; uint32_t *d_dir2; float *o3;
    CK(cudaMalloc(&d_pk2, packed2.size() * COPIES));
    for (int c = 0; c < COPIES; ++c) CK(cudaMemcpy(d_pk2 + packed2.size() * c, packed2.data(), packed2.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dir2, dir2.size() * 4)); CK(cudaMemcpy(d_dir2, dir2.data(), dir2.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&o3, TOKENS * COLS * 4));
    CK(cudaMalloc(&o1, TOKENS * COLS * 4)); CK(cudaMalloc(&o2, TOKENS * COLS * 4));
    Act x{d_act, d_as};
    gemv_raw<<<TILES, THREADS>>>(x, d_raw, d_ws, o1);
    gemv_b<<<TILES, THREADS>>>(x, d_pk, d_dir, d_fl, d_ws, o2);
    gemv_b2<<<TILES, THREADS>>>(x, reinterpret_cast<const uint4 *>(d_pk2), d_dir2, d_ws, o3);
    CK(cudaDeviceSynchronize());
    {
        std::vector<float> a(TOKENS * COLS), b(TOKENS * COLS);
        CK(cudaMemcpy(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), o3, b.size() * 4, cudaMemcpyDeviceToHost));
        size_t df = 0; for (size_t i = 0; i < a.size(); ++i) df += memcmp(&a[i], &b[i], 4) != 0;
        printf("B2 outputs differing: %zu of %zu\n", df, a.size());
    }
    std::vector<float> h1(TOKENS * COLS), h2(TOKENS * COLS);
    CK(cudaMemcpy(h1.data(), o1, h1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2.data(), o2, h2.size() * 4, cudaMemcpyDeviceToHost));
    size_t diff = 0; for (size_t i = 0; i < h1.size(); ++i) diff += memcmp(&h1[i], &h2[i], 4) != 0;
    printf("outputs differing: %zu of %zu (sample %g %g)\n", diff, h1.size(), h1[5], h2[5]);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int N = 2000;
    for (int round = 0; round < 5; ++round) {
        float ms[3];
        for (int arm = 0; arm < 3; ++arm) {
            cudaEventRecord(e0);
            for (int i = 0; i < N; ++i) {
                const int c = i % COPIES;
                if (arm == 0) gemv_raw<<<TILES, THREADS>>>(x, d_raw + PLANE * c, d_ws, o1);
                else if (arm == 1) gemv_b<<<TILES, THREADS>>>(x, d_pk + packed.size() * c, d_dir, d_fl, d_ws, o2);
                else gemv_b2<<<TILES, THREADS>>>(x, reinterpret_cast<const uint4 *>(d_pk2 + packed2.size() * c), d_dir2, d_ws, o3);
            }
            cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms[arm], e0, e1);
        }
        const double us0 = ms[0] * 1e3 / N, us1 = ms[1] * 1e3 / N;
        const double us2 = ms[2] * 1e3 / N;
        printf("round %d: raw %.2f us (%.0f GB/s)  layoutB %.2f us (%+.2f%%)  layoutB2 %.2f us (%+.2f%%)\n", round, us0, PLANE / us0 / 1e3, us1, 100.0 * (us1 / us0 - 1), us2, 100.0 * (us2 / us0 - 1));
    }
    CK(cudaGetLastError());
    return 0;
}
