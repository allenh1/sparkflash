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

// gb10-hostw-multirow: does one launch that reads a host-weight projection once for every verify
// row beat one launch a row? (D24 in docs/next-optimization-levers.md.)
//
//  The shapes are DeepSeek V4.1 Flash's compressor pair: wkv and wgate, 512 columns each over the
//  5120-wide hidden state, B12x-tiled BF16 weights, f32 activations and outputs. L2 is flushed
//  before every timed launch, so the weights come from DRAM as they do in a decode step.
//
//    m1    today's path: the M = 1 body once a row (grid cols/32 x rows), two launches
//    d24   the committed opt_rows_hostw_bf16w_f32o_mr body: one warp a weight tile, every row
//    fix   the same one-launch grid with each K chunk of the rows' activations staged by 16 B
//          loads issued together, and the weight pipeline running across chunk boundaries
//    floor a plain streaming read of the same weight bytes over the whole GPU
//
//  Every variant keeps a column's ascending-K chain, so the "bits" column must read "same".
//  Build: nvcc -O3 -arch=sm_121a -std=c++17 -o gb10-hostw-multirow gb10-hostw-multirow.cu

#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)

constexpr uint32_t QB = 32, TILE = 1024, LANEV = 32, PIPE = 4;

__device__ __forceinline__ uint4 ld128(const void *p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float bitsf(uint32_t b) { return __uint_as_float(b); }

__device__ __forceinline__ void blk(const uint4 *b, const float *a, float &acc) {
    const uint32_t *w = reinterpret_cast<const uint32_t *>(b);
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        const float lo = bitsf((w[i] & 0xffffu) << 16), hi = bitsf(w[i] & 0xffff0000u);
        acc = __fadd_rn(acc, __fmul_rn(a[2 * i], lo));
        acc = __fadd_rn(acc, __fmul_rn(a[2 * i + 1], hi));
    }
}

// today's M = 1 body, one row per blockIdx.y
template <uint32_t PIPE>
__global__ void __launch_bounds__(32) k_m1(const float *a_all, const __nv_bfloat16 *w, float *out,
                                           uint32_t cols, uint32_t inner) {
    extern __shared__ __align__(16) float av[];
    const uint32_t lane = threadIdx.x, y = blockIdx.y;
    const uint4 *src = reinterpret_cast<const uint4 *>(a_all + (uint64_t)y * inner);
    for (uint32_t g = lane; g < inner / 4; g += 32) reinterpret_cast<uint4 *>(av)[g] = src[g];
    __syncwarp();
    const uint32_t kb_n = inner / QB, col = blockIdx.x * 32 + lane;
    const __nv_bfloat16 *column = w + (uint64_t)blockIdx.x * kb_n * TILE + lane * LANEV;
    uint4 pre[PIPE][4];
#pragma unroll
    for (uint32_t p = 0; p < PIPE; ++p)
#pragma unroll
        for (uint32_t v = 0; v < 4; ++v) pre[p][v] = ld128(reinterpret_cast<const uint4 *>(column + p * TILE) + v);
    float acc = 0.f;
    for (uint32_t b = 0; b < kb_n; b += PIPE) {
#pragma unroll
        for (uint32_t p = 0; p < PIPE; ++p) {
            blk(pre[p], av + (b + p) * QB, acc);
            const uint32_t nx = b + p + PIPE;
            if (nx < kb_n)
#pragma unroll
                for (uint32_t v = 0; v < 4; ++v) pre[p][v] = ld128(reinterpret_cast<const uint4 *>(column + nx * TILE) + v);
        }
    }
    out[(uint64_t)y * cols + col] = acc;
}

// committed D24 body (row-table/ring addressing dropped: plain [rows][cols] outputs)
__global__ void __launch_bounds__(32) k_d24(const float *__restrict__ a_all, const __nv_bfloat16 *__restrict__ w0,
                                            const __nv_bfloat16 *__restrict__ w1, float *out0, float *out1,
                                            uint32_t cols, uint32_t inner, uint32_t rows) {
    const uint32_t n_tiles = cols / 32;
    const bool second = blockIdx.x >= n_tiles;
    const uint32_t tile_n = second ? blockIdx.x - n_tiles : blockIdx.x;
    const __nv_bfloat16 *w = second ? w1 : w0;
    float *ob = second ? out1 : out0;
    const uint32_t lane = threadIdx.x, col = tile_n * 32 + lane, k_blocks = inner / QB;
    const __nv_bfloat16 *column = w + (uint64_t)tile_n * k_blocks * TILE + lane * LANEV;
    __shared__ __align__(16) float s_a[8][32];
    for (uint32_t y0 = 0; y0 < rows; y0 += 8) {
        const uint32_t live = rows - y0 < 8 ? rows - y0 : 8;
        float acc[8];
#pragma unroll
        for (uint32_t y = 0; y < 8; ++y) acc[y] = 0.f;
        uint4 pre[PIPE][4];
#pragma unroll
        for (uint32_t p = 0; p < PIPE; ++p)
            if (p < k_blocks)
#pragma unroll
                for (uint32_t v = 0; v < 4; ++v) pre[p][v] = ld128(reinterpret_cast<const uint4 *>(column + p * TILE) + v);
        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            const uint32_t p = kb & (PIPE - 1), k_base = kb * 32;
            for (uint32_t y = 0; y < live; ++y) s_a[y][lane] = __ldg(a_all + (uint64_t)(y0 + y) * inner + k_base + lane);
            __syncwarp();
            const uint32_t *words = reinterpret_cast<const uint32_t *>(pre[p]);
#pragma unroll
            for (uint32_t i = 0; i < 16; ++i) {
                const float lo = bitsf((words[i] & 0xffffu) << 16), hi = bitsf(words[i] & 0xffff0000u);
#pragma unroll
                for (uint32_t y = 0; y < 8; ++y)
                    if (y < live) {
                        acc[y] = __fadd_rn(acc[y], __fmul_rn(s_a[y][2 * i], lo));
                        acc[y] = __fadd_rn(acc[y], __fmul_rn(s_a[y][2 * i + 1], hi));
                    }
            }
            const uint32_t next = kb + PIPE;
            if (next < k_blocks)
#pragma unroll
                for (uint32_t v = 0; v < 4; ++v) pre[p][v] = ld128(reinterpret_cast<const uint4 *>(column + next * TILE) + v);
        }
        for (uint32_t y = 0; y < live; ++y) ob[(uint64_t)(y0 + y) * cols + col] = acc[y];
    }
}

// The same one-launch, weight-sharing grid done properly: each K chunk of every row's activations
// is staged with 16 B loads issued together (one round trip a chunk, not one a K block), and the
// weight pipeline runs straight across chunk boundaries. Rows are a template bound so acc stays
// in registers. Same per-column ascending-K chain as k_m1, so bit-identical.
template <uint32_t R, uint32_t KC, uint32_t P>
__global__ void __launch_bounds__(32) k_fix(const float *__restrict__ a_all, const __nv_bfloat16 *__restrict__ w0,
                                            const __nv_bfloat16 *__restrict__ w1, float *out0, float *out1,
                                            uint32_t cols, uint32_t inner, uint32_t rows) {
    __shared__ __align__(16) float s_a[R][KC * QB];
    const uint32_t n_tiles = cols / 32;
    const bool second = blockIdx.x >= n_tiles;
    const uint32_t tile_n = second ? blockIdx.x - n_tiles : blockIdx.x;
    const __nv_bfloat16 *w = second ? w1 : w0;
    float *ob = second ? out1 : out0;
    const uint32_t lane = threadIdx.x, col = tile_n * 32 + lane, kb_n = inner / QB;
    const __nv_bfloat16 *column = w + (uint64_t)tile_n * kb_n * TILE + lane * LANEV;
    float acc[R];
#pragma unroll
    for (uint32_t y = 0; y < R; ++y) acc[y] = 0.f;
    uint4 pre[P][4];
#pragma unroll
    for (uint32_t p = 0; p < P; ++p)
#pragma unroll
        for (uint32_t v = 0; v < 4; ++v) pre[p][v] = ld128(reinterpret_cast<const uint4 *>(column + p * TILE) + v);
    for (uint32_t c0 = 0; c0 < kb_n; c0 += KC) {
        __syncwarp();
        const uint32_t vec = KC * QB / 4;  // uint4 per row per chunk
        for (uint32_t y = 0; y < R; ++y) {
            if (y < rows) {
                const uint4 *src = reinterpret_cast<const uint4 *>(a_all + (uint64_t)y * inner + c0 * QB);
#pragma unroll 4
                for (uint32_t g = lane; g < vec; g += 32) reinterpret_cast<uint4 *>(s_a[y])[g] = src[g];
            }
        }
        __syncwarp();
        for (uint32_t k = 0; k < KC; k += P) {
#pragma unroll
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t kb = c0 + k + p;
                const uint32_t *words = reinterpret_cast<const uint32_t *>(pre[p]);
#pragma unroll
                for (uint32_t i = 0; i < 16; ++i) {
                    const float lo = bitsf((words[i] & 0xffffu) << 16), hi = bitsf(words[i] & 0xffff0000u);
#pragma unroll
                    for (uint32_t y = 0; y < R; ++y) {
                        acc[y] = __fadd_rn(acc[y], __fmul_rn(s_a[y][(k + p) * QB + 2 * i], lo));
                        acc[y] = __fadd_rn(acc[y], __fmul_rn(s_a[y][(k + p) * QB + 2 * i + 1], hi));
                    }
                }
                const uint32_t nx = kb + P;
                if (nx < kb_n)
#pragma unroll
                    for (uint32_t v = 0; v < 4; ++v) pre[p][v] = ld128(reinterpret_cast<const uint4 *>(column + nx * TILE) + v);
            }
        }
    }
#pragma unroll
    for (uint32_t y = 0; y < R; ++y)
        if (y < rows) ob[(uint64_t)y * cols + col] = acc[y];
}

__global__ void k_floor(const uint4 *w, size_t n16, uint32_t *sink) {
    uint32_t x = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = ld128(w + i);
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x12345678u) *sink = x;
}

__global__ void k_flush(uint4 *buf, size_t n16) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = buf[i]; v.x += 1; buf[i] = v;
    }
}

int main(int argc, char **argv) {
    const uint32_t inner = 5120, cols = 512, ITER = argc > 1 ? atoi(argv[1]) : 200;
    const size_t wn = (size_t)cols * inner;
    std::vector<uint16_t> hw0(wn), hw1(wn);
    std::vector<float> ha(8 * inner);
    uint32_t s = 12345;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    for (auto &v : hw0) v = (uint16_t)(0x3c00 + (rnd() >> 22) - 512) ^ ((rnd() & 1) << 15);
    for (auto &v : hw1) v = (uint16_t)(0x3c00 + (rnd() >> 22) - 512) ^ ((rnd() & 1) << 15);
    for (auto &v : ha) v = ((int)(rnd() >> 16) - 32768) / 4096.0f;
    __nv_bfloat16 *w0, *w1; float *a, *o0, *o1, *r0, *r1; uint4 *fl; uint32_t *sink;
    const size_t flush16 = (64ull << 20) / 16;
    CK(cudaMalloc(&w0, wn * 2)); CK(cudaMalloc(&w1, wn * 2)); CK(cudaMalloc(&a, ha.size() * 4));
    CK(cudaMalloc(&o0, 8 * cols * 4)); CK(cudaMalloc(&o1, 8 * cols * 4)); CK(cudaMalloc(&r0, 8 * cols * 4)); CK(cudaMalloc(&r1, 8 * cols * 4));
    CK(cudaMalloc(&fl, flush16 * 16)); CK(cudaMalloc(&sink, 4)); CK(cudaMemset(fl, 0, flush16 * 16));
    CK(cudaMemcpy(w0, hw0.data(), wn * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w1, hw1.data(), wn * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(a, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaFuncSetAttribute(k_m1<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, inner * 4));
    CK(cudaFuncSetAttribute(k_m1<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, inner * 4));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timed = [&](auto launch) {
        std::vector<float> t;
        for (uint32_t i = 0; i < ITER; ++i) {
            k_flush<<<192, 256>>>(fl, flush16);
            CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1000.f);
        }
        CK(cudaGetLastError());
        std::sort(t.begin(), t.end());
        return std::make_pair(t[t.size() / 2], t[t.size() / 10]);
    };
    auto fl_t = timed([&] { k_floor<<<192, 256>>>(reinterpret_cast<const uint4 *>(w0), wn * 2 / 16, sink);
                            k_floor<<<192, 256>>>(reinterpret_cast<const uint4 *>(w1), wn * 2 / 16, sink); });
    printf("DRAM floor (two 5.24 MB weights, cold L2): med %.1f us  p10 %.1f us  (%.0f GB/s)\n", fl_t.first, fl_t.second,
           2.0 * wn * 2 / (fl_t.first * 1e3));
    printf("rows |   m1 (2 launches)  | m1 P16 |   d24 (committed)  | fix P4 | fix P8 | fix P16 | bits d24 fix\n");
    for (uint32_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 8u}) {
        auto m1_16 = timed([&] { k_m1<16><<<dim3(cols / 32, rows), 32, inner * 4>>>(a, w0, o0, cols, inner);
                              k_m1<16><<<dim3(cols / 32, rows), 32, inner * 4>>>(a, w1, o1, cols, inner); });
        auto m1 = timed([&] { k_m1<4><<<dim3(cols / 32, rows), 32, inner * 4>>>(a, w0, r0, cols, inner);
                              k_m1<4><<<dim3(cols / 32, rows), 32, inner * 4>>>(a, w1, r1, cols, inner); });
        auto d24 = timed([&] { k_d24<<<2 * cols / 32, 32>>>(a, w0, w1, o0, o1, cols, inner, rows); });
        CK(cudaDeviceSynchronize());
        std::vector<float> A(rows * cols * 2), B(rows * cols * 2);
        auto cmp = [&]() {
            CK(cudaMemcpy(A.data(), r0, rows * cols * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(A.data() + rows * cols, r1, rows * cols * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(B.data(), o0, rows * cols * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(B.data() + rows * cols, o1, rows * cols * 4, cudaMemcpyDeviceToHost));
            return memcmp(A.data(), B.data(), A.size() * 4) == 0;
        };
        const bool d24_ok = cmp();
        auto launch_fix = [&](auto kern) { return timed([&] { kern<<<2 * cols / 32, 32>>>(a, w0, w1, o0, o1, cols, inner, rows); }); };
        auto f4 = rows <= 4 ? launch_fix(k_fix<4, 32, 4>) : launch_fix(k_fix<8, 32, 4>);
        auto f8 = rows <= 4 ? launch_fix(k_fix<4, 32, 8>) : launch_fix(k_fix<8, 32, 8>);
        auto f16 = rows <= 4 ? launch_fix(k_fix<4, 32, 16>) : launch_fix(k_fix<8, 32, 16>);
        CK(cudaDeviceSynchronize());
        const bool fix_ok = cmp();
        printf("%4u | %7.1f (p10 %5.1f) | %6.1f | %7.1f (p10 %6.1f) | %6.1f | %6.1f | %7.1f | %s %s\n", rows, m1.first, m1.second,
               m1_16.first, d24.first, d24.second, f4.first, f8.first, f16.first, d24_ok ? "same" : "DIFF", fix_ok ? "same" : "DIFF");
    }
    return 0;
}
