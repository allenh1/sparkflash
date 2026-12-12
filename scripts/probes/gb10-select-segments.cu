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

// scripts/probes/gb10-select-segments.cu: decode-math Proposal 5's exactness and speed check.
// nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -Ikernels scripts/probes/gb10-select-segments.cu
// On one GB10 (2026-12-12): 54 cases (ties, -inf, masks, 600 to 262,144 positions), 0 slots differ.
// P5 probe: opt_select_rows vs opt_select_rows_seg + opt_select_rows_merge, every slot compared.
#define SPARK_INSTANCE_OPT_REF_SELECT_HIDDEN 5120
#define SPARK_INSTANCE_OPT_REF_SELECT_INDEX_HEADS 32
#define SPARK_INSTANCE_OPT_REF_SELECT_INDEX_HEAD_DIM 128
#define SPARK_INSTANCE_OPT_REF_SELECT_POSITIONS 2097152
#define SPARK_INSTANCE_OPT_SELECT_ROWS_HIDDEN 5120
#define SPARK_INSTANCE_OPT_SELECT_ROWS_SEG_HIDDEN 5120
#define SPARK_INSTANCE_OPT_SELECT_ROWS_MERGE_HIDDEN 5120
#include "../../kernels/opt_select_sm121.cu"
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
int main() {
    const uint32_t ratio = 4, topk = 512, rows = 4;
    const uint32_t ns[] = {600, 4096, 4097, 4600, 8192, 8193, 20000, 83500, 262144};
    std::mt19937 rng(7);
    long long total_bad = 0, cases = 0;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (uint32_t levels : {1000000u, 64u, 3u}) for (uint32_t mask_mode : {0u, 1u}) for (uint32_t nn : ns) {
        const uint32_t reach = nn + rows;  // the last row's n
        const uint32_t stride = (reach + 3) / 4 * 4, mask_stride = (reach + 31) / 32 + 8;
        const uint32_t scratch_words = reach + (reach + 3) / 4, sel_stride = 1024;
        std::vector<float> sc((size_t)rows * stride);
        for (auto &v : sc) {
            uint32_t r = rng() % levels;
            v = (rng() % 50 == 0) ? -INFINITY : (float)r * 0.37f - 5.0f;
        }
        std::vector<uint32_t> mask((size_t)rows * mask_stride);
        for (auto &m : mask) m = rng() & rng();  // about a quarter set
        float *d_sc; uint32_t *d_mask, *d_scr, *d_a, *d_b;
        CK(cudaMalloc(&d_sc, sc.size() * 4)); CK(cudaMalloc(&d_mask, mask.size() * 4));
        CK(cudaMalloc(&d_scr, (size_t)rows * scratch_words * 4));
        CK(cudaMalloc(&d_a, rows * sel_stride * 4)); CK(cudaMalloc(&d_b, rows * sel_stride * 4));
        CK(cudaMemcpy(d_sc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mask, mask.data(), mask.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_a, 0xEE, rows * sel_stride * 4)); CK(cudaMemset(d_b, 0xEE, rows * sel_stride * 4));
        const uint32_t p0 = nn * ratio - 1;  // row y: n = nn + (y + 1) / 4 ... (p0 + y + 1) / 4
        const uint32_t *mi = mask_mode == 1 ? d_mask : nullptr;
        cudaEventRecord(e0);
        opt_select::opt_select_rows<<<rows, 1024>>>(d_sc, d_a, mi, nullptr, d_scr, rows, p0, ratio, topk, mask_mode, 0, 0,
                                                    stride, sel_stride, mask_stride, scratch_words);
        cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float t_old; cudaEventElapsedTime(&t_old, e0, e1);
        const uint32_t segs = (reach + 4095) / 4096;
        cudaEventRecord(e0);
        opt_select::opt_select_rows_seg<<<dim3(segs, rows), 1024>>>(d_sc, nullptr, d_b, mi, d_scr, p0, ratio, topk, mask_mode,
                                                                   stride, sel_stride, mask_stride, scratch_words);
        opt_select::opt_select_rows_merge<<<rows, 1024>>>(d_sc, nullptr, d_b, mi, d_scr, p0, ratio, topk, mask_mode,
                                                          stride, sel_stride, mask_stride, scratch_words);
        cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float t_new; cudaEventElapsedTime(&t_new, e0, e1);
        CK(cudaGetLastError());
        std::vector<uint32_t> a(rows * sel_stride), b(rows * sel_stride);
        CK(cudaMemcpy(a.data(), d_a, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), d_b, b.size() * 4, cudaMemcpyDeviceToHost));
        long long bad = 0;
        for (uint32_t i = 0; i < rows * sel_stride; ++i) bad += a[i] != b[i];
        total_bad += bad; ++cases;
        printf("levels %7u mask %u n %6u segs %3u: differing %lld  old %.1f us  seg+merge %.1f us\n", levels, mask_mode, nn,
               segs, bad, t_old * 1e3f, t_new * 1e3f);
        cudaFree(d_sc); cudaFree(d_mask); cudaFree(d_scr); cudaFree(d_a); cudaFree(d_b);
    }
    printf("P5PROBE cases %lld differing %lld\n", cases, total_bad);
}
