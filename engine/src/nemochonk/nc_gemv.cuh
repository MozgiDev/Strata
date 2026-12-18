// src/nemochonk/nc_gemv.cuh - y[t] = act(W x[t]) for the layout of nc_quant.hpp, T = 1..4 vectors in one pass.
#pragma once
#include "nc_quant.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
namespace nemochonk {
enum { kActNone = 0, kActReluSq = 1 };
__device__ __forceinline__ float crelu2(float x) {
    const float t = 16.f * tanhf(fmaxf(x, 0.f) * 0.0625f);
    return t * t;
}
template <int B> __device__ __forceinline__ float nc_val(const uint32_t* w, int i) {
    const int bit = i * B, k = bit >> 5, sh = bit & 31;
    if (B == 8) return (float) (signed char) (w[k] >> sh);
    if (sh + B <= 32) return (float) ((int) (w[k] << (32 - B - sh)) >> (32 - B));
    return (float) ((int) ((w[k] >> sh | w[k + 1] << (32 - sh)) << (32 - B)) >> (32 - B));
}
/// One warp's 32 rows.  x points to [T][ldx] floats (shared or global).
template <int B, int T, class X>
__device__ __forceinline__ void gemv_rows(const uint32_t* __restrict__ w, const X* __restrict__ x, int ldx, int nsb, float (&y)[T]) {
#pragma unroll
    for (int t = 0; t < T; ++t) y[t] = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
        if (B == 16) {
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                const uint32_t u0 = w[32 * i], u1 = w[32 * (i + 1)];
                const float a = __uint_as_float(u0 << 16), b = __uint_as_float(u0 & 0xffff0000u);
                const float c = __uint_as_float(u1 << 16), d = __uint_as_float(u1 & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 v = *(const float4*) (x + t * ldx + 64 * sb + 2 * i);
                    y[t] = fmaf(a, v.x, fmaf(b, v.y, fmaf(c, v.z, fmaf(d, v.w, y[t]))));
                }
            }
            w += 32 * 32;
            continue;
        }
        const uint32_t s2 = w[0];
        w += 32;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[B + 1];
#pragma unroll
            for (int i = 0; i < B; ++i) q[i] = w[32 * i];
            w += 32 * B;
            const float s = __half2float(__ushort_as_half((unsigned short) (h ? s2 >> 16 : s2 & 0xffff)));
            float a[T];
#pragma unroll
            for (int t = 0; t < T; ++t) a[t] = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const float v0 = nc_val<B>(q, i), v1 = nc_val<B>(q, i + 1), v2 = nc_val<B>(q, i + 2), v3 = nc_val<B>(q, i + 3);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 v = *(const float4*) (x + t * ldx + 64 * sb + 32 * h + i);
                    a[t] = fmaf(v0, v.x, fmaf(v1, v.y, fmaf(v2, v.z, fmaf(v3, v.w, a[t]))));
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) y[t] = fmaf(a[t], s, y[t]);
        }
    }
    if (B != 16)
#pragma unroll
        for (int t = 0; t < T; ++t) y[t] *= 1.f / kScaleMul;
}
constexpr int kGvThreads = 256;
/// SH: x is copied to shared memory first (T * cols <= 12288 floats)
template <int B, int T, int ACT, bool SH>
__global__ void k_gemv(const uint32_t* __restrict__ W, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int rows, int nsb) {
    extern __shared__ float4 sx[];
    x += (size_t) blockIdx.y * T * ldx; y += (size_t) blockIdx.y * T * ldy;   // chunks of T rows of a longer window
    const int tid = threadIdx.x, g = blockIdx.x * (kGvThreads / 32) + (tid >> 5), row = g * 32 + (tid & 31);
    const int n = nsb * 64;
    if (SH) {
        for (int i = tid; i < T * n / 4; i += kGvThreads) {
            const int t = i / (n / 4);
            sx[i] = *(const float4*) (x + t * ldx + (i - t * (n / 4)) * 4);
        }
        __syncthreads();
    }
    if (g * 32 >= rows) return;
    float a[T];
    const uint32_t* w = W + (size_t) g * nsb * sb_words(B) * 32 + (tid & 31);
    if (SH) gemv_rows<B, T>(w, (const float*) sx, n, nsb, a);
    else gemv_rows<B, T>(w, x, ldx, nsb, a);
    if (row < rows)
#pragma unroll
        for (int t = 0; t < T; ++t) y[t * ldy + row] = ACT == kActReluSq ? crelu2(a[t]) : a[t];
}
/// Version 2: KS warps of a block share one group of 32 rows, each taking 1/KS of the columns; their sums meet in shared
/// memory.  Small matrices (3072 rows: 96 groups) then fill the 28 SMs.
template <int B, int T, int ACT, bool SH, int KS>
__global__ void __launch_bounds__(kGvThreads) k_gemv2(const uint32_t* __restrict__ W, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int rows, int nsb) {
    extern __shared__ float4 sx[];
    x += (size_t) blockIdx.y * T * ldx; y += (size_t) blockIdx.y * T * ldy;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int g = blockIdx.x * (8 / KS) + wp / KS, k = wp % KS, n = nsb * 64;
    if (SH) {
        for (int i = tid; i < T * n / 4; i += kGvThreads) {
            const int t = i / (n / 4);
            sx[i] = *(const float4*) (x + t * ldx + (i - t * (n / 4)) * 4);
        }
        __syncthreads();
    }
    const int sb0 = nsb * k / KS, sb1 = nsb * (k + 1) / KS;
    const bool ok = g * 32 < rows;
    float a[T];
#pragma unroll
    for (int t = 0; t < T; ++t) a[t] = 0.f;
    if (ok) {
        const uint32_t* w = W + ((size_t) g * nsb + sb0) * sb_words(B) * 32 + lane;
        if (SH) gemv_rows<B, T>(w, (const float*) sx + 64 * sb0, n, sb1 - sb0, a);
        else gemv_rows<B, T>(w, x + 64 * sb0, ldx, sb1 - sb0, a);
    }
    if (KS > 1) {
        float* red = (float*) sx;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) red[(wp * T + t) * 32 + lane] = a[t];
        __syncthreads();
        if (k != 0) return;
#pragma unroll
        for (int j = 1; j < KS; ++j)
#pragma unroll
            for (int t = 0; t < T; ++t) a[t] += red[((wp + j) * T + t) * 32 + lane];
    }
    const int row = g * 32 + lane;
    if (ok && row < rows)
#pragma unroll
        for (int t = 0; t < T; ++t) y[t * ldy + row] = ACT == kActReluSq ? crelu2(a[t]) : a[t];
}
/// Version 3, for x too large for shared memory (T * cols > 12288 floats, e.g. the dense FFN's w2 at T >= 2): x is staged
/// in chunks of 12288 / T columns; within each chunk the KS warps of a row group split the columns as in version 2.
template <int B, int T, int ACT, int KS>
__global__ void __launch_bounds__(kGvThreads) k_gemv3(const uint32_t* __restrict__ W, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int rows, int nsb) {
    extern __shared__ float4 sx[];
    x += (size_t) blockIdx.y * T * ldx; y += (size_t) blockIdx.y * T * ldy;
    constexpr int CW = 12288 / T / 64;   // superblocks per chunk
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int g = blockIdx.x * (8 / KS) + wp / KS, k = wp % KS;
    const bool ok = g * 32 < rows;
    float a[T];
#pragma unroll
    for (int t = 0; t < T; ++t) a[t] = 0.f;
    for (int c0 = 0; c0 < nsb; c0 += CW) {
        const int cn = min(CW, nsb - c0), q = cn * 16;   // float4 per token row of the chunk
        __syncthreads();
        for (int i = tid; i < T * q; i += kGvThreads) {
            const int t = i / q;
            sx[i] = *(const float4*) (x + t * ldx + c0 * 64 + (i - t * q) * 4);
        }
        __syncthreads();
        const int s0 = cn * k / KS, s1 = cn * (k + 1) / KS;
        if (ok && s1 > s0) {
            float b[T];
            gemv_rows<B, T>(W + ((size_t) g * nsb + c0 + s0) * sb_words(B) * 32 + lane, (const float*) sx + 64 * s0, cn * 64, s1 - s0, b);
#pragma unroll
            for (int t = 0; t < T; ++t) a[t] += b[t];
        }
    }
    if (KS > 1) {
        float* red = (float*) sx;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) red[(wp * T + t) * 32 + lane] = a[t];
        __syncthreads();
        if (k != 0) return;
#pragma unroll
        for (int j = 1; j < KS; ++j)
#pragma unroll
            for (int t = 0; t < T; ++t) a[t] += red[((wp + j) * T + t) * 32 + lane];
    }
    const int row = g * 32 + lane;
    if (ok && row < rows)
#pragma unroll
        for (int t = 0; t < T; ++t) y[t * ldy + row] = ACT == kActReluSq ? crelu2(a[t]) : a[t];
}
template <int B, int T, int ACT>
inline void gemv3_launch(const uint32_t* W, const float* x, int ldx, float* y, int ldy, int rows, int cols, int nc, cudaStream_t st) {
    const int groups = (rows + 31) / 32;
    int ks = 1;
    while (ks < 8 && groups * ks < 1536) ks *= 2;
    const int blocks = (groups + 8 / ks - 1) / (8 / ks);
    const size_t sh = (size_t) 12288 * 4;
    switch (ks) {
        case 1: k_gemv3<B, T, ACT, 1><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
        case 2: k_gemv3<B, T, ACT, 2><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
        case 4: k_gemv3<B, T, ACT, 4><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
        default: k_gemv3<B, T, ACT, 8><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
    }
}
template <int B, int T, int ACT, bool SH>
inline void gemv2_launch(const uint32_t* W, const float* x, int ldx, float* y, int ldy, int rows, int cols, int nc, cudaStream_t st) {
    const int groups = (rows + 31) / 32;
    int ks = 1;
    while (ks < 8 && groups * ks < 1536) ks *= 2;
    const int blocks = (groups + 8 / ks - 1) / (8 / ks);
    const size_t red = (size_t) 8 * T * 32 * 4, sh = SH ? std::max((size_t) T * cols * 4, red) : (ks > 1 ? red : 0);
    switch (ks) {
        case 1: k_gemv2<B, T, ACT, SH, 1><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
        case 2: k_gemv2<B, T, ACT, SH, 2><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
        case 4: k_gemv2<B, T, ACT, SH, 4><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
        default: k_gemv2<B, T, ACT, SH, 8><<<dim3(blocks, nc), kGvThreads, sh, st>>>(W, x, ldx, y, ldy, rows, cols / 64); break;
    }
}
template <int B, int T, int ACT>
inline void gemv_launch(const uint32_t* W, const float* x, int ldx, float* y, int ldy, int rows, int cols, int nc, cudaStream_t st) {
    static const int v = getenv("NC_GV1") ? 1 : 2;
    if (v == 2) {
        static const bool v3 = !getenv("NC_GV3_OFF");
        if (T * cols <= 12288) gemv2_launch<B, T, ACT, true>(W, x, ldx, y, ldy, rows, cols, nc, st);
        else if (v3) gemv3_launch<B, T, ACT>(W, x, ldx, y, ldy, rows, cols, nc, st);
        else gemv2_launch<B, T, ACT, false>(W, x, ldx, y, ldy, rows, cols, nc, st);
        return;
    }
    const int blocks = (rows + kGvThreads - 1) / kGvThreads;
    if (T * cols <= 9216) k_gemv<B, T, ACT, true><<<dim3(blocks, nc), kGvThreads, (size_t) T * cols * 4, st>>>(W, x, ldx, y, ldy, rows, cols / 64);
    else k_gemv<B, T, ACT, false><<<dim3(blocks, nc), kGvThreads, 0, st>>>(W, x, ldx, y, ldy, rows, cols / 64);
}
template <int B, int ACT>
inline void gemv_t(const uint32_t* W, const float* x, int ldx, float* y, int ldy, int rows, int cols, int T, int nc, cudaStream_t st) {
    switch (T) {
        case 1: gemv_launch<B, 1, ACT>(W, x, ldx, y, ldy, rows, cols, nc, st); break;
        case 2: gemv_launch<B, 2, ACT>(W, x, ldx, y, ldy, rows, cols, nc, st); break;
        case 3: gemv_launch<B, 3, ACT>(W, x, ldx, y, ldy, rows, cols, nc, st); break;
        case 4: gemv_launch<B, 4, ACT>(W, x, ldx, y, ldy, rows, cols, nc, st); break;
        // larger windows (prompts): rounded up; the extra rows read and write the buffers' spare rows (kMaxT rows each)
        case 5: case 6: case 7: case 8: gemv_launch<B, 8, ACT>(W, x, ldx, y, ldy, rows, cols, nc, st); break;
        default: gemv_launch<B, 16, ACT>(W, x, ldx, y, ldy, rows, cols, nc, st); break;
    }
}
inline void gemv(int B, int act, const uint32_t* W, const float* x, int ldx, float* y, int ldy, int rows, int cols, int T, cudaStream_t st) {
    // windows past 16 rows (long prompts): one launch, chunks of 16 rows on the grid's y (the weights read once per chunk;
    // the last chunk's extra rows use the buffers' spare rows)
    int nc = 1;   // (chunks of 32 rows spill registers: 2x slower)
    if (T > 16) { nc = (T + 15) / 16; T = 16; }
#define NC_CASE(b) case b: act ? gemv_t<b, 1>(W, x, ldx, y, ldy, rows, cols, T, nc, st) : gemv_t<b, 0>(W, x, ldx, y, ldy, rows, cols, T, nc, st); break;
    switch (B) { NC_CASE(4) NC_CASE(5) NC_CASE(6) NC_CASE(8) default: NC_CASE(16) }
#undef NC_CASE
}
}  // namespace nemochonk
