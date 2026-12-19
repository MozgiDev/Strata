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
/// Long windows (T > 16, prompts): a tiled GEMM.  A block owns 64 rows (two groups of 32) and up to 128 rows of x; per
/// half superblock (32 columns) it decodes the 64 x 32 weights once into shared memory, stages x transposed, and each
/// thread accumulates 4 rows x 8 tokens.  The weights are read and decoded once for the whole window.
template <int B, int ACT, int RB>
__global__ void __launch_bounds__(256) k_gemm(const uint32_t* __restrict__ W, const float* __restrict__ x, int ldx, float* __restrict__ y,
                                               int ldy, int rows, int nsb, int T) {
    // split K: blockIdx.y takes a share of the superblocks and adds its sums to y (zeroed first; no activation then)
    const int sbA = nsb * blockIdx.y / gridDim.y, sbB = nsb * (blockIdx.y + 1) / gridDim.y;
    constexpr int BR = RB * 32, RT = BR / 16;   // rows per block, rows per thread
    __shared__ float4 ws4[32 * (BR / 4 + 1)];   // [k][BR rows + 4 pad] as float4
    __shared__ float4 xs4[32 * 33];     // [k][128 tokens + 4 pad]
    float* ws = (float*) ws4;
    float* xs = (float*) xs4;
    constexpr int WL = BR + 4, XL = 132;
    const int tid = threadIdx.x, tr = tid & 15, tt = tid >> 4;
    const int groups = (rows + 31) / 32, g0 = blockIdx.x * RB;
    float acc[RT][8];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    // decode role: row dr of the block, columns dp*NV .. dp*NV+NV-1 of the half
    constexpr int NV = BR / 8;   // values per thread: 8 (64 rows) or 16 (128 rows)
    const int dr = tid % BR, dp = tid / BR, dg = g0 + (dr >> 5), dl = dr & 31;
    const bool dok = dg < groups;
    const uint32_t* wg = W + (size_t) (dok ? dg : 0) * nsb * sb_words(B) * 32 + dl;
    for (int sb = sbA; sb < sbB; ++sb) {
        for (int h = 0; h < 2; ++h) {
            __syncthreads();
            // x: 128 tokens x 32 columns, transposed into xs[k][t]
            for (int i = tid; i < 128 * 8; i += 256) {
                const int t = i >> 3, c4 = i & 7;
                const float4 v = t < T ? *(const float4*) (x + (size_t) t * ldx + sb * 64 + h * 32 + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
                xs[(c4 * 4 + 0) * XL + t] = v.x; xs[(c4 * 4 + 1) * XL + t] = v.y;
                xs[(c4 * 4 + 2) * XL + t] = v.z; xs[(c4 * 4 + 3) * XL + t] = v.w;
            }
            // w: 8 values of row dr
            float v[NV];
            if (!dok) {
#pragma unroll
                for (int j = 0; j < NV; ++j) v[j] = 0.f;
            } else if (B == 16) {
                const uint32_t* w = wg + (size_t) sb * 32 * 32;
#pragma unroll
                for (int j = 0; j < NV; j += 2) {
                    const uint32_t u = w[32 * ((h * 32 + dp * NV + j) >> 1)];
                    v[j] = __uint_as_float(u << 16); v[j + 1] = __uint_as_float(u & 0xffff0000u);
                }
            } else {
                const uint32_t* w = wg + (size_t) sb * sb_words(B) * 32;
                const uint32_t s2 = w[0];
                const float sc = __half2float(__ushort_as_half((unsigned short) (h ? s2 >> 16 : s2 & 0xffff))) * (1.f / kScaleMul);
                uint32_t q[B + 1];
#pragma unroll
                for (int i = 0; i < B; ++i) q[i] = w[32 * (1 + h * B + i)];
                q[B] = 0;
#pragma unroll
                for (int j = 0; j < NV; ++j) v[j] = nc_val<B>(q, dp * NV + j) * sc;
            }
#pragma unroll
            for (int j = 0; j < NV; ++j) ws[(dp * NV + j) * WL + dr] = v[j];
            __syncthreads();
#pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                float av[RT];
#pragma unroll
                for (int i = 0; i < RT; i += 4) {
                    const float4 a = *(const float4*) (ws + k * WL + i * 16 + tr * 4);   // rows i*16 + tr*4 .. + 3
                    av[i] = a.x; av[i + 1] = a.y; av[i + 2] = a.z; av[i + 3] = a.w;
                }
                const float4 b0 = *(const float4*) (xs + k * XL + tt * 8), b1 = *(const float4*) (xs + k * XL + tt * 8 + 4);
                const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < RT; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int row = g0 * 32 + (i & ~3) * 16 + tr * 4 + (i & 3);
        if (row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = tt * 8 + j;
            if (t < T) {
                if (gridDim.y > 1) atomicAdd(y + (size_t) t * ldy + row, acc[i][j]);
                else y[(size_t) t * ldy + row] = ACT == kActReluSq ? crelu2(acc[i][j]) : acc[i][j];
            }
        }
    }
}
/// The window's x quantized once per call for k_gemm8 (NC_GEMM8_PRE): int8 [T][cols] and one scale per 32 columns.
struct Gemm8Scratch { int8_t* q = nullptr; float* d = nullptr; size_t cap = 0; };
inline Gemm8Scratch& gemm8_scratch() { static Gemm8Scratch s; return s; }
/// Call once before any graph capture: room for T rows of up to cols columns.
inline void gemm8_init(int T, int cols) {
    Gemm8Scratch& s = gemm8_scratch();
    if (s.q) return;
    s.cap = (size_t) T * cols;
    if (cudaMalloc(&s.q, s.cap) != cudaSuccess || cudaMalloc(&s.d, s.cap / 32 * sizeof(float)) != cudaSuccess) { s.q = nullptr; s.d = nullptr; s.cap = 0; cudaGetLastError(); }
}
/// One warp per 32 columns of one row: absmax, scale, int8.
__global__ void k_qx(const float* __restrict__ x, int ldx, int cols, int8_t* __restrict__ q, float* __restrict__ d, int T) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31, nb = cols / 32;
    if (g >= T * nb) return;
    const int t = g / nb, b = g % nb;
    const float v = x[(size_t) t * ldx + b * 32 + l];
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    q[(size_t) t * cols + b * 32 + l] = (int8_t) __float2int_rn(m > 0.f ? v * (127.f / m) : 0.f);
    if (l == 0) d[(size_t) t * nb + b] = m / 127.f;
}
/// NC_GEMM8: the same tiles in integers.  Per half-superblock (32 columns): x is quantized per token to int8 (absmax /
/// 127), the weights' B-bit codes (B <= 8) are int8 as they are, dp4a sums 4 products at a time; each 32-column block
/// adds its integer sums times both scales.  64 or 128 rows x 128 tokens per block, like k_gemm.
template <int B> __device__ __forceinline__ int nc_ival(const uint32_t* w, int i) {
    const int bit = i * B, k = bit >> 5, sh = bit & 31;
    if (B == 8) return (int) (signed char) (w[k] >> sh);
    if (sh + B <= 32) return (int) (w[k] << (32 - B - sh)) >> (32 - B);
    return (int) ((w[k] >> sh | w[k + 1] << (32 - sh)) << (32 - B)) >> (32 - B);
}
template <int B, int ACT, int RB, bool PRE>
__global__ void __launch_bounds__(256) k_gemm8(const uint32_t* __restrict__ W, const float* __restrict__ x, int ldx, float* __restrict__ y,
                                                int ldy, int rows, int nsb, int T, const int8_t* __restrict__ xq = nullptr, const float* __restrict__ xd = nullptr) {
    constexpr int BR = RB * 32, RT = BR / 16, WL = BR + 4, XL = 132, NV = BR / 8;
    __shared__ int4 ws4[8 * WL / 4];   // [word k 0..7][row]: 4 int8 codes of columns 4k..4k+3
    __shared__ int4 xs4[8 * XL / 4];   // [word k][token]
    __shared__ __align__(16) float sw[BR];
    __shared__ __align__(16) float dx[128];
    int* ws = (int*) ws4;
    int* xs = (int*) xs4;
    const int tid = threadIdx.x, tr = tid & 15, tt = tid >> 4;
    const int groups = (rows + 31) / 32, g0 = blockIdx.x * RB;
    float acc[RT][8];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    const int dr = tid % BR, dp = tid / BR, dg = g0 + (dr >> 5), dl = dr & 31;
    const bool dok = dg < groups;
    const uint32_t* wg = W + (size_t) (dok ? dg : 0) * nsb * sb_words(B) * 32 + dl;
    for (int sb = 0; sb < nsb; ++sb) {
        for (int h = 0; h < 2; ++h) {
            __syncthreads();
            if (PRE) {   // x already int8: token t = tid / 2, 4 words each
                const int t = tid >> 1, hw = tid & 1, cols = nsb * 64;
                int4 v = make_int4(0, 0, 0, 0);
                if (t < T) v = *(const int4*) (xq + (size_t) t * cols + sb * 64 + h * 32 + hw * 16);
                xs[(hw * 4 + 0) * XL + t] = v.x; xs[(hw * 4 + 1) * XL + t] = v.y; xs[(hw * 4 + 2) * XL + t] = v.z; xs[(hw * 4 + 3) * XL + t] = v.w;
                if (hw == 0) dx[t] = t < T ? xd[(size_t) t * (cols / 32) + sb * 2 + h] : 0.f;
            } else {   // x: token t = tid / 2, 16 columns each; the pair shares one scale
                const int t = tid >> 1, c0 = (tid & 1) * 16;
                float v[16];
                if (t < T) {
                    const float4* p = (const float4*) (x + (size_t) t * ldx + sb * 64 + h * 32 + c0);
#pragma unroll
                    for (int q = 0; q < 4; ++q) { const float4 f = p[q]; v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w; }
                } else {
#pragma unroll
                    for (int q = 0; q < 16; ++q) v[q] = 0.f;
                }
                float m = 0.f;
#pragma unroll
                for (int q = 0; q < 16; ++q) m = fmaxf(m, fabsf(v[q]));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                const float id = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int a = __float2int_rn(v[4 * q] * id), b = __float2int_rn(v[4 * q + 1] * id), c = __float2int_rn(v[4 * q + 2] * id), d = __float2int_rn(v[4 * q + 3] * id);
                    xs[((tid & 1) * 4 + q) * XL + t] = (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((d & 0xff) << 24);
                }
                if ((tid & 1) == 0) dx[t] = m / 127.f;
            }
            {   // w: row dr, columns dp * NV .. + NV - 1 of the half, as int8 words
                int wv[NV / 4];
                float sc = 0.f;
                if (!dok) {
#pragma unroll
                    for (int j = 0; j < NV / 4; ++j) wv[j] = 0;
                } else {
                    const uint32_t* w = wg + (size_t) sb * sb_words(B) * 32;
                    const uint32_t s2 = w[0];
                    sc = __half2float(__ushort_as_half((unsigned short) (h ? s2 >> 16 : s2 & 0xffff))) * (1.f / kScaleMul);
                    uint32_t q[B + 1];
#pragma unroll
                    for (int i = 0; i < B; ++i) q[i] = w[32 * (1 + h * B + i)];
                    q[B] = 0;
#pragma unroll
                    for (int j = 0; j < NV / 4; ++j) {
                        const int c = dp * NV + 4 * j;
                        wv[j] = (nc_ival<B>(q, c) & 0xff) | ((nc_ival<B>(q, c + 1) & 0xff) << 8) | ((nc_ival<B>(q, c + 2) & 0xff) << 16) | ((nc_ival<B>(q, c + 3) & 0xff) << 24);
                    }
                }
#pragma unroll
                for (int j = 0; j < NV / 4; ++j) ws[(dp * NV / 4 + j) * WL + dr] = wv[j];
                if (dp == 0) sw[dr] = sc;
            }
            __syncthreads();
            int is[RT][8];
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) is[i][j] = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int av[RT];
#pragma unroll
                for (int i = 0; i < RT; i += 4) {
                    const int4 a = *(const int4*) (ws + k * WL + i * 16 + tr * 4);
                    av[i] = a.x; av[i + 1] = a.y; av[i + 2] = a.z; av[i + 3] = a.w;
                }
                const int4 b0 = *(const int4*) (xs + k * XL + tt * 8), b1 = *(const int4*) (xs + k * XL + tt * 8 + 4);
                const int bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < RT; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) is[i][j] = __dp4a(av[i], bv[j], is[i][j]);
            }
            float sv[RT], dv[8];
#pragma unroll
            for (int i = 0; i < RT; i += 4) {
                const float4 a = *(const float4*) (sw + i * 16 + tr * 4);
                sv[i] = a.x; sv[i + 1] = a.y; sv[i + 2] = a.z; sv[i + 3] = a.w;
            }
            {
                const float4 a = *(const float4*) (dx + tt * 8), b = *(const float4*) (dx + tt * 8 + 4);
                dv[0] = a.x; dv[1] = a.y; dv[2] = a.z; dv[3] = a.w; dv[4] = b.x; dv[5] = b.y; dv[6] = b.z; dv[7] = b.w;
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf((float) is[i][j], sv[i] * dv[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int row = g0 * 32 + (i & ~3) * 16 + tr * 4 + (i & 3);
        if (row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = tt * 8 + j;
            if (t < T) y[(size_t) t * ldy + row] = ACT == kActReluSq ? crelu2(acc[i][j]) : acc[i][j];
        }
    }
}
/// k_gemm8 with a whole superblock (64 columns) per step (NC_GEMM8_K64): half the barriers and tile set-ups.
template <int B, int ACT, int RB>
__global__ void __launch_bounds__(256) k_gemm8w(const uint32_t* __restrict__ W, float* __restrict__ y, int ldy, int rows, int nsb, int T,
                                                 const int8_t* __restrict__ xq, const float* __restrict__ xd) {
    constexpr int BR = RB * 32, RT = BR / 16, WL = BR + 4, XL = 132, NV = BR / 8;
    __shared__ int4 ws4[16 * WL / 4];   // [word 0..15][row]
    __shared__ int4 xs4[16 * XL / 4];   // [word][token]
    __shared__ __align__(16) float sw[2][BR];
    __shared__ __align__(16) float dx[2][128];
    int* ws = (int*) ws4;
    int* xs = (int*) xs4;
    const int tid = threadIdx.x, tr = tid & 15, tt = tid >> 4;
    const int groups = (rows + 31) / 32, g0 = blockIdx.x * RB, cols = nsb * 64;
    float acc[RT][8];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    const int dr = tid % BR, dp = tid / BR, dg = g0 + (dr >> 5), dl = dr & 31;
    const bool dok = dg < groups;
    const uint32_t* wg = W + (size_t) (dok ? dg : 0) * nsb * sb_words(B) * 32 + dl;
    for (int sb = 0; sb < nsb; ++sb) {
        __syncthreads();
        {   // x: token tid / 2, 32 bytes (8 words) each of the 64 columns' 2 halves
            const int t = tid >> 1, hw = tid & 1;   // hw: which half (32 columns)
            int4 a = make_int4(0, 0, 0, 0), b = make_int4(0, 0, 0, 0);
            if (t < T) { const int4* p = (const int4*) (xq + (size_t) t * cols + sb * 64 + hw * 32); a = p[0]; b = p[1]; }
            int* d = xs + hw * 8 * XL + t;
            d[0 * XL] = a.x; d[1 * XL] = a.y; d[2 * XL] = a.z; d[3 * XL] = a.w; d[4 * XL] = b.x; d[5 * XL] = b.y; d[6 * XL] = b.z; d[7 * XL] = b.w;
            dx[hw][t] = t < T ? xd[(size_t) t * (cols / 32) + sb * 2 + hw] : 0.f;
        }
        {   // w: row dr, both halves, columns dp * NV .. + NV - 1 of each
            const uint32_t* w = wg + (size_t) sb * sb_words(B) * 32;
            const uint32_t s2 = dok ? w[0] : 0u;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int wv[NV / 4];
                if (!dok) {
#pragma unroll
                    for (int j = 0; j < NV / 4; ++j) wv[j] = 0;
                } else {
                    uint32_t q[B + 1];
#pragma unroll
                    for (int i = 0; i < B; ++i) q[i] = w[32 * (1 + h * B + i)];
                    q[B] = 0;
#pragma unroll
                    for (int j = 0; j < NV / 4; ++j) {
                        const int c = dp * NV + 4 * j;
                        wv[j] = (nc_ival<B>(q, c) & 0xff) | ((nc_ival<B>(q, c + 1) & 0xff) << 8) | ((nc_ival<B>(q, c + 2) & 0xff) << 16) | ((nc_ival<B>(q, c + 3) & 0xff) << 24);
                    }
                }
#pragma unroll
                for (int j = 0; j < NV / 4; ++j) ws[(h * 8 + dp * NV / 4 + j) * WL + dr] = wv[j];
                if (dp == 0) sw[h][dr] = dok ? __half2float(__ushort_as_half((unsigned short) (h ? s2 >> 16 : s2 & 0xffff))) * (1.f / kScaleMul) : 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int is[RT][8];
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) is[i][j] = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int av[RT];
#pragma unroll
                for (int i = 0; i < RT; i += 4) {
                    const int4 a = *(const int4*) (ws + (h * 8 + k) * WL + i * 16 + tr * 4);
                    av[i] = a.x; av[i + 1] = a.y; av[i + 2] = a.z; av[i + 3] = a.w;
                }
                const int4 b0 = *(const int4*) (xs + (h * 8 + k) * XL + tt * 8), b1 = *(const int4*) (xs + (h * 8 + k) * XL + tt * 8 + 4);
                const int bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < RT; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) is[i][j] = __dp4a(av[i], bv[j], is[i][j]);
            }
            float sv[RT], dv[8];
#pragma unroll
            for (int i = 0; i < RT; i += 4) {
                const float4 a = *(const float4*) (&sw[h][0] + i * 16 + tr * 4);
                sv[i] = a.x; sv[i + 1] = a.y; sv[i + 2] = a.z; sv[i + 3] = a.w;
            }
            {
                const float4 a = *(const float4*) (&dx[h][0] + tt * 8), b = *(const float4*) (&dx[h][0] + tt * 8 + 4);
                dv[0] = a.x; dv[1] = a.y; dv[2] = a.z; dv[3] = a.w; dv[4] = b.x; dv[5] = b.y; dv[6] = b.z; dv[7] = b.w;
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf((float) is[i][j], sv[i] * dv[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int row = g0 * 32 + (i & ~3) * 16 + tr * 4 + (i & 3);
        if (row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = tt * 8 + j;
            if (t < T) y[(size_t) t * ldy + row] = ACT == kActReluSq ? crelu2(acc[i][j]) : acc[i][j];
        }
    }
}
template <int B, int ACT>
inline void gemm_launch(const uint32_t* W, const float* x, int ldx, float* y, int ldy, int rows, int cols, int T, cudaStream_t st) {
    const int groups = (rows + 31) / 32;
    // 128 rows per block when that still gives two blocks per SM (28 SMs), else 64.  (Splitting the columns of the
    // small matrices over more blocks, with atomic adds, was slower.)
    const int rb = groups >= 4 * 56 ? 4 : 2, blocks = (groups + rb - 1) / rb, nsb = cols / 64;
    const dim3 grid(blocks, 1);
    static const bool g8 = getenv("NC_GEMM8") ? atoi(getenv("NC_GEMM8")) != 0 : true;
    if (g8 && B <= 8) {
        constexpr int BB = B <= 8 ? B : 8;
        static const int rb8 = getenv("NC_GEMM8_RB") ? atoi(getenv("NC_GEMM8_RB")) : 2;   // 2 or 4: rows per block / 32
        static const bool pre = getenv("NC_GEMM8_PRE") ? atoi(getenv("NC_GEMM8_PRE")) != 0 : true;
        const int r = rb8 == 4 ? 4 : 2;
        const dim3 g((groups + r - 1) / r, 1);
        Gemm8Scratch& sc = gemm8_scratch();
        if (pre && sc.q && (size_t) T * cols <= sc.cap) {
            const int nw = T * (cols / 32);
            k_qx<<<(nw + 7) / 8, 256, 0, st>>>(x, ldx, cols, sc.q, sc.d, T);
            static const bool k64 = getenv("NC_GEMM8_K64") ? atoi(getenv("NC_GEMM8_K64")) != 0 : false;   // measured slower (fewer blocks per SM)
            if (k64 && r == 2) { k_gemm8w<BB, ACT, 2><<<g, 256, 0, st>>>(W, y, ldy, rows, nsb, T, sc.q, sc.d); return; }
            if (r == 2) k_gemm8<BB, ACT, 2, true><<<g, 256, 0, st>>>(W, x, ldx, y, ldy, rows, nsb, T, sc.q, sc.d);
            else k_gemm8<BB, ACT, 4, true><<<g, 256, 0, st>>>(W, x, ldx, y, ldy, rows, nsb, T, sc.q, sc.d);
        } else {
            if (r == 2) k_gemm8<BB, ACT, 2, false><<<g, 256, 0, st>>>(W, x, ldx, y, ldy, rows, nsb, T);
            else k_gemm8<BB, ACT, 4, false><<<g, 256, 0, st>>>(W, x, ldx, y, ldy, rows, nsb, T);
        }
        return;
    }
    if (rb == 2) k_gemm<B, ACT, 2><<<grid, 256, 0, st>>>(W, x, ldx, y, ldy, rows, nsb, T);
    else k_gemm<B, ACT, 4><<<grid, 256, 0, st>>>(W, x, ldx, y, ldy, rows, nsb, T);
}
template <int B, int T, int ACT, bool SH>
inline void gemv2_launch(const uint32_t* W, const float* x, int ldx, float* y, int ldy, int rows, int cols, int nc, cudaStream_t st) {
    const int groups = (rows + 31) / 32;
    int ks = 1;
    while (ks < 8 && groups * ks < 1536) ks *= 2;
    // NC_GV_KS2: with T >= 2 and x staged in more than 16 KB, at most this many warps per row group
    static const int ks2 = getenv("NC_GV_KS2") ? atoi(getenv("NC_GV_KS2")) : 4;
    if (SH && T >= 2 && (size_t) T * cols * 4 > 16384) ks = std::min(ks, ks2);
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
        // NC_GV_SHMAX (floats): above it x stays in global memory (staging 32 KB per block left 3 blocks per SM)
        static const int shmax = getenv("NC_GV_SHMAX") ? atoi(getenv("NC_GV_SHMAX")) : 12288;
        if (T * cols <= shmax) gemv2_launch<B, T, ACT, true>(W, x, ldx, y, ldy, rows, cols, nc, st);
        else if (T * cols <= 12288) gemv2_launch<B, T, ACT, false>(W, x, ldx, y, ldy, rows, cols, nc, st);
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
    static const bool gemm = !getenv("NC_GEMM_OFF");
    if (T > 16 && gemm) {   // long windows: the tiled GEMM, 128 rows at a time
        for (int t0 = 0; t0 < T; t0 += 128) {
            const int n = T - t0 < 128 ? T - t0 : 128;
            const float* xx = x + (size_t) t0 * ldx; float* yy = y + (size_t) t0 * ldy;
#define NC_GCASE(b) case b: act ? gemm_launch<b, 1>(W, xx, ldx, yy, ldy, rows, cols, n, st) : gemm_launch<b, 0>(W, xx, ldx, yy, ldy, rows, cols, n, st); break;
            switch (B) { NC_GCASE(4) NC_GCASE(5) NC_GCASE(6) NC_GCASE(8) default: NC_GCASE(16) }
#undef NC_GCASE
        }
        return;
    }
    int nc = 1;   // (chunks of 32 rows spill registers: 2x slower)
    if (T > 16) { nc = (T + 15) / 16; T = 16; }
#define NC_CASE(b) case b: act ? gemv_t<b, 1>(W, x, ldx, y, ldy, rows, cols, T, nc, st) : gemv_t<b, 0>(W, x, ldx, y, ldy, rows, cols, T, nc, st); break;
    switch (B) { NC_CASE(4) NC_CASE(5) NC_CASE(6) NC_CASE(8) default: NC_CASE(16) }
#undef NC_CASE
}
}  // namespace nemochonk
