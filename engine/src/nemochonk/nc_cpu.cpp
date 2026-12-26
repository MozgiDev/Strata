// src/nemochonk/nc_cpu.cpp - see nc_cpu.hpp.  AVX-512 VNNI only: the engine checks the CPU at start.
#include "nc_cpu.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <malloc.h>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace nemochonk {
namespace {

#ifndef NC_PF
#define NC_PF 2048   // bytes of software prefetch ahead
#endif

// 2*value + 12 for the 16 E2M1 codes: 0 .5 1 1.5 2 3 4 6 and their negatives, as an unsigned byte
alignas(64) const uint8_t kTab[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
// Signed 2*E2M1 for VNNI dpbusd (uint8 crelu2 activations x signed int8 weights, zero offset!)
alignas(64) const int8_t kTabS8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
// 2*E2M1 as floats for nt == 1 register-resident path (matches Act2U8::s = 0.5f * max / 255.f)
alignas(64) const float kFp4Lut2[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
    0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f
};
// VBMI vpermb permutation: [4 cols][16 rows] -> [16 rows][4 cols]
alignas(64) const uint8_t kTrans4x16[64] = {
     0,16,32,48,  1,17,33,49,  2,18,34,50,  3,19,35,51,
     4,20,36,52,  5,21,37,53,  6,22,38,54,  7,23,39,55,
     8,24,40,56,  9,25,41,57, 10,26,42,58, 11,27,43,59,
    12,28,44,60, 13,29,45,61, 14,30,46,62, 15,31,47,63
};

/// Non-negative hidden activation quantized to uint8 (0..255) per 32-col block + non-zero bitmask for sparse w2_col.
struct Act2U8 {
    alignas(64) uint8_t q[kHid];
    alignas(64) float s[kHid / 32];      // 0.5f * max / 255.f
    alignas(64) uint32_t m[kHid / 32];   // bit lc set iff q[b*32 + lc] != 0
};

inline void quant_block_u8(__m512 h0, __m512 h1, Act2U8& a, int b) {
    const float mx = _mm512_reduce_max_ps(_mm512_max_ps(h0, h1));
    if (mx <= 1e-30f) {
        _mm256_store_si256((__m256i*) (a.q + 32 * b), _mm256_setzero_si256());
        a.s[b] = 0.f;
        a.m[b] = 0u;
        return;
    }
    const __m512 inv = _mm512_set1_ps(255.f / mx);
    const __m128i b0 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(h0, inv)));
    const __m128i b1 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(h1, inv)));
    _mm_store_si128((__m128i*) (a.q + 32 * b), b0);
    _mm_store_si128((__m128i*) (a.q + 32 * b + 16), b1);
    a.s[b] = 0.5f * (mx / 255.f);
    const uint32_t m0 = (uint32_t) _mm_cmpneq_epu8_mask(b0, _mm_setzero_si128());
    const uint32_t m1 = (uint32_t) _mm_cmpneq_epu8_mask(b1, _mm_setzero_si128());
    a.m[b] = m0 | (m1 << 16);
}

inline void pf_block(const uint8_t* sb, uint32_t m) {
    if (!m) return;
    _mm_prefetch((const char*) sb, _MM_HINT_T0);
    _mm_prefetch((const char*) (sb + 64), _MM_HINT_T0);
    const uint8_t* cols = sb + 128;
    while (m) {
        const unsigned long lc = _tzcnt_u32(m);
        m &= m - 1;
        _mm_prefetch((const char*) (cols + lc * 64), _MM_HINT_T0);
    }
}

/// Per-32-col-block metadata padded to 64 B so parallel up(j, c) tasks never false-share cache lines.
struct alignas(64) BlockMeta {
    uint32_t umask;
    uint8_t ngrp;                   // number of active 4-col groups (0..8)
    uint8_t pad[3];
    uint8_t lc[32];                 // active column indices, padded to 4*ngrp
};
/// Compact precomputed sparse VBMI+VNNI plan for one expert job with nt >= 2 (built in parallel per w1 task, shared by all 6 slices).
struct VnniPlan {
    BlockMeta bm[128];
    alignas(64) uint32_t pa[128 * 8 * kJobT];
};

void build_vnni_plan_range(const Act2U8* a, int nt, int b0, int b1, VnniPlan& P) {
    for (int b = b0; b < b1; ++b) {
        BlockMeta& M = P.bm[b];
        uint32_t u = 0;
        for (int t = 0; t < nt; ++t) u |= a[t].m[b];
        M.umask = u;
        if (!u) { M.ngrp = 0; continue; }
        int na = 0;
        uint32_t tmp = u;
        while (tmp) { M.lc[na++] = (uint8_t) _tzcnt_u32(tmp); tmp &= tmp - 1; }
        const int ng = (na + 3) >> 2;
        M.ngrp = (uint8_t) ng;
        for (int i = na; i < ng * 4; ++i) M.lc[i] = M.lc[0];
        uint32_t* bpa = P.pa + (size_t) b * 8 * nt;
        for (int k = 0; k < ng; ++k) {
            const int i0 = k * 4, c0 = b * 32 + M.lc[i0];
            const int c1 = i0 + 1 < na ? b * 32 + M.lc[i0 + 1] : -1;
            const int c2 = i0 + 2 < na ? b * 32 + M.lc[i0 + 2] : -1;
            const int c3 = i0 + 3 < na ? b * 32 + M.lc[i0 + 3] : -1;
            uint32_t* dst = bpa + (size_t) k * nt;
            for (int t = 0; t < nt; ++t) {
                const uint8_t* q = a[t].q;
                uint32_t v = (uint32_t) q[c0];
                if (c1 >= 0) v |= (uint32_t) q[c1] << 8;
                if (c2 >= 0) v |= (uint32_t) q[c2] << 16;
                if (c3 >= 0) v |= (uint32_t) q[c3] << 24;
                dst[t] = v;
            }
        }
    }
}

/// Sparse w2 for nt == 1: 128 rows held in 8 ZMM registers, bitmask lookahead prefetch PF = 4, zero plan overhead.
void down_slice_1_u8(const uint8_t* __restrict base, const Act2U8& act, float wt, float* __restrict dst) {
    const __m512 lut = _mm512_load_ps(kFp4Lut2);
    constexpr int PF = 4;
    for (int p = 0; p < PF; ++p) pf_block(base + (size_t) p * kW2ColBlk, act.m[p]);
    __m512 y[8];
    for (int i = 0; i < 8; ++i) y[i] = _mm512_setzero_ps();
    for (int b = 0; b < 128; ++b) {
        if (b + PF < 128) pf_block(base + (size_t) (b + PF) * kW2ColBlk, act.m[b + PF]);
        uint32_t m = act.m[b];
        if (!m) continue;
        const uint8_t* sb = base + (size_t) b * kW2ColBlk;
        const uint8_t* cols = sb + 128;
        __m512 a[8];
        for (int i = 0; i < 8; ++i) a[i] = _mm512_setzero_ps();
        while (m) {
            const unsigned long lc = _tzcnt_u32(m);
            m &= m - 1;
            const __m512 vh = _mm512_set1_ps((float) act.q[b * 32 + lc]);
            const uint8_t* col = cols + lc * 64;
            for (int q = 0; q < 4; ++q) {
                const __m512i raw = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (col + q * 16)));
                a[2 * q]     = _mm512_fmadd_ps(_mm512_permutexvar_ps(raw, lut), vh, a[2 * q]);
                a[2 * q + 1] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(raw, 4), lut), vh, a[2 * q + 1]);
            }
        }
        const __m512 as = _mm512_broadcastss_ps(_mm_load_ss(&act.s[b]));
        for (int i = 0; i < 8; ++i) {
            const __m512 sc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + i * 16))), 23));
            y[i] = _mm512_fmadd_ps(a[i], _mm512_mul_ps(sc, as), y[i]);
        }
    }
    const __m512 vw = _mm512_set1_ps(wt);
    for (int i = 0; i < 8; ++i)
        _mm512_store_ps(dst + i * 16, _mm512_fmadd_ps(y[i], vw, _mm512_load_ps(dst + i * 16)));
}

/// Register-resident sparse VBMI+VNNI w2 for nt == 1: packs 4 active columns inline (no VnniPlan), holds y[8] in ZMMs.
void down_slice_vnni_1(const uint8_t* __restrict base, const Act2U8& act, float wt, float* __restrict dst) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTabS8));
    const __m512i tr = _mm512_load_si512(kTrans4x16);
    const __m512i lo4 = _mm512_set1_epi8(15);
    constexpr int PF = 4;
    for (int p = 0; p < PF; ++p) pf_block(base + (size_t) p * kW2ColBlk, act.m[p]);
    __m512 y[8];
    for (int i = 0; i < 8; ++i) y[i] = _mm512_setzero_ps();
    for (int b = 0; b < 128; ++b) {
        if (b + PF < 128) pf_block(base + (size_t) (b + PF) * kW2ColBlk, act.m[b + PF]);
        uint32_t m = act.m[b];
        if (!m) continue;
        uint8_t lc[32];
        int na = 0;
        while (m) { lc[na++] = (uint8_t) _tzcnt_u32(m); m &= m - 1; }
        const int ng = (na + 3) >> 2;
        for (int i = na; i < ng * 4; ++i) lc[i] = lc[0];
        uint32_t pa[8];
        const uint8_t* qb = act.q + b * 32;
        for (int k = 0; k < ng; ++k) {
            const int i0 = k * 4;
            uint32_t v = (uint32_t) qb[lc[i0]];
            if (i0 + 1 < na) v |= (uint32_t) qb[lc[i0 + 1]] << 8;
            if (i0 + 2 < na) v |= (uint32_t) qb[lc[i0 + 2]] << 16;
            if (i0 + 3 < na) v |= (uint32_t) qb[lc[i0 + 3]] << 24;
            pa[k] = v;
        }
        const uint8_t* sb = base + (size_t) b * kW2ColBlk;
        const uint8_t* cols = sb + 128;
        const __m512 as = _mm512_broadcastss_ps(_mm_load_ss(&act.s[b]));
        for (int q = 0; q < 4; ++q) {
            __m512i alo = _mm512_setzero_si512(), ahi = _mm512_setzero_si512();
            for (int k = 0; k < ng; ++k) {
                __m512i z = _mm512_castsi128_si512(_mm_load_si128((const __m128i*) (cols + (size_t) lc[k * 4 + 0] * 64 + q * 16)));
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lc[k * 4 + 1] * 64 + q * 16)), 1);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lc[k * 4 + 2] * 64 + q * 16)), 2);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lc[k * 4 + 3] * 64 + q * 16)), 3);
                const __m512i zt = _mm512_permutexvar_epi8(tr, z);
                const __m512i wl = _mm512_shuffle_epi8(tab, _mm512_and_si512(zt, lo4));
                const __m512i wh = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(zt, 4), lo4));
                const __m512i pv = _mm512_set1_epi32((int) pa[k]);
                alo = _mm512_dpbusd_epi32(alo, pv, wl);
                ahi = _mm512_dpbusd_epi32(ahi, pv, wh);
            }
            const __m512 scl = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32))), 23));
            const __m512 sch = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32 + 16))), 23));
            y[2 * q]     = _mm512_fmadd_ps(_mm512_cvtepi32_ps(alo), _mm512_mul_ps(scl, as), y[2 * q]);
            y[2 * q + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ahi), _mm512_mul_ps(sch, as), y[2 * q + 1]);
        }
    }
    const __m512 vw = _mm512_set1_ps(wt);
    for (int i = 0; i < 8; ++i)
        _mm512_store_ps(dst + i * 16, _mm512_fmadd_ps(y[i], vw, _mm512_load_ps(dst + i * 16)));
}

/// Register-resident sparse VBMI+VNNI w2 for nt == 2: holds all 16 output ZMM accumulators (y0[8], y1[8]) in registers across 128 blocks!
void down_slice_vnni_2(const uint8_t* __restrict base, const Act2U8* __restrict a, const VnniPlan& P,
                       const int* __restrict tok, const float* __restrict wt, float (*out)[kLat], int s) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTabS8));
    const __m512i tr = _mm512_load_si512(kTrans4x16);
    const __m512i lo4 = _mm512_set1_epi8(15);
    constexpr int PF = 4;
    for (int p = 0; p < PF; ++p) pf_block(base + (size_t) p * kW2ColBlk, P.bm[p].umask);
    __m512 y0[8], y1[8];
    for (int i = 0; i < 8; ++i) { y0[i] = _mm512_setzero_ps(); y1[i] = _mm512_setzero_ps(); }
    for (int b = 0; b < 128; ++b) {
        if (b + PF < 128) pf_block(base + (size_t) (b + PF) * kW2ColBlk, P.bm[b + PF].umask);
        const int ng = P.bm[b].ngrp;
        if (!ng) continue;
        const uint8_t* sb = base + (size_t) b * kW2ColBlk;
        const uint8_t* cols = sb + 128;
        const uint8_t* lcs = P.bm[b].lc;
        const uint32_t* pbase = P.pa + (size_t) b * 16;
        const __m512 as0 = _mm512_broadcastss_ps(_mm_load_ss(&a[0].s[b]));
        const __m512 as1 = _mm512_broadcastss_ps(_mm_load_ss(&a[1].s[b]));
        for (int q = 0; q < 4; ++q) {
            __m512i alo0 = _mm512_setzero_si512(), alo1 = _mm512_setzero_si512();
            __m512i ahi0 = _mm512_setzero_si512(), ahi1 = _mm512_setzero_si512();
            for (int k = 0; k < ng; ++k) {
                __m512i z = _mm512_castsi128_si512(_mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 0] * 64 + q * 16)));
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 1] * 64 + q * 16)), 1);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 2] * 64 + q * 16)), 2);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 3] * 64 + q * 16)), 3);
                const __m512i zt = _mm512_permutexvar_epi8(tr, z);
                const __m512i wl = _mm512_shuffle_epi8(tab, _mm512_and_si512(zt, lo4));
                const __m512i wh = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(zt, 4), lo4));
                const __m512i p0 = _mm512_broadcastd_epi32(_mm_loadu_si32(pbase + (size_t) k * 2));
                const __m512i p1 = _mm512_broadcastd_epi32(_mm_loadu_si32(pbase + (size_t) k * 2 + 1));
                alo0 = _mm512_dpbusd_epi32(alo0, p0, wl);
                alo1 = _mm512_dpbusd_epi32(alo1, p1, wl);
                ahi0 = _mm512_dpbusd_epi32(ahi0, p0, wh);
                ahi1 = _mm512_dpbusd_epi32(ahi1, p1, wh);
            }
            const __m512 scl = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32))), 23));
            const __m512 sch = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32 + 16))), 23));
            y0[2 * q]     = _mm512_fmadd_ps(_mm512_cvtepi32_ps(alo0), _mm512_mul_ps(scl, as0), y0[2 * q]);
            y0[2 * q + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ahi0), _mm512_mul_ps(sch, as0), y0[2 * q + 1]);
            y1[2 * q]     = _mm512_fmadd_ps(_mm512_cvtepi32_ps(alo1), _mm512_mul_ps(scl, as1), y1[2 * q]);
            y1[2 * q + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ahi1), _mm512_mul_ps(sch, as1), y1[2 * q + 1]);
        }
    }
    const __m512 vw0 = _mm512_set1_ps(wt[0]), vw1 = _mm512_set1_ps(wt[1]);
    float* o0 = out[tok[0]] + s * 128;
    float* o1 = out[tok[1]] + s * 128;
    for (int i = 0; i < 8; ++i) _mm512_store_ps(o0 + i * 16, _mm512_fmadd_ps(y0[i], vw0, _mm512_load_ps(o0 + i * 16)));
    for (int i = 0; i < 8; ++i) _mm512_store_ps(o1 + i * 16, _mm512_fmadd_ps(y1[i], vw1, _mm512_load_ps(o1 + i * 16)));
}

/// Sparse VBMI+VNNI w2 for nt = 2..8: branchless, skips all zero columns, register-resident q-tiled accumulators.
template <int NT>
void down_slice_vnni_small(const uint8_t* __restrict base, const Act2U8* __restrict a, const VnniPlan& P,
                           const int* __restrict tok, const float* __restrict wt, float (*out)[kLat], int s) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTabS8));
    const __m512i tr = _mm512_load_si512(kTrans4x16);
    const __m512i lo4 = _mm512_set1_epi8(15);
    constexpr int PF = NT <= 2 ? 4 : 3;
    for (int p = 0; p < PF; ++p) pf_block(base + (size_t) p * kW2ColBlk, P.bm[p].umask);
    alignas(64) float yt[NT][128];
    memset(yt, 0, sizeof yt);
    for (int b = 0; b < 128; ++b) {
        if (b + PF < 128) pf_block(base + (size_t) (b + PF) * kW2ColBlk, P.bm[b + PF].umask);
        const int ng = P.bm[b].ngrp;
        if (!ng) continue;
        const uint8_t* sb = base + (size_t) b * kW2ColBlk;
        const uint8_t* cols = sb + 128;
        const uint8_t* lcs = P.bm[b].lc;
        const uint32_t* pbase = P.pa + (size_t) b * 8 * NT;
        for (int q = 0; q < 4; ++q) {
            __m512i alo[NT], ahi[NT];
            for (int t = 0; t < NT; ++t) { alo[t] = _mm512_setzero_si512(); ahi[t] = _mm512_setzero_si512(); }
            for (int k = 0; k < ng; ++k) {
                __m512i z = _mm512_castsi128_si512(_mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 0] * 64 + q * 16)));
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 1] * 64 + q * 16)), 1);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 2] * 64 + q * 16)), 2);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 3] * 64 + q * 16)), 3);
                const __m512i zt = _mm512_permutexvar_epi8(tr, z);
                const __m512i wl = _mm512_shuffle_epi8(tab, _mm512_and_si512(zt, lo4));
                const __m512i wh = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(zt, 4), lo4));
                const uint32_t* pa = pbase + (size_t) k * NT;
                for (int t = 0; t < NT; ++t)
                    alo[t] = _mm512_dpbusd_epi32(alo[t], _mm512_broadcastd_epi32(_mm_loadu_si32(pa + t)), wl);
                for (int t = 0; t < NT; ++t)
                    ahi[t] = _mm512_dpbusd_epi32(ahi[t], _mm512_broadcastd_epi32(_mm_loadu_si32(pa + t)), wh);
            }
            const __m512 scl = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32))), 23));
            const __m512 sch = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32 + 16))), 23));
            for (int t = 0; t < NT; ++t) {
                const __m512 as = _mm512_broadcastss_ps(_mm_load_ss(&a[t].s[b]));
                _mm512_store_ps(yt[t] + q * 32,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(alo[t]), _mm512_mul_ps(scl, as), _mm512_load_ps(yt[t] + q * 32)));
                _mm512_store_ps(yt[t] + q * 32 + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(ahi[t]), _mm512_mul_ps(sch, as), _mm512_load_ps(yt[t] + q * 32 + 16)));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m512 vw = _mm512_set1_ps(wt[t]);
        float* o = out[tok[t]] + s * 128;
        for (int i = 0; i < 8; ++i)
            _mm512_store_ps(o + i * 16, _mm512_fmadd_ps(_mm512_load_ps(yt[t] + i * 16), vw, _mm512_load_ps(o + i * 16)));
    }
}

template <int NT>
inline void accum_vnni_q(const __m512i* wl, const __m512i* wh, int ng, const uint32_t* pbase, int nt, int t0,
                         __m512 scl, __m512 sch, const Act2U8* a, int b, int q, float (*yt)[128]) {
    __m512i alo[NT], ahi[NT];
    for (int t = 0; t < NT; ++t) { alo[t] = _mm512_setzero_si512(); ahi[t] = _mm512_setzero_si512(); }
    for (int k = 0; k < ng; ++k) {
        const __m512i l = wl[k], h = wh[k];
        const uint32_t* p = pbase + (size_t) k * nt + t0;
        for (int t = 0; t < NT; ++t)
            alo[t] = _mm512_dpbusd_epi32(alo[t], _mm512_broadcastd_epi32(_mm_loadu_si32(p + t)), l);
        for (int t = 0; t < NT; ++t)
            ahi[t] = _mm512_dpbusd_epi32(ahi[t], _mm512_broadcastd_epi32(_mm_loadu_si32(p + t)), h);
    }
    for (int t = 0; t < NT; ++t) {
        const __m512 as = _mm512_broadcastss_ps(_mm_load_ss(&a[t0 + t].s[b]));
        _mm512_store_ps(yt[t0 + t] + q * 32,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(alo[t]), _mm512_mul_ps(scl, as), _mm512_load_ps(yt[t0 + t] + q * 32)));
        _mm512_store_ps(yt[t0 + t] + q * 32 + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(ahi[t]), _mm512_mul_ps(sch, as), _mm512_load_ps(yt[t0 + t] + q * 32 + 16)));
    }
}

/// Sparse VBMI+VNNI w2 for nt > 8: decodes active columns ONCE per (b, q), then sweeps all tokens in 8-token ZMM batches.
void down_slice_vnni_large(const uint8_t* __restrict base, const Act2U8* __restrict a, const VnniPlan& P,
                           int nt, const int* __restrict tok, const float* __restrict wt, float (*out)[kLat], int s) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTabS8));
    const __m512i tr = _mm512_load_si512(kTrans4x16);
    const __m512i lo4 = _mm512_set1_epi8(15);
    constexpr int PF = 3;
    for (int p = 0; p < PF; ++p) pf_block(base + (size_t) p * kW2ColBlk, P.bm[p].umask);
    alignas(64) float yt[kJobT][128];
    memset(yt, 0, sizeof(float) * (size_t) nt * 128);
    for (int b = 0; b < 128; ++b) {
        if (b + PF < 128) pf_block(base + (size_t) (b + PF) * kW2ColBlk, P.bm[b + PF].umask);
        const int ng = P.bm[b].ngrp;
        if (!ng) continue;
        const uint8_t* sb = base + (size_t) b * kW2ColBlk;
        const uint8_t* cols = sb + 128;
        const uint8_t* lcs = P.bm[b].lc;
        const uint32_t* pbase = P.pa + (size_t) b * 8 * nt;
        for (int q = 0; q < 4; ++q) {
            __m512i wl[8], wh[8];
            for (int k = 0; k < ng; ++k) {
                __m512i z = _mm512_castsi128_si512(_mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 0] * 64 + q * 16)));
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 1] * 64 + q * 16)), 1);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 2] * 64 + q * 16)), 2);
                z = _mm512_inserti32x4(z, _mm_load_si128((const __m128i*) (cols + (size_t) lcs[k * 4 + 3] * 64 + q * 16)), 3);
                const __m512i zt = _mm512_permutexvar_epi8(tr, z);
                wl[k] = _mm512_shuffle_epi8(tab, _mm512_and_si512(zt, lo4));
                wh[k] = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(zt, 4), lo4));
            }
            const __m512 scl = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32))), 23));
            const __m512 sch = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sb + q * 32 + 16))), 23));
            for (int t0 = 0; t0 < nt; t0 += 8) {
                const int rem = nt - t0;
                if (rem >= 8) accum_vnni_q<8>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt);
                else switch (rem) {
                    case 1: accum_vnni_q<1>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt); break;
                    case 2: accum_vnni_q<2>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt); break;
                    case 3: accum_vnni_q<3>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt); break;
                    case 4: accum_vnni_q<4>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt); break;
                    case 5: accum_vnni_q<5>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt); break;
                    case 6: accum_vnni_q<6>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt); break;
                    case 7: accum_vnni_q<7>(wl, wh, ng, pbase, nt, t0, scl, sch, a, b, q, yt); break;
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        const __m512 vw = _mm512_set1_ps(wt[t]);
        float* o = out[tok[t]] + s * 128;
        for (int i = 0; i < 8; ++i)
            _mm512_store_ps(o + i * 16, _mm512_fmadd_ps(_mm512_load_ps(yt[t] + i * 16), vw, _mm512_load_ps(o + i * 16)));
    }
}

using Act2 = Act<kHid>;

template <int N> void quant(const float* x, Act<N>& a) {
    const __m512 sgn = _mm512_set1_ps(-0.f);
    for (int b = 0; b < N / 32; ++b) {
        const __m512 x0 = _mm512_loadu_ps(x + 32 * b), x1 = _mm512_loadu_ps(x + 32 * b + 16);
        const float m = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_andnot_ps(sgn, x0), _mm512_andnot_ps(sgn, x1)));
        const float s = m / 127.f, inv = m > 1e-30f ? 127.f / m : 0.f;
        const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, _mm512_set1_ps(inv)));
        const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(x1, _mm512_set1_ps(inv)));
        _mm_store_si128((__m128i*) (a.q + 32 * b), _mm512_cvtsepi32_epi8(i0));
        _mm_store_si128((__m128i*) (a.q + 32 * b + 16), _mm512_cvtsepi32_epi8(i1));
        a.s[b] = 0.5f * s;
        a.c[b] = 12 * (_mm512_reduce_add_epi32(i0) + _mm512_reduce_add_epi32(i1));
    }
}

/// Quantize one 32-value non-negative block (h0 = [0..15], h1 = [16..31]) directly from registers into Act<N>.
template <int N> inline void quant_block_pos(__m512 h0, __m512 h1, Act<N>& a, int b) {
    const float m = _mm512_reduce_max_ps(_mm512_max_ps(h0, h1));
    if (m <= 1e-30f) {
        _mm256_store_si256((__m256i*) (a.q + 32 * b), _mm256_setzero_si256());
        a.s[b] = 0.f;
        a.c[b] = 0;
        return;
    }
    const float s = m / 127.f, inv = 127.f / m;
    const __m512 vinv = _mm512_set1_ps(inv);
    const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(h0, vinv));
    const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(h1, vinv));
    _mm_store_si128((__m128i*) (a.q + 32 * b), _mm512_cvtsepi32_epi8(i0));
    _mm_store_si128((__m128i*) (a.q + 32 * b + 16), _mm512_cvtsepi32_epi8(i1));
    a.s[b] = 0.5f * s;
    a.c[b] = 12 * (_mm512_reduce_add_epi32(i0) + _mm512_reduce_add_epi32(i1));
}

/// One row-group `g` (16 rows) of a matrix with `CB` blocks of 32 columns, for NT activations; emit(t, y) per token.
/// When CONTIG is true, act[t] is base + t (only 1 base pointer needed, avoiding GPR spills in MSVC).
template <int NT, int CB, bool PREFETCH, bool SKIP_ZERO, bool CONTIG, class A, class Emit>
inline void row_group(const uint8_t* __restrict codes, const uint8_t* __restrict scales, const A* __restrict base, const A* const* __restrict act, int g, Emit&& emit) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTab));
    const __m512i lo4 = _mm512_set1_epi8(15);
    const uint8_t* c = codes + (size_t) g * CB * 256;
    const uint8_t* sc = scales + (size_t) g * CB * 16;
    auto at = [&](int t) -> const A* { return CONTIG ? (base + t) : act[t]; };
    __m512 y[NT];
    for (int t = 0; t < NT; ++t) y[t] = _mm512_setzero_ps();
    for (int b = 0; b < CB; ++b, c += 256, sc += 16) {
        if constexpr (SKIP_ZERO && NT <= 2) {
            bool any = false;
            for (int t = 0; t < NT; ++t) any |= at(t)->s[b] != 0.f;
            if (!any) continue;
        }
        __m512i acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_set1_epi32(-at(t)->c[b]);
        for (int k = 0; k < 4; ++k) {
            if constexpr (PREFETCH) _mm_prefetch((const char*) c + NC_PF + 64 * k, _MM_HINT_T0);
            const __m512i z = _mm512_load_si512(c + 64 * k);
            const __m512i l = _mm512_shuffle_epi8(tab, _mm512_and_si512(z, lo4));
            const __m512i h = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(z, 4), lo4));
            const int off = 32 * b + 8 * k;
            // Separate l and h loops + memory broadcast: hides VNNI latency & avoids GPR->SIMD stalls
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm512_dpbusd_epi32(acc[t], l, _mm512_broadcastd_epi32(_mm_loadu_si32(at(t)->q + off)));
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm512_dpbusd_epi32(acc[t], h, _mm512_broadcastd_epi32(_mm_loadu_si32(at(t)->q + off + 4)));
        }
        const __m512 s = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) sc)), 23));
        for (int t = 0; t < NT; ++t)
            y[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[t]), _mm512_mul_ps(s, _mm512_broadcastss_ps(_mm_load_ss(&at(t)->s[b]))), y[t]);
    }
    for (int t = 0; t < NT; ++t) emit(t, y[t]);
}

/// Fused pair of consecutive row-groups (g, g + 1) for NT <= 2: broadcasts each Act1 activation word once for both groups.
template <int NT, int CB, bool PREFETCH, class A, class Emit>
inline void row_group_pair(const uint8_t* __restrict codes, const uint8_t* __restrict scales, const A* const* __restrict act, int g, Emit&& emit) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTab));
    const __m512i lo4 = _mm512_set1_epi8(15);
    const uint8_t* c0 = codes + (size_t) g * CB * 256;
    const uint8_t* c1 = c0 + (size_t) CB * 256;
    const uint8_t* sc0 = scales + (size_t) g * CB * 16;
    const uint8_t* sc1 = sc0 + (size_t) CB * 16;
    __m512 y0[NT], y1[NT];
    for (int t = 0; t < NT; ++t) { y0[t] = _mm512_setzero_ps(); y1[t] = _mm512_setzero_ps(); }
    for (int b = 0; b < CB; ++b, c0 += 256, c1 += 256, sc0 += 16, sc1 += 16) {
        __m512i a0[NT], a1[NT];
        for (int t = 0; t < NT; ++t) { a0[t] = a1[t] = _mm512_set1_epi32(-act[t]->c[b]); }
        for (int k = 0; k < 4; ++k) {
            if constexpr (PREFETCH) {
                _mm_prefetch((const char*) c0 + NC_PF + 64 * k, _MM_HINT_T0);
                _mm_prefetch((const char*) c1 + NC_PF + 64 * k, _MM_HINT_T0);
            }
            const __m512i z0 = _mm512_load_si512(c0 + 64 * k);
            const __m512i l0 = _mm512_shuffle_epi8(tab, _mm512_and_si512(z0, lo4));
            const __m512i h0 = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(z0, 4), lo4));
            const __m512i z1 = _mm512_load_si512(c1 + 64 * k);
            const __m512i l1 = _mm512_shuffle_epi8(tab, _mm512_and_si512(z1, lo4));
            const __m512i h1 = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(z1, 4), lo4));
            const int off = 32 * b + 8 * k;
            for (int t = 0; t < NT; ++t) {
                const __m512i ql = _mm512_broadcastd_epi32(_mm_loadu_si32(act[t]->q + off));
                a0[t] = _mm512_dpbusd_epi32(a0[t], l0, ql);
                a1[t] = _mm512_dpbusd_epi32(a1[t], l1, ql);
            }
            for (int t = 0; t < NT; ++t) {
                const __m512i qh = _mm512_broadcastd_epi32(_mm_loadu_si32(act[t]->q + off + 4));
                a0[t] = _mm512_dpbusd_epi32(a0[t], h0, qh);
                a1[t] = _mm512_dpbusd_epi32(a1[t], h1, qh);
            }
        }
        const __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) sc0)), 23));
        const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) sc1)), 23));
        for (int t = 0; t < NT; ++t) {
            const __m512 as = _mm512_broadcastss_ps(_mm_load_ss(&act[t]->s[b]));
            y0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0[t]), _mm512_mul_ps(s0, as), y0[t]);
            y1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1[t]), _mm512_mul_ps(s1, as), y1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) emit(t, y0[t], y1[t]);
}

/// (16 tanh(max(x,0) / 16))^2; tanh(u) = 1 - 2 / (e^(2u) + 1)
inline __m512 crelu2(__m512 x) {
    x = _mm512_max_ps(x, _mm512_setzero_ps());
    // e^(x/8) = 2^(x / (8 ln 2))
    const __m512 z = _mm512_min_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.18033688f)), _mm512_set1_ps(60.f));
    const __m512 n = _mm512_roundscale_ps(z, 0);
    const __m512 f = _mm512_mul_ps(_mm512_sub_ps(z, n), _mm512_set1_ps(0.69314718f));
    // expm1 of the fraction, so that small x keeps its precision
    __m512 p = _mm512_set1_ps(1.f / 720.f);
    for (float k : {1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f}) p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(k));
    p = _mm512_mul_ps(p, f);
    const __m512 e2 = _mm512_scalef_ps(_mm512_set1_ps(1.f), n);
    const __m512 em1 = _mm512_fmadd_ps(p, e2, _mm512_sub_ps(e2, _mm512_set1_ps(1.f)));   // e^(x/8) - 1
    const __m512 den = _mm512_add_ps(em1, _mm512_set1_ps(2.f));
    __m512 r = _mm512_rcp14_ps(den);
    r = _mm512_mul_ps(r, _mm512_fnmadd_ps(den, r, _mm512_set1_ps(2.f)));   // 1 NR step -> 24-bit exact
    const __m512 t = _mm512_mul_ps(_mm512_set1_ps(16.f), _mm512_mul_ps(em1, r));
    return _mm512_mul_ps(t, t);
}

constexpr int kG1 = kHid / 16, kG2 = kLat / 16;   // row groups of w1 and w2
constexpr int kC1 = 16, kC2 = 4;                  // groups per task
constexpr int kT1 = kG1 / kC1, kT2 = kG2 / kC2, kT2Col = 6;

struct alignas(64) Slot {                         // one job's intermediate state: its rows in the shared pool
    Act1* la = nullptr;
    Act2* a2 = nullptr;
    Act2U8* a2u = nullptr;
    VnniPlan* plan = nullptr;
    std::atomic<int> left{0};                     // w1 tasks not finished
    std::atomic<int> ready{0};
};

struct alignas(64) Worker {
    alignas(64) float out[kMaxT][kLat];
    uint32_t zero_ep = 0;
    int sink = 0;
};

std::vector<int> physical_cores() {
    std::vector<int> r;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> v(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (GetLogicalProcessorInformation(v.data(), &len))
        for (auto& i : v)
            if (i.Relationship == RelationProcessorCore)
                for (int b = 0; b < 64; ++b)
                    if (i.ProcessorMask >> b & 1) { r.push_back(b); break; }
#endif
    return r;
}

void pin(int cpu) {
#if defined(_WIN32)
    if (cpu >= 0) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
}

}  // namespace

struct CpuPool::Impl {
    std::vector<std::thread> th;
    std::vector<Worker> w;
    std::unique_ptr<Slot[]> slot;
    std::unique_ptr<Act1[]> a1;
    const Act1* a1_ptr = nullptr;
    const CpuJob* jobs = nullptr;
    int n = 0, T = 0, total = 0;
    static constexpr int kPfBytes = 65536, kPfChunks = (int) (kRec / kPfBytes);
    static_assert(kRec % kPfBytes == 0);
    int mode = 0;                                  // 0 = experts, 1 = prefetch, 2 = parallel reduce, 3 = parallel quant, 4 = exact_head
    uint32_t moe_ep = 0;
    const float* x_in = nullptr;
    float* out_dst = nullptr;
    // mode == 4 (parallel exact_head)
    const float *eh_hid = nullptr, *eh_hs = nullptr;
    const int8_t* eh_h = nullptr;
    int eh_rows = 0, eh_dim = 0, eh_kcand = 0, eh_tot = 0;
    const int *eh_cnt = nullptr, *eh_ids = nullptr;
    float* eh_lgs = nullptr;
    static constexpr int kEhCap = 131072;   // kHeadRows (16) * kCand (8192)
    int eh_row_of[kEhCap], eh_idx_of[kEhCap];
    const uint8_t* const* pf = nullptr;
    const volatile uint32_t* pf_stop = nullptr;
    uint32_t pf_val = 0;
    alignas(64) std::atomic<uint64_t> head{0};    // epoch << 32 | next task
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> quit{false}, hot{false};
    std::mutex mu;
    std::condition_variable cv;
    uint32_t epoch = 0;

    bool w2_col = false;
    // the jobs' intermediate rows: contiguous Act1 copies + either Act2 (legacy dense w2) or Act2U8 + VnniPlan (sparse block-column w2)
    Act1* lapool = nullptr;
    Act2* a2pool = nullptr;
    Act2U8* a2upool = nullptr;
    std::unique_ptr<VnniPlan[]> plans;
    explicit Impl(bool wc) : slot(new Slot[kMaxJobs]), a1(new Act1[kMaxT]), w2_col(wc) {
        lapool = new Act1[(size_t) kMaxT * kTopK];
        if (w2_col) {
            a2upool = new Act2U8[(size_t) kMaxT * kTopK];
            plans.reset(new VnniPlan[kMaxJobs]);
        } else {
            a2pool = new Act2[(size_t) kMaxT * kTopK];
        }
    }
    ~Impl() {
        delete[] lapool;
        delete[] a2pool;
        delete[] a2upool;
    }

    /// tokens t0 .. t0 + NT - 1 of job j on row-group pair (g, g + 1): fused crelu2 + int8 quant directly into S.a2
    template <int NT, bool PF, bool CONTIG> void up_pair(const CpuJob& J, Slot& S, const Act1* la, int t0, int g) {
        const Act1* a[NT];
        if constexpr (!CONTIG) for (int t = 0; t < NT; ++t) a[t] = &a1_ptr[J.tok[t0 + t]];
        __m512 h0[NT];
        row_group<NT, kLat / 32, PF, false, CONTIG>(J.rec, J.rec + kW1Codes, la, a, g,
            [&](int t, __m512 y) { h0[t] = crelu2(y); });
        const int b = g >> 1;
        row_group<NT, kLat / 32, PF, false, CONTIG>(J.rec, J.rec + kW1Codes, la, a, g + 1,
            [&](int t, __m512 y) { quant_block_pos<kHid>(h0[t], crelu2(y), S.a2[t0 + t], b); });
    }
    /// w2_col mode: fused crelu2 + uint8 (0..255) quantization + non-zero bitmask directly into S.a2u.
    template <int NT, bool PF, bool CONTIG> void up_pair_col(const CpuJob& J, Slot& S, const Act1* la, int t0, int g) {
        const Act1* a[NT];
        if constexpr (!CONTIG) for (int t = 0; t < NT; ++t) a[t] = &a1_ptr[J.tok[t0 + t]];
        const int b = g >> 1;
        if constexpr (!CONTIG && NT <= 2) {
            static const bool rgp = !getenv("NC_CPU_RGP") || atoi(getenv("NC_CPU_RGP")) != 0;
            if (rgp) {
                row_group_pair<NT, kLat / 32, PF>(J.rec, J.rec + kW1Codes, a, g,
                    [&](int t, __m512 y0, __m512 y1) { quant_block_u8(crelu2(y0), crelu2(y1), S.a2u[t0 + t], b); });
                return;
            }
        }
        __m512 h0[NT];
        row_group<NT, kLat / 32, PF, false, CONTIG>(J.rec, J.rec + kW1Codes, la, a, g,
            [&](int t, __m512 y) { h0[t] = crelu2(y); });
        row_group<NT, kLat / 32, PF, false, CONTIG>(J.rec, J.rec + kW1Codes, la, a, g + 1,
            [&](int t, __m512 y) { quant_block_u8(h0[t], crelu2(y), S.a2u[t0 + t], b); });
    }
    template <bool PF, bool COL> void up_pair_n(const CpuJob& J, Slot& S, const Act1* la, int t0, int nt, int g) {
        if constexpr (COL) {
            switch (nt) {
                case 1: up_pair_col<1, PF, true>(J, S, la, t0, g); break;
                case 2: up_pair_col<2, PF, true>(J, S, la, t0, g); break;
                case 3: up_pair_col<3, PF, true>(J, S, la, t0, g); break;
                case 4: up_pair_col<4, PF, true>(J, S, la, t0, g); break;
                case 5: up_pair_col<5, PF, true>(J, S, la, t0, g); break;
                case 6: up_pair_col<6, PF, true>(J, S, la, t0, g); break;
                case 7: up_pair_col<7, PF, true>(J, S, la, t0, g); break;
                default: up_pair_col<8, PF, true>(J, S, la, t0, g); break;
            }
        } else {
            switch (nt) {
                case 1: up_pair<1, PF, true>(J, S, la, t0, g); break;
                case 2: up_pair<2, PF, true>(J, S, la, t0, g); break;
                case 3: up_pair<3, PF, true>(J, S, la, t0, g); break;
                case 4: up_pair<4, PF, true>(J, S, la, t0, g); break;
                case 5: up_pair<5, PF, true>(J, S, la, t0, g); break;
                case 6: up_pair<6, PF, true>(J, S, la, t0, g); break;
                case 7: up_pair<7, PF, true>(J, S, la, t0, g); break;
                default: up_pair<8, PF, true>(J, S, la, t0, g); break;
            }
        }
    }
    void up(int j, int c) {
        const CpuJob& J = jobs[j];
        Slot& S = slot[j];
        if (w2_col) {
            if (J.nt <= 2) {
                for (int g = c * kC1; g < (c + 1) * kC1; g += 2) {
                    if (J.nt == 1) up_pair_col<1, true, false>(J, S, nullptr, 0, g);
                    else up_pair_col<2, true, false>(J, S, nullptr, 0, g);
                }
            } else {
                const Act1* la = S.la;
                for (int g = c * kC1; g < (c + 1) * kC1; g += 2) {
                    up_pair_n<true, true>(J, S, la, 0, std::min(8, J.nt), g);
                    for (int t0 = 8; t0 < J.nt; t0 += 8)
                        up_pair_n<false, true>(J, S, la + t0, t0, std::min(8, J.nt - t0), g);
                }
            }
            if (J.nt >= 2) build_vnni_plan_range(S.a2u, J.nt, c * (kC1 / 2), (c + 1) * (kC1 / 2), *S.plan);
        } else {
            if (J.nt <= 2) {
                for (int g = c * kC1; g < (c + 1) * kC1; g += 2) {
                    if (J.nt == 1) up_pair<1, true, false>(J, S, nullptr, 0, g);
                    else up_pair<2, true, false>(J, S, nullptr, 0, g);
                }
            } else {
                const Act1* la = S.la;
                for (int g = c * kC1; g < (c + 1) * kC1; g += 2) {
                    up_pair_n<true, false>(J, S, la, 0, std::min(8, J.nt), g);
                    for (int t0 = 8; t0 < J.nt; t0 += 8)
                        up_pair_n<false, false>(J, S, la + t0, t0, std::min(8, J.nt - t0), g);
                }
            }
        }
        if (S.left.fetch_sub(1, std::memory_order_acq_rel) == 1)
            S.ready.store(1, std::memory_order_release);
    }
    void down_col(int j, int s, Worker& W) {
        const CpuJob& J = jobs[j];
        Slot& S = slot[j];
        if (W.zero_ep != moe_ep) { memset(W.out, 0, sizeof(float) * (size_t) T * kLat); W.zero_ep = moe_ep; }
        while (!S.ready.load(std::memory_order_acquire)) _mm_pause();
        const uint8_t* base = J.rec + kRec / 2 + (size_t) s * 128 * kW2ColBlk;
        static const bool vnni1 = getenv("NC_CPU_VNNI1") && atoi(getenv("NC_CPU_VNNI1")) != 0;
        switch (J.nt) {
            case 1:
                if (vnni1) down_slice_vnni_1(base, S.a2u[0], J.w[0], W.out[J.tok[0]] + s * 128);
                else down_slice_1_u8(base, S.a2u[0], J.w[0], W.out[J.tok[0]] + s * 128);
                break;
            case 2: down_slice_vnni_2(base, S.a2u, *S.plan, J.tok, J.w, W.out, s); break;
            case 3: down_slice_vnni_small<3>(base, S.a2u, *S.plan, J.tok, J.w, W.out, s); break;
            case 4: down_slice_vnni_small<4>(base, S.a2u, *S.plan, J.tok, J.w, W.out, s); break;
            case 5: down_slice_vnni_small<5>(base, S.a2u, *S.plan, J.tok, J.w, W.out, s); break;
            case 6: down_slice_vnni_small<6>(base, S.a2u, *S.plan, J.tok, J.w, W.out, s); break;
            case 7: down_slice_vnni_small<7>(base, S.a2u, *S.plan, J.tok, J.w, W.out, s); break;
            case 8: down_slice_vnni_small<8>(base, S.a2u, *S.plan, J.tok, J.w, W.out, s); break;
            default: down_slice_vnni_large(base, S.a2u, *S.plan, J.nt, J.tok, J.w, W.out, s); break;
        }
    }
    template <int NT, bool PF> void down_g(const CpuJob& J, Slot& S, int t0, int g, Worker& W) {
        const uint8_t* r = J.rec + kW1Codes + kW1Scales;
        row_group<NT, kHid / 32, PF, true, true>(r, r + kW1Codes, &S.a2[t0], (const Act2* const*) nullptr, g,
            [&](int t, __m512 y) {
                float* o = W.out[J.tok[t0 + t]] + 16 * g;
                _mm512_store_ps(o, _mm512_fmadd_ps(y, _mm512_set1_ps(J.w[t0 + t]), _mm512_load_ps(o)));
            });
    }
    template <bool PF> void down_g_n(const CpuJob& J, Slot& S, int t0, int nt, int g, Worker& W) {
        switch (nt) {
            case 1: down_g<1, PF>(J, S, t0, g, W); break;
            case 2: down_g<2, PF>(J, S, t0, g, W); break;
            case 3: down_g<3, PF>(J, S, t0, g, W); break;
            case 4: down_g<4, PF>(J, S, t0, g, W); break;
            case 5: down_g<5, PF>(J, S, t0, g, W); break;
            case 6: down_g<6, PF>(J, S, t0, g, W); break;
            case 7: down_g<7, PF>(J, S, t0, g, W); break;
            default: down_g<8, PF>(J, S, t0, g, W); break;
        }
    }
    void down(int j, int c, Worker& W) {
        const CpuJob& J = jobs[j];
        Slot& S = slot[j];
        if (W.zero_ep != moe_ep) { memset(W.out, 0, sizeof(float) * (size_t) T * kLat); W.zero_ep = moe_ep; }
        while (!S.ready.load(std::memory_order_acquire)) _mm_pause();
        // One row-group of w2 (32 KB) stays in Zen 5's 48 KB L1D across all 8-token batches
        for (int g = c * kC2; g < (c + 1) * kC2; ++g) {
            down_g_n<true>(J, S, 0, std::min(8, J.nt), g, W);
            for (int t0 = 8; t0 < J.nt; t0 += 8)
                down_g_n<false>(J, S, t0, std::min(8, J.nt - t0), g, W);
        }
    }
    void task(int i, Worker& W) {
        if (mode == 1) {
            if (*pf_stop == pf_val) return;
            const uint8_t* p = pf[i / kPfChunks] + (size_t) (i % kPfChunks) * kPfBytes;
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < kPfBytes; k += 256)
                acc = _mm512_or_si512(_mm512_or_si512(acc, _mm512_load_si512(p + k)),
                                      _mm512_or_si512(_mm512_or_si512(_mm512_load_si512(p + k + 64), _mm512_load_si512(p + k + 128)), _mm512_load_si512(p + k + 192)));
            W.sink = _mm512_reduce_or_epi32(acc);
            return;
        }
        if (mode == 4) {
            const int nw = (int) w.size();
            const int c0 = i * eh_tot / nw, c1 = (i + 1) * eh_tot / nw;
            const int dim = eh_dim, kcand = eh_kcand;
            for (int c = c0; c < c1; ++c) {
                const int r = eh_row_of[c], idx = eh_idx_of[c];
                const int id = eh_ids[(size_t) r * kcand + idx];
                const float* hv = eh_hid + (size_t) r * dim;
                const int8_t* ww = eh_h + (size_t) id * dim;
                const float* gs = eh_hs + (size_t) id * (dim / 32);
                if (c + 1 < c1) {
                    const int nid = eh_ids[(size_t) eh_row_of[c + 1] * kcand + eh_idx_of[c + 1]];
                    const char* np = (const char*) (eh_h + (size_t) nid * dim);
                    _mm_prefetch(np, _MM_HINT_T0); _mm_prefetch(np + 64, _MM_HINT_T0);
                    _mm_prefetch(np + 128, _MM_HINT_T0); _mm_prefetch(np + 192, _MM_HINT_T0);
                }
                __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                for (int d = 0; d < dim; d += 32) {
                    if (d + 256 < dim) _mm_prefetch((const char*) (ww + d + 256), _MM_HINT_T0);
                    const __m512 sc = _mm512_set1_ps(gs[d >> 5]);
                    const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*) (ww + d))));
                    const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*) (ww + d + 16))));
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(hv + d)), sc, acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(hv + d + 16)), sc, acc1);
                }
                eh_lgs[(size_t) r * kcand + idx] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            }
            return;
        }
        if (mode == 3) {
            const int nw = (int) w.size();
            const int t0 = i * T / nw, t1 = (i + 1) * T / nw;
            for (int t = t0; t < t1; ++t) quant<kLat>(x_in + (size_t) t * kLat, a1[t]);
            return;
        }
        if (mode == 2) {
            const int nw = (int) w.size();
            const int t0 = i * T / nw, t1 = (i + 1) * T / nw;
            for (int t = t0; t < t1; ++t)
                for (int c = 0; c < kLat; c += 16) {
                    __m512 s = _mm512_setzero_ps();
                    for (size_t k = 0; k < w.size(); ++k)
                        if (w[k].zero_ep == moe_ep) s = _mm512_add_ps(s, _mm512_load_ps(w[k].out[t] + c));
                    _mm512_storeu_ps(out_dst + (size_t) t * kLat + c, s);
                }
            return;
        }
        // Interleave up + down in batches of 8 jobs when n >= 24 (prefill) so Act2U8 + VnniPlan stay L3-hot;
        // for small n (decode), run all up before down so workers never spin on S.ready.
        if (n < 24) {
            if (i < n * kT1) {
                up(i / kT1, i % kT1);
            } else {
                const int d = i - n * kT1;
                if (w2_col) down_col(d / kT2Col, d % kT2Col, W);
                else down(d / kT2, d % kT2, W);
            }
            return;
        }
        constexpr int kBatch = 8;
        const int t2 = w2_col ? kT2Col : kT2, per = kT1 + t2;
        const int nb = n / kBatch;   // fold tiny remainder (< kBatch) into the last batch when < 4, else own batch
        const int full_end = (n - nb * kBatch < 4 ? nb - 1 : nb) * kBatch;
        int j0, m, rem;
        if (i < full_end * per) {
            const int bidx = i / (kBatch * per);
            j0 = bidx * kBatch; m = kBatch; rem = i - bidx * kBatch * per;
        } else {
            j0 = full_end; m = n - full_end; rem = i - full_end * per;
        }
        if (rem < m * kT1) {
            up(j0 + rem / kT1, rem % kT1);
        } else {
            const int d = rem - m * kT1;
            if (w2_col) down_col(j0 + d / kT2Col, d % kT2Col, W);
            else down(j0 + d / kT2, d % kT2, W);
        }
    }
    /// Claims tasks of batch `ep` until there are none left.  A late worker's claim fails on the epoch.
    void drain(uint32_t ep, Worker& W) {
        for (;;) {
            uint64_t h = head.load(std::memory_order_acquire);
            if ((uint32_t) (h >> 32) != ep) return;
            const int i = (int) (uint32_t) h;
            if (i >= total) return;
            if (!head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel)) continue;
            task(i, W);
            done.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void worker(int id, int cpu) {
        pin(cpu);
        uint32_t seen = 0;
        for (;;) {
            const uint32_t e = (uint32_t) (head.load(std::memory_order_acquire) >> 32);
            if (e != seen) {
                seen = e;
                drain(e, w[(size_t) id]);
                continue;
            }
            if (quit.load(std::memory_order_relaxed)) return;
            if (hot.load(std::memory_order_relaxed)) { _mm_pause(); continue; }
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit.load() || hot.load() || (uint32_t) (head.load() >> 32) != seen; });
        }
    }
};

void transpose_w2(uint8_t* w2, uint8_t* tmp) {
    const uint8_t* codes = w2;
    const uint8_t* sc = w2 + kW1Codes;
    for (int s = 0; s < 6; ++s) {
        for (int b = 0; b < 128; ++b) {
            uint8_t* dst = tmp + ((size_t) s * 128 + b) * kW2ColBlk;
            uint8_t* dsc = dst;
            uint8_t* dcol = dst + 128;
            for (int q = 0; q < 4; ++q) {
                const int rg0 = s * 8 + q * 2, rg1 = rg0 + 1;
                memcpy(dsc + q * 32, sc + ((size_t) rg0 * 128 + b) * 16, 16);
                memcpy(dsc + q * 32 + 16, sc + ((size_t) rg1 * 128 + b) * 16, 16);
                const uint8_t* c0 = codes + ((size_t) rg0 * 128 + b) * 256;
                const uint8_t* c1 = codes + ((size_t) rg1 * 128 + b) * 256;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t* p0 = c0 + k * 64;
                    const uint8_t* p1 = c1 + k * 64;
                    for (int r = 0; r < 16; ++r) {
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t v0 = p0[r * 4 + j], v1 = p1[r * 4 + j];
                            dcol[(k * 8 + j) * 64 + q * 16 + r] = (uint8_t) ((v0 & 15) | ((v1 & 15) << 4));
                            dcol[(k * 8 + 4 + j) * 64 + q * 16 + r] = (uint8_t) ((v0 >> 4) | ((v1 >> 4) << 4));
                        }
                    }
                }
            }
        }
    }
    memcpy(w2, tmp, kRec / 2);
}

CpuPool::CpuPool(int threads, bool w2_col) : p_(new Impl(w2_col)) {
    const std::vector<int> cores = physical_cores();
    if (threads <= 0) threads = cores.empty() ? (int) std::thread::hardware_concurrency() / 2 : (int) cores.size();
    p_->w.resize((size_t) threads);
    memset((void*) p_->w.data(), 0, sizeof(Worker) * p_->w.size());
    pin(cores.empty() ? -1 : cores[0]);
    for (int i = 1; i < threads; ++i) p_->th.emplace_back([this, i, c = i < (int) cores.size() ? cores[(size_t) i] : -1] { p_->worker(i, c); });
}
CpuPool::~CpuPool() {
    { std::lock_guard<std::mutex> lk(p_->mu); p_->quit = true; }
    p_->cv.notify_all();
    for (auto& t : p_->th) t.join();
}
int CpuPool::threads() const { return (int) p_->w.size(); }
void CpuPool::exact_head(const float* hhid, const int8_t* hhead, const float* hhead_s, int rows, int dim, int kcand,
                         const int* cnt, const int* ids, float* lgs, int* best) {
    Impl& P = *p_;
    int tot = 0;
    for (int r = 0; r < rows; ++r) {
        const int n = std::min(cnt[r], kcand);
        for (int i = 0; i < n && tot < Impl::kEhCap; ++i) { P.eh_row_of[tot] = r; P.eh_idx_of[tot] = i; ++tot; }
    }
    if (tot <= 0) { for (int r = 0; r < rows; ++r) best[r] = 0; return; }
    P.eh_hid = hhid; P.eh_h = hhead; P.eh_hs = hhead_s;
    P.eh_rows = rows; P.eh_dim = dim; P.eh_kcand = kcand; P.eh_tot = tot;
    P.eh_cnt = cnt; P.eh_ids = ids; P.eh_lgs = lgs;
    if (tot >= 16 && P.w.size() > 1) {
        P.mode = 4; P.total = (int) P.w.size();
        P.done.store(0, std::memory_order_relaxed);
        ++P.epoch;
        if (!P.hot.load(std::memory_order_relaxed)) {
            { std::lock_guard<std::mutex> lk(P.mu); P.head.store((uint64_t) P.epoch << 32, std::memory_order_release); }
            P.cv.notify_all();
        } else {
            P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
        }
        P.drain(P.epoch, P.w[0]);
        while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
        P.mode = 0;
    } else {
        for (int c = 0; c < tot; ++c) {
            const int r = P.eh_row_of[c], idx = P.eh_idx_of[c];
            const int id = ids[(size_t) r * kcand + idx];
            const float* hv = hhid + (size_t) r * dim;
            const int8_t* ww = hhead + (size_t) id * dim;
            const float* gs = hhead_s + (size_t) id * (dim / 32);
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            for (int d = 0; d < dim; d += 32) {
                const __m512 sc = _mm512_set1_ps(gs[d >> 5]);
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*) (ww + d))));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*) (ww + d + 16))));
                acc0 = _mm512_fmadd_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(hv + d)), sc, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(hv + d + 16)), sc, acc1);
            }
            lgs[(size_t) r * kcand + idx] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        }
    }
    for (int r = 0; r < rows; ++r) {
        const int n = std::min(cnt[r], kcand);
        float bv = -INFINITY; int bi = n > 0 ? ids[(size_t) r * kcand] : 0;
        for (int i = 0; i < n; ++i) {
            const float v = lgs[(size_t) r * kcand + i];
            const int id = ids[(size_t) r * kcand + i];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        best[r] = bi;
    }
}
void CpuPool::awake(bool on) {
    { std::lock_guard<std::mutex> lk(p_->mu); p_->hot = on; }
    if (on) p_->cv.notify_all();
}

void CpuPool::prefetch(const uint8_t* const* recs, int n, const volatile uint32_t* stop, uint32_t stop_val) {
    Impl& P = *p_;
    if (n <= 0) return;
    P.mode = 1; P.pf = recs; P.pf_stop = stop; P.pf_val = stop_val;
    P.total = n * Impl::kPfChunks;
    P.done.store(0, std::memory_order_relaxed);
    ++P.epoch;
    P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
    if (!P.hot.load(std::memory_order_relaxed)) { std::lock_guard<std::mutex> lk(P.mu); P.cv.notify_all(); }
    P.drain(P.epoch, P.w[0]);
    while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
    P.mode = 0;
}

void CpuPool::run_q(const Act1* a1_in, int T, const CpuJob* jobs, int n, float* out) {
    Impl& P = *p_;
    if (n <= 0) { memset(out, 0, sizeof(float) * (size_t) T * kLat); return; }
    P.a1_ptr = a1_in;
    for (int j = 0, off = 0; j < n; ++j) {
        if (jobs[j].nt >= 3) {
            Act1* dst = P.lapool + off;
            for (int t = 0; t < jobs[j].nt; ++t) dst[t] = a1_in[jobs[j].tok[t]];
            P.slot[j].la = dst;
        }
        if (P.w2_col) {
            P.slot[j].a2u = P.a2upool + off;
            P.slot[j].plan = &P.plans[j];
        } else {
            P.slot[j].a2 = P.a2pool + off;
        }
        off += jobs[j].nt;
        P.slot[j].left.store(kT1, std::memory_order_relaxed);
        P.slot[j].ready.store(0, std::memory_order_relaxed);
    }
    P.mode = 0;
    P.jobs = jobs; P.n = n; P.T = T; P.total = n * (kT1 + (P.w2_col ? kT2Col : kT2));
    P.done.store(0, std::memory_order_relaxed);
    ++P.epoch;
    P.moe_ep = P.epoch;
    if (!P.hot.load(std::memory_order_relaxed)) {
        { std::lock_guard<std::mutex> lk(P.mu); P.head.store((uint64_t) P.epoch << 32, std::memory_order_release); }
        P.cv.notify_all();
    } else {
        P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
    }
    P.drain(P.epoch, P.w[0]);
    while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
    if (T >= 16 && P.w.size() > 1) {
        P.mode = 2; P.out_dst = out; P.total = (int) P.w.size();
        P.done.store(0, std::memory_order_relaxed);
        ++P.epoch;
        if (!P.hot.load(std::memory_order_relaxed)) {
            { std::lock_guard<std::mutex> lk(P.mu); P.head.store((uint64_t) P.epoch << 32, std::memory_order_release); }
            P.cv.notify_all();
        } else {
            P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
        }
        P.drain(P.epoch, P.w[0]);
        while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
        P.mode = 0;
    } else {
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < kLat; i += 16) {
                __m512 s = _mm512_setzero_ps();
                for (size_t k = 0; k < P.w.size(); ++k)
                    if (P.w[k].zero_ep == P.moe_ep) s = _mm512_add_ps(s, _mm512_load_ps(P.w[k].out[t] + i));
                _mm512_storeu_ps(out + (size_t) t * kLat + i, s);
            }
    }
}

void CpuPool::run(const float* x, int T, const CpuJob* jobs, int n, float* out) {
    Impl& P = *p_;
    if (n <= 0) { memset(out, 0, sizeof(float) * (size_t) T * kLat); return; }
    if (T >= 32 && P.w.size() > 1) {
        P.mode = 3; P.x_in = x; P.T = T; P.total = (int) P.w.size();
        P.done.store(0, std::memory_order_relaxed);
        ++P.epoch;
        if (!P.hot.load(std::memory_order_relaxed)) {
            { std::lock_guard<std::mutex> lk(P.mu); P.head.store((uint64_t) P.epoch << 32, std::memory_order_release); }
            P.cv.notify_all();
        } else {
            P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
        }
        P.drain(P.epoch, P.w[0]);
        while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
        P.mode = 0;
    } else {
        for (int t = 0; t < T; ++t) quant<kLat>(x + (size_t) t * kLat, P.a1[t]);
    }
    run_q(P.a1.get(), T, jobs, n, out);
}

}  // namespace nemochonk
