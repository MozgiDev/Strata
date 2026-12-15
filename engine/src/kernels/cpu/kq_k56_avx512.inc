// src/kernels/cpu/kq_k56_avx512.inc - Q5_K and Q6_K rows for several tokens at once on AVX-512 VNNI (opt-in, STRATA_CPU_AVX512=1),
// BIT-EXACT against the Arith::Avx2 one-token dots (ggml's AVX2 q5_K / q6_K branches, src/quant/x86/x86_dots.inc), which the pool runs
// today (as their 1-row / x4 AVX-512 ports).  Included by kq_avx512.cpp (same /arch:AVX512 translation unit, its helpers: half_at,
// hsum_float_8, q8s_prep, kTile, kMaxNbK, kQ8sStack); reached through kq512_rows / kq512_gu_rows for types 13 / 14 only.
//
// Why: in a decode window a missed expert often serves 2-4 tokens; the per-token dots then decode every Q5_K / Q6_K block once per token
// and the pool is compute bound (bench: 27-45 GB/s with 6 threads at 4 tokens, against ~57 GB/s of RAM).  Here a row is decoded once
// into 64-byte vectors and every token of the group runs on it from L1, as kq_avx512.cpp does for Q4_K.
//
// What is the same as the AVX2 dot, token by token and block by block:
//   - the integer lane values.  ggml's lane i (of 8) is the sum over the block's 32-byte chunks of scale * (bytes 4i..4i+3 of the chunk
//     multiplied pairwise: maddubs + madd).  Here vpdpbusd adds the same four byte products into one i32 lane (Q5_K values 0..31, Q6_K
//     0..63, unsigned; activations signed), vpdpwssd multiplies that lane by its scale (the scale as the low 16 bits of the i32, high
//     half zero; the lane's sum - at most 31 * 128 * 4 = 15872 for Q5_K, 63 * 128 * 4 = 32256 for Q6_K in magnitude - fits the i16
//     view, its high half times zero is zero), and the two 256-bit halves (two chunks) are added at the end: integer sums, exact in any
//     order.  Q6_K's -32 offset is ggml's own lane-wise correction: (madd(bsums, scales16) << 5) subtracted from the lanes.
//   - the float steps: d = y.d * x.d (Q5_K: dmin = -y.d * x.dmin and the scalar mins sum `summs += dmin * (int)`), one fmadd of
//     d * the block's eight lanes per block in order, hsum_float_8 last (Q5_K: + summs).
// The self-check of native_expert.cpp (kq512_ok) compares these rows with the build's dot on first use; a mismatch turns them off.

namespace {
namespace k56 {   // (the upstream file has its own Q5KExp / Q6KExp / q5k_* / q6k_* since 0.2.2x: these are the opt-in's, kept as measured)

// ---- Q5_K: the Q4_K layout of Q4KExp with the fifth bit from qh (bit 2j of byte l for value l of chunk 2j, bit 2j+1 for chunk 2j+1)
struct alignas(64) Q5KExp {
    __m512i w[4];
    __m512i s[4];
    __m128i mins;
    float xd, xdmin;
};

inline void q5k_expand(const block_q5_K* x, int nb, Q5KExp* e) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i one = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i) {
        e[i].xd = half_at(&x[i], 0);
        e[i].xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        uint8_t sc[16];
        std::memcpy(sc, utmp, 16);
        e[i].mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        for (int j = 0; j < 4; ++j) {
            const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
            // (shift counts 2j and 2j+1 < 8 on bytes masked to one bit afterwards: no bit crosses into a neighbouring byte's result)
            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hbits, 2 * j), one), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hbits, 2 * j + 1), one), 4);
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(q5bits, m4), h0);
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), h1);
            e[i].w[j] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            e[i].s[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * j])), _mm256_set1_epi32(sc[2 * j + 1]), 1);
        }
    }
}

template <int NT>
inline void q5k_tile(const Q5KExp* e, int nb, const void* const* act, const __m128i* q8s_all, float* res) {
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    const __m512i zero = _mm512_setzero_si512();
    const __m128i mzero = _mm_setzero_si128();
    for (int i = 0; i < nb; ++i) {
        const Q5KExp& b = e[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * b.xd;
            const float dmin = -y->d * b.xdmin;
            const __m128i prod = _mm_madd_epi16(b.mins, q8s_all[(size_t) t * (size_t) nb + (size_t) i]);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * _mm_extract_epi32(hsum, 0);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i a16 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], y0));
            a16 = _mm512_dpwssd_epi32(a16, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], y1));
            a16 = _mm512_dpwssd_epi32(a16, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], y2));
            a16 = _mm512_dpwssd_epi32(a16, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], y3));
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K: vector k holds the values 64k..64k+63 (chunks 2k | 2k+1 of ggml's loop), as unsigned 0..63; its scale vector gives lane L
// (4 bytes) the scale of its 16 values, scales[4k + L/4], as a zero-extended 16-bit value.  sc16: the 16 scales as i16 for the correction.
struct alignas(64) Q6KExp {
    __m512i w[4];
    __m512i s[4];
    __m256i sc16;
    float xd;
};

inline void q6k_expand(const block_q6_K* x, int nb, Q6KExp* e) {
    const __m256i m3 = _mm256_set1_epi8(3), m15 = _mm256_set1_epi8(15);
    const __m512i lo16 = _mm512_set1_epi32(0xFFFF);
    for (int i = 0; i < nb; ++i) {
        e[i].xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        e[i].sc16 = _mm256_cvtepi8_epi16(scales);
        for (int h = 0; h < 2; ++h) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64 * h));
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64 * h + 32));
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32 * h));
            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);
            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
            // ggml's chunk order inside a 128-value half: q4_0 (values 0-31), q4_1 (32-63), q4_2 (64-95), q4_3 (96-127)
            e[i].w[2 * h + 0] = _mm512_inserti64x4(_mm512_castsi256_si512(q4_0), q4_1, 1);
            e[i].w[2 * h + 1] = _mm512_inserti64x4(_mm512_castsi256_si512(q4_2), q4_3, 1);
        }
        for (int k = 0; k < 4; ++k) {
            const char b0 = (char) (4 * k), b1 = (char) (4 * k + 1), b2 = (char) (4 * k + 2), b3 = (char) (4 * k + 3);
            const __m128i idx = _mm_setr_epi8(b0, b0, b0, b0, b1, b1, b1, b1, b2, b2, b2, b2, b3, b3, b3, b3);
            e[i].s[k] = _mm512_and_si512(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(scales, idx)), lo16);
        }
    }
}

template <int NT>
inline void q6k_tile(const Q6KExp* e, int nb, const void* const* act, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const Q6KExp& b = e[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * b.xd;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, b.sc16), 5);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i a16 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], y0));
            a16 = _mm512_dpwssd_epi32(a16, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], y1));
            a16 = _mm512_dpwssd_epi32(a16, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], y2));
            a16 = _mm512_dpwssd_epi32(a16, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], y3));
            __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
            sumi = _mm256_sub_epi32(sumi, q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template <typename F>
inline void k56_tiles(int nt, F&& f) {   // f(t0, k): run tokens t0..t0+k-1 (k <= kTile)
    for (int t0 = 0; t0 < nt; t0 += kTile) f(t0, nt - t0 < kTile ? nt - t0 : kTile);
}

#define K56_SWITCH(FN, k, ...)                                \
    switch (k) {                                              \
        case 1: FN<1>(__VA_ARGS__); break;                    \
        case 2: FN<2>(__VA_ARGS__); break;                    \
        case 3: FN<3>(__VA_ARGS__); break;                    \
        case 4: FN<4>(__VA_ARGS__); break;                    \
        case 5: FN<5>(__VA_ARGS__); break;                    \
        default: FN<6>(__VA_ARGS__); break;                   \
    }

// one row (or a gate/up pair) of type 13 / 14 for nt tokens; nb <= kMaxNbK (checked by the callers)
void k56_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    if (type == 13) {
        Q5KExp e[kMaxNbK];
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        for (int r = r0; r < r1; ++r) {
            q5k_expand((const block_q5_K*) (w + (size_t) r * row_bytes), nb, e);
            k56_tiles(nt, [&](int t0, int k) {
                float s[kTile];
                K56_SWITCH(q5k_tile, k, e, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            });
        }
        if (q8s != q8s_stack) std::free(q8s);
    } else {
        Q6KExp e[kMaxNbK];
        for (int r = r0; r < r1; ++r) {
            q6k_expand((const block_q6_K*) (w + (size_t) r * row_bytes), nb, e);
            k56_tiles(nt, [&](int t0, int k) {
                float s[kTile];
                K56_SWITCH(q6k_tile, k, e, nb, act + t0, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            });
        }
    }
}

void k56_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff,
                 int r0, int r1) {
    const int nb = n / QK_K;
    if (type == 13) {
        Q5KExp eg[kMaxNbK], eu[kMaxNbK];
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        for (int r = r0; r < r1; ++r) {
            q5k_expand((const block_q5_K*) (blob + (size_t) r * gu_row), nb, eg);
            q5k_expand((const block_q5_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            k56_tiles(nt, [&](int t0, int k) {
                float g[kTile], u[kTile];
                K56_SWITCH(q5k_tile, k, eg, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, g);
                K56_SWITCH(q5k_tile, k, eu, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, u);
                // native_gu_rows' own SwiGLU expression, as kq512_gu_rows
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            });
        }
        if (q8s != q8s_stack) std::free(q8s);
    } else {
        Q6KExp eg[kMaxNbK], eu[kMaxNbK];
        for (int r = r0; r < r1; ++r) {
            q6k_expand((const block_q6_K*) (blob + (size_t) r * gu_row), nb, eg);
            q6k_expand((const block_q6_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            k56_tiles(nt, [&](int t0, int k) {
                float g[kTile], u[kTile];
                K56_SWITCH(q6k_tile, k, eg, nb, act + t0, g);
                K56_SWITCH(q6k_tile, k, eu, nb, act + t0, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            });
        }
    }
}

#undef K56_SWITCH

}  // namespace k56
}  // namespace
