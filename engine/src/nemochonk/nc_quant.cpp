#include "nc_quant.hpp"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
namespace nemochonk {
namespace {
float from_bf16(uint16_t v) { const uint32_t u = (uint32_t) v << 16; float f; memcpy(&f, &u, 4); return f; }
uint16_t to_half(float f) { return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0); }
float from_half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
/// the scale (a half) that minimizes the squared error of one block of 32 values
uint16_t fit(const float* x, int B, int8_t* q) {
    const int qm = (1 << (B - 1)) - 1;
    float m = 0;
    for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[i]));
    if (m <= 1e-30f) { memset(q, 0, 32); return 0; }
    const __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    const __m512 lo = _mm512_set1_ps((float) (-qm - 1)), hi = _mm512_set1_ps((float) qm);
    uint16_t bs = 0; float be = INFINITY;
    const int steps = B >= 8 ? 1 : B == 6 ? 8 : 16;
    for (int k = 0; k < steps; ++k) {
        const float s0 = m / (float) qm * (1.f - 0.025f * (float) k * (B == 6 ? 0.6f : 1.f));
        const uint16_t h = to_half(s0 * kScaleMul);
        const float s = from_half(h) / kScaleMul;
        if (s <= 1e-30f) continue;
        const __m512 is = _mm512_set1_ps(1.f / s), vs = _mm512_set1_ps(s);
        const auto err = [&](__m512 v) {
            const __m512 r = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_roundscale_ps(_mm512_mul_ps(v, is), 0)));
            const __m512 d = _mm512_fnmadd_ps(r, vs, v);
            return _mm512_reduce_add_ps(_mm512_mul_ps(d, d));
        };
        const float e = err(a) + err(b);
        if (e < be) { be = e; bs = h; }
    }
    const float s = from_half(bs) / kScaleMul;
    if (s <= 1e-30f) { memset(q, 0, 32); return 0; }
    for (int i = 0; i < 32; ++i) q[i] = (int8_t) std::clamp((int) std::lrintf(x[i] / s), -qm - 1, qm);
    return bs;
}
}  // namespace
void quantize_bf16(const uint16_t* src, int64_t rows, int64_t cols, int B, uint32_t* dst, int threads) {
    const int64_t groups = (rows + 31) / 32, nsb = cols / 64;
    const int W = sb_words(B);
    std::atomic<int64_t> next{0};
    auto work = [&] {
        for (;;) {
            const int64_t g = next.fetch_add(1);
            if (g >= groups) return;
            uint32_t* D = dst + g * nsb * W * 32;
            memset(D, 0, (size_t) nsb * W * 128);
            for (int r = 0; r < 32 && g * 32 + r < rows; ++r) {
                const uint16_t* s = src + (g * 32 + r) * cols;
                for (int64_t sb = 0; sb < nsb; ++sb, s += 64) {
                    uint32_t* d = D + sb * W * 32 + r;
                    if (B == 16) {
                        for (int i = 0; i < 32; ++i) d[32 * i] = (uint32_t) s[2 * i] | (uint32_t) s[2 * i + 1] << 16;
                        continue;
                    }
                    uint32_t sc = 0;
                    for (int h = 0; h < 2; ++h) {
                        float x[32]; int8_t q[32];
                        for (int i = 0; i < 32; ++i) x[i] = from_bf16(s[32 * h + i]);
                        sc |= (uint32_t) fit(x, B, q) << (16 * h);
                        uint32_t* w = d + 32 * (1 + h * B);
                        for (int i = 0; i < 32; ++i) {
                            const uint64_t v = (uint64_t) ((uint32_t) q[i] & ((1u << B) - 1)) << (i * B % 32);
                            w[32 * (i * B / 32)] |= (uint32_t) v;
                            if (v >> 32) w[32 * (i * B / 32 + 1)] |= (uint32_t) (v >> 32);
                        }
                    }
                    d[0] = sc;
                }
            }
        }
    };
    std::vector<std::thread> t;
    for (int i = 1; i < threads; ++i) t.emplace_back(work);
    work();
    for (auto& i : t) i.join();
}
}  // namespace nemochonk
