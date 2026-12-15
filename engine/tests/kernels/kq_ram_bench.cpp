// kq_ram_bench.cpp - standalone (no CUDA) microbenchmark of the CPU expert pool's dot path, using the REAL quant-layer kernels
// (src/quant, linked from source). One expert matrix shape as the pool sees it:
//   gate/up: 512 rows x 2048 cols (Q4_K layers 0-23, Q5_K layers 24-39)
//   down   : 2048 rows x 512 cols (Q5_K layers 0-15, Q6_K layers 16-39)
// against Q8_K activations, 1 and 4 tokens, cycling through >= 400 MB of weights (RAM, not cache), 1 and 6 threads.
// Kernels: the dispatch the pool uses (checked_dot_kernel(type, default_arith) for nt==1, dot_x4_kernel for nt>=2), capped at
// Isa::Avx2 or Isa::Avx512 to compare. Also a pure 512-bit read loop on the same buffer as the RAM ceiling.
// Parity: AVX-512 vs AVX2 outputs compared bitwise on the random data.
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <vector>

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/types.hpp"
#include "strata/kernels/cpu/kq_avx512.hpp"
static bool g_kq512 = false;

namespace sq = strata::quant;

static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static inline uint64_t rnd() { g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17; return g_seed; }

struct Case { const char* name; sq::Type t; int n; int rows; };

static size_t row_bytes(sq::Type t, int n) { return sq::row_bytes((int) t, n); }

// fill a buffer of K-quant rows with random bytes, fix the f16 scales to sane values
static void fill_rows(uint8_t* p, size_t bytes, sq::Type t) {
    uint64_t* q = (uint64_t*) p;
    for (size_t i = 0; i < bytes / 8; ++i) q[i] = rnd();
    const size_t bb = sq::type_info((int) t)->bytes;
    for (size_t off = 0; off + bb <= bytes; off += bb) {
        uint8_t* b = p + off;
        if (t == sq::Type::Q6_K) { b[bb - 2] = 0x66; b[bb - 1] = 0x1e; }               // d at the end (~0.006)
        else { b[0] = 0x66; b[1] = 0x1e; b[2] = 0x66; b[3] = 0x1a; }                  // d, dmin
    }
}

static void pin(int i) { SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << (2 * i)); }

struct Res { double gbps; double secs; };

// worker: walk matrices [m0, m1) for `passes` passes
static void run_mats(const uint8_t* base, size_t mat_bytes, size_t m0, size_t m1, int passes, const Case& c, int nt,
                     const sq::DotKernel* k1, const sq::DotX4Kernel* k4, const void* const* act, float* sink) {
    const size_t rb = row_bytes(c.t, c.n);
    float acc = 0.f;
    std::vector<float> out((size_t) nt * c.rows);
    for (int p = 0; p < passes; ++p)
        for (size_t m = m0; m < m1; ++m) {
            const uint8_t* w = base + m * mat_bytes;
            if (g_kq512) {
                float* op[4];
                for (int t = 0; t < nt; ++t) op[t] = &out[(size_t) t * c.rows];
                strata::kernels::cpu::kq512_k56_rows((int) c.t, w, rb, c.n, act, nt, op, 0, c.rows);
            } else if (k4) {
                for (int r = 0; r + 4 <= c.rows; r += 4)
                    for (int t = 0; t < nt; ++t) {
                        float s4[4];
                        k4->fn(c.n, s4, w + (size_t) r * rb, rb, act[t]);
                        out[(size_t) t * c.rows + r + 0] = s4[0]; out[(size_t) t * c.rows + r + 1] = s4[1];
                        out[(size_t) t * c.rows + r + 2] = s4[2]; out[(size_t) t * c.rows + r + 3] = s4[3];
                    }
            } else {
                for (int r = 0; r < c.rows; ++r)
                    for (int t = 0; t < nt; ++t) k1->fn(c.n, &out[(size_t) t * c.rows + r], w + (size_t) r * rb, act[t]);
            }
            acc += out[0];
        }
    *sink += acc;
}

static Res bench(const uint8_t* base, size_t nmat, size_t mat_bytes, const Case& c, int nt, const sq::DotKernel* k1,
                 const sq::DotX4Kernel* k4, const void* const* act, int nthr, int passes) {
    std::vector<std::thread> th;
    std::vector<float> sinks(nthr * 16, 0.f);
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::chrono::steady_clock::time_point> t_end(nthr);
    for (int i = 0; i < nthr; ++i)
        th.emplace_back([&, i] {
            pin(i);
            const size_t m0 = nmat * i / nthr, m1 = nmat * (i + 1) / nthr;
            ready++;
            while (!go.load()) _mm_pause();
            run_mats(base, mat_bytes, m0, m1, passes, c, nt, k1, k4, act, &sinks[i * 16]);
        });
    while (ready.load() < nthr) _mm_pause();
    t0 = std::chrono::steady_clock::now();
    go = true;
    for (auto& t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    float z = 0; for (float v : sinks) z += v;
    if (z == 12345.f) std::printf(".");
    return {(double) nmat * mat_bytes * passes / s / 1e9, s};
}

static double read_bw(const uint8_t* base, size_t bytes, int nthr, int passes) {
    std::vector<std::thread> th;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<long long> sinks(nthr * 8);
    for (int i = 0; i < nthr; ++i)
        th.emplace_back([&, i] {
            pin(i);
            const size_t b0 = (bytes / 64 * i / nthr) * 64, b1 = (bytes / 64 * (i + 1) / nthr) * 64;
            ready++;
            while (!go.load()) _mm_pause();
            __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
            for (int p = 0; p < passes; ++p)
                for (size_t o = b0; o + 256 <= b1; o += 256) {
                    a0 = _mm512_xor_si512(a0, _mm512_load_si512(base + o));
                    a1 = _mm512_xor_si512(a1, _mm512_load_si512(base + o + 64));
                    a2 = _mm512_xor_si512(a2, _mm512_load_si512(base + o + 128));
                    a3 = _mm512_xor_si512(a3, _mm512_load_si512(base + o + 192));
                }
            sinks[i * 8] = _mm512_reduce_add_epi64(_mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3)));
        });
    while (ready.load() < nthr) _mm_pause();
    auto t0 = std::chrono::steady_clock::now();
    go = true;
    for (auto& t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    long long z = 0; for (auto v : sinks) z ^= v;
    if (z == 12345) std::printf(".");
    return (double) bytes * passes / s / 1e9;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t total_mb = argc > 1 ? (size_t) std::atoi(argv[1]) : 512;
    const int passes = argc > 2 ? std::atoi(argv[2]) : 3;
    const auto& cp = sq::caps();
    std::printf("caps: avx2=%d avx512=%d vnni=%d  default_arith=%d best_isa=%d\n", cp.avx2, cp.avx512, cp.avx512_vnni,
                (int) sq::default_arith(), (int) sq::best_isa());
    const Case cases[] = {
        {"Q4_K gate/up 512x2048", sq::Type::Q4_K, 2048, 512},
        {"Q5_K gate/up 512x2048", sq::Type::Q5_K, 2048, 512},
        {"Q5_K down 2048x512", sq::Type::Q5_K, 512, 2048},
        {"Q6_K down 2048x512", sq::Type::Q6_K, 512, 2048},
    };
    const sq::Arith ar = sq::default_arith();
    // activations: 4 tokens of 2048 floats -> Q8_K
    const sq::ActKernel* ak = sq::checked_act_kernel(sq::Type::Q8_K, ar);
    if (!ak) { std::printf("no Q8_K act kernel\n"); return 1; }
    std::vector<std::vector<uint8_t>> actbuf(4, std::vector<uint8_t>(row_bytes(sq::Type::Q8_K, 2048)));
    const void* act[4];
    for (int t = 0; t < 4; ++t) {
        std::vector<float> x(2048);
        for (auto& v : x) v = (float) ((int) (rnd() % 20001) - 10000) / 3000.f;
        ak->fn(x.data(), actbuf[t].data(), 2048);
        act[t] = actbuf[t].data();
    }
    const size_t total = total_mb << 20;
    uint8_t* buf = (uint8_t*) _aligned_malloc(total, 4096);
    {
        double rb1 = 0, rb6 = 0;
        fill_rows(buf, total, sq::Type::Q4_K);
        rb1 = read_bw(buf, total, 1, passes);
        rb6 = read_bw(buf, total, 6, passes);
        std::printf("pure 512-bit read of %zu MB: 1 thread %.1f GB/s, 6 threads %.1f GB/s\n", total_mb, rb1, rb6);
    }
    for (const Case& c : cases) {
        const size_t mb = row_bytes(c.t, c.n) * c.rows;
        const size_t nmat = total / mb;
        fill_rows(buf, nmat * mb, c.t);
        const sq::DotKernel* k2 = sq::dot_kernel(c.t, ar, sq::Isa::Avx2);
        const sq::DotKernel* k5 = sq::dot_kernel(c.t, ar, sq::Isa::Avx512);
        const sq::DotKernel* kc = sq::checked_dot_kernel(c.t, ar);
        const sq::DotX4Kernel* x2 = sq::dot_x4_kernel(c.t, ar, sq::Isa::Avx2);
        const sq::DotX4Kernel* x5 = sq::dot_x4_kernel(c.t, ar, sq::Isa::Avx512);
        const sq::DotX4Kernel* xp = sq::dot_x4_kernel(c.t, ar);
        std::printf("\n== %s: %zu B/matrix, %zu matrices (%.0f MB)\n   pool picks nt=1: %s | nt>=2: %s | avx2-capped x4: %s\n", c.name, mb, nmat,
                    nmat * mb / 1e6, kc ? kc->name : "-", xp ? xp->name : "-", x2 ? x2->name : "none (1-row dots)");
        // parity: AVX-512 vs AVX2, all rows of 8 matrices, 4 tokens, 1-row and x4 kernels
        {
            size_t diff1 = 0, diff4 = 0, diffx = 0, cnt = 0;
            const size_t rb = row_bytes(c.t, c.n);
            for (size_t m = 0; m < 8; ++m)
                for (int r = 0; r + 4 <= c.rows; r += 4)
                    for (int t = 0; t < 4; ++t) {
                        const uint8_t* w = buf + m * mb + (size_t) r * rb;
                        float a2[4], a5[4], b2[4], b5[4];
                        for (int k = 0; k < 4; ++k) { k2->fn(c.n, &a2[k], w + k * rb, act[t]); k5->fn(c.n, &a5[k], w + k * rb, act[t]); }
                        if (x2) x2->fn(c.n, b2, w, rb, act[t]); else std::memcpy(b2, a2, 16);
                        x5->fn(c.n, b5, w, rb, act[t]);
                        diff1 += std::memcmp(a2, a5, 16) != 0;
                        diff4 += std::memcmp(b2, b5, 16) != 0;
                        diffx += std::memcmp(a2, b5, 16) != 0;
                        cnt++;
                    }
            std::printf("   parity (groups of 4 rows, %zu): 1-row avx512 vs avx2 differ %zu, x4 avx512 vs avx2 differ %zu, x4-avx512 vs 1-row-avx2 differ %zu\n",
                        cnt, diff1, diff4, diffx);
        }
        for (int nt : {1, 2, 4}) {
            for (int thr : {1, 6}) {
                // what the pool runs: nt==1 -> 1-row dot; nt>=2 -> x4
                const Res r2 = bench(buf, nmat, mb, c, nt, k2, nt >= 2 ? x2 : nullptr, act, thr, passes);
                const Res r5 = bench(buf, nmat, mb, c, nt, k5, nt >= 2 ? x5 : nullptr, act, thr, passes);
                std::printf("   nt=%d thr=%d: AVX2 %.1f GB/s | AVX-512 VNNI %.1f GB/s  (%.2fx)\n", nt, thr, r2.gbps, r5.gbps, r5.gbps / r2.gbps);
            }
        }
        {
            // parity of the decode-once kernel (kq512_rows) against the pool's per-token dot
            size_t d = 0, cnt = 0;
            const size_t rb = row_bytes(c.t, c.n);
            for (int nt : {1, 2, 3, 4}) for (size_t m = 0; m < 8; ++m) {
                std::vector<float> o((size_t) 4 * c.rows); float* op[4];
                for (int t = 0; t < 4; ++t) op[t] = &o[(size_t) t * c.rows];
                strata::kernels::cpu::kq512_k56_rows((int) c.t, buf + m * mb, rb, c.n, act, nt, op, 0, c.rows);
                for (int t = 0; t < nt; ++t) for (int r = 0; r < c.rows; ++r) {
                    float ref; kc->fn(c.n, &ref, buf + m * mb + (size_t) r * rb, act[t]);
                    d += std::memcmp(&ref, &op[t][r], 4) != 0; cnt++;
                }
            }
            std::printf("   kq512_rows (decode-once, AVX-512 VNNI) vs pool dot: %zu of %zu outputs differ\n", d, cnt);
            // gate/up form (SwiGLU of two rows), matrix pairs: gate = matrix 2m, up = matrix 2m+1
            if (c.rows == 512) {
                size_t dg = 0, cg = 0;
                for (int nt : {1, 2, 3, 4}) for (size_t m = 0; m < 4; ++m) {
                    const uint8_t* g = buf + 2 * m * mb;
                    std::vector<float> o((size_t) 4 * c.rows); float* op[4];
                    for (int t = 0; t < 4; ++t) op[t] = &o[(size_t) t * c.rows];
                    strata::kernels::cpu::kq512_k56_gu_rows((int) c.t, g, rb, mb, c.n, act, nt, op, 0, c.rows);
                    for (int t = 0; t < nt; ++t) for (int r = 0; r < c.rows; ++r) {
                        float gg = 0.f, uu = 0.f;
                        kc->fn(c.n, &gg, g + (size_t) r * rb, act[t]);
                        kc->fn(c.n, &uu, g + mb + (size_t) r * rb, act[t]);
                        const float gs = *static_cast<volatile const float*>(&gg), us = *static_cast<volatile const float*>(&uu);
                        const float want = (gs / (1.f + std::exp(-gs))) * us;
                        dg += std::memcmp(&want, &op[t][r], 4) != 0; cg++;
                    }
                }
                std::printf("   kq512_gu_rows (SwiGLU) vs pool dot + SwiGLU: %zu of %zu outputs differ\n", dg, cg);
            }
            for (int nt : {1, 2, 3, 4}) for (int thr : {1, 6}) {
                const Res rx = bench(buf, nmat, mb, c, nt, k5, nt >= 2 ? x5 : nullptr, act, thr, passes);
                g_kq512 = true;
                const Res rk = bench(buf, nmat, mb, c, nt, k5, nullptr, act, thr, passes);
                g_kq512 = false;
                std::printf("   nt=%d thr=%d: pool path %.1f GB/s | kq512_rows %.1f GB/s (%.2fx)\n", nt, thr, rx.gbps, rk.gbps, rk.gbps / rx.gbps);
            }
        }
        // one more: per-matrix compute rate from L2 (same matrix every time) for the AVX-512 path, 1 thread
        {
            const int reps = 400;
            for (int nt : {1, 4}) {
                Res r = bench(buf, 1, mb, c, nt, k5, nt >= 2 ? x5 : nullptr, act, 1, reps);
                Res q = bench(buf, 1, mb, c, nt, k2, nt >= 2 ? x2 : nullptr, act, 1, reps);
                std::printf("   cache-resident (1 matrix, L2), 1 thread, nt=%d: AVX2 %.1f GB/s | AVX-512 %.1f GB/s  (%.1f / %.1f us per matrix)\n", nt,
                            q.gbps, r.gbps, q.secs / reps * 1e6, r.secs / reps * 1e6);
            }
        }
    }
    _aligned_free(buf);
    return 0;
}
