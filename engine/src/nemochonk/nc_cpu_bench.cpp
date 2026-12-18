// nc_cpu_bench - the CPU experts against a plain double loop, then their speed on cold memory.
#include "nc_cpu.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#if defined(_WIN32)
#include <malloc.h>
#endif
using namespace nemochonk;
static const double V[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
static double at(const uint8_t* codes, const uint8_t* sc, int cols, int r, int c) {
    const uint8_t b = codes[(size_t) (r / 16) * (cols / 8) * 64 + (size_t) (c / 8) * 64 + (r % 16) * 4 + (c % 4)];
    const int s = sc[(size_t) (r / 16) * (cols / 32) * 16 + (size_t) (c / 32) * 16 + r % 16];
    return s ? V[(c % 8) < 4 ? b & 15 : b >> 4] * std::ldexp(1.0, s - 127) : 0.0;
}
int main(int argc, char** argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 0, N = argc > 2 ? atoi(argv[2]) : 1200;
    uint8_t* m = (uint8_t*) _aligned_malloc(kRec * (size_t) N, 4096);
    std::mt19937_64 g(1);
    for (int e = 0; e < N; ++e) {
        uint8_t* r = m + kRec * (size_t) e;
        for (int h = 0; h < 2; ++h, r += kRec / 2) {
            for (size_t i = 0; i < kW1Codes; i += 8) { const uint64_t v = g(); memcpy(r + i, &v, 8); }
            for (size_t i = 0; i < kW1Scales; ++i) r[kW1Codes + i] = (uint8_t) (h ? 117 + g() % 4 : 120 + g() % 4);
        }
    }
    CpuPool P(threads);
    P.awake(true);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(kMaxT * kLat), out(kMaxT * kLat);
    for (auto& v : x) v = nd(g);
    {   // two experts, tokens {0,1,2} and {1}
        CpuJob j[2];
        j[0] = {m, 3, {0, 1, 2}, {.5f, .25f, 1.f}};
        j[1] = {m + kRec, 1, {1}, {2.f}};
        P.run(x.data(), 3, j, 2, out.data());
        std::vector<double> ref(3 * kLat, 0.0);
        for (auto& q : j)
            for (int k = 0; k < q.nt; ++k) {
                std::vector<double> h(kHid);
                for (int r = 0; r < kHid; ++r) {
                    double s = 0;
                    for (int c = 0; c < kLat; ++c) s += at(q.rec, q.rec + kW1Codes, kLat, r, c) * x[(size_t) q.tok[k] * kLat + c];
                    s = s > 0 ? 16 * std::tanh(s / 16) : 0;
                    h[r] = s * s;
                }
                const uint8_t* d = q.rec + kRec / 2;
                for (int r = 0; r < kLat; ++r) {
                    double s = 0;
                    for (int c = 0; c < kHid; ++c) s += at(d, d + kW1Codes, kHid, r, c) * h[c];
                    ref[(size_t) q.tok[k] * kLat + r] += q.w[k] * s;
                }
            }
        for (int t = 0; t < 3; ++t) {
            double e = 0, n = 0;
            for (int i = 0; i < kLat; ++i) { const double a = ref[t * kLat + i], b = out[t * kLat + i]; e += (a - b) * (a - b); n += a * a; }
            printf("token %d: relative error %.5f\n", t, std::sqrt(e / n));
        }
    }
    for (int nt = 1; nt <= 3; ++nt)
        for (int nj : {7, 10}) {
            CpuJob j[40];
            double best = 1e9, sum = 0;
            const int it = 400;
            for (int k = 0; k < it; ++k) {
                static const bool hot = getenv("HOT") != nullptr; for (int i = 0; i < nj; ++i) { j[i] = {m + kRec * (hot ? (size_t) i : g() % N), nt, {0, 1, 2}, {1.f, 1.f, 1.f}}; }
                const auto a = std::chrono::steady_clock::now();
                P.run(x.data(), nt, j, nj, out.data());
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
                best = std::min(best, us); sum += us;
            }
            printf("%d threads, %2d experts x %d token(s): mean %.0f us, best %.0f us, %.1f GB/s\n", P.threads(), nj, nt, sum / it,
                   best, kRec * (double) nj / (sum / it) / 1e3);
        }
}
