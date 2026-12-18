// nc_q3sim.inc - NC_Q3SIM=LAYERS (e.g. 0-27, or 0-11,14): fidelity emulation of a 3-bit expert format, applied to the
// host copy of the experts at load (included inside nc_engine.cu's anonymous namespace).
// Each block of 32 values keeps its E8M0 exponent and picks one of 8 codebooks of 8 MXFP4 levels (nc_q3_books.h,
// chosen by q3_books.py), so the block still reads as MXFP4 and every kernel runs unchanged.  Stored as a real format
// that is 3 bits a value plus one byte a block (5-bit exponent in a 32-step window per matrix, 3-bit codebook):
// 3.25 bits per weight; blocks whose exponent falls below the window become zero.
#include "nc_q3_books.h"

void q3sim_matrix(uint8_t* codes, uint8_t* scales, int R, int C, int64_t& nz) {
    const int CB = C / 32;
    int mx = 0;
    for (int i = 0; i < R * CB; ++i) mx = std::max<int>(mx, scales[i]);
    for (int g = 0; g < R / 16; ++g)
        for (int b = 0; b < CB; ++b) {
            uint8_t* c = codes + ((size_t) g * CB + b) * 256;
            uint8_t* s = scales + ((size_t) g * CB + b) * 16;
            for (int r = 0; r < 16; ++r) {
                if (!s[r]) continue;
                float h[16] = {};
                for (int k = 0; k < 4; ++k)
                    for (int j = 0; j < 4; ++j) { const uint8_t v = c[64 * k + 4 * r + j]; h[v & 15] += 1; h[v >> 4] += 1; }
                int best = 0; float be = INFINITY;
                for (int q = 0; q < kQ3Books; ++q) {
                    float e = 0;
                    for (int i = 0; i < 16; ++i) e += h[i] * kQ3Err[q][i];
                    if (e < be) { be = e; best = q; }
                }
                const int ns = s[r] + kQ3Shift[best];
                if (ns < mx - 31 || ns <= 0) {   // below the exponent window: the block becomes zero
                    s[r] = 0; ++nz;
                    for (int k = 0; k < 4; ++k) for (int j = 0; j < 4; ++j) c[64 * k + 4 * r + j] = 0;
                    continue;
                }
                s[r] = (uint8_t) ns;
                for (int k = 0; k < 4; ++k)
                    for (int j = 0; j < 4; ++j) {
                        uint8_t& v = c[64 * k + 4 * r + j];
                        v = (uint8_t) (kQ3Map[best][v & 15] | kQ3Map[best][v >> 4] << 4);
                    }
            }
        }
}

void q3sim(uint8_t* experts, const char* spec) {
    std::vector<int> layers;
    for (const char* p = spec; *p;) {
        int a = (int) strtol(p, (char**) &p, 10), b = a;
        if (*p == '-') b = (int) strtol(p + 1, (char**) &p, 10);
        for (int l = a; l <= b; ++l) layers.push_back(l);
        if (*p == ',') ++p; else if (*p) break;
    }
    const int part = env_int("NC_Q3SIM_PART", 3);   // 1: w1 only, 2: w2 only
    const auto t0 = Clock::now();
    std::atomic<int> next{0}; std::atomic<int64_t> nz{0};
    const int n = (int) layers.size() * kExperts;
    auto work = [&] {
        int64_t z = 0;
        for (int i; (i = next.fetch_add(1)) < n;) {
            uint8_t* r = experts + ((size_t) layers[(size_t) (i / kExperts)] * kExperts + i % kExperts) * kRec;
            if (part & 1) q3sim_matrix(r, r + kW1Codes, kHid, kLat, z);
            if (part & 2) q3sim_matrix(r + kW1Codes + kW1Scales, r + 2 * kW1Codes + kW1Scales, kLat, kHid, z);
        }
        nz += z;
    };
    std::vector<std::thread> t;
    for (int i = 0; i < 11; ++i) t.emplace_back(work);
    work();
    for (auto& x : t) x.join();
    fprintf(stderr, "q3 emulation on %zu layers (%s): %lld blocks zeroed, %.1f s\n", layers.size(), spec, (long long) nz.load(), ms_since(t0) / 1e3);
}
