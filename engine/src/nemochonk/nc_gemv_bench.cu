#include "nc_gemv.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace nemochonk;
int main() {
    struct Sh { const char* n; int r, c; } sh[] = {{"gdp in", 18528, 3072}, {"gdp out", 3072, 1536}, {"route", 1280, 3072}, {"latent up", 3072, 768}, {"mqa out", 3072, 4096}, {"shared w1", 4096, 3072}, {"shared w2", 3072, 4096}, {"head/4", 65536, 3072}, {"ffn w1", 12288, 3072}, {"ffn w2", 3072, 12288}};
    std::mt19937 g(1); std::normal_distribution<float> nd(0, 1);
    float *x, *y; cudaMalloc(&x, 128 * 12288 * 4); cudaMalloc(&y, (size_t) 128 * 65536 * 4);
    std::vector<float> hx(128 * 12288); for (auto& v : hx) v = nd(g);
    cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    for (auto& s : sh) {
        std::vector<uint16_t> src((size_t) s.r * s.c);
        for (auto& v : src) { float f = nd(g) * .01f; uint32_t u; memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
        for (int B : {4, 5, 6, 8, 16}) {
            const size_t nb = mat_bytes(B, s.r, s.c);
            std::vector<uint32_t> q(nb / 4); quantize_bf16(src.data(), s.r, s.c, B, q.data(), 12);
            uint32_t* W; if (cudaMalloc(&W, nb)) { printf("no VRAM\n"); return 1; }
            cudaMemcpy(W, q.data(), nb, cudaMemcpyHostToDevice);
            printf("%-10s B=%-2d %6.1f MB ", s.n, B, nb / 1e6);
            for (int T : {1, 2, 4, 128}) {
                gemv(B, 0, W, x, 12288, y, 65536, s.r, s.c, T, 0); cudaDeviceSynchronize();
                const int it = 60;
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0); for (int i = 0; i < it; ++i) gemv(B, 0, W, x, 12288, y, 65536, s.r, s.c, T, 0); cudaEventRecord(e1);
                cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1);
                printf(" T%d %6.1f us %5.0f GB/s", T, ms / it * 1e3, nb / (ms / it) / 1e6);
            }
            std::vector<float> o(4 * 65536); cudaMemcpy(o.data(), y, o.size() * 4, cudaMemcpyDeviceToHost);
            double e = 0, n = 0;
            for (int t = 0; t < 4; ++t) for (int r = 0; r < 256; ++r) {
                double a = 0; for (int c = 0; c < s.c; ++c) { uint32_t u = (uint32_t) src[(size_t) r * s.c + c] << 16; float f; memcpy(&f, &u, 4); a += (double) f * hx[t * 12288 + c]; }
                e += (a - o[t * 65536 + r]) * (a - o[t * 65536 + r]); n += a * a; }
            printf("  err %.5f\n", std::sqrt(e / n));
            cudaFree(W);
        }
    }
    printf("%s\n", cudaGetErrorString(cudaGetLastError()));
}
