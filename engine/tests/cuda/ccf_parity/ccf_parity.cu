// STRATA_CCF parity + timing: copy_rows_from_mapped -> moe_hit_add -> combine_k10_vec4 (default) against
// native_moe_combine_mapped (combine_mapped.cu), bitwise, on random data with special values; then both chains
// replayed in CUDA graphs (mapped host memory as the CPU rows) to time a layer's launches.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
void ref_copy_rows(float*, const float*, int64_t, int64_t, const int32_t*, const int32_t*, cudaStream_t);
void ref_hit_add(float*, const float*, const int32_t*, const int32_t*, int64_t, int64_t, cudaStream_t);
void ref_combine(const float*, const float*, const float*, float*, int64_t, int, cudaStream_t);
int ref_ku();
namespace strata::kernels {
bool native_moe_combine_mapped(const float*, const float*, const int32_t*, const int32_t*, const float*, const float*,
                               float*, int64_t, int64_t, int, void*);
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); return 2; } } while (0)

static float special(std::mt19937& rng, std::uniform_real_distribution<float>& u) {
    const int r = (int) (rng() % 64);
    if (r == 0) return -0.0f;
    if (r == 1) return 0.0f;
    if (r == 2) { uint32_t b = 0x00000001u + (rng() & 0x7fffffu); float f; std::memcpy(&f, &b, 4); return (rng() & 1) ? -f : f; }   // denormal
    if (r == 3) return u(rng) * 1e30f;
    if (r == 4) return u(rng) * 1e-30f;
    return u(rng);
}

int main() {
    const int N = 2048, K = ref_ku(), MAXT = 8;
    std::printf("K (compiled n_expert_used) = %d, N = %d\n", K, N);
    const size_t rowsMax = (size_t) MAXT * K, fl = rowsMax * N;
    float *mapped_h = nullptr, *mapped_d = nullptr;
    CK(cudaHostAlloc((void**) &mapped_h, fl * 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**) &mapped_d, mapped_h, 0));
    float *parts, *hits, *w, *sh, *out_ref, *out_new;
    int32_t *dst, *cnt;
    CK(cudaMalloc(&parts, fl * 4)); CK(cudaMalloc(&hits, fl * 4)); CK(cudaMalloc(&w, rowsMax * 4));
    CK(cudaMalloc(&sh, (size_t) MAXT * N * 4)); CK(cudaMalloc(&out_ref, (size_t) MAXT * N * 4)); CK(cudaMalloc(&out_new, (size_t) MAXT * N * 4));
    CK(cudaMalloc(&dst, rowsMax * 4)); CK(cudaMalloc(&cnt, 16));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    long long checks = 0, bad = 0, words = 0;
    std::vector<float> hv(fl), hh(fl), hw(rowsMax), hs((size_t) MAXT * N), o1((size_t) MAXT * N), o2((size_t) MAXT * N);
    for (int trial = 0; trial < 240; ++trial) {
        const int n = 2 + trial % (MAXT - 1);   // the fused path's n > 1
        const int rows = n * K;
        int nhit;
        const int mode = trial % 6;
        if (mode == 0) nhit = 0; else if (mode == 1) nhit = rows; else nhit = (int) (rng() % (rows + 1));
        std::vector<int32_t> perm(rows); for (int i = 0; i < rows; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int32_t> hd(perm.begin(), perm.begin() + nhit);
        if (trial & 1) std::sort(hd.begin(), hd.end());
        for (size_t i = 0; i < (size_t) rows * N; ++i) { hv[i] = special(rng, u); hh[i] = special(rng, u); }
        for (int i = 0; i < rows; ++i) hw[i] = (trial % 7 == 3) ? special(rng, u) : std::fabs(u(rng)) * 0.3f;
        for (size_t i = 0; i < (size_t) n * N; ++i) hs[i] = special(rng, u);
        std::memcpy(mapped_h, hv.data(), (size_t) rows * N * 4);
        CK(cudaMemcpy(hits, hh.data(), (size_t) rows * N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(w, hw.data(), rows * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(sh, hs.data(), (size_t) n * N * 4, cudaMemcpyHostToDevice));
        int32_t c4[4] = {0, nhit, 0, 0};
        if (nhit) CK(cudaMemcpy(dst, hd.data(), nhit * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(cnt, c4, 16, cudaMemcpyHostToDevice));
        CK(cudaMemset(parts, 0x7f, fl * 4));   // stale bytes the copy must overwrite
        ref_copy_rows(parts, mapped_d, rows, N, dst, cnt + 1, s);
        ref_hit_add(parts, hits, dst, cnt + 1, rows, N, s);
        ref_combine(parts, w, sh, out_ref, N, n, s);
        if (!strata::kernels::native_moe_combine_mapped(mapped_d, hits, dst, cnt + 1, w, sh, out_new, N, K, n, s)) { std::printf("fused launch refused\n"); return 2; }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(o1.data(), out_ref, (size_t) n * N * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o2.data(), out_new, (size_t) n * N * 4, cudaMemcpyDeviceToHost));
        ++checks;
        const int diff = std::memcmp(o1.data(), o2.data(), (size_t) n * N * 4);
        if (diff) {
            ++bad;
            for (size_t i = 0; i < (size_t) n * N; ++i) if (std::memcmp(&o1[i], &o2[i], 4)) ++words;
        }
    }
    std::printf("parity: %lld cases (n = 2..%d, hits 0 / all / random, -0, denormals, 1e+-30), %lld differ, %lld words differ\n", checks, MAXT, bad, words);

    // timing: one layer's chain, n = 4 (T = 4), ~4 CPU rows of 32, in a graph of L layers replayed
    {
        const int n = 4, rows = n * K, L = 40;
        std::vector<int32_t> hd; for (int i = 0; i < rows; ++i) if (i % 8 != 3) hd.push_back(i);   // 28 hits, 4 CPU rows
        int32_t c4[4] = {0, (int) hd.size(), 0, 0};
        CK(cudaMemcpy(dst, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(cnt, c4, 16, cudaMemcpyHostToDevice));
        cudaGraph_t g[2]; cudaGraphExec_t ge[2];
        for (int v = 0; v < 2; ++v) {
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < L; ++l) {
                if (v == 0) { ref_copy_rows(parts, mapped_d, rows, N, dst, cnt + 1, s); ref_hit_add(parts, hits, dst, cnt + 1, rows, N, s); ref_combine(parts, w, sh, out_ref, N, n, s); }
                else strata::kernels::native_moe_combine_mapped(mapped_d, hits, dst, cnt + 1, w, sh, out_new, N, K, n, s);
            }
            CK(cudaStreamEndCapture(s, &g[v]));
            CK(cudaGraphInstantiate(&ge[v], g[v], 0));
        }
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int rep = 0; rep < 3; ++rep)
            for (int v = 0; v < 2; ++v) {
                for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(ge[v], s));
                CK(cudaEventRecord(a, s));
                const int R = 200;
                for (int i = 0; i < R; ++i) CK(cudaGraphLaunch(ge[v], s));
                CK(cudaEventRecord(b, s));
                CK(cudaEventSynchronize(b));
                float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
                std::printf("timing rep %d %s: %.2f us per layer (%d layers x %d graph replays)\n", rep,
                            v == 0 ? "default copy+hit_add+combine" : "STRATA_CCF fused        ", ms * 1000.0f / (R * L), L, R);
            }
        for (int v = 0; v < 2; ++v) { cudaGraphExecDestroy(ge[v]); cudaGraphDestroy(g[v]); }
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    cudaFree(parts); cudaFree(hits); cudaFree(w); cudaFree(sh); cudaFree(out_ref); cudaFree(out_new); cudaFree(dst); cudaFree(cnt);
    cudaFreeHost(mapped_h); cudaStreamDestroy(s);
    return bad ? 1 : 0;
}
