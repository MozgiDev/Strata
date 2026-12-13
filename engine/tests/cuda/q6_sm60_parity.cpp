// tests/cuda/q6_sm60_parity.cpp - STRATA_Q6_SM60 (the Q6_K head rewritten in place, read by the Pascal Q6_K GEMV of
// src/kernels/cuda/q6_sm60.cuh) against the GGUF-layout kernels, bit for bit.
//
// Synthetic, no model: random Q6_K matrices (every code / scale byte random, finite fp16 d), random activations quantized
// to q8_1, T = 1..8 columns.  For each shape: the outputs of native_mmvq / native_mmvq_il / native_q6_k_mmvq on the GGUF
// bytes, then the same calls after native_q6_k_sm60_repack rewrote the matrix in place, must be the same bytes; a row
// subset gathered (gather_rows, as the MTP drafter does) from the GGUF matrix and from the rewritten one, the latter
// registered with native_q6_k_pack, must give the same bytes too; a captured graph replay as well; and
// native_q6_k_sm60_unrepack must give back the GGUF bytes.  The real head shape (248320 x 2048) is also timed, old path
// (what verify runs: native_mmvq_il where supported, else native_mmvq) against the new one, cold weights (one copy; a
// 128 MiB scratch is written before every timed launch to flush L2; about 0.75 GB of VRAM in all, skipped with a line
// when that is not free).
//
//     q6_sm60_parity [--small] [--iters N]     --small: the small shapes only (no 248320-row case, no timing)
//
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q6_sm60.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
void* dalloc(size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "malloc");
    return p;
}
std::vector<uint8_t> d2h(const void* p, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    ck(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost), "d2h");
    return h;
}

int g_fail = 0;
bool same(const char* what, int T, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t diff = 0, first = SIZE_MAX;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) { ++diff; if (first == SIZE_MAX) first = i; }
    if (diff == 0) return true;
    ++g_fail;
    float fa = 0, fb = 0;
    std::memcpy(&fa, a.data() + (first & ~size_t(3)), 4);
    std::memcpy(&fb, b.data() + (first & ~size_t(3)), 4);
    std::printf("  FAIL %s T=%d: %zu differing bytes of %zu (first at float %zu: %.9g vs %.9g)\n", what, T, diff, a.size(),
                first / 4, fa, fb);
    return false;
}

// the call verify makes for the head: the interleaved kernels where the table takes them, else native_mmvq
void verify_path(const void* w, const void* xq, void* xil, float* y, int n_in, int n_out, int T, cudaStream_t s) {
    if (k::native_mmvq_il_supported(14, T, n_out)) {
        if (T >= 2) k::native_q8_1_interleave(xq, xil, n_in, T, s);
        k::native_mmvq_il(14, w, xq, xil, y, n_in, n_out, T, s);
    } else {
        k::native_mmvq(14, w, xq, y, n_in, n_out, T, s);
    }
}

void run_case(int n_in, int n_out, int n_draft, bool bench, int iters, cudaStream_t s) {
    constexpr int TMAX = 8;
    const size_t row_bytes = size_t(n_in / 256) * 210;
    const size_t wbytes = row_bytes * size_t(n_out);
    std::printf("case %d x %d (%.1f MiB)%s\n", n_out, n_in, double(wbytes) / 1048576.0, bench ? ", timed" : "");
    std::mt19937_64 rng(0x5136ull * uint64_t(n_out) + uint64_t(n_in));
    std::vector<uint8_t> hw(wbytes);
    for (size_t i = 0; i + 8 <= wbytes; i += 8) { const uint64_t r = rng(); std::memcpy(hw.data() + i, &r, 8); }
    for (size_t b = 0; b < wbytes / 210; ++b) {   // d: a finite fp16 of either sign, 2^-12 .. 2^-6
        const uint32_t r = uint32_t(rng());
        const uint16_t d = uint16_t(((r & 1u) << 15) | ((3u + (r >> 1) % 7u) << 10) | ((r >> 8) & 0x3ffu));
        std::memcpy(hw.data() + b * 210 + 208, &d, 2);
    }
    std::vector<float> hx(size_t(n_in) * TMAX);
    std::uniform_real_distribution<float> ux(-2.0f, 2.0f);
    for (float& v : hx) v = ux(rng);
    for (int j = 0; j < TMAX; ++j) hx[size_t(j) * n_in + size_t(rng() % n_in)] = 25.0f;   // an outlier a column

    const int ncopies = 1;
    void* flush = nullptr;
    constexpr size_t kFlush = size_t(128) << 20;
    if (bench) flush = dalloc(kFlush);
    std::vector<void*> W(ncopies);
    for (auto& p : W) { p = dalloc(wbytes); ck(cudaMemcpy(p, hw.data(), wbytes, cudaMemcpyHostToDevice), "w h2d"); }
    float* xs = (float*) dalloc(hx.size() * sizeof(float));
    ck(cudaMemcpy(xs, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "x h2d");
    void* xq = dalloc(k::native_q8_1_bytes(n_in, TMAX));
    void* xil = dalloc(k::native_q8_1_il_bytes(n_in, TMAX));
    k::native_quantize_q8_1(xs, xq, n_in, TMAX, s);
    const size_t ybytes = size_t(n_out) * TMAX * sizeof(float);
    float* y = (float*) dalloc(ybytes);

    // the draft head: n_draft distinct rows in a random order
    std::vector<int32_t> ids((size_t) n_out);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(size_t(n_draft));
    int32_t* dids = (int32_t*) dalloc(ids.size() * 4);
    ck(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids h2d");
    uint8_t* g_old = (uint8_t*) dalloc(row_bytes * size_t(n_draft));
    uint8_t* g_new = (uint8_t*) dalloc(row_bytes * size_t(n_draft));
    k::gather_rows((const uint8_t*) W[0], int64_t(row_bytes), dids, n_draft, g_old, s);

    auto out = [&](int T, size_t n) { ck(cudaStreamSynchronize(s), "sync"); return d2h(y, size_t(T) * n * sizeof(float)); };
    auto poison = [&]() { ck(cudaMemsetAsync(y, 0xff, ybytes, s), "poison"); };

    // reference outputs on the GGUF bytes
    std::vector<std::vector<uint8_t>> ref_plain(TMAX + 1), ref_verify(TMAX + 1), ref_draft(TMAX + 1);
    for (int T = 1; T <= TMAX; ++T) {
        poison(); k::native_mmvq(14, W[0], xq, y, n_in, n_out, T, s); ref_plain[T] = out(T, n_out);
        poison(); verify_path(W[0], xq, xil, y, n_in, n_out, T, s); ref_verify[T] = out(T, n_out);
        same("GGUF: verify path vs native_mmvq (pre-existing claim)", T, ref_plain[T], ref_verify[T]);
        poison(); k::native_mmvq(14, g_old, xq, y, n_in, n_draft, T, s); ref_draft[T] = out(T, n_draft);
    }
    auto time_path = [&](int T) {   // median of `iters` launches, each after an L2 flush (the interleave launch included)
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
        for (int i = 0; i < 3; ++i) verify_path(W[0], xq, xil, y, n_in, n_out, T, s);
        std::vector<float> v;
        for (int i = 0; i < iters; ++i) {
            ck(cudaMemsetAsync(flush, i & 0xff, kFlush, s), "flush");
            ck(cudaEventRecord(e0, s), "rec");
            verify_path(W[0], xq, xil, y, n_in, n_out, T, s);
            ck(cudaEventRecord(e1, s), "rec");
            ck(cudaEventSynchronize(e1), "evsync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            v.push_back(ms);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        std::sort(v.begin(), v.end());
        return double(v[v.size() / 2]);
    };
    double t_old[TMAX + 1] = {}, t_new[TMAX + 1] = {};
    if (bench) for (int T = 1; T <= 5; ++T) t_old[T] = time_path(T);

    // rewrite in place
    for (int c = 0; c < ncopies; ++c) {
        if (!k::native_q6_k_sm60_repack(W[c], n_in, n_out, "test matrix")) {
            std::printf("  FAIL native_q6_k_sm60_repack declined or failed\n");
            ++g_fail;
            return;
        }
    }
    for (int T = 1; T <= TMAX; ++T) {
        poison(); k::native_mmvq(14, W[0], xq, y, n_in, n_out, T, s); same("native_mmvq", T, ref_plain[T], out(T, n_out));
        poison(); verify_path(W[0], xq, xil, y, n_in, n_out, T, s); same("verify path", T, ref_plain[T], out(T, n_out));
        poison(); k::native_q6_k_mmvq(W[0], xq, y, n_in, n_out, T, s); same("native_q6_k_mmvq", T, ref_plain[T], out(T, n_out));
        if (T >= 2) {   // native_mmvq_il called anyway (it now declines this shape, but a caller may not ask first)
            poison(); k::native_q8_1_interleave(xq, xil, n_in, T, s); k::native_mmvq_il(14, W[0], xq, xil, y, n_in, n_out, T, s);
            same("native_mmvq_il", T, ref_plain[T], out(T, n_out));
        }
    }
    // the draft head gathered from the rewritten matrix
    k::gather_rows((const uint8_t*) W[0], int64_t(row_bytes), dids, n_draft, g_new, s);
    ck(cudaStreamSynchronize(s), "gather");
    if (!k::native_q6_k_pack(g_new, n_in, n_draft, "test draft head")) {
        std::printf("  FAIL native_q6_k_pack refused the gathered subset\n");
        ++g_fail;
    } else {
        for (int T = 1; T <= TMAX; ++T) {
            poison(); k::native_mmvq(14, g_new, xq, y, n_in, n_draft, T, s); same("draft head", T, ref_draft[T], out(T, n_draft));
        }
    }
    // a captured graph, replayed twice
    {
        const int T = 3;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        poison();
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "capture");
        verify_path(W[0], xq, xil, y, n_in, n_out, T, s);
        ck(cudaStreamEndCapture(s, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
        for (int r = 0; r < 2; ++r) {
            poison();
            ck(cudaGraphLaunch(ge, s), "graph launch");
            same("graph replay", T, ref_plain[T], out(T, n_out));
        }
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
    }
    if (bench) for (int T = 1; T <= 5; ++T) t_new[T] = time_path(T);

    // back to the GGUF bytes
    if (!k::native_q6_k_sm60_unrepack(W[0])) { std::printf("  FAIL unrepack\n"); ++g_fail; }
    else if (std::memcmp(d2h(W[0], wbytes).data(), hw.data(), wbytes) != 0) { std::printf("  FAIL unrepack: not the GGUF bytes\n"); ++g_fail; }
    else std::printf("  unrepack: the GGUF bytes back\n");

    if (bench) {
        std::printf("  %-3s %12s %10s %12s %10s %8s\n", "T", "old ms", "old GB/s", "new ms", "new GB/s", "speedup");
        for (int T = 1; T <= 5; ++T)
            std::printf("  %-3d %12.4f %10.1f %12.4f %10.1f %7.2fx\n", T, t_old[T], double(wbytes) / (t_old[T] * 1e6), t_new[T],
                        double(wbytes) / (t_new[T] * 1e6), t_old[T] / t_new[T]);
    }
    k::native_q6_k_unpack(g_new);
    for (int c = 1; c < ncopies; ++c) k::native_q6_k_sm60_unrepack(W[c]);
    for (auto p : W) cudaFree(p);
    cudaFree(xs); cudaFree(xq); cudaFree(xil); cudaFree(y); cudaFree(dids); cudaFree(g_old); cudaFree(g_new);
    if (flush) cudaFree(flush);
    std::printf("  %s\n", g_fail ? "FAILURES so far" : "bitwise equal: native_mmvq, verify path, native_q6_k_mmvq, draft head, graph (T = 1..8)");
}

}  // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    _putenv_s("STRATA_Q6_SM60", "1");
#else
    setenv("STRATA_Q6_SM60", "1", 1);
#endif
    bool small = false;
    int iters = 30;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--small") small = true;
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device\n"); return 77; }
    if (!k::native_q6_k_sm60_enabled()) { std::printf("STRATA_Q6_SM60 is not compiled in (HIP build?)\n"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    run_case(2048, 8192, 1000, false, iters, s);
    run_case(4096, 3000, 777, false, iters, s);    // two chunks a row
    run_case(2048, 1001, 37, false, iters, s);     // a row count that is no multiple of anything
    if (!small) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "meminfo");
        const size_t need = size_t(248320) * 1680 + size_t(46211) * 1680 * 2 + (size_t(256) << 20);
        if (free_b < need)
            std::printf("case 248320 x 2048 SKIPPED: %zu MiB free, about %zu MiB needed (the 8192-row case above is the "
                        "largest checked)\n", free_b >> 20, need >> 20);
        else
            run_case(2048, 248320, 46211, true, iters, s);
    }
    cudaStreamDestroy(s);
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
