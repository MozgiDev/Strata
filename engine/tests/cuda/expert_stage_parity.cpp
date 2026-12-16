// tests/cuda/expert_stage_parity.cpp - STRATA_EXPERT_STAGE (expert_stage.cuh): native_expert_grouped with the weights staged in
// shared memory against the default mode-8 kernels, byte for byte (the out rows and the q8_1 h rows of the scratch).
//
//     expert_stage_parity                              synthetic blobs (random codes, finite scales), every format pair
//     expert_stage_parity --native <experts.gguf> <native_experts.txt> [layer,...]   real blobs of a pack's layers
//     ... --bench                                      then both arms timed in CUDA graphs (cold weights, T = 1..5 windows)
//
// Windows of T = 1..5 tokens x 8 experts over 64 experts, consecutive tokens sharing 0 / 40 / 90 % of their experts, 75 or
// 100 % of the distinct experts in VRAM (the call's groups), both arms from the same NaN pattern.  Exits 77 without a GPU,
// 0 where the switch has no kernels (a build without the expert layouts) after checking the call still matches.
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template<typename V> V* dalloc(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(V) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(V) + 256), "memset");
    return (V*) p;
}

constexpr int H = 2048, FF = 512, NE = 64, KX = 8, TM = 5, CAP = TM * KX;

struct Layer { int id = -1, gu = 0, dn = 0; k::NativeExpertLayout L; uint8_t* d = nullptr; };

uint16_t half_bits(float f) { const __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }

// random K-quant blocks: any code bytes are valid, the fp16 scales small and finite
void fill_rows(uint8_t* p, int type, size_t rows, size_t row_bytes, std::mt19937& rng) {
    for (size_t i = 0; i < rows * row_bytes; ++i) p[i] = (uint8_t) (rng() & 0xffu);
    const size_t bb = type == 12 ? 144 : type == 13 ? 176 : type == 20 ? 18 : 210;
    std::uniform_real_distribution<float> u(0.0005f, 0.004f);
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < row_bytes / bb; ++b) {
            uint8_t* blk = p + r * row_bytes + b * bb;
            if (type == 14) { const uint16_t d = half_bits(u(rng)); std::memcpy(blk + 208, &d, 2); }
            else if (type == 20) { const uint16_t d = half_bits(u(rng)); std::memcpy(blk, &d, 2); }   // IQ4_NL: d, 16 code bytes
            else { const uint16_t d = half_bits(u(rng)), m = half_bits(u(rng)); std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &m, 2); }
        }
}

Layer synth_layer(int gu, int dn, std::mt19937& rng) {
    Layer ly; ly.gu = gu; ly.dn = dn; ly.L = k::native_expert_layout(gu, dn, H, FF);
    std::vector<uint8_t> h((size_t) NE * ly.L.bytes);
    for (int e = 0; e < NE; ++e) {
        uint8_t* b = h.data() + (size_t) e * ly.L.bytes;
        fill_rows(b, gu, 2 * FF, ly.L.gu_row, rng);
        fill_rows(b + ly.L.down_off, dn, H, ly.L.d_row, rng);
    }
    ly.d = dalloc<uint8_t>(h.size());
    ck(cudaMemcpy(ly.d, h.data(), h.size(), cudaMemcpyHostToDevice), "blobs");
    return ly;
}

bool native_layer(const char* gguf, const char* list, int id, Layer& ly) {
    FILE* f = std::fopen(list, "r");
    if (!f) return false;
    char line[1024];
    unsigned long long go = 0, uo = 0, dofs = 0;
    bool found = false;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        int l, a, b; unsigned long long off, bb, g, u, d;
        if (std::sscanf(line, "%d %d %d %llu %llu %llu %llu %llu", &l, &a, &b, &off, &bb, &g, &u, &d) == 8 && l == id) {
            ly.gu = a; ly.dn = b; go = g; uo = u; dofs = d; found = true;
        }
    }
    std::fclose(f);
    if (!found) return false;
    ly.id = id;
    ly.L = k::native_expert_layout(ly.gu, ly.dn, H, FF);
    std::vector<uint8_t> h((size_t) NE * ly.L.bytes);
    FILE* g = std::fopen(gguf, "rb");
    if (!g) return false;
    auto rd = [&](unsigned long long off, uint8_t* dst, size_t n) {
#if defined(_WIN32)
        _fseeki64(g, (long long) off, SEEK_SET);
#else
        fseeko(g, (off_t) off, SEEK_SET);
#endif
        return std::fread(dst, 1, n, g) == n;
    };
    bool ok = true;
    for (int e = 0; e < NE && ok; ++e) {
        uint8_t* b = h.data() + (size_t) e * ly.L.bytes;
        ok = rd(go + (unsigned long long) e * ly.L.up_off, b, ly.L.up_off) &&
             rd(uo + (unsigned long long) e * ly.L.up_off, b + ly.L.up_off, ly.L.up_off) &&
             rd(dofs + (unsigned long long) e * H * ly.L.d_row, b + ly.L.down_off, (size_t) H * ly.L.d_row);
    }
    std::fclose(g);
    if (!ok) return false;
    ly.d = dalloc<uint8_t>(h.size());
    ck(cudaMemcpy(ly.d, h.data(), h.size(), cudaMemcpyHostToDevice), "blobs");
    return true;
}

struct Plan { std::vector<unsigned long long> ptr; std::vector<int32_t> start, dst, tok; int G = 0; size_t bytes = 0; };
Plan mkplan(const Layer& ly, int T, int share, int hit, std::mt19937& rng) {
    std::vector<std::vector<int>> sel((size_t) T);
    for (int t = 0; t < T; ++t) {
        std::vector<int>& s = sel[(size_t) t];
        if (t > 0) for (int e : sel[(size_t) t - 1]) if ((int) (rng() % 100) < share && (int) s.size() < KX) s.push_back(e);
        while ((int) s.size() < KX) { const int e = (int) (rng() % NE); if (std::find(s.begin(), s.end(), e) == s.end()) s.push_back(e); }
    }
    std::map<int, std::vector<std::pair<int, int>>> by;
    for (int t = 0; t < T; ++t) for (int j = 0; j < KX; ++j) by[sel[(size_t) t][(size_t) j]].push_back({t, t * KX + j});
    Plan p;
    p.start.push_back(0);
    for (auto& kv : by) {
        if ((int) (rng() % 100) >= hit) continue;
        p.ptr.push_back((unsigned long long) (ly.d + (size_t) kv.first * ly.L.bytes));
        for (auto& e : kv.second) { p.tok.push_back(e.first); p.dst.push_back(e.second); }
        p.start.push_back((int32_t) p.tok.size());
        ++p.G; p.bytes += ly.L.bytes;
    }
    const int cap = T * KX;
    p.ptr.resize((size_t) cap, 0); p.start.resize((size_t) cap + 1, p.start.back()); p.dst.resize((size_t) cap, 0); p.tok.resize((size_t) cap, 0);
    return p;
}
struct DPlan { unsigned long long* ptr; int32_t *start, *n, *dst, *tok; int G, cap; size_t bytes; };
DPlan upload(const Plan& p, int cap) {
    DPlan d{dalloc<unsigned long long>((size_t) cap), dalloc<int32_t>((size_t) cap + 1), dalloc<int32_t>(1), dalloc<int32_t>((size_t) cap),
            dalloc<int32_t>((size_t) cap), p.G, cap, p.bytes};
    ck(cudaMemcpy(d.ptr, p.ptr.data(), (size_t) cap * 8, cudaMemcpyHostToDevice), "u");
    ck(cudaMemcpy(d.start, p.start.data(), ((size_t) cap + 1) * 4, cudaMemcpyHostToDevice), "u");
    ck(cudaMemcpy(d.n, &p.G, 4, cudaMemcpyHostToDevice), "u");
    ck(cudaMemcpy(d.dst, p.dst.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "u");
    ck(cudaMemcpy(d.tok, p.tok.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "u");
    return d;
}
void release(DPlan& d) { cudaFree(d.ptr); cudaFree(d.start); cudaFree(d.n); cudaFree(d.dst); cudaFree(d.tok); }

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("expert_stage_parity: no GPU, skipped\n"); return 77; }
    bool bench = false, iq4_only = false;
    const char *gguf = nullptr, *list = nullptr;
    std::vector<int> ids = {0, 16, 24};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--iq4") == 0) iq4_only = true;   // only the IQ4_NL pair (the MTP drafter's experts)
        else if (std::strcmp(argv[i], "--native") == 0 && i + 2 < argc) {
            gguf = argv[++i]; list = argv[++i];
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                ids.clear();
                for (const char* c = argv[++i]; *c;) { ids.push_back(std::atoi(c)); while (*c && *c != ',') ++c; if (*c) ++c; }
            }
        }
    }
    std::mt19937 rng(20261216u);
    std::vector<Layer> lys;
    if (gguf) {
        for (int id : ids) {
            Layer ly;
            if (!native_layer(gguf, list, id, ly)) { std::fprintf(stderr, "layer %d: cannot read it from %s / %s\n", id, gguf, list); return 2; }
            std::printf("layer %d (native): gate/up %d, down %d, blob %zu bytes\n", id, ly.gu, ly.dn, ly.L.bytes);
            lys.push_back(ly);
        }
    } else {
        const int pairs[5][2] = {{12, 13}, {12, 14}, {13, 13}, {13, 14}, {20, 20}};   // 20: IQ4_NL (STRATA_EXPERT_STAGE_IQ4NL)
        for (auto& pr : pairs) { if (iq4_only && pr[0] != 20) continue; lys.push_back(synth_layer(pr[0], pr[1], rng)); std::printf("synthetic: gate/up %d, down %d\n", pr[0], pr[1]); }
    }
    // activations: TM q8_1 rows as the quantizer leaves them
    std::vector<uint8_t> hx((size_t) TM * (H / 32) * 36);
    std::normal_distribution<float> gs(0.f, 1.f);
    for (size_t b = 0; b < hx.size() / 36; ++b) {
        float v[32], amax = 0.f;
        for (float& x : v) { x = 0.3f * gs(rng); amax = std::max(amax, std::fabs(x)); }
        const float d = amax / 127.f;
        int sum = 0;
        for (int i = 0; i < 32; ++i) { const int q = (int) std::lround(v[i] / d); hx[b * 36 + 4 + (size_t) i] = (uint8_t) (int8_t) q; sum += q; }
        const uint16_t dh = half_bits(d), sh = half_bits(d * (float) sum);
        std::memcpy(&hx[b * 36], &dh, 2); std::memcpy(&hx[b * 36 + 2], &sh, 2);
    }
    uint8_t* d_x = dalloc<uint8_t>(hx.size());
    ck(cudaMemcpy(d_x, hx.data(), hx.size(), cudaMemcpyHostToDevice), "x");
    const size_t scratch_bytes = k::native_expert_scratch_bytes(CAP, FF);
    const size_t fa = (((size_t) CAP * FF * 4) + 255) & ~(size_t) 255;
    const size_t hq_bytes = (size_t) CAP * (FF / 32) * 36;
    uint8_t* d_scr = dalloc<uint8_t>(scratch_bytes);
    float* d_out = dalloc<float>((size_t) CAP * H);
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    auto call = [&](const Layer& ly, const DPlan& p) {
        k::native_expert_grouped(ly.L, p.ptr, p.start, p.n, p.dst, p.tok, p.cap, p.cap, d_x, d_scr, d_out, s, 0);
    };
    long long cases = 0, bad = 0, bytes = 0;
    std::vector<uint8_t> o[2], q[2];
    for (const Layer& ly : lys)
        for (int T = 1; T <= TM; ++T)
            for (int pi = 0; pi < 24; ++pi) {
                const int share = pi % 3 == 0 ? 0 : pi % 3 == 1 ? 40 : 90, hit = pi % 4 == 0 ? 100 : 75;
                const Plan hp = mkplan(ly, T, share, hit, rng);
                DPlan p = upload(hp, T * KX);
                for (int arm = 0; arm < 2; ++arm) {
                    k::native_expert_set_stage(arm ? (ly.gu == 20 ? 2 : 1) : 0);
                    ck(cudaMemsetAsync(d_out, 0xff, (size_t) CAP * H * 4, s), "ms");
                    ck(cudaMemsetAsync(d_scr, 0xff, scratch_bytes, s), "ms");
                    call(ly, p);
                    ck(cudaGetLastError(), "launch");
                    ck(cudaStreamSynchronize(s), "sync");
                    o[arm].resize((size_t) CAP * H * 4); q[arm].resize(hq_bytes);
                    ck(cudaMemcpy(o[arm].data(), d_out, o[arm].size(), cudaMemcpyDeviceToHost), "back");
                    ck(cudaMemcpy(q[arm].data(), d_scr + 3 * fa, hq_bytes, cudaMemcpyDeviceToHost), "back");
                }
                size_t diff = 0;
                for (size_t i = 0; i < o[0].size(); ++i) diff += o[0][i] != o[1][i];
                for (size_t i = 0; i < q[0].size(); ++i) diff += q[0][i] != q[1][i];
                ++cases; bytes += (long long) (o[0].size() + q[0].size());
                if (diff) {
                    if (bad < 10) std::printf("  FAIL gate/up %d down %d T=%d plan %d (%d groups): %zu differing bytes\n", ly.gu, ly.dn, T, pi, hp.G, diff);
                    ++bad;
                }
                release(p);
            }
    k::native_expert_set_stage(-1);
    std::printf("expert_stage_parity: %lld calls, %lld bytes compared, %lld failing - %s\n", cases, bytes, bad,
                bad ? "FAIL" : "0 differing bytes");
    if (bad) return 1;
    if (!bench) return 0;
    // timing: graphs of 60 calls (layers in turn, each its own plan), replayed 15 times, medians; both arms on the same plans
    constexpr int KC = 60, REP = 15;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int T = 1; T <= TM; ++T) {
        std::vector<DPlan> ps; std::vector<int> pl; double mb = 0, groups = 0;
        for (int i = 0; i < KC; ++i) {
            const int li = i % (int) lys.size();
            ps.push_back(upload(mkplan(lys[(size_t) li], T, 40, 75, rng), T * KX)); pl.push_back(li);
            mb += (double) ps.back().bytes / 1e6; groups += ps.back().G;
        }
        double us[2] = {0, 0};
        for (int rep2 = 0; rep2 < 2; ++rep2)   // A B A B: the first round warms the card up
            for (int arm = 0; arm < 2; ++arm) {
                k::native_expert_set_stage(arm ? 2 : 0);
                ck(cudaStreamSynchronize(s), "s");
                cudaGraph_t g; cudaGraphExec_t gx;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "cap");
                for (int i = 0; i < KC; ++i) call(lys[(size_t) pl[(size_t) i]], ps[(size_t) i]);
                ck(cudaStreamEndCapture(s, &g), "endcap");
                ck(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0), "inst");
                for (int w = 0; w < 3; ++w) ck(cudaGraphLaunch(gx, s), "gl");
                ck(cudaStreamSynchronize(s), "s");
                std::vector<float> ts;
                for (int r = 0; r < REP; ++r) {
                    cudaEventRecord(e0, s); cudaGraphLaunch(gx, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
                }
                std::sort(ts.begin(), ts.end());
                us[arm] = 1e3 * ts[REP / 2] / KC;
                cudaGraphExecDestroy(gx); cudaGraphDestroy(g);
            }
        k::native_expert_set_stage(-1);
        for (auto& p : ps) release(p);
        std::printf("T=%d: %.1f groups, %.1f MB a call: default %.1f us (%.0f GB/s), staged %.1f us (%.0f GB/s), %+.1f%%\n", T, groups / KC,
                    mb / KC, us[0], mb / KC * 1e3 / us[0], us[1], mb / KC * 1e3 / us[1], 100.0 * (us[1] / us[0] - 1.0));
    }
    return 0;
}
