// src/nemochonk/nc_engine.cu - NemoChonk-Nano (Mistral 5 Nano, 95B-A7B) with most experts in host memory.
//
// The whole window runs as one CUDA graph on the card.  Each MoE layer routes from the state before its mixer (the
// model's "shortcut"), so the host computes the missing experts while the card runs the mixer, the shared expert and
// the experts it holds; the card then waits on the host's flag.
#include "nc_kernels.cuh"
#include "nc_quant.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <unordered_map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <immintrin.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

using namespace nemochonk;
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
[[noreturn]] void die(const std::string& s) { fprintf(stderr, "nemochonk: %s\n", s.c_str()); fflush(stderr); _exit(1); }
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) die(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
int env_int(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }

struct Entry { std::string dt; int64_t r = 0, c = 0, off = 0, n = 0; };
struct Pack {
    std::string dir, pattern;
    std::map<std::string, Entry> e;
    HANDLE f = INVALID_HANDLE_VALUE;
    void open(const std::string& d) {
        dir = d;
        std::ifstream in(d + "/index.txt");
        if (!in) die("cannot read " + d + "/index.txt");
        std::string line, k;
        while (std::getline(in, line)) {
            std::istringstream s(line); s >> k;
            if (k == "pattern") { s >> pattern; continue; }
            Entry x; s >> x.dt >> x.r >> x.c >> x.off >> x.n; e[k] = x;
        }
        f = CreateFileA((d + "/dense.bin").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (f == INVALID_HANDLE_VALUE) die("cannot open dense.bin");
    }
    const Entry& at(const std::string& n) const { auto i = e.find(n); if (i == e.end()) die("no tensor " + n); return i->second; }
    void read(const Entry& x, void* p) {
        for (int64_t d = 0; d < x.n;) {
            OVERLAPPED o{}; o.Offset = (DWORD) (x.off + d); o.OffsetHigh = (DWORD) ((x.off + d) >> 32);
            DWORD got = 0;
            if (!ReadFile(f, (char*) p + d, (DWORD) std::min<int64_t>(x.n - d, 64 << 20), &got, &o) || !got) die("read error in dense.bin");
            d += got;
        }
    }
    std::vector<uint16_t> bf16(const std::string& n) {
        const Entry& x = at(n);
        if (x.dt != "BF16") die(n + " is not BF16");
        std::vector<uint16_t> v((size_t) x.n / 2); read(x, v.data()); return v;
    }
    std::vector<float> f32(const std::string& n) {
        const Entry& x = at(n);
        if (x.dt == "F32") { std::vector<float> v((size_t) x.n / 4); read(x, v.data()); return v; }
        const auto h = bf16(n); std::vector<float> v(h.size());
        for (size_t i = 0; i < h.size(); ++i) { const uint32_t u = (uint32_t) h[i] << 16; memcpy(&v[i], &u, 4); }
        return v;
    }
};

struct Mat { int B = 0, r = 0, c = 0; uint32_t* w = nullptr; };
struct Layer {
    char mix = 'M', ffn = 0;
    int gi = -1, ai = -1, mi = -1;          // index among the GDP, attention and MoE layers
    Wr wr_mix{}, wr_ffn{};
    Mat in, out, w1, w2, route, up, iq;     // mixer in / out, FFN or shared expert, router + latent down, latent up, indexer q
    float4* conv = nullptr;
    float *alog = nullptr, *dtb = nullptr, *onorm = nullptr, *S = nullptr, *raw = nullptr, *qkv = nullptr;
    float *ikn = nullptr, *ikb = nullptr, *iqn = nullptr, *iqb = nullptr;
    __half *K = nullptr, *V = nullptr, *IK = nullptr;
    float *bias = nullptr, *lnorm = nullptr;
};

__global__ void k_mean3(const float* __restrict__ R, float* __restrict__ o) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < kDim; i += 256) {
        const float* r = R + (size_t) t * 3 * kDim + i;
        o[t * kDim + i] = (r[0] + r[kDim] + r[2 * kDim]) / 3.f;
    }
}
__global__ void k_set(int16_t* tab, int i, int v) { tab[i] = (int16_t) v; }
/// The step's control block from page-locked host memory, and the best tokens back: small kernels, not copies, because
/// the copy engine may be busy with experts for tens of milliseconds and a copy would wait behind them.
__global__ void k_ctl(const Ctl* h, Ctl* d) { if (threadIdx.x < (int) (sizeof(Ctl) / 4)) ((int*) d)[threadIdx.x] = ((const volatile int*) h)[threadIdx.x]; }
__global__ void k_ctl_n(const Ctl* h, Ctl* d, int n) {
    const int tot = n * (int) (sizeof(Ctl) / 4);
    for (int i = threadIdx.x; i < tot; i += blockDim.x) ((int*) d)[i] = ((const volatile int*) h)[i];
}
__global__ void k_ctl_bp(const BatchPtrs* h, BatchPtrs* d) {
    constexpr int tot = (int) (sizeof(BatchPtrs) / 4);
    for (int i = threadIdx.x; i < tot; i += blockDim.x) ((int*) d)[i] = ((const volatile int*) h)[i];
}
__global__ void k_zero64(unsigned long long* p, int n) { if (threadIdx.x < n) p[threadIdx.x] = 0ull; }
__global__ void k_put64(const unsigned long long* d, unsigned long long* h, int n) {
    if (threadIdx.x < n) *(volatile unsigned long long*) (h + threadIdx.x) = d[threadIdx.x];
    __threadfence_system();
}

struct Engine {
    float* dbg = nullptr;
    float* tap = nullptr; int tap_b = -1;   // NC_DBG_BLOCK
    void tapc(int k, const float* x, int ld, int w, int T) { if (tap) CK(cudaMemcpy2DAsync(tap + (size_t) k * kMaxT * 4096, 4096 * 4, x, (size_t) ld * 4, (size_t) w * 4, T, cudaMemcpyDeviceToDevice, st)); }   // NC_DUMP_BLOCKS: the mean of the streams after each block, [40][T][3072]
    Pack pk;
    int ctx = 4096, isc_cap = 0, slots = 0;
    std::vector<Layer> L;                   // 40 blocks, then the MTP block
    int n_moe = 0, n_att = 0, n_gdp = 0;
    Mat head, mtp_in, draft_head; int draft_v = 262144;
    std::vector<int> vocab_perm;   // optional NC_DRAFT_MAP permutation: compact head row -> real Tekken vocab ID (0 extra VRAM!)
    bool draft_perm = false;       // true iff draft_head rows are permuted by vocab_perm
    float *mtp_ne = nullptr, *mtp_nh = nullptr;
    std::vector<uint16_t> emb;
    size_t dense_bytes = 0;
    float *R, *xa, *xs, *xf, *rt, *mix, *h1, *sh, *acc, *z, *up2, *eh, *hid, *logits, *mq, *part, *att, *att_exp, *ent_w, *rawlin, *qlin;
    uint8_t *scratch = nullptr, *hq = nullptr, *w2_tmp = nullptr; float *hd = nullptr, *rt_d = nullptr; int *rt_q = nullptr;
    bool w2_col = false; int w2_mb = 1; bool tab_dirty = false;
    int *grp_n = nullptr, *grp_e = nullptr, *grp_slot = nullptr, *grp_cnt = nullptr;   // long windows: the card experts' token groups (k_groups)
    bool commit = false; int head_off = 0;   // commit: the window is a prompt (Ctl::commit); head_off: a window past kHeadRows has its head on the last row only
    int *ent_exp = nullptr, zc_n = 0;
    float skip_thr = 0.f; int skip_max = 0; bool skip_renorm = false; int64_t n_skip = 0;   // NC_SKIP
    std::vector<const uint8_t*> zt_host; const uint8_t** zt = nullptr;   // NC_ZC: experts per layer the card reads over PCIe
    int *grp_ord = nullptr, *grp_rk = nullptr;
    int maxT = 512;
    int *ent_slot, *sel, *cand_cnt = nullptr, *cand_cnt_d = nullptr; HostCand* HC = nullptr; HostCand* HCd = nullptr;   // HCd: the draft head's candidates
    float *xn = nullptr, *iqv = nullptr, *isc = nullptr, *isc_dyn = nullptr; bool lng = false, isc16 = false;   // the indexer, in graphs for more than kTopAtt keys
    unsigned long long* best;
    static constexpr int kMaxBatch = nemochonk::kMaxBatch;
    static constexpr size_t kGdpS = sizeof(float) * kHeads * kVd * kKd;
    static constexpr size_t kGdpR = sizeof(float) * kRing * kRaw;
    static constexpr size_t kGdpQ = sizeof(float) * kRing * kQkvRow;
    static constexpr size_t kGdpLayer = kGdpS + kGdpR + kGdpQ;
    struct BatchSlot {
        int pos = 0, spos = 0;
        uint8_t* kv_base = nullptr;     // position-0 private base pointer (kv_top - kv_tok when kv_elastic)
        uint8_t* gdp_base = nullptr;    // nullptr for slot 0 (uses l.S/raw/qkv directly), else [n_gdp x kGdpLayer]
        uint8_t* sh_base = nullptr;     // optional shared read-only prefix KV base (pos 0..sh_len-1)
        int sh_len = 0;                 // number of shared prefix tokens (0 = none)
    };
    Ctl *C, *hC, *C_b = nullptr, *hC_b = nullptr;
    BatchPtrs *BP = nullptr, *hBP = nullptr;
    std::map<int, cudaGraphExec_t> batch_seg_graphs;
    int16_t *slot_tab, *hslot;              // [29][512]
    uint8_t* pool = nullptr;
    // the keys of the MQA layers (nc_kernels.cuh, c_kvs): kv_elastic puts them at the top of the expert pool, where they
    // take slots only as the conversation grows (kv_taken slots, given back when a new conversation starts)
    bool kv_elastic = true, kv8 = false; __half* kv = nullptr; uint8_t* last_kv_top = nullptr; long long kv_tok = 0; int kv_taken = 0;
    std::vector<int> owner, free_sl;        // owner[slot]: the expert in it (-1: none); free_sl: slots with no expert
    HostOut* HO; HostIn* HI;
    HostPred* HP = nullptr; float* rt2 = nullptr; int pred = 0, pf_n = 0; double t_pf = 0; std::vector<int> moe_block;   // NC_PRED
    int64_t pr_miss = 0, pr_hit10 = 0, pr_hit16 = 0, pr_out = 0, pr_n = 0;
    float *hemb, *hlogits; unsigned long long* hbest;
    bool head2 = false; float head2_margin = 2.5f; int8_t* hhead = nullptr; float* hhead_s = nullptr; float* hhid = nullptr; int hbest2[kHeadRows] = {};
    uint8_t* experts = nullptr; bool pinned = false; size_t reg_end = 0;   // experts below reg_end are page-locked
    uint8_t* stage = nullptr; int n_stage = 0;
    float lay_ema[32] = {}, lay_win[32] = {}, lay_cwait[32] = {}; unsigned long long lay_troute[32] = {};                 // host time per MoE layer and step (us), averaged: NC_XL takes slots from the layers with time to spare
    // the adaptive cache (NC_UP > 0): after each layer, up to NC_UP experts the host just computed are copied into the
    // slots of that layer's least used resident experts; the copies run on the copy engine while the card works
    int dyn_up = 0; float dyn_decay = 0.97f; std::vector<float> score; cudaEvent_t ev_up = nullptr; int64_t n_up = 0, up_at_step = 0;
    int16_t* cells = nullptr; unsigned n_cell = 0;   // page-locked values for the table updates, a ring
    cudaStream_t st = nullptr, cp = nullptr;
    std::unique_ptr<CpuPool> cpu;
    uint32_t seq = 0;
    int pos = 0, spos = 0;
    float lthr = 0.f;
    bool nohead = false, nh_now = false;   // nohead: a prompt window whose logits nobody reads (no head, no draft head)   // sampling candidates: logit >= best + lthr
    std::map<int, cudaGraphExec_t> graphs;
    std::vector<float> prof_out;
    FILE* trace = nullptr;         // NC_TRACE_OUT: per token, 28 layers x 10 experts as int16   // NC_PROFILE_OUT: how often each expert was chosen, [29][512] floats
    double t_wait = 0, t_cpu = 0, t_tail = 0, t_upwait = 0, t_flush = 0; int64_t n_miss = 0, n_used = 0, n_steps = 0, n_jobs = 0;

    template <class T> T* dev(size_t n, bool zero = true) {
        T* p; const size_t b = n * sizeof(T);
        if (cudaMalloc(&p, b) != cudaSuccess) die("out of VRAM allocating " + std::to_string(b >> 20) + " MiB");
        if (zero) CK(cudaMemset(p, 0, b));
        return p;
    }
    template <class T> T* pin(size_t n) { T* p; CK(cudaHostAlloc((void**) &p, n * sizeof(T), cudaHostAllocDefault)); memset((void*) p, 0, n * sizeof(T)); return p; }
    float* vec(const std::string& n) {
        const auto v = pk.f32(n); float* p = dev<float>(v.size(), false);
        CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return p;
    }
    /// several BF16 tensors of one width stacked by rows
    Mat mat(const std::vector<std::string>& names, int B, int max_rows = 0) {
        Mat m; m.B = B;
        std::vector<uint16_t> a;
        for (auto& n : names) {
            const auto v = pk.bf16(n); a.insert(a.end(), v.begin(), v.end());
            m.c = (int) pk.at(n).c; m.r += (int) pk.at(n).r;
        }
        if (max_rows && m.r > max_rows) { m.r = max_rows; a.resize((size_t) m.r * m.c); }
        const size_t b = mat_bytes(B, m.r, m.c);
        std::vector<uint32_t> q(b / 4);
        quantize_bf16(a.data(), m.r, m.c, B, q.data(), 12);
        m.w = dev<uint32_t>(b / 4, false);
        CK(cudaMemcpy(m.w, q.data(), b, cudaMemcpyHostToDevice));
        dense_bytes += b;
        return m;
    }
    Wr wr(const std::string& w) {
        Wr c{};
        const auto wl = pk.f32(w + "writer.write_logit"), rl = pk.f32(w + "writer.discount.retention_logit");
        for (int i = 0; i < 3; ++i) { c.w[i] = 2.f / (1.f + std::exp(-wl[i])); c.r[i] = 1.f - 0.1f / (1.f + std::exp(rl[i])); }
        return c;
    }
    void rd(float (&a)[3], const std::string& n) { const auto v = pk.f32(n); for (int i = 0; i < 3; ++i) a[i] = 1.f / (1.f + std::exp(-v[i])); }
    std::map<std::string, const float*> norms;
    const float* norm(const std::string& n) { auto& p = norms[n]; if (!p) p = vec(n); return p; }
    /// the reads after a write: block b's mixer input and, for a MoE block, its router input; b = 40: the output
    void next_reads(Wr& c, int b) {
        const std::string p = "b" + std::to_string(b) + ".";
        c.n2 = nullptr;
        if (b == 40) { rd(c.a1, "wide_residual_readout.read_logit"); c.n1 = norm("norm.weight"); return; }
        rd(c.a1, p + "attention_connection.reader.read_logit"); c.n1 = norm(p + "attention_norm.weight");
        if (L[(size_t) b].ffn == 'E') { rd(c.a2, p + "shortcut_moe_reader.read_logit"); c.n2 = norm(p + "shortcut_moe_pre_norm.weight"); }
    }
    Wr wr_init{}, m_init{}, m_mix{}, m_ffn{};   // the MTP block keeps one plain residual (stream 0)

    void load(const std::string& dir) {
        const auto t0 = Clock::now();
        pk.open(dir);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
        for (char ch : pk.pattern) { if (ch == 'M' || ch == '*') { L.push_back({}); L.back().mix = ch; } else L.back().ffn = ch; }
        L.push_back({}); L.back().mix = '*'; L.back().ffn = 'E';
        const int Bg = env_int("NC_B_GDP", 8), Bs = env_int("NC_B_SHARED", 8), Bh = env_int("NC_B_HEAD", 6), Ba = env_int("NC_B_ATT", 8),
                  Br = env_int("NC_B_ROUTE", 8), Bu = env_int("NC_B_UP", 8);
        w2_col = env_int("NC_W2COL", 1) != 0 && !(env_int("NC_EXP", 4) == 3 && env_int("NC_ZC", 0) > 0);
        std::thread ex([&] { load_experts(); });
        { const Entry& x = pk.at("tok_embeddings.weight"); emb.resize((size_t) x.n / 2); pk.read(x, emb.data()); }
        for (size_t b = 0; b < L.size(); ++b) {
            Layer& l = L[b]; const std::string p = "b" + std::to_string(b) + ".", a = p + "attention.";
            if (l.ffn == 'E') { l.mi = n_moe++; moe_block.push_back((int) b); }
            if (l.mix == '*') {
                l.ai = n_att++;
                l.in = mat({a + "wq.weight", a + "wk.weight", a + "wv.weight", a + "indexer.wk.weight", a + "indexer.weights_proj.weight"}, Ba);
                l.iq = mat({a + "indexer.wq_b.weight"}, Ba);
                l.ikn = vec(a + "indexer.k_norm.weight"); l.ikb = vec(a + "indexer.k_norm.bias");
                l.iqn = vec(a + "indexer.q_input_norm.weight"); l.iqb = vec(a + "indexer.q_input_norm.bias");
            } else {
                l.gi = n_gdp++;
                l.in = mat({a + "wq.weight", a + "wk.weight", a + "wv.weight", a + "wo_gate.weight", a + "w_decay.weight", a + "w_beta.weight"}, Bg);
                std::vector<float> cw;
                for (const char* q : {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"}) { const auto v = pk.f32(a + q); cw.insert(cw.end(), v.begin(), v.end()); }
                l.conv = (float4*) dev<float>(cw.size(), false); CK(cudaMemcpy(l.conv, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice));
                l.alog = vec(a + "decay.A_log"); l.dtb = vec(a + "decay.dt_bias"); l.onorm = vec(a + "o_norm.weight");
                l.S = dev<float>((size_t) kHeads * kVd * kKd); l.raw = dev<float>((size_t) kRing * kRaw); l.qkv = dev<float>((size_t) kRing * kQkvRow);
            }
            l.out = mat({a + "wo.weight"}, l.mix == '*' ? Ba : Bg);
            if (l.ffn == 'E') {
                l.w1 = mat({p + "shared_experts.w1.weight"}, Bs); l.w2 = mat({p + "shared_experts.w2.weight"}, Bs);
                l.route = mat({p + "gate.weight", p + "routed_expert_down_proj.weight"}, Br); l.up = mat({p + "routed_expert_up_proj.weight"}, Bu);
                l.bias = vec(p + "router_biases"); l.lnorm = vec(p + "routed_expert_norm.weight");
            } else if (l.ffn == '-') {
                l.w1 = mat({p + "ffn.ffn.w1.weight"}, Bs); l.w2 = mat({p + "ffn.ffn.w2.weight"}, Bs);
            }
        }
        head2 = env_int("NC_HEAD2", 1) != 0;
        if (!head2) head = mat({"output.weight"}, Bh);
        else {
            // NC_HEAD2: an approximate head on the card (NC_HEAD2_B bits) lists the candidates within a margin, the host
            // computes their exact logits from an int8 copy (one scale per row)
            const auto a = pk.bf16("output.weight");
            const Entry& x = pk.at("output.weight");
            head.B = env_int("NC_HEAD2_B", 4); head.r = (int) x.r; head.c = (int) x.c;
            // Optional NC_DRAFT_MAP: permute head rows so priority language/code tokens sit at [0..map_n) (0 extra VRAM!)
            int map_n = 0;
            if (const char* dm = getenv("NC_DRAFT_MAP"); dm && *dm) {
                FILE* mf = fopen(dm, "rb");
                if (mf) {
                    fseek(mf, 0, SEEK_END);
                    const long fsz = ftell(mf);
                    fseek(mf, 0, SEEK_SET);
                    const int n_ids = (int) (fsz / 4);
                    if (n_ids >= 8192 && n_ids <= head.r && (n_ids % 8192) == 0) {
                        std::vector<int> prio((size_t) n_ids);
                        if (fread(prio.data(), 4, (size_t) n_ids, mf) == (size_t) n_ids) {
                            std::vector<uint8_t> seen((size_t) head.r, 0);
                            vocab_perm.clear();
                            vocab_perm.reserve((size_t) head.r);
                            for (int id : prio) if (id >= 0 && id < head.r && !seen[(size_t) id]) { seen[(size_t) id] = 1; vocab_perm.push_back(id); }
                            map_n = ((int) vocab_perm.size() / 8192) * 8192;
                            for (int id = 0; id < head.r; ++id) if (!seen[(size_t) id]) vocab_perm.push_back(id);
                            fprintf(stderr, "draft map: %s (%d priority tokens packed into head[0..%d), 0 extra VRAM)\n", dm, map_n, map_n);
                        }
                    }
                    fclose(mf);
                }
            }
            const size_t b = mat_bytes(head.B, head.r, head.c);
            std::vector<uint32_t> q(b / 4);
            if (!vocab_perm.empty()) {
                std::vector<uint16_t> ap((size_t) head.r * head.c);
                for (int r = 0; r < head.r; ++r)
                    memcpy(ap.data() + (size_t) r * head.c, a.data() + (size_t) vocab_perm[(size_t) r] * head.c, (size_t) head.c * 2);
                quantize_bf16(ap.data(), head.r, head.c, head.B, q.data(), 12);
            } else {
                quantize_bf16(a.data(), head.r, head.c, head.B, q.data(), 12);
            }
            head.w = dev<uint32_t>(b / 4, false);
            CK(cudaMemcpy(head.w, q.data(), b, cudaMemcpyHostToDevice));
            dense_bytes += b;
            hhead = (int8_t*) _aligned_malloc((size_t) head.r * head.c, 64); hhead_s = new float[(size_t) head.r * (head.c / 32)];
            std::vector<std::thread> th;
            const int nt = 6;
            for (int k = 0; k < nt; ++k) th.emplace_back([&, k] {
                for (int r = k; r < head.r; r += nt) {
                    const uint16_t* row = a.data() + (size_t) r * head.c;
                    for (int g = 0; g < head.c / 32; ++g) {   // one scale per 32 values, as the card's formats
                        float f[32], m = 0.f;
                        for (int c = 0; c < 32; ++c) { const uint32_t u = (uint32_t) row[g * 32 + c] << 16; memcpy(&f[c], &u, 4); m = std::max(m, std::fabs(f[c])); }
                        const float inv = m > 0.f ? 127.f / m : 0.f;
                        for (int c = 0; c < 32; ++c) hhead[(size_t) r * head.c + g * 32 + c] = (int8_t) std::lrint(f[c] * inv);
                        hhead_s[(size_t) r * (head.c / 32) + g] = m / 127.f;
                    }
                }
            });
            for (auto& t : th) t.join();
            head2_margin = (float) env_int("NC_HEAD2_MARGIN", 250) / 100.f;
            fprintf(stderr, "head: %d bits on the card, exact logits of the candidates (margin %.2f) from an int8 copy on the host\n", head.B, head2_margin);
        }
        // the MTP draft's own head: the first NC_DRAFT_VOCAB tokens (or NC_DRAFT_MAP priority rows), NC_B_DRAFT bits
        draft_v = env_int("NC_DRAFT_VOCAB", !vocab_perm.empty() ? 81920 : 65536);
        if (!vocab_perm.empty() && !getenv("NC_DRAFT_VOCAB")) {
            // Default draft_v to the exact map size when NC_DRAFT_MAP is provided without explicit NC_DRAFT_VOCAB
            FILE* mf = fopen(getenv("NC_DRAFT_MAP"), "rb");
            if (mf) { fseek(mf, 0, SEEK_END); int mn = (int) (ftell(mf) / 4); fclose(mf); if (mn >= 8192 && (mn % 8192) == 0) draft_v = mn; }
        }
        // NC_DRAFT_SHARE (with NC_HEAD2): the draft head is the first draft_v rows of the card's approximate head
        if (head2 && env_int("NC_DRAFT_SHARE", 1)) { draft_head = head; draft_head.r = std::min(draft_v, head.r); draft_perm = !vocab_perm.empty(); }
        else { draft_head = draft_v >= 262144 ? head : mat({"output.weight"}, env_int("NC_B_DRAFT", 6), draft_v); draft_perm = (draft_v >= 262144 && !vocab_perm.empty()); }
        mtp_in = mat({"mtp_linear.weight"}, Ba);
        wr_init.r[0] = -1.f; next_reads(wr_init, 0);
        for (int b = 0; b < 40; ++b) {
            Layer& l = L[(size_t) b]; const std::string p = "b" + std::to_string(b) + ".";
            l.wr_mix = wr(p + "attention_connection.");
            if (!l.ffn) { next_reads(l.wr_mix, b + 1); continue; }
            rd(l.wr_mix.a1, p + "ffn_connection.reader.read_logit"); l.wr_mix.n1 = norm(p + "ffn_norm.weight"); l.wr_mix.n2 = nullptr;
            l.wr_ffn = wr(p + "ffn_connection."); next_reads(l.wr_ffn, b + 1);
        }
        for (Wr* c : {&m_init, &m_mix, &m_ffn}) { c->a1[0] = c->a2[0] = 1.f; for (int i = 0; i < 3; ++i) c->r[i] = c->w[i] = 1.f; c->n2 = nullptr; }
        m_init.r[0] = -1.f; m_init.n1 = norm("b40.attention_norm.weight"); m_init.n2 = norm("b40.shortcut_moe_pre_norm.weight");
        m_mix.n1 = norm("b40.ffn_norm.weight"); m_ffn.n1 = norm("mtp_norm.weight");
        mtp_ne = vec("mtp_norm_e.weight"); mtp_nh = vec("mtp_norm_h.weight");
        // the card's window buffers for the largest window this run uses (--win / NC_WIN, default 512; multiple of 16, at most kMaxT)
        maxT = std::max(16, std::min(kMaxT, ((maxT > 0 ? maxT : env_int("NC_WIN", 512)) + 15) & ~15));
        const size_t T = (size_t) maxT;
        gemm8_init(maxT, 12288);   // the int8 GEMM's quantized x: maxT rows of up to 12288 columns (single 2D-grid launch)
        R = dev<float>(T * 3 * kDim); xa = dev<float>(T * kDim); xs = dev<float>(T * kDim); xf = dev<float>(T * kDim); rt = dev<float>(T * 1280);
        acc = dev<float>(T * kLat); z = dev<float>(T * kLat); hid = dev<float>(T * kDim);
        // Alias phase-exclusive scratch buffers (GDP mixer / MQA mixer / MoE+FFN / MTP init / Head) in one VRAM arena
        auto al256 = [](size_t b) { return (b + 255) & ~(size_t) 255; };
        const bool exp_u8 = env_int("NC_EXP", 4) == 4;
        const bool dbg_idx = getenv("NC_DBG_IDX") != nullptr;
        const size_t sz_mix = al256(T * kDim * 4);
        const size_t sz_att_gdp = al256(T * 1536 * 4), sz_rawlin = al256(T * kRaw * 4), sz_qlin = al256(T * kQkvRow * 4);
        const size_t sz_att_mqa = al256(T * 4096 * 4), sz_mq = al256(T * kMqaRows * 4), sz_xn = al256(T * kDim * 4),
                     sz_iqv = al256(T * 512 * 4), sz_part = al256((size_t) kHeadRows * kAttBlocks * kAttPart * 4);
        const size_t sz_sh = al256(T * kDim * 4), sz_up2 = al256(T * kDim * 4), sz_h1 = al256(T * 12288 * 4),
                     sz_hq = al256(T * kTopK * kHid), sz_hd = al256(T * kTopK * (kHid / 32) * 4),
                     sz_att_exp = al256(T * kTopK * kHid * 4);
        const size_t sz_eh = al256(T * 2 * kDim * 4), sz_logits = al256((size_t) kHeadRows * 262144 * 4);
        const size_t ph_gdp = sz_mix + sz_att_gdp + sz_rawlin + sz_qlin;
        const size_t ph_mqa_base = sz_mix + sz_att_mqa + (dbg_idx ? 0 : sz_mq + sz_iqv) + sz_xn + sz_part;
        const size_t ph_moe = sz_sh + sz_up2 + sz_h1 + (exp_u8 ? sz_hq + sz_hd : sz_att_exp);
        const size_t ph_mtp = sz_mix + sz_eh;
        const size_t arena = std::max({ph_gdp, ph_mqa_base, ph_moe, ph_mtp, sz_logits});
        scratch = dev<uint8_t>(arena);
        if (w2_col) {
            w2_mb = std::max(1, std::min(16, env_int("NC_W2_MB", 1)));
            w2_tmp = dev<uint8_t>((size_t) w2_mb * (kRec / 2), false);
        }
        // Phase A (GDP): mix | att (GDP) | rawlin | qlin
        mix = (float*) scratch;
        att = (float*) (scratch + sz_mix);
        rawlin = (float*) (scratch + sz_mix + sz_att_gdp);
        qlin = (float*) (scratch + sz_mix + sz_att_gdp + sz_rawlin);
        // Phase B (MQA): mix | att (MQA) | xn | part | [mq | iqv | isc (uses remaining arena slack, grows on demand)]
        size_t o = sz_mix + sz_att_mqa;
        xn = (float*) (scratch + o); o += sz_xn;
        part = (float*) (scratch + o); o += sz_part;
        if (dbg_idx) {
            isc16 = false;
            isc_cap = (std::max(ctx > 0 ? ctx : 65536, 65536) + 7) & ~7;
            mq = dev<float>(T * kMqaRows); iqv = dev<float>(T * 512); isc = dev<float>((size_t) kHeadRows * isc_cap);
        } else {
            isc16 = kv8 && env_int("NC_IDX16", 1) != 0 && env_int("NC_IDXQ", 1) != 0 && env_int("NC_ISC16", 0) != 0;
            mq = (float*) (scratch + o); o += sz_mq;
            iqv = (float*) (scratch + o); o += sz_iqv;
            isc = (float*) (scratch + o);
            isc_cap = (int) ((arena - o) / ((size_t) kHeadRows * (isc16 ? 2 : 4))) & ~7;
        }
        // Phase C (MoE / Dense FFN): sh | up2 | h1 | (hq + hd  or  att_exp)
        sh = (float*) scratch;
        up2 = (float*) (scratch + sz_sh);
        h1 = (float*) (scratch + sz_sh + sz_up2);
        hq = scratch + sz_sh + sz_up2 + sz_h1;
        hd = (float*) (hq + sz_hq);
        rt_q = dev<int>(T * (kLat / 4));     // persistent across moe_begin -> mixer -> moe_end (~0.86 MiB)
        rt_d = dev<float>(T * (kLat / 32));
        att_exp = (float*) hq;   // legacy NC_EXP != 4 float hidden buffer (disjoint from mixer's att)
        // Phase D (MTP init): mix | eh
        eh = (float*) (scratch + sz_mix);
        // Phase E (Head): logits
        logits = (float*) scratch;
        ent_w = dev<float>(kEnt);
        cand_cnt = dev<int>(kHeadRows); HC = pin<HostCand>(1); cand_cnt_d = dev<int>(kHeadRows); HCd = pin<HostCand>(1); ent_exp = dev<int>(kEnt);
        ent_slot = dev<int>(kEnt); grp_n = dev<int>(kEnt); grp_e = dev<int>((size_t) kEnt * kGrpMax); grp_slot = dev<int>(kEnt); grp_cnt = dev<int>(1); grp_ord = dev<int>(kEnt); grp_rk = dev<int>(kEnt); sel = dev<int>((size_t) kHeadRows * kTopAtt); best = dev<unsigned long long>(kHeadRows); C = dev<Ctl>(1); C_b = dev<Ctl>(kMaxBatch); BP = dev<BatchPtrs>(1);
        slot_tab = dev<int16_t>((size_t) n_moe * kExperts); hslot = pin<int16_t>((size_t) n_moe * kExperts);
        hC = pin<Ctl>(1); hC_b = pin<Ctl>(kMaxBatch); hBP = pin<BatchPtrs>(1); HO = pin<HostOut>((size_t) n_moe); HI = pin<HostIn>((size_t) n_moe);
        pf_n = std::min(kPred, env_int("NC_PF", 0));
        pred = env_int("NC_PRED", 0) || pf_n > 0;
        if (pred) { HP = pin<HostPred>((size_t) n_moe); rt2 = dev<float>(T * 1280); }
        hemb = pin<float>(T * kDim); hlogits = pin<float>((size_t) kHeadRows * 262144); hbest = pin<unsigned long long>(kHeadRows); hhid = pin<float>((size_t) kHeadRows * kDim);
        fprintf(stderr, "dense weights %.2f GiB in VRAM (%.1f s)\n", dense_bytes / 1073741824.0, ms_since(t0) / 1e3);
        ex.join();
        fprintf(stderr, "experts loaded (%.1f s, %s)\n", ms_since(t0) / 1e3, pinned ? "pinned" : "not pinned");
        cpu.reset(new CpuPool(env_int("NC_THREADS", 0), w2_col));
        if (const char* s = getenv("NC_SKIP")) {   // NC_SKIP=threshold[,max per token[,renorm]] e.g. 0.15,2,1
            skip_thr = (float) atof(s); skip_max = kTopK; int mx = 0, rn = 0;
            if (const char* c = strchr(s, ',')) { mx = atoi(c + 1); skip_max = mx; if (const char* c2 = strchr(c + 1, ',')) rn = atoi(c2 + 1); }
            skip_renorm = rn != 0;
            fprintf(stderr, "expert skip: host experts under weight %.3f, at most %d per token%s\n", skip_thr, skip_max, skip_renorm ? ", kept weights rescaled" : "");
        }
        zc_n = env_int("NC_EXP", 3) == 3 ? std::min(8, env_int("NC_ZC", 0)) : 0;   // only the k_exp*m kernels know the lane
        if (zc_n) {
            // the card reads the registered pieces through their card addresses
            for (auto* d : zt_host) if (!d) { zc_n = 0; fprintf(stderr, "no PCIe lane: a piece has no card address\n"); break; }
            if (zc_n) {
                zt = (const uint8_t**) dev<const uint8_t*>(zt_host.size(), false);
                CK(cudaMemcpy((void*) zt, zt_host.data(), zt_host.size() * sizeof(void*), cudaMemcpyHostToDevice));
                fprintf(stderr, "PCIe lane: %d experts per layer, %zu pieces\n", zc_n, zt_host.size());
            }
        }
        // kv_tok: bytes per position for all the MQA layers (kv_row each)
        kv8 = env_int("NC_KV8", 1) != 0;
        const long long kv_row = kv8 ? kKv8Row : 1280;
        kv_tok = (long long) n_att * kv_row;
        kv_elastic = env_int("NC_KV_ELASTIC", 1) != 0;
        if (!kv_elastic) {
            if (ctx <= 0) ctx = 32768;
            kv = (__half*) dev<uint8_t>((size_t) ctx * kv_tok);
        }
        place();
        if (kv_elastic) {
            // position 0 at the top of the pool, the next ones below it
            const int keep = env_int("NC_KV_KEEP_SLOTS", 64);
            const long long most = (long long) std::max(0, slots - keep) * (long long) kRec / kv_tok;
            if (ctx <= 0) {
                ctx = (int) most;
            } else if (ctx > most) {
                fprintf(stderr, "context %d is more than the expert pool can hold beside %d experts: %lld\n", ctx, keep, most);
                ctx = (int) most;
            }
            last_kv_top = pool + (size_t) slots * kRec;
            kv = (__half*) (last_kv_top - kv_tok);
        }
        // c_kvs counts halves (16 bits) or bytes (NC_KV8)
        const long long stride = (kv_elastic ? -kv_tok : kv_tok) / (kv8 ? 1 : 2);
        const int k8 = kv8 ? 1 : 0;
        CK(cudaMemcpyToSymbol(c_kvs, &stride, sizeof stride));
        CK(cudaMemcpyToSymbol(c_kv8, &k8, sizeof k8));
        for (auto& l : L) if (l.mix == '*') {
            uint8_t* b = (uint8_t*) kv + (size_t) l.ai * kv_row;
            l.K = (__half*) b; l.V = (__half*) (b + (kv8 ? 256 : 512)); l.IK = (__half*) (b + (kv8 ? 512 : 1024));
        }
        fprintf(stderr, "keys: %lld bytes per token (%d MQA layers, %s), %s, context %d\n", kv_tok, n_att, kv8 ? "8 bits" : "16 bits",
                kv_elastic ? "taken from the expert pool as the conversation grows" : "allocated for the whole context", ctx);
    }
    /// Grows the indexer score scratch buffer on demand if a conversation passes the free arena capacity (~760k tokens).
    void ensure_isc(int need) {
        if (need <= isc_cap) return;
        const int nc = (std::min(ctx, std::max(need, isc_cap + 262144)) + 7) & ~7;
        CK(cudaStreamSynchronize(st));
        for (auto& kv_g : graphs) if (kv_g.second) cudaGraphExecDestroy(kv_g.second);
        graphs.clear();
        for (auto& kv_g : seg_graphs) if (kv_g.second) cudaGraphExecDestroy(kv_g.second);
        seg_graphs.clear();
        for (auto& kv_g : batch_seg_graphs) if (kv_g.second) cudaGraphExecDestroy(kv_g.second);
        batch_seg_graphs.clear();
        if (isc_dyn) { cudaFree(isc_dyn); isc_dyn = nullptr; }
        const size_t el_bytes = isc16 ? 2 : 4;
        isc_dyn = (float*) dev<uint8_t>((size_t) kHeadRows * nc * el_bytes, false);
        isc = isc_dyn;
        isc_cap = nc;
        fprintf(stderr, "dynamic context: indexer buffer expanded to %d tokens (%.1f MiB)\n", isc_cap, (double) kHeadRows * isc_cap * el_bytes / 1048576.0);
    }
    /// Reserves `bytes` at the top of the elastic expert pool (for KV caches and extra batch GDP states);
    /// with trim, returns freed slots to `free_sl` so the expert cache refills them.
    bool pool_fit_bytes(size_t bytes, bool trim = false) {
        if (!kv_elastic) return false;
        const int need = (int) ((bytes + kRec - 1) / kRec);
        if (need > slots) die("the keys do not fit the expert pool");
        if (need > kv_taken) {
            for (int s = slots - need; s < slots - kv_taken; ++s) {
                const int e = owner[(size_t) s];
                if (e >= 0) { hslot[e] = -1; set_tab(e, -1); owner[(size_t) s] = -1; }
                free_sl.erase(std::remove(free_sl.begin(), free_sl.end(), s), free_sl.end());
            }
            kv_taken = need;
            return true;
        } else if (trim && need < kv_taken) {
            for (int s = slots - kv_taken; s < slots - need; ++s) free_sl.push_back(s);
            kv_taken = need;
        }
        return false;
    }
    /// Shifts the solo/prefill KV top downward (e.g. below a pinned shared read-only prefix) or restores it.
    /// Invalidates solo CUDA graphs only when `top` actually changes (batch_seg_graphs use dynamic BP pointers).
    void set_kv_top(uint8_t* top) {
        if (!kv_elastic || top == last_kv_top) return;
        CK(cudaStreamSynchronize(st));
        for (auto& kv_g : graphs) if (kv_g.second) cudaGraphExecDestroy(kv_g.second);
        graphs.clear();
        for (auto& kv_g : seg_graphs) if (kv_g.second) cudaGraphExecDestroy(kv_g.second);
        seg_graphs.clear();
        last_kv_top = top;
        kv = (__half*) (top - kv_tok);
        const long long kv_row = kv8 ? kKv8Row : 1280;
        for (auto& l : L) if (l.mix == '*') {
            uint8_t* b = (uint8_t*) kv + (size_t) l.ai * kv_row;
            l.K = (__half*) b; l.V = (__half*) (b + (kv8 ? 256 : 512)); l.IK = (__half*) (b + (kv8 ? 512 : 1024));
        }
    }
    /// The keys of positions [0, n) need ceil(n * kv_tok / kRec) slots below last_kv_top: grow (their experts
    /// leave the card) or, with trim, shrink (the slots come back empty and the cache fills them).
    bool kv_fit(long long n, bool trim = false) {
        const size_t base_off = (kv_elastic && last_kv_top) ? (size_t) ((pool + (size_t) slots * kRec) - last_kv_top) : 0;
        return pool_fit_bytes(base_off + (size_t) std::max<long long>(0, n) * (size_t) kv_tok, trim);
    }
    void load_experts() {
        const size_t n = (size_t) 29 * kExperts * kRec;
        experts = (uint8_t*) VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!experts) die("cannot allocate host memory for the experts");
        std::atomic<size_t> next{0};
        const size_t step = 64 << 20;
        auto rdr = [&] {
            HANDLE f = CreateFileA((pk.dir + "/experts.bin").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            if (f == INVALID_HANDLE_VALUE) die("cannot open experts.bin");
            for (size_t o; (o = next.fetch_add(step)) < n;) {
                OVERLAPPED v{}; v.Offset = (DWORD) o; v.OffsetHigh = (DWORD) (o >> 32);
                const DWORD want = (DWORD) std::min(step, n - o); DWORD got = 0;
                if (!ReadFile(f, experts + o, want, &got, &v) || got != want) die("read error in experts.bin");
            }
            CloseHandle(f);
        };
        std::vector<std::thread> t;
        for (int i = 0; i < 4; ++i) t.emplace_back(rdr);
        for (auto& i : t) i.join();
        if (w2_col) {
            const int ne = 29 * kExperts;
            std::atomic<int> cur{0};
            std::vector<std::thread> tt;
            for (int k = 0; k < 6; ++k) tt.emplace_back([&] {
                uint8_t* tmp = (uint8_t*) _aligned_malloc(kRec / 2, 64);
                for (int e; (e = cur.fetch_add(16)) < ne;) {
                    const int e1 = std::min(ne, e + 16);
                    for (int i = e; i < e1; ++i) transpose_w2(experts + (size_t) i * kRec + kRec / 2, tmp);
                }
                _aligned_free(tmp);
            });
            for (auto& th : tt) th.join();
        }
        // a few page-locked slots first: copies of experts that stay pageable go through them (flush)
        n_stage = env_int("NC_STAGE", 4);
        if (n_stage > 0 && cudaHostAlloc((void**) &stage, (size_t) n_stage * kRec, cudaHostAllocDefault) != cudaSuccess) { stage = nullptr; n_stage = 0; cudaGetLastError(); }
        // registered in pieces of whole experts (a copy may not span two registrations); what Windows refuses stays pageable
        pinned = env_int("NC_PIN", 1) != 0;
        const size_t piece = (size_t) kZcPiece * kRec;
        for (size_t o = 0; o < n && pinned; o += piece)
            if (cudaHostRegister(experts + o, std::min(piece, n - o), cudaHostRegisterMapped) != cudaSuccess) {
                fprintf(stderr, "host registration stopped at %.1f GiB of %.1f\n", o / 1073741824.0, n / 1073741824.0);
                pinned = false; cudaGetLastError();
            } else {
                reg_end = o + std::min(piece, n - o);
                void* d = nullptr;
                if (cudaHostGetDevicePointer(&d, experts + o, 0) != cudaSuccess) { d = nullptr; cudaGetLastError(); }
                zt_host.push_back((const uint8_t*) d);
            }
    }
    const uint8_t* rec(int l, int e) const { return experts + ((size_t) l * kExperts + e) * kRec; }
    void copy_expert_to_slot(int sl, const uint8_t* src, cudaStream_t stream) {
        if (!w2_col) {
            CK(cudaMemcpyAsync(pool + (size_t) sl * kRec, src, kRec, cudaMemcpyHostToDevice, stream));
            return;
        }
        CK(cudaMemcpyAsync(pool + (size_t) sl * kRec, src, kRec / 2, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(w2_tmp, src + kRec / 2, kRec / 2, cudaMemcpyHostToDevice, stream));
        k_w2_col_to_row<<<6 * 128, 128, 0, stream>>>(w2_tmp, pool + (size_t) sl * kRec + kRec / 2);
    }
    void place() {
        size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
        const size_t keep = (size_t) env_int("NC_VRAM_RESERVE_MIB", 400) << 20;
        slots = env_int("NC_SLOTS", -1);
        if (slots < 0) slots = fr > keep ? (int) ((fr - keep) / kRec) : 0;
        pool = slots ? dev<uint8_t>((size_t) slots * kRec, false) : nullptr;
        for (int i = 0; i < n_moe * kExperts; ++i) hslot[i] = -1;
        std::vector<std::pair<float, int>> o;
        std::vector<float> prof((size_t) n_moe * kExperts, 0.f);
        if (const char* f = getenv("NC_PROFILE")) { std::ifstream in(f, std::ios::binary); in.read((char*) prof.data(), (std::streamsize) prof.size() * 4); }
        // without a profile: the same number of experts per layer
        for (int i = 0; i < n_moe * kExperts; ++i) o.push_back({prof[(size_t) i] - 1e-6f * (float) (i % kExperts), i});
        std::sort(o.begin(), o.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (env_int("NC_XL_PLACE", env_int("NC_XL", 1))) {
            // the order of the experts: each next slot to the layer whose host time (estimated from the profile) passes
            // NC_XL_W us the most, its most used expert; once no layer passes it, by use alone.  A step of R rows uses
            // expert e with probability 1 - exp(-u_e), u_e = 10 R x its share of its layer's uses; each costs kXlUs on the host.
            const float R = 1.7f, us = (float) env_int("NC_XL_US", 55), W = (float) env_int("NC_XL_W", 300);
            std::vector<std::vector<std::pair<float, int>>> per((size_t) n_moe);
            std::vector<float> h((size_t) n_moe, 0.f);
            for (int L = 0; L < n_moe; ++L) {
                double tot = 0; for (int e = 0; e < kExperts; ++e) tot += prof[(size_t) L * kExperts + e];
                for (int e = 0; e < kExperts; ++e) {
                    const float u = tot > 0 ? (float) (10.0 * R * prof[(size_t) L * kExperts + e] / tot) : 10.f * R / kExperts;
                    const float pu = us * (1.f - std::exp(-u));
                    per[(size_t) L].push_back({pu, L * kExperts + e}); h[(size_t) L] += pu;
                }
                std::sort(per[(size_t) L].begin(), per[(size_t) L].end(), [](auto& a, auto& b) { return a.first > b.first; });
            }
            std::vector<size_t> nx((size_t) n_moe, 0);
            o.clear();
            for (int k = 0; k < n_moe * kExperts; ++k) {
                int best = -1; float bv = -1.f;
                for (int L = 0; L < n_moe; ++L) {
                    if (nx[(size_t) L] >= per[(size_t) L].size()) continue;
                    const float g = per[(size_t) L][nx[(size_t) L]].first * (h[(size_t) L] > W ? 1.f : 0.05f);
                    if (g > bv) { bv = g; best = L; }
                }
                auto& c = per[(size_t) best][nx[(size_t) best]++];
                o.push_back({c.first, c.second}); h[(size_t) best] -= c.first;
            }
        }
        owner.assign((size_t) slots, -1);
        for (int s = 0; s < slots; ++s) {
            // the most used experts at the bottom (o is sorted by use): the keys take the top slots first
            const int sl = s;
            hslot[o[(size_t) s].second] = (int16_t) sl; owner[(size_t) sl] = o[(size_t) s].second;
            copy_expert_to_slot(sl, experts + (size_t) o[(size_t) s].second * kRec, cp);
        }
        CK(cudaStreamSynchronize(cp));
        CK(cudaMemcpy(slot_tab, hslot, sizeof(int16_t) * n_moe * kExperts, cudaMemcpyHostToDevice));
        dyn_up = env_int("NC_UP", 12); dyn_decay = (float) atof(getenv("NC_DECAY") ? getenv("NC_DECAY") : "0.97");
        // the profile is a prior: the mean expert starts at NC_PRIOR (in uses)
        double tot_p = 0; for (float v : prof) tot_p += v;
        const float pr = (float) atof(getenv("NC_PRIOR") ? getenv("NC_PRIOR") : "0.02");
        score.assign(prof.size(), 0.f);
        if (tot_p > 0) for (size_t i = 0; i < prof.size(); ++i) score[i] = pr * prof[i] / (float) (tot_p / prof.size());
        CK(cudaEventCreateWithFlags(&ev_up, cudaEventDisableTiming));
        cells = pin<int16_t>(1 << 16); used_now.assign((size_t) n_moe * kExperts, 0);
        CK(cudaMemGetInfo(&fr, &tot));
        fprintf(stderr, "%d expert slots in VRAM of %d (%.1f %%), %.0f MiB free\n", slots, n_moe * kExperts, 100.0 * slots / (n_moe * kExperts), fr / 1048576.0);
    }
    void reset() {
        pos = spos = 0;
        for (auto& l : L)
            if (l.S) { CK(cudaMemset(l.S, 0, sizeof(float) * kHeads * kVd * kKd)); CK(cudaMemset(l.raw, 0, sizeof(float) * kRing * kRaw)); }
    }
    void gv(const Mat& m, int act, const float* x, int ldx, float* y, int ldy, int T) { gemv(m.B, act, m.w, x, ldx, y, ldy, m.r, m.c, T, st); }

    // NC_PROF=1 (with NC_GRAPH=0): card time per kernel group, from events between the groups
    bool prof_on = false; std::vector<cudaEvent_t> evs; std::vector<int> cats; int nev = 0; double cat_ms[32] = {};
    void P(int c) {
        if (!prof_on) return;
        if (nev == (int) evs.size()) { evs.push_back(nullptr); CK(cudaEventCreate(&evs.back())); cats.push_back(0); }
        CK(cudaEventRecord(evs[(size_t) nev], st)); cats[(size_t) nev++] = c;
    }
    void prof_collect() {
        if (!prof_on || nev < 2) { nev = 0; return; }
        CK(cudaEventSynchronize(evs[(size_t) nev - 1]));
        for (int i = 0; i + 1 < nev; ++i) { float ms; CK(cudaEventElapsedTime(&ms, evs[(size_t) i], evs[(size_t) i + 1])); cat_ms[cats[(size_t) i]] += ms; }
        nev = 0;
    }
    void mixer(Layer& l, const float* x, int T) {
        if (l.mix == 'M') {
            P(0);
            gv(l.in, 0, x, kDim, rawlin, kRaw, T);
            const bool ring_dir = T <= 8;
            P(2);
            if (ring_dir) k_conv<true><<<T * kHeads, 128, 0, st>>>(l.raw, rawlin, l.conv, l.alog, l.dtb, C, l.qkv);
            else k_conv<false><<<T * kHeads, 128, 0, st>>>(l.raw, rawlin, l.conv, l.alog, l.dtb, C, qlin);
            P(3);
            static const int sc2e = env_int("NC_SCAN2", 4);   // rows per warp of k_scan2 on windows of more than 4 rows (0: version 1)
            static const int sc2d = env_int("NC_SCAN2_DEC", 0);   // rows per warp of k_scan2 on decode windows T <= 4 (0: k_scan)
            const int sc2 = T > 4 ? sc2e : sc2d;
            const float* qsrc = ring_dir ? nullptr : qlin;
            if (sc2 == 4) { k_scan2<4><<<kHeads * (kVd / 4), 32, 0, st>>>(l.S, l.qkv, qsrc, rawlin, C, T, att); k_scan_norm<<<T * kHeads, 64, 0, st>>>(att, l.onorm); }
            else if (sc2 == 2) { k_scan2<2><<<kHeads * (kVd / 2), 32, 0, st>>>(l.S, l.qkv, qsrc, rawlin, C, T, att); k_scan_norm<<<T * kHeads, 64, 0, st>>>(att, l.onorm); }
            else if (sc2 == 8) { k_scan2<8><<<kHeads * (kVd / 8), 32, 0, st>>>(l.S, l.qkv, qsrc, rawlin, C, T, att); k_scan_norm<<<T * kHeads, 64, 0, st>>>(att, l.onorm); }
            else k_scan<<<kHeads, 256, 0, st>>>(l.S, l.qkv, qsrc, rawlin, l.onorm, C, T, att);
            P(1);
            if (!ring_dir) {
                const int r0 = std::max(0, T - kRing);   // the rings keep the window's last kRing rows
                k_ring2<<<(T - r0) * 36, 256, 0, st>>>(rawlin, qlin, C, r0, l.raw, l.qkv);
            }
            P(4);
            gv(l.out, 0, att, 1536, mix, kDim, T);
        } else {
            P(5);
            gv(l.in, 0, x, kDim, mq, kMqaRows, T);
            P(6);
            k_kvput<<<T, 128, 0, st>>>(mq, kMqaRows, l.ikn, l.ikb, C, l.K, l.V, l.IK);
            if (lng) {
                k_ln<<<T, 256, 0, st>>>(x, l.iqn, l.iqb, xn);
                gv(l.iq, 0, xn, kDim, iqv, 512, T);
            }
            for (int t0 = 0; t0 < T; t0 += kHeadRows) {   // the scores and partial sums: kHeadRows rows at a time
                const int n = std::min(kHeadRows, T - t0);
                if (lng) {
                    static const bool it16 = env_int("NC_IDX16", 1) != 0 || kv8;   // the old kernel reads 16-bit keys only
                    static const bool idxq = env_int("NC_IDXQ", 1) != 0;
                    if (isc16) {
                        if (n > 4) k_iscore16q<true><<<kItBlocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0, n);
                        else if (n == 1) k_iscore4q<1, true><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else if (n == 2) k_iscore4q<2, true><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else k_iscore4q<4, true><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        k_topsel16<<<n, 1024, 0, st>>>((const uint16_t*) isc, C, isc_cap, sel, t0);
                        static const int ts2 = env_int("NC_TOPSEL_X", 0);
                        for (int x = 0; x < ts2; ++x) k_topsel16<<<n, 1024, 0, st>>>((const uint16_t*) isc, C, isc_cap, sel, t0);
                    } else {
                        if (it16 && n > 4 && kv8 && idxq) k_iscore16q<false><<<kItBlocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0, n);
                        else if (it16 && n > 4) k_iscore16<<<kItBlocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0, n);
                        else if (it16 && n == 1 && kv8 && idxq) k_iscore4q<1, false><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else if (it16 && n == 2 && kv8 && idxq) k_iscore4q<2, false><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else if (it16 && n <= 4 && kv8 && idxq) k_iscore4q<4, false><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else if (it16 && n == 1) k_iscore4<1><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else if (it16 && n == 2) k_iscore4<2><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else if (it16 && n <= 4) k_iscore4<4><<<kIs4Blocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        else k_iscore<<<n * kIdxBlocks, 256, 0, st>>>(iqv + (size_t) t0 * 512, mq + (size_t) t0 * kMqaRows, kMqaRows, l.IK, C, isc, isc_cap, t0);
                        k_topsel<<<n, 1024, 0, st>>>(isc, C, isc_cap, sel, t0);
                        static const int ts2 = env_int("NC_TOPSEL_X", 0);   // timing test: the selection again
                        for (int x = 0; x < ts2; ++x) k_topsel<<<n, 1024, 0, st>>>(isc, C, isc_cap, sel, t0);
                    }
                }
                P(7);
                static const int asub_def = env_int("NC_ATT_SUB", 4);   // chunks of 32 keys per block (1: version 2)
                static const int asub_dec = env_int("NC_ATT_SUB_DEC", 0);   // optional override for n <= 2 (1 or 2 to fill all 28 SMs)
                const int asub = (asub_dec > 0 && n <= 2) ? asub_dec : asub_def;
                static const bool attq = env_int("NC_ATTQ", 1) != 0;
                if (asub == 4 && attq && kv8) k_att1q<4><<<n * (kTopAtt / (kAttChunk * 4)), 256, 0, st>>>(mq + (size_t) t0 * kMqaRows, kMqaRows, l.K, l.V, sel, C, part, t0);
                else if (asub == 2 && attq && kv8) k_att1q<2><<<n * (kTopAtt / (kAttChunk * 2)), 256, 0, st>>>(mq + (size_t) t0 * kMqaRows, kMqaRows, l.K, l.V, sel, C, part, t0);
                else if (asub == 1 && attq && kv8) k_att1q<1><<<n * kAttBlocks, 256, 0, st>>>(mq + (size_t) t0 * kMqaRows, kMqaRows, l.K, l.V, sel, C, part, t0);
                else if (asub == 4) k_att1s<4><<<n * (kTopAtt / (kAttChunk * 4)), 256, 0, st>>>(mq + (size_t) t0 * kMqaRows, kMqaRows, l.K, l.V, sel, C, part, t0);
                else if (asub == 2) k_att1s<2><<<n * (kTopAtt / (kAttChunk * 2)), 256, 0, st>>>(mq + (size_t) t0 * kMqaRows, kMqaRows, l.K, l.V, sel, C, part, t0);
                else if (asub == 8) k_att1s<8><<<n * (kTopAtt / (kAttChunk * 8)), 256, 0, st>>>(mq + (size_t) t0 * kMqaRows, kMqaRows, l.K, l.V, sel, C, part, t0);
                else k_att1v<<<n * kAttBlocks, 256, 0, st>>>(mq + (size_t) t0 * kMqaRows, kMqaRows, l.K, l.V, sel, C, part, t0);
                P(8);
                k_att2<<<n * 16, 256, 0, st>>>(part, C, att + (size_t) t0 * 4096, t0, (asub == 2 || asub == 4 || asub == 8 ? asub : 1) * kAttChunk);
            }
            P(9);
            gv(l.out, 0, att, 4096, mix, kDim, T);
        }
    }
    void moe_begin(Layer& l, int T) {
        P(10);
        gv(l.route, 0, xs, kDim, rt, 1280, T);
        P(11);
        const int lim = zc_n > 0 ? (int) std::min<int64_t>(kExperts, std::max<int64_t>(0, (int64_t) (reg_end / kRec) - (int64_t) l.mi * kExperts)) : 0;
        k_route<<<T, 128, 0, st>>>(rt, l.bias, slot_tab + (size_t) l.mi * kExperts, HO + l.mi, C, ent_slot, ent_w, acc, ent_exp, lim == 0,
                                   skip_thr, skip_max, skip_renorm, rt_q, rt_d);
        if (lim > 0) k_zc<<<1, 32, 0, st>>>(ent_slot, ent_exp, HO + l.mi, C, T, zc_n, lim);
        if (pred && l.mi + 1 < 28 && env_int("NC_PRED_EARLY", 0)) enqueue_pred(l, T);
    }
    /// The guess at the next MoE layer's experts: its router (the 512 routing rows only) on the current routing stream.
    void enqueue_pred(const Layer& l, int T) {
        Mat m = L[(size_t) moe_block[(size_t) l.mi + 1]].route;
        m.r = kExperts;
        gv(m, 0, xs, kDim, rt2, 1280, T);
        k_pred<<<1, 128, 0, st>>>(rt2, L[(size_t) moe_block[(size_t) l.mi + 1]].bias, HP + l.mi + 1, C, T);
    }
    void moe_end(Layer& l, int T, bool run_up = true) {
        P(12);
        gv(l.w1, kActReluSq, xf, kDim, h1, 12288, T); gv(l.w2, 0, h1, 12288, sh, kDim, T);
        if (slots || zc_n) {
            P(14);
            static const int ev = env_int("NC_EXP", 4);
            if (ev == 3) {
                if (T <= 4) {   // short windows: groups of 4 (less shared memory, more blocks per SM)
                    k_exp1m<4><<<T * kTopK * 16, 256, 0, st>>>(pool, ent_slot, rt, att_exp, zt, l.mi * kExperts);
                    k_exp2m<4><<<T * kTopK * 3 * kE2Parts, 256, 0, st>>>(pool, ent_slot, ent_w, att_exp, acc, zt, l.mi * kExperts);
                } else {
                    k_groups<8><<<1, 1024, 0, st>>>(ent_slot, T * kTopK, grp_n, grp_e, grp_ord, grp_rk);
                    k_exp1m<8><<<T * kTopK * 16, 256, 0, st>>>(pool, ent_slot, rt, att_exp, zt, l.mi * kExperts, grp_n, grp_e);
                    k_exp2m<8><<<T * kTopK * 3 * kE2Parts, 256, 0, st>>>(pool, ent_slot, ent_w, att_exp, acc, zt, l.mi * kExperts, grp_n, grp_e);
                }
            } else if (ev == 4) {
                static const int e2p = env_int("NC_E2P", 4);
                if (T <= 2) {
                    k_exp1q<2><<<T * kTopK * 16, 256, 0, st>>>(pool, ent_slot, rt, hq, hd, zt, l.mi * kExperts, nullptr, nullptr, nullptr, nullptr, rt_q, rt_d);
                    if (e2p == 16) k_exp2q<2, 16><<<T * kTopK * 3 * 16, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts);
                    else if (e2p == 8) k_exp2q<2, 8><<<T * kTopK * 3 * 8, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts);
                    else k_exp2q<2, 4><<<T * kTopK * 3 * 4, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts);
                } else if (T <= 4) {
                    k_exp1q<4><<<T * kTopK * 16, 256, 0, st>>>(pool, ent_slot, rt, hq, hd, zt, l.mi * kExperts, nullptr, nullptr, nullptr, nullptr, rt_q, rt_d);
                    if (e2p == 16) k_exp2q<4, 16><<<T * kTopK * 3 * 16, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts);
                    else if (e2p == 8) k_exp2q<4, 8><<<T * kTopK * 3 * 8, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts);
                    else k_exp2q<4, 4><<<T * kTopK * 3 * 4, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts);
                } else if (env_int("NC_EXPGEMM", 1) != 0) {   // long windows: 2D register-tiled double-buffered dp4a GEMM (rt_q/rt_d already quantized in k_route)
                    const int ne = T * kTopK, max_g = std::min(ne, kExperts + ne / 32);
                    k_groups<32><<<1, 1024, 0, st>>>(ent_slot, ne, grp_n, grp_e, grp_ord, grp_rk, grp_slot, grp_cnt);
                    k_exp1_gemm<<<max_g * 64, 64, 0, st>>>(pool, rt_q, rt_d, hq, hd, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                    k_exp2_gemm<<<max_g * 12 * kE2GemmParts, 64, 0, st>>>(pool, ent_w, hq, hd, acc, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                } else if (env_int("NC_GRP", 16) >= 16) {   // fallback: 2 rows/thread compacted groups (up to 16 tokens)
                    const int ne = T * kTopK, max_g = std::min(ne, kExperts + ne / 16);
                    k_groups<16><<<1, 1024, 0, st>>>(ent_slot, ne, grp_n, grp_e, grp_ord, grp_rk, grp_slot, grp_cnt);
                    static const bool r2 = env_int("NC_EXPR2", 1) != 0;
                    if (r2) k_exp1q2<16><<<max_g * 8, 256, 0, st>>>(pool, ent_slot, rt, hq, hd, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                    else k_exp1q<16><<<max_g * 16, 256, 0, st>>>(pool, ent_slot, rt, hq, hd, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                    if (r2) k_exp2q2<16><<<max_g * 2 * kE2Parts, 192, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                    else k_exp2q<16><<<max_g * 3 * kE2Parts, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                } else {
                    const int ne = T * kTopK, max_g = std::min(ne, kExperts + ne / 8);
                    k_groups<8><<<1, 1024, 0, st>>>(ent_slot, ne, grp_n, grp_e, grp_ord, grp_rk, grp_slot, grp_cnt);
                    k_exp1q<8><<<max_g * 16, 256, 0, st>>>(pool, ent_slot, rt, hq, hd, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                    k_exp2q<8><<<max_g * 3 * kE2Parts, 256, 0, st>>>(pool, ent_slot, ent_w, hq, hd, acc, zt, l.mi * kExperts, grp_n, grp_e, grp_slot, grp_cnt);
                }
            } else if (ev == 1) {
                k_exp1<<<T * kTopK * 16, 256, 0, st>>>(pool, ent_slot, rt, att_exp);
                k_exp2<<<T * kTopK * 3 * kE2Parts, 256, 0, st>>>(pool, ent_slot, ent_w, att_exp, acc);
            } else {
                k_exp1v<<<T * kTopK * 32, 256, 0, st>>>(pool, ent_slot, rt, att_exp);
                k_exp2v<<<T * kTopK * 6 * kE2vParts, 256, 0, st>>>(pool, ent_slot, ent_w, att_exp, acc);
            }
        }
        // the card would wait for the host here anyway
        if (pred && l.mi + 1 < 28 && !env_int("NC_PRED_EARLY", 0)) enqueue_pred(l, T);
        P(15);
        static const bool finup = env_int("NC_FINUP", 0) != 0;   // measured: within noise (the flag relay costs what the launch saved)
        if (finup && run_up && T <= 2 && l.up.B == 8 && l.up.c == kLat) {
            // the wait, the norm and the latent up product in one kernel (one launch less on the critical path)
            const int groups = (l.up.r + 31) / 32, blocks = groups;   // 8 warps share one row group (KS = 8)
            const size_t sh = std::max((size_t) T * kLat * 4, (size_t) 8 * T * 32 * 4);
            if (T == 1) k_finup<8, 1, 8><<<blocks, kGvThreads, sh, st>>>(l.up.w, acc, HI + l.mi, C, l.lnorm, z, up2, kDim, l.up.r, kLat / 64, l.mi);
            else k_finup<8, 2, 8><<<blocks, kGvThreads, sh, st>>>(l.up.w, acc, HI + l.mi, C, l.lnorm, z, up2, kDim, l.up.r, kLat / 64, l.mi);
            P(16);
        } else {
            k_moe_fin<<<T, 192, 0, st>>>(acc, HI + l.mi, C, l.lnorm, z);
            P(16);
            if (run_up) gv(l.up, 0, z, kLat, up2, kDim, T);
        }
    }
    void enqueue_trunk(int T) {
        for (int s = 0; s <= 40; ++s) enqueue_seg(s, T);
    }
    /// Segment s of the trunk: block s (the window's start before block 0), or the head (s = 40).  A long window is
    /// launched segment by segment (step), so that the launch queue never fills while the card waits for the host.
    void enqueue_seg(int s, int T) {
        if (s == 40) { if (!nh_now) enqueue_head(hid, T); return; }
        if (s == 0) {
            k_ctl<<<1, 32, 0, st>>>(hC, C);   // not a copy: the copy engine may be busy with experts
            k_wrT<768><<<T, 768, 0, st>>>(R, hemb, nullptr, kDim, wr_init, xa, xs);
        }
        {
            const int b = s;
            Layer& l = L[(size_t) b];
            const bool tp = b == tap_b;
            if (tp) { tapc(0, xa, kDim, kDim, T); tapc(1, xs, kDim, kDim, T); }
            if (l.ffn == 'E') moe_begin(l, T);
            mixer(l, xa, T);
            if (tp) { tapc(2, mix, kDim, kDim, T); tapc(3, rt, 1280, 1280, T); }
            float* o1 = b == 39 ? hid : xa;
            P(17);
            k_wrT<768><<<T, 768, 0, st>>>(R, mix, nullptr, kDim, l.wr_mix, l.ffn ? xf : o1, xs);
            if (l.ffn == 'E') {
                moe_end(l, T);
                if (tp) { tapc(4, xf, kDim, kDim, T); tapc(5, sh, kDim, kDim, T); tapc(6, z, kLat, kLat, T); tapc(7, up2, kDim, kDim, T); }
                P(17);
                k_wrT<768><<<T, 768, 0, st>>>(R, sh, up2, kDim, l.wr_ffn, o1, xs);
            } else if (l.ffn == '-') {
                P(18);
                gv(l.w1, kActReluSq, xf, kDim, h1, 12288, T); gv(l.w2, 0, h1, 12288, sh, kDim, T);
                P(17);
                k_wrT<768><<<T, 768, 0, st>>>(R, sh, nullptr, kDim, l.wr_ffn, o1, xs);
            }
            if (dbg) k_mean3<<<T, 256, 0, st>>>(R, dbg + (size_t) b * kMaxT * kDim);
        }
    }
    void enqueue_head(const float* x, int T, bool draft = false) {
        const Mat& h = draft ? draft_head : head;
        if (T > kHeadRows) { x += (size_t) (T - 1) * kDim; T = 1; }   // a long prompt window: its last row only (head_off)
        P(19);
        gv(h, 0, x, kDim, logits, 262144, T);
        k_zero64<<<1, 32, 0, st>>>(best, kHeadRows);
        P(20);
        k_argmax<<<T * (h.r / 8192), 256, 0, st>>>(logits, 262144, h.r, best);
        k_cand<<<T * (h.r / 8192), 256, 0, st>>>(logits, 262144, h.r, best, C, draft ? cand_cnt_d : cand_cnt, draft ? HCd : HC, draft || !head2 ? 0.f : head2_margin);
        if (head2 && !draft) k_hidput<<<1, 1024, 0, st>>>(x, hhid, T);
        k_cand_n<<<1, 32, 0, st>>>(draft ? cand_cnt_d : cand_cnt, draft ? HCd : HC, T);
        k_put64<<<1, 32, 0, st>>>(best, hbest, T);
        P(21);
    }
    /// The MTP block: h_t (the trunk's normed output, in hid) with token t+1 (hemb) -> logits for token t+2.
    void enqueue_mtp(int T) {
        k_ctl<<<1, 32, 0, st>>>(hC, C);   // not a copy: the copy engine may be busy with experts
        k_rms<<<T, 256, 0, st>>>(hemb, kDim, mtp_ne, kDim, eh, 2 * kDim);
        k_rms<<<T, 256, 0, st>>>(hid, kDim, mtp_nh, kDim, eh + kDim, 2 * kDim);
        gv(mtp_in, 0, eh, 2 * kDim, mix, kDim, T);
        k_wrT<768><<<T, 768, 0, st>>>(R, mix, nullptr, kDim, m_init, xa, xs);
        Layer& l = L[40];
        moe_begin(l, T); mixer(l, xa, T);
        k_wrT<768><<<T, 768, 0, st>>>(R, mix, nullptr, kDim, m_mix, xf, xs);
        moe_end(l, T);
        k_wrT<768><<<T, 768, 0, st>>>(R, sh, up2, kDim, m_ffn, hid, xs);
        if (!nh_now) enqueue_head(hid, T, true);
    }
    static constexpr int kKeyMtp = 1 << 12, kKeyLng = 1 << 13, kKeyNoHead = 1 << 14;
    std::map<int, cudaGraphExec_t> seg_graphs;
    static bool graph_cache_ok(int T) { return T <= 8 || ((T & (T - 1)) == 0 && T >= 16); }
    void enq_seg(int key, int s, int T) {
        nh_now = (key & kKeyNoHead) != 0; lng = (key & kKeyLng) != 0;
        enqueue_seg(s, T);
        lng = false; nh_now = false;
    }
    void prepare_segs(int key, int T) {
        if (!env_int("NC_GRAPH", 1) || !graph_cache_ok(T)) return;
        for (int s = 0; s <= 40; ++s) {
            auto& g = seg_graphs[key * 64 + s];
            if (g) continue;
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); enq_seg(key, s, T); CK(cudaStreamEndCapture(st, &gr));
            const cudaError_t err = cudaGraphInstantiate(&g, gr, nullptr, nullptr, 0);
            CK(cudaGraphDestroy(gr));
            if (err != cudaSuccess) { g = nullptr; cudaGetLastError(); break; }
        }
    }
    void launch_seg(int key, int s, int T) {
        if (!env_int("NC_GRAPH", 1) || !graph_cache_ok(T)) { enq_seg(key, s, T); cudaStreamQuery(st); return; }
        const auto it = seg_graphs.find(key * 64 + s);
        if (it == seg_graphs.end() || !it->second) { enq_seg(key, s, T); cudaStreamQuery(st); return; }
        CK(cudaGraphLaunch(it->second, st)); cudaStreamQuery(st);
    }
    void launch(int key, int T) {
        static const bool use = env_int("NC_GRAPH", 1) != 0;
        // key: T (bits 0..11) | kKeyMtp | kKeyLng (indexer runs past kTopAtt) | kKeyNoHead
        auto enq = [&] {
            nh_now = (key & kKeyNoHead) != 0; lng = (key & kKeyLng) != 0;
            if (key & kKeyMtp) enqueue_mtp(T); else enqueue_trunk(T);
            lng = false; nh_now = false;
        };
        if (!use || !graph_cache_ok(T)) { enq(); cudaStreamQuery(st); return; }
        auto& g = graphs[key];
        if (!g) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); enq(); CK(cudaStreamEndCapture(st, &gr));
            const cudaError_t err = cudaGraphInstantiate(&g, gr, nullptr, nullptr, 0);
            CK(cudaGraphDestroy(gr));
            if (err != cudaSuccess) { g = nullptr; cudaGetLastError(); enq(); cudaStreamQuery(st); return; }
        }
        CK(cudaGraphLaunch(g, st)); cudaStreamQuery(st);
    }
    /// Images: img_at[p] >= 0 gives the row of img_emb that stands for the [IMG] token at position p (the vision
    /// encoder's output, nc_server.py); shift 1 for the MTP block, whose row t holds the token at position + 1.
    const int* img_at = nullptr; int64_t img_at_n = 0; const float* img_emb = nullptr;
    void put_emb(const int* tok, int T, int shift = 0) {
        for (int t = 0; t < T; ++t) {
            const int64_t p = (int64_t) pos + t + shift;
            if (img_at && p < img_at_n && img_at[p] >= 0) { memcpy(hemb + (size_t) t * kDim, img_emb + (size_t) img_at[p] * kDim, sizeof(float) * kDim); continue; }
            const uint16_t* s = emb.data() + (size_t) tok[t] * kDim; float* d = hemb + (size_t) t * kDim;
            for (int i = 0; i < kDim; i += 16)
                _mm512_storeu_ps(d + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (s + i))), 16)));
        }
    }
    void serve_moe(int mi, int T) {
        HostOut& H = HO[mi];
        auto a = Clock::now();
        for (int t = 0, n = 0; t < T; ++t)
            while (H.seq[t] != seq) {
                _mm_pause();
                if ((++n & 0xfffff) == 0 && cudaStreamQuery(st) != cudaErrorNotReady && H.seq[t] != seq)
                    die("the card stopped before MoE layer " + std::to_string(mi) + ": " + cudaGetErrorString(cudaGetLastError()));
            }
        t_wait_last = ms_since(a); t_wait += t_wait_last; a = Clock::now();
        {   // the card's window for this layer (router -> k_moe_fin) and its wait, from the last step that ran it
            const unsigned long long r = lay_troute[mi], f0 = HI[mi].t_fin0, f1 = HI[mi].t_fin1;
            if (r && f0 > r && f1 >= f0 && f0 - r < 20000000ull) {
                lay_win[mi] = 0.9f * lay_win[mi] + 0.1f * (float) ((f0 - r) / 1000.0);
                lay_cwait[mi] = 0.9f * lay_cwait[mi] + 0.1f * (float) ((f1 - f0) / 1000.0);
            }
            lay_troute[mi] = H.t_route;
        }
        if (tl_on) tl_host.push_back({0, a});
        static std::vector<CpuJob> jv((size_t) kMaxJobs);
        CpuJob* j = jv.data(); int n = 0; int16_t at[kExperts]; memset(at, -1, sizeof at);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kTopK; ++k) {
                const int e = H.id[t][k]; ++n_used;
                if (e >= 0 && H.w[t][k] == 0.f) { ++n_skip; ++n_miss; if (!prof_out.empty()) prof_out[(size_t) mi * kExperts + e] += 1.f; continue; }
                if (!prof_out.empty()) prof_out[(size_t) mi * kExperts + (e < 0 ? -1 - e : e)] += 1.f;
                if (e < 0) continue;
                ++n_miss;
                if (at[e] < 0) ++n_distinct;
                if (at[e] < 0 || j[at[e]].nt == kJobT) { at[e] = (int16_t) n; j[n].rec = rec(mi, e); j[n++].nt = 0; }
                CpuJob& J = j[at[e]]; J.tok[J.nt] = t; J.w[J.nt++] = H.w[t][k];
            }
        n_jobs += n;
        static const bool pstats = env_int("NC_PRED", 0) != 0;
        if (pstats && mi > 0 && mi < 28) {
            const HostPred& Pp = HP[mi];
            while (Pp.seq != seq) _mm_pause();
            uint8_t in10[kExperts] = {}, in16[kExperts] = {};
            for (int t = 0; t < T; ++t) for (int k = 0; k < kPred; ++k) { const int e = Pp.id[t][k]; in16[e] = 1; if (k < 10) in10[e] = 1; }
            for (int i = 0; i < n; ++i) {
                const int e = (int) ((j[i].rec - rec(mi, 0)) / kRec);
                ++pr_miss; pr_hit10 += in10[e]; pr_hit16 += in16[e];
            }
            for (int e = 0; e < kExperts; ++e) pr_out += in16[e] && hslot[(size_t) mi * kExperts + e] < 0;
            ++pr_n;
        }
        if (trace && mi < 28)
            for (int t = 0; t < T; ++t) { int16_t v[kTopK]; for (int k = 0; k < kTopK; ++k) { const int e = H.id[t][k]; v[k] = (int16_t) (e < 0 ? -1 - e : e); } fwrite(v, 2, kTopK, trace); }
        static const bool nocpu = env_int("NC_NOCPU", 0) != 0;   // timing test only: the host's share is left out
        if (!nocpu) cpu->run_q(H.a1, T, j, n, &HI[mi].y[0][0]);
        if (getenv("NC_TRACE") && n_steps == 0 && mi < 2) {
            double sy = 0, sl = 0; for (int i = 0; i < kLat; ++i) sy += std::fabs(HI[mi].y[0][i]);
            for (int b = 0; b < kLat / 32; ++b) sl += std::fabs(H.a1[0].s[b]);
            fprintf(stderr, "layer %d: %d jobs, |s| %.3f |y| %.3f ids %d %d %d w %.3f\n", mi, n, sl, sy, H.id[0][0], H.id[0][1], H.id[0][2], H.w[0][0]);
        }
        _mm_sfence(); HI[mi].seq = seq; _mm_sfence();
        if (tl_on) tl_host.push_back({1, Clock::now()});
        { const double cur = ms_since(a); lay_ms[mi] += cur; lay_jobs[mi] += n; lay_wait[mi] += t_wait_last; lay_ema[mi] = 0.95f * lay_ema[mi] + 0.05f * (float) (1000 * cur); }
        t_cpu += ms_since(a);
        if (pf_n > 0 && mi + 1 < 28) {
            // the guessed experts of the next layer that are not in VRAM, best first, into the caches while the card works
            const auto f0 = Clock::now();
            const HostPred& Pp = HP[mi + 1];
            while (Pp.seq != seq) _mm_pause();
            const uint8_t* pr[kPred]; int np = 0;
            const int16_t* hs = hslot + (size_t) (mi + 1) * kExperts;
            for (int k = 0; k < kPred && np < pf_n; ++k)
                for (int t = 0; t < T && np < pf_n; ++t) {
                    const int e = Pp.id[t][k];
                    if (hs[e] >= 0) continue;
                    bool dup = false;
                    for (int i = 0; i < np; ++i) dup |= pr[i] == rec(mi + 1, e);
                    if (!dup) pr[np++] = rec(mi + 1, e);
                }
            cpu->prefetch(pr, np, &HO[mi + 1].seq[T - 1], seq);
            t_pf += ms_since(f0);
        }
        if (dyn_up && slots) {
            adapt(mi, T);
            // NC_UP_EARLY=k (default 0): disabled by default because queueing CUDA calls on `cp` while `k_moe_fin`
            // is in flight on `st` can trigger a WDDM shared-queue AB-BA deadlock under sustained load.
            static const int early = env_int("NC_UP_EARLY", 0);
            if (early > 0 && T <= 4 && mi > 0 && mi < n_moe - 2 && (mi + 1) % early == 0)
                flush((dyn_up * early + n_moe - 2) / (n_moe - 1), mi - 1);
        }
    }
    /// the ring is safe: each step waits for the last step's copies, and a step makes far fewer than 65536 updates
    void set_tab(int i, int v) {
        int16_t* c = cells + (n_cell++ & 0xffff); *c = (int16_t) v;
        CK(cudaMemcpyAsync(slot_tab + i, c, 2, cudaMemcpyHostToDevice, cp));
        tab_dirty = true;
    }
    /// After each layer: the scores move and the experts the host computed become candidates.  The copies wait for flush().
    std::vector<uint8_t> used_now; std::vector<std::pair<float, int>> pend;
    void adapt(int mi, int T) {
        const HostOut& H = HO[mi];
        float* sc = score.data() + (size_t) mi * kExperts;
        uint8_t* u = used_now.data() + (size_t) mi * kExperts;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kTopK; ++k) {
                if (H.w[t][k] == 0.f) continue;
                const int id = H.id[t][k], e = id < 0 ? -1 - id : id;
                if (!u[e]) { u[e] = 1; sc[e] += 1.f; if (hslot[(size_t) mi * kExperts + e] < 0) pend.push_back({0.f, mi * kExperts + e}); }
            }
    }
    /// After the last MoE layer of a step, while the card computes the head: the best candidates replace the least used
    /// resident experts of their layer that this step did not use.  The copies share PCIe with nothing then.
    static bool env_xl() { static const bool x = env_int("NC_XL", 1) != 0; return x; }
    int staged_step = 0;
    void flush(int budget = -1, int max_layer = 999) {
        if (budget < 0) budget = dyn_up;
        static const int xfirst = env_int("NC_XL_FIRST", 1);   // the candidates of the layers where the card waits go first
        for (auto& c : pend) {
            const int L = c.second / kExperts;
            c.first = score[(size_t) c.second] + (xfirst && env_xl() && lay_cwait[L] > 15.f ? 1e6f : 0.f);
        }
        std::sort(pend.begin(), pend.end(), [](auto& a, auto& b) { return a.first > b.first; });
        static const bool nocopy = env_int("NC_NOCOPY", 0) != 0;   // timing test only: wrong results
        // NC_XL: a layer whose host time passes NC_XL_W us may take the slot of a less used expert of a layer whose host
        // time stays under NC_XL_W - NC_XL_MARGIN (the card would not wait there); otherwise slots stay in their layer
        static const int xl = env_int("NC_XL", 1);
        static const float xw = (float) env_int("NC_XL_W", 300), xm = (float) env_int("NC_XL_MARGIN", 80);
        static const int xmin = env_int("NC_XL_MIN", 16), xcw = env_int("NC_XL_CW", 15);
        static const float xlam = (float) env_int("NC_XL_LAMBDA", 100) / 100.f;
        const int lim_L = std::min(n_moe - 1, max_layer);
        int dmin[32], dres[32];
        auto donor_scan = [&](int L) {
            const float* sc = score.data() + (size_t) L * kExperts; const int16_t* hs = hslot + (size_t) L * kExperts;
            const uint8_t* u = used_now.data() + (size_t) L * kExperts;
            int v = -1, r = 0;
            for (int i = 0; i < kExperts; ++i) if (hs[i] >= 0) { ++r; if (!u[i] && (v < 0 || sc[i] < sc[v])) v = i; }
            dmin[L] = v; dres[L] = r;
        };
        bool scanned = false;
        int n = 0;
        std::vector<int> untrans;
        std::vector<std::pair<int, int>> untrans_mb;
        auto drain_mb = [&] {
            for (auto& pr : untrans_mb)
                k_w2_col_to_row<<<6 * 128, 128, 0, cp>>>(w2_tmp + (size_t) pr.second * (kRec / 2), pool + (size_t) pr.first * kRec + kRec / 2);
            untrans_mb.clear();
        };
        std::vector<std::pair<float, int>> keep;
        for (auto& c : pend) {
            const int mi = c.second / kExperts, e = c.second % kExperts;
            if (mi > lim_L) { keep.push_back(c); continue; }
            if (n >= budget) continue;
            const bool paged = ((size_t) c.second + 1) * kRec > reg_end;   // pageable: through a staging slot
            if (paged && staged_step >= n_stage) continue;
            const float* sc = score.data() + (size_t) mi * kExperts; int16_t* hs = hslot + (size_t) mi * kExperts;
            const uint8_t* u = used_now.data() + (size_t) mi * kExperts;
            int sl;
            if (!free_sl.empty()) { sl = free_sl.back(); free_sl.pop_back(); }
            else {
                int v = -1;
                for (int i = 0; i < kExperts; ++i) if (hs[i] >= 0 && !u[i] && (v < 0 || sc[i] < sc[v])) v = i;
                int dl = -1;
                static const int xmode = env_int("NC_XL_MODE", 1);   // 1: the card's measured waits and windows; 0: NC_XL_W
                auto critical = [&](int L) { return xmode ? lay_cwait[L] > (float) xcw : lay_ema[L] > xw; };
                auto donor = [&](int L) { return xmode ? lay_win[L] - lay_ema[L] > xm && lay_cwait[L] < 5.f : lay_ema[L] < xw - xm; };
                if (xl && critical(mi)) {
                    if (!scanned) { for (int L = 0; L <= lim_L; ++L) donor_scan(L); scanned = true; }
                    for (int L = 0; L <= lim_L; ++L) {
                        if (L == mi || dmin[L] < 0 || dres[L] <= xmin || !donor(L)) continue;
                        const float s = score[(size_t) L * kExperts + dmin[L]];
                        if (dl < 0 || s < score[(size_t) dl * kExperts + dmin[dl]]) dl = L;
                    }
                    // a donor's expert costs nothing on the host while its layer keeps slack: its score counts NC_XL_LAMBDA %
                    if (dl >= 0 && v >= 0 && xlam * score[(size_t) dl * kExperts + dmin[dl]] >= sc[v]) dl = -1;
                }
                if (dl >= 0) {
                    const int dv = dmin[dl];
                    if (xlam * score[(size_t) dl * kExperts + dv] >= sc[e]) continue;
                    int16_t* dh = hslot + (size_t) dl * kExperts;
                    sl = dh[dv]; dh[dv] = -1;
                    set_tab(dl * kExperts + dv, -1);
                    donor_scan(dl);
                } else {
                    if (v < 0 || sc[v] >= sc[e]) continue;
                    sl = hs[v]; hs[v] = -1;
                    set_tab(mi * kExperts + v, -1);
                    if (scanned) donor_scan(mi);
                }
            }
            hs[e] = (int16_t) sl; owner[(size_t) sl] = c.second;
            const uint8_t* src = rec(mi, e);
            if (paged) { uint8_t* sp = stage + (size_t) staged_step++ * kRec; memcpy(sp, src, kRec); src = sp; }
            if (!nocopy) {
                if (w2_col && w2_mb > 1) {
                    // Multi-buffer w2_tmp: H2D w1 to pool & w2 directly to w2_tmp[bidx] (ZERO D2D copy!), untranspose in batch.
                    if ((int) untrans_mb.size() >= w2_mb) drain_mb();
                    const int bidx = (int) untrans_mb.size();
                    CK(cudaMemcpyAsync(pool + (size_t) sl * kRec, src, kRec / 2, cudaMemcpyHostToDevice, cp));
                    CK(cudaMemcpyAsync(w2_tmp + (size_t) bidx * (kRec / 2), src + kRec / 2, kRec / 2, cudaMemcpyHostToDevice, cp));
                    untrans_mb.push_back({sl, bidx});
                } else {
                    // Queue pure H2D DMA transfers back-to-back first; untranspose w2 on GPU after all H2D complete.
                    CK(cudaMemcpyAsync(pool + (size_t) sl * kRec, src, kRec, cudaMemcpyHostToDevice, cp));
                    if (w2_col) untrans.push_back(sl);
                }
            }
            set_tab(mi * kExperts + e, sl);
            if (scanned) donor_scan(mi);
            ++n; ++n_up;
        }
        if (!untrans_mb.empty()) drain_mb();
        for (int sl : untrans) {
            CK(cudaMemcpyAsync(w2_tmp, pool + (size_t) sl * kRec + kRec / 2, kRec / 2, cudaMemcpyDeviceToDevice, cp));
            k_w2_col_to_row<<<6 * 128, 128, 0, cp>>>(w2_tmp, pool + (size_t) sl * kRec + kRec / 2);
        }
        pend.swap(keep);
    }
    void finish() {
        const auto a = Clock::now();
        cudaError_t e;
        while ((e = cudaStreamQuery(st)) == cudaErrorNotReady) _mm_pause();
        CK(e); t_tail += ms_since(a);
    }
    /// T tokens at `pos`: hbest / logits hold their results.  The caller then moves pos by what it accepts.
    double lay_ms[32] = {}, lay_wait[32] = {}, t_wait_last = 0; int64_t lay_jobs[32] = {};
    double tl_sum[4] = {}; int tl_cnt = 0; int64_t n_distinct = 0;
    bool tl_on = false; std::vector<std::pair<int, Clock::time_point>> tl_host;
    void step(const int* tok, int T) {
        const auto s0 = Clock::now();
        draft_last = false;
        static const int tl_at = env_int("NC_TL", 0);   // timing test: the card's and the host's times in step NC_TL of the decode
        static const int tl_every = env_int("NC_TL_EVERY", 0);   // the same, every k-th step, summed (printed at the end)
        tl_on = (tl_at > 0 && n_steps == tl_at) || (tl_every > 0 && n_steps > 50 && n_steps % tl_every == 0);
        if (tl_at > 0 || tl_every > 0) { const int on = tl_on ? 1 : 0, z = 0; CK(cudaMemcpyToSymbolAsync(g_tl_on, &on, 4, 0, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyToSymbolAsync(g_tl_n, &z, 4, 0, cudaMemcpyHostToDevice, st)); }
        hC->pos = pos; hC->spos = spos; hC->seq = ++seq; hC->lthr = lthr; hC->commit = commit; up_at_step = n_up;
        static const int nocpu2 = env_int("NC_NOCPU", 0);   // 2: timing test, the card never waits for the host
        if (nocpu2 == 2) for (int m = 0; m < n_moe; ++m) HI[m].seq = seq;
        head_off = T > kHeadRows ? T - 1 : 0;
        put_emb(tok, T);
        if (pos + T > ctx) die("the context is full (" + std::to_string(ctx) + " tokens)");
        ensure_isc(pos + T);
        const bool kv_grew = kv_fit(pos + T);     // before the wait below: the slot table's changes go with the copies
        if ((kv_grew || tab_dirty) && !(dyn_up && slots)) { CK(cudaEventRecord(ev_up, cp)); CK(cudaStreamWaitEvent(st, ev_up, 0)); tab_dirty = false; }
        if (dyn_up && slots) {
            // the last step's copies end before this step routes; the scores fade once per step
            static const bool nowait = env_int("NC_NOWAIT", 0) != 0;   // timing test only: unsafe
            if (!nowait) {
                CK(cudaEventRecord(ev_up, cp));
                const auto a0 = Clock::now();
                if (env_int("NC_UPSYNC", 0)) CK(cudaEventSynchronize(ev_up));   // timing test: the host waits, to measure the stall
                t_upwait += ms_since(a0);
                CK(cudaStreamWaitEvent(st, ev_up, 0));
                tab_dirty = false;
            }
            for (float& v : score) v *= dyn_decay;
        }
        const int key = T | (pos + T > kTopAtt ? kKeyLng : 0) | (nohead ? kKeyNoHead : 0);
        if (T > kHeadRows) {
            // a long window, segment by segment: never launch past the current MoE block before serving it, so a WDDM
            // cudaGraphLaunch flush can never block behind an unserved k_moe_fin (AB-BA deadlock); every segment's graph
            // exists before the first launch so building one cannot wait for the card either.
            prepare_segs(key, T);
            int next = 0;
            auto upto = [&](int s) { while (next <= s) launch_seg(key, next++, T); };
            for (int m = 0; m < n_moe - 1; ++m) { upto(moe_block[(size_t) m]); serve_moe(m, T); }
            upto(40);
        } else {
            launch(key, T);
            for (int m = 0; m < n_moe - 1; ++m) serve_moe(m, T);
        }
        if (dyn_up && slots) {
            const auto f0 = Clock::now();
            static const int early = env_int("NC_UP_EARLY", 0);
            // a long window: NC_UP_LONG copies per 16 rows (the cache follows a long prompt's topic as often as before)
            static const int up_long = env_int("NC_UP_LONG", 24);
            const int budget = T > kHeadRows ? up_long * ((T + 15) / 16) : dyn_up;
            flush(early > 0 && T <= 4 ? std::max(0, budget - (int) (n_up - up_at_step)) : budget);
            staged_step = 0;
            std::fill(used_now.begin(), used_now.end(), (uint8_t) 0);
            t_flush += ms_since(f0);
        }
        finish(); prof_collect();
        if (head2 && !nohead) exact_head(T > kHeadRows ? 1 : T);
        if (tl_on) {
            unsigned long long g[4096][2]; int gn = 0;
            CK(cudaMemcpyFromSymbol(&gn, g_tl_n, 4)); CK(cudaMemcpyFromSymbol(g, g_tl, sizeof g));
            gn = std::min(gn, 4096);
            {   // sums: card waits in k_moe_fin, card time before the first router, after the last k_moe_fin
                double w = 0, pre = 0, post = 0; unsigned long long first = 0, last = 0;
                for (int i = 0; i < gn; ++i) {
                    if (g[i][0] == 1) { for (int k = i + 1; k < gn; ++k) if (g[k][0] == 2) { w += (g[k][1] - g[i][1]) / 1000.0; break; } }
                    if (g[i][0] == 0 && !first) first = g[i][1];
                    if (g[i][0] == 2) last = g[i][1];
                }
                tl_sum[0] += w; tl_sum[1] += (last - first) / 1000.0; ++tl_cnt;
                (void) pre; (void) post;
            }
            FILE* f = fopen("tl.txt", "w");
            for (int i = 0; i < gn; ++i) fprintf(f, "card %llu %.3f\n", g[i][0], (g[i][1] - g[0][1]) / 1000.0);
            for (auto& h : tl_host) fprintf(f, "host %d %.3f\n", h.first, std::chrono::duration<double, std::micro>(h.second - tl_host[0].second).count());
            fclose(f); tl_host.clear(); tl_on = false;
        }
        spos = commit ? pos + T : pos; ++n_steps;
        t_trunk += ms_since(s0);
    }
    /// Batched decode mixer for B concurrent agents (1 token per slot): 100% graph-capturable (all per-slot pointers
    /// live in device table BP), using k_scan2_b<4>, batched k_iscore4q_b + k_topsel_b, and shared-prefix-ready k_att1q_b.
    void mixer_batch(Layer& l, const float* x, int B, bool any_lng) {
        if (l.mix == 'M') {
            gv(l.in, 0, x, kDim, rawlin, kRaw, B);
            k_conv_b<<<B * kHeads, 128, 0, st>>>(BP, l.gi, rawlin, l.conv, l.alog, l.dtb, C_b);
            static const int sc2d = env_int("NC_SCAN2_DEC", 4);
            if (sc2d == 4) {
                k_scan2_b<4><<<B * kHeads * (kVd / 4), 32, 0, st>>>(BP, l.gi, rawlin, C_b, att);
                k_scan_norm<<<B * kHeads, 64, 0, st>>>(att, l.onorm);
            } else {
                k_scan_b<<<B * kHeads, 256, 0, st>>>(BP, l.gi, rawlin, l.onorm, C_b, att);
            }
            gv(l.out, 0, att, 1536, mix, kDim, B);
        } else {
            gv(l.in, 0, x, kDim, mq, kMqaRows, B);
            k_kvput_b<<<B, 128, 0, st>>>(mq, kMqaRows, l.ikn, l.ikb, C_b, BP, l.ai);
            if (any_lng) {
                k_ln<<<B, 256, 0, st>>>(x, l.iqn, l.iqb, xn);
                gv(l.iq, 0, xn, kDim, iqv, 512, B);
                k_iscore4q_b<<<B * kIs4Blocks, 256, 0, st>>>(iqv, mq, kMqaRows, BP, l.ai, C_b, isc, isc_cap);
                k_topsel_b<<<B, 1024, 0, st>>>(isc, C_b, isc_cap, sel);
            }
            k_att1q_b<4><<<B * (kTopAtt / (kAttChunk * 4)), 256, 0, st>>>(mq, kMqaRows, BP, l.ai, sel, C_b, part);
            k_att2_b<<<B * 16, 256, 0, st>>>(part, C_b, att, 4 * kAttChunk);
            gv(l.out, 0, att, 4096, mix, kDim, B);
        }
    }
    /// Enqueues GPU-only segment `m` (0..n_moe-1) of step_batch(B, any_lng): each segment ends right after k_moe_fin
    /// (for m < n_moe-1) so CPU serve_moe(m, B) runs between graph launches with zero WDDM AB-BA deadlock risk!
    void enq_batch_seg(int B, bool any_lng, int m) {
        const int b_start = m == 0 ? 0 : (moe_block[(size_t) (m - 1)] + 1);
        const int b_end = m < n_moe - 1 ? moe_block[(size_t) m] : 39;
        if (m == 0) {
            k_ctl<<<1, 32, 0, st>>>(hC, C);
            k_ctl_n<<<1, 32, 0, st>>>(hC_b, C_b, B);
            k_ctl_bp<<<1, 256, 0, st>>>(hBP, BP);
            k_wrT<768><<<B, 768, 0, st>>>(R, hemb, nullptr, kDim, wr_init, xa, xs);
        } else {
            const int prev = moe_block[(size_t) (m - 1)];
            Layer& lp = L[(size_t) prev];
            float* po1 = prev == 39 ? hid : xa;
            gv(lp.up, 0, z, kLat, up2, kDim, B);
            k_wrT<768><<<B, 768, 0, st>>>(R, sh, up2, kDim, lp.wr_ffn, po1, xs);
        }
        for (int b = b_start; b <= b_end; ++b) {
            Layer& l = L[(size_t) b];
            if (l.ffn == 'E') moe_begin(l, B);
            mixer_batch(l, xa, B, any_lng);
            float* o1 = b == 39 ? hid : xa;
            k_wrT<768><<<B, 768, 0, st>>>(R, mix, nullptr, kDim, l.wr_mix, l.ffn ? xf : o1, xs);
            if (l.ffn == 'E') {
                moe_end(l, B, false);   // ends at k_moe_fin; gv(up) + k_wrT start segment m + 1
            } else if (l.ffn == '-') {
                gv(l.w1, kActReluSq, xf, kDim, h1, 12288, B);
                gv(l.w2, 0, h1, 12288, sh, kDim, B);
                k_wrT<768><<<B, 768, 0, st>>>(R, sh, nullptr, kDim, l.wr_ffn, o1, xs);
            }
        }
        if (m == n_moe - 1) enqueue_head(hid, B);
    }
    void prepare_batch_segs(int B, bool any_lng) {
        if (!env_int("NC_GRAPH", 1) || !kv8) return;
        const int base = (B << 9) | ((any_lng ? 1 : 0) << 8);
        if (batch_seg_graphs.count(base)) return;
        for (int m = 0; m < n_moe; ++m) {
            auto& g = batch_seg_graphs[base + m];
            if (g) continue;
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            enq_batch_seg(B, any_lng, m);
            CK(cudaStreamEndCapture(st, &gr));
            const cudaError_t err = cudaGraphInstantiate(&g, gr, nullptr, nullptr, 0);
            CK(cudaGraphDestroy(gr));
            if (err != cudaSuccess) { g = nullptr; cudaGetLastError(); break; }
        }
    }
    void launch_batch_seg(int B, bool any_lng, int m) {
        if (!env_int("NC_GRAPH", 1) || !kv8) { enq_batch_seg(B, any_lng, m); cudaStreamQuery(st); return; }
        const int key = (B << 9) | ((any_lng ? 1 : 0) << 8) | m;
        const auto it = batch_seg_graphs.find(key);
        if (it == batch_seg_graphs.end() || !it->second) { enq_batch_seg(B, any_lng, m); cudaStreamQuery(st); return; }
        CK(cudaGraphLaunch(it->second, st)); cudaStreamQuery(st);
    }
    /// One batched decode step for B concurrent agents (1 token each, committed into each slot's state).
    void step_batch(const int* tok, int B, const BatchSlot* bs) {
        const auto s0 = Clock::now();
        draft_last = false;
        head_off = 0;
        hC->pos = bs[0].pos; hC->spos = bs[0].spos; hC->seq = ++seq; hC->lthr = lthr; hC->commit = 1; up_at_step = n_up;
        int max_pos = 0;
        bool any_lng = false;
        for (int i = 0; i < B; ++i) {
            hC_b[i].pos = bs[i].pos; hC_b[i].spos = bs[i].spos; hC_b[i].seq = seq; hC_b[i].lthr = lthr; hC_b[i].commit = 1;
            if (bs[i].pos > max_pos) max_pos = bs[i].pos;
            if (bs[i].pos + 1 > kTopAtt) any_lng = true;
        }
        const long long kv_row = kv8 ? kKv8Row : 1280;
        for (size_t b = 0; b < 40; ++b) {
            const Layer& l = L[b];
            if (l.mix == 'M') {
                BatchGdpPtrs& bp = hBP->gdp[l.gi];
                for (int i = 0; i < B; ++i) {
                    if (bs[i].gdp_base) {
                        uint8_t* g = bs[i].gdp_base + (size_t) l.gi * kGdpLayer;
                        bp.S[i] = (float*) g;
                        bp.R[i] = (float*) (g + kGdpS);
                        bp.Q[i] = (float*) (g + kGdpS + kGdpR);
                    } else {
                        bp.S[i] = l.S; bp.R[i] = l.raw; bp.Q[i] = l.qkv;
                    }
                }
            } else {
                BatchKvPtrs& kp = hBP->kv[l.ai];
                for (int i = 0; i < B; ++i) {
                    kp.base[i] = bs[i].kv_base + (size_t) l.ai * kv_row;
                    kp.sh_base[i] = bs[i].sh_base ? (bs[i].sh_base + (size_t) l.ai * kv_row) : nullptr;
                    kp.sh_len[i] = bs[i].sh_len;
                }
            }
        }
        put_emb(tok, B);
        ensure_isc(max_pos + 1);
        prepare_batch_segs(B, any_lng);
        if (dyn_up && slots) {
            CK(cudaEventRecord(ev_up, cp));
            CK(cudaStreamWaitEvent(st, ev_up, 0));
            tab_dirty = false;
            for (float& v : score) v *= dyn_decay;
        } else if (tab_dirty) {
            CK(cudaEventRecord(ev_up, cp));
            CK(cudaStreamWaitEvent(st, ev_up, 0));
            tab_dirty = false;
        }
        for (int m = 0; m < n_moe - 1; ++m) {
            launch_batch_seg(B, any_lng, m);
            serve_moe(m, B);
        }
        launch_batch_seg(B, any_lng, n_moe - 1);
        if (dyn_up && slots) {
            const auto f0 = Clock::now();
            static const int early = env_int("NC_UP_EARLY", 0);
            flush(early > 0 ? std::max(0, dyn_up - (int) (n_up - up_at_step)) : dyn_up);
            staged_step = 0;
            std::fill(used_now.begin(), used_now.end(), (uint8_t) 0);
            t_flush += ms_since(f0);
        }
        finish();
        if (head2) exact_head(B);
        ++n_steps;
        t_trunk += ms_since(s0);
    }
    /// The MTP block over the T rows of the last trunk step: tok_next[t] is the token after row t.  Same pos as that step.
    double t_trunk = 0, t_mtp = 0;
    /// NC_MTP_TAIL: the MTP block's keys of a prompt window it skips, zeroed (its attention then finds nothing there).
    void mtp_skip(int T) {
        hC->pos = pos;
        k_ctl<<<1, 32, 0, st>>>(hC, C);
        k_kvzero<<<T, 128, 0, st>>>(L[40].K, C, kv8 ? kKv8Row : 1280);
        CK(cudaStreamSynchronize(st));
    }
    void mtp_step(const int* tok_next, int T) {
        const auto m0 = Clock::now();
        draft_last = true;
        hC->pos = pos; hC->spos = spos; hC->seq = ++seq; hC->commit = 0;
        head_off = T > kHeadRows ? T - 1 : 0;
        put_emb(tok_next, T, 1);
        launch(T | kKeyMtp | (pos + T > kTopAtt ? kKeyLng : 0) | (nohead ? kKeyNoHead : 0), T);
        serve_moe(n_moe - 1, T);
        finish();
        if (draft_perm && !nohead) {
            const int rows = T > kHeadRows ? 1 : T;
            for (int r = 0; r < rows; ++r) {
                const int n = std::min(HCd->n[r], kCand);
                for (int i = 0; i < n; ++i) HCd->id[r][i] = vocab_perm[(size_t) HCd->id[r][i]];
            }
        }
        t_mtp += ms_since(m0);
    }
    /// Chains a 2nd speculative MTP draft from row `from_row` of the previous mtp_step's output `hid` + `draft_tok`.
    void mtp_chain(int from_row, int draft_tok) {
        if (from_row > 0) CK(cudaMemcpyAsync(hid, hid + (size_t) from_row * kDim, sizeof(float) * kDim, cudaMemcpyDeviceToDevice, st));
        mtp_step(&draft_tok, 1);
    }
    bool draft_last = false;   // the last head was the MTP draft head (its best stays the card's)
    int best_of(int t) const {
        if (head2 && !draft_last) return hbest2[t - head_off];
        const int idx = (int) (0xffffffffu - (uint32_t) hbest[t - head_off]);
        const bool perm = draft_last ? draft_perm : !vocab_perm.empty();
        return perm ? vocab_perm[(size_t) idx] : idx;
    }
    /// NC_HEAD2: the candidates' exact logits (int8 rows x the head's input), into HC; the exact best per row
    void exact_head(int rows) {
        if (!vocab_perm.empty()) {
            for (int r = 0; r < rows; ++r) {
                const int n = std::min(HC->n[r], kCand);
                for (int i = 0; i < n; ++i) HC->id[r][i] = vocab_perm[(size_t) HC->id[r][i]];
            }
        }
        cpu->exact_head(hhid, hhead, hhead_s, rows, kDim, kCand, HC->n, &HC->id[0][0], &HC->lg[0][0], hbest2);
        static const bool chk = env_int("NC_HEAD2_CHECK", 0) != 0;   // test: the best over the whole vocabulary
        if (chk) {
            for (int r = 0; r < rows; ++r) {
                const int n = std::min(HC->n[r], kCand), bi = hbest2[r];
                const float* hv = hhid + (size_t) r * kDim;
                float bv = -INFINITY;
                for (int i = 0; i < n; ++i) if (HC->id[r][i] == bi) { bv = HC->lg[r][i]; break; }
                float fb = -INFINITY; int fi = 0;
                for (int id = 0; id < head.r; ++id) {
                    const int8_t* w = hhead + (size_t) id * kDim; const float* gs = hhead_s + (size_t) id * (kDim / 32);
                    float v = 0.f;
                    for (int d = 0; d < kDim; ++d) v += (float) w[d] * gs[d / 32] * hv[d];
                    if (v > fb) { fb = v; fi = id; }
                }
                ++chk_n; chk_bad += fi != bi;
                if (fi != bi && chk_bad <= 5) fprintf(stderr, "head2 check: row %d candidates %d, best %d (%.3f) but full best %d (%.3f)\n", r, n, bi, bv, fi, fb);
            }
        }
    }
    int chk_n = 0, chk_bad = 0;
};


#include "nc_serve.inc"
#include "nc_probe.inc"
}  // namespace

int main(int argc, char** argv) {
    std::string dir, ids, dump, dump_mtp, pgen, pfol; int n = 64, ctx = 4096, win = std::max(16, std::min(kMaxT, env_int("NC_WIN", 512))); bool srv = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto v = [&] { if (i + 1 >= argc) die("missing value"); return std::string(argv[++i]); };
        if (a == "--pack") dir = v(); else if (a == "--ids") ids = v(); else if (a == "--dump") dump = v(); else if (a == "--dump-mtp") dump_mtp = v(); else if (a == "--serve") srv = true;
        else if (a == "--probe-gen") pgen = v(); else if (a == "--probe-follow") pfol = v();
        else if (a == "--n") n = atoi(v().c_str()); else if (a == "--ctx") ctx = atoi(v().c_str()); else if (a == "--win") win = atoi(v().c_str());
        else die("unknown option " + a);
    }
    win = std::max(16, std::min(kMaxT, win));
    static Engine E; E.ctx = ctx; E.maxT = win; E.load(dir);
    if (srv) { const int rc = serve(E, win); fflush(stdout); fflush(stderr); _exit(rc); }
    if (!pgen.empty() || !pfol.empty()) {
        const int rc = pgen.empty() ? probe_follow(E, pfol, win) : probe_gen(E, pgen, n, win);
        fflush(stdout); fflush(stderr); _exit(rc);
    }
    FILE* bf = getenv("NC_DUMP_BLOCKS") ? fopen(getenv("NC_DUMP_BLOCKS"), "wb") : nullptr;
    std::vector<float> hb(bf ? (size_t) 40 * kMaxT * kDim : 0);
    if (!dump.empty() || !dump_mtp.empty()) win = std::min(win, kHeadRows);   // the dumps need every row's logits
    if (bf) E.dbg = E.dev<float>(hb.size());
    if (getenv("NC_DBG_BLOCK")) { E.tap_b = atoi(getenv("NC_DBG_BLOCK")); E.tap = E.dev<float>((size_t) 8 * kMaxT * 4096); }
    std::vector<int> tok;
    { std::ifstream f(ids); std::string s; while (std::getline(f, s, ',')) tok.push_back(atoi(s.c_str())); }
    E.cpu->awake(true);
    if (getenv("NC_TRACE_OUT")) E.trace = fopen(getenv("NC_TRACE_OUT"), "ab");
    E.prof_on = env_int("NC_PROF", 0) != 0;
    if (getenv("NC_PROFILE_OUT")) E.prof_out.assign((size_t) E.n_moe * kExperts, 0.f);
    FILE* df = dump.empty() ? nullptr : fopen(dump.c_str(), "wb");
    FILE* mf = dump_mtp.empty() ? nullptr : fopen(dump_mtp.c_str(), "wb");
    auto t0 = Clock::now();
    int nx = 0;
    for (size_t i = 0; i < tok.size();) {
        const int T = (int) std::min<size_t>((size_t) win, tok.size() - i);
        E.nohead = !df && !mf && i + (size_t) T < tok.size() && !env_int("NC_PROMPT_HEAD", 0);
        E.commit = true;
        E.step(tok.data() + i, T);
        E.commit = false;
        if (df) { CK(cudaMemcpy(E.hlogits, E.logits, (size_t) T * 262144 * 4, cudaMemcpyDeviceToHost)); fwrite(E.hlogits, 4, (size_t) T * 262144, df); }
        if (df && getenv("NC_DUMP_BEST")) {   // test: each row's best token as the engine picks it (NC_HEAD2: the exact one)
            static FILE* bfp = fopen(getenv("NC_DUMP_BEST"), "w");
            for (int t = 0; t < T; ++t) fprintf(bfp, "%d\n", E.best_of(t));
            fflush(bfp);
        }
        nx = E.best_of(T - 1);
        static const int mtail = env_int("NC_MTP_TAIL", 4096);
        if (!mf && env_int("NC_MTP", 0) && mtail > 0 && i + (size_t) T + (size_t) mtail < tok.size()) E.mtp_skip(T);
        else if (mf || env_int("NC_MTP", 0)) {
            // as nc_serve: the MTP block over the prompt (its attention needs those keys), the last row's next token from the trunk
            int nt[kMaxT];
            for (int t = 0; t < T; ++t) nt[t] = i + (size_t) t + 1 < tok.size() ? tok[i + (size_t) t + 1] : nx;
            const int m = mf ? (int) std::min<size_t>((size_t) T, tok.size() - i - 1) : T;
            if (m > 0) E.mtp_step(nt, m);
            if (mf && m > 0) { CK(cudaMemcpy(E.hlogits, E.logits, (size_t) m * 262144 * 4, cudaMemcpyDeviceToHost)); fwrite(E.hlogits, 4, (size_t) m * 262144, mf); }
        }
        E.nohead = false;
        E.pos += T; i += T;
        if (bf) {
            CK(cudaMemcpy(hb.data(), E.dbg, hb.size() * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) for (int b = 0; b < 40; ++b) fwrite(&hb[((size_t) b * kMaxT + t) * kDim], 4, kDim, bf);
        }
        if (E.tap && i == (size_t) T) {
            std::vector<float> h((size_t) 8 * kMaxT * 4096);
            CK(cudaMemcpy(h.data(), E.tap, h.size() * 4, cudaMemcpyDeviceToHost));
            FILE* tf = fopen("tap.f32", "wb"); fwrite(h.data(), 4, h.size(), tf); fclose(tf);
        }
    }
    if (df) fclose(df);
    if (mf) fclose(mf);
    if (getenv("NC_DBG_IDX") && E.pos > kTopAtt && !E.kv8) {
        // the last window's first row, for the last MQA layer of the trunk: inputs, scores and choice of the indexer
        const int T = (int) ((tok.size() - 1) % (size_t) win) + 1, p0 = E.pos - T, nk = p0 + 1;
        int lm = -1; for (int b = 0; b < 40; ++b) if (E.L[(size_t) b].mix == '*') lm = b;
        std::vector<float> iq(512), sc((size_t) nk), mq(kMqaRows); std::vector<int> sl(kTopAtt); std::vector<__half> ik((size_t) nk * 128);
        CK(cudaMemcpy(iq.data(), E.iqv, 512 * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sc.data(), E.isc, (size_t) nk * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mq.data(), E.mq, kMqaRows * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sl.data(), E.sel, kTopAtt * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy2D(ik.data(), 256, E.L[(size_t) lm].IK - (E.kv_elastic ? (size_t) (nk - 1) * E.kv_tok / 2 : 0), (size_t) E.kv_tok, 256, (size_t) nk, cudaMemcpyDeviceToHost));
        if (E.kv_elastic) for (int i = 0; i < nk / 2; ++i) std::swap_ranges(ik.begin() + (size_t) i * 128, ik.begin() + (size_t) i * 128 + 128, ik.begin() + (size_t) (nk - 1 - i) * 128);
        FILE* f = fopen("idx.bin", "wb"); fwrite(&nk, 4, 1, f); fwrite(iq.data(), 4, 512, f); fwrite(mq.data() + 4736, 4, 4, f);
        fwrite(ik.data(), 2, ik.size(), f); fwrite(sc.data(), 4, sc.size(), f); fwrite(sl.data(), 4, sl.size(), f); fclose(f);
        fprintf(stderr, "indexer dump: layer %d, %d keys\n", lm, nk);
    }
    fprintf(stderr, "prompt: %.1f distinct host experts per window\n", (double) E.n_distinct / std::max<int64_t>(1, E.n_steps));
    fprintf(stderr, "prompt %zu tokens, %.1f tok/s (per window: host experts %.2f ms, waits for the card %.2f ms, %.1f jobs, %.1f host experts of %.1f)\n",
            tok.size(), tok.size() / ms_since(t0) * 1e3, E.t_cpu / std::max<int64_t>(1, E.n_steps), E.t_wait / std::max<int64_t>(1, E.n_steps),
            (double) E.n_jobs / std::max<int64_t>(1, E.n_steps), (double) E.n_miss / std::max<int64_t>(1, E.n_steps), (double) E.n_used / std::max<int64_t>(1, E.n_steps));
    if (E.prof_on && getenv("NC_PROF_PROMPT")) {
        double tot = 0; for (int i = 0; i < 22; ++i) tot += E.cat_ms[i];
        for (int i = 0; i < 22; ++i) if (E.cat_ms[i] > 0) fprintf(stderr, "  prompt group %2d %9.1f ms %5.1f %%\n", i, E.cat_ms[i], 100 * E.cat_ms[i] / tot);
    }
    std::fill(E.cat_ms, E.cat_ms + 32, 0.0);
    E.t_wait = E.t_cpu = E.t_tail = E.t_upwait = E.t_flush = 0; E.n_miss = E.n_used = E.n_steps = E.n_jobs = E.n_up = 0; E.t_pf = 0; E.n_skip = 0;
    E.t_trunk = E.t_mtp = 0; std::fill(E.lay_ms, E.lay_ms + 32, 0.0); std::fill(E.lay_wait, E.lay_wait + 32, 0.0); std::fill(E.lay_jobs, E.lay_jobs + 32, (int64_t) 0);
    t0 = Clock::now();
    // NC_MTP=1: one draft from the MTP block, checked in a window of two.  The text is the same as without it.
    const bool use_mtp = env_int("NC_MTP", 0) != 0;
    int64_t n_draft = 0, n_acc = 0;
    if (!use_mtp)
    {
        FILE* ddf = getenv("NC_DUMP_DECODE") ? fopen(getenv("NC_DUMP_DECODE"), "wb") : nullptr;   // the decode steps' logits (test)
        for (int i = 0; i < n; ++i) {
            printf("%d%s", nx, i + 1 < n ? "," : "\n"); E.step(&nx, 1); E.pos++; nx = E.best_of(0);
            if (ddf) { CK(cudaMemcpy(E.hlogits, E.logits, (size_t) 262144 * 4, cudaMemcpyDeviceToHost)); fwrite(E.hlogits, 4, 262144, ddf); }
        }
        if (ddf) fclose(ddf);
    }
    else {
        int d = -1, emitted = 0;
        auto emit = [&](int tk) { if (emitted < n) printf("%d%s", tk, ++emitted < n ? "," : "\n"); };
        while (emitted < n) {
            const int tk[2] = {nx, d};
            const int T = d < 0 ? 1 : 2;
            E.step(tk, T);
            const int g0 = E.best_of(0);
            emit(nx);
            int mt;
            if (T == 2) ++n_draft;
            if (T == 2 && g0 == d) {
                ++n_acc; emit(d);
                const int g1 = E.best_of(1), nt[2] = {d, g1};
                E.mtp_step(nt, 2); mt = 2; E.pos += 2; nx = g1;
            } else {
                const int nt[1] = {g0};
                E.mtp_step(nt, 1); mt = 1; E.pos += 1; nx = g0;
            }
            d = E.best_of(mt - 1);
            if (getenv("NC_DBG_DRAFT")) fprintf(stderr, "draft pos %d: next %d draft %d\n", E.pos, nx, d);
        }
    }
    const double ms = ms_since(t0);
    fprintf(stderr, "decode %d tokens, %.1f tok/s, %.2f ms/token: wait card %.2f, host experts %.2f, tail %.2f; experts in VRAM %.1f %%, %.1f copied in per token\n", n,
            n / ms * 1e3, ms / n, E.t_wait / n, E.t_cpu / n, E.t_tail / n, 100.0 - 100.0 * (double) E.n_miss / (double) std::max<int64_t>(1, E.n_used), (double) E.n_up / n);
    if (E.dyn_up) fprintf(stderr, "copies: planning %.3f ms per token; the next step waited %.2f ms per token for them (NC_UPSYNC=1 to measure)\n", E.t_flush / n, E.t_upwait / n);
    if (env_int("NC_LSTAT", 0)) {
        const double st = (double) std::max<int64_t>(1, E.n_steps);
        for (int m = 0; m < E.n_moe; ++m) {
            int held = 0; for (int e = 0; e < kExperts; ++e) held += E.hslot[(size_t) m * kExperts + e] >= 0;
            fprintf(stderr, "layer %2d: %3d slots, %5.2f host experts, host %6.1f us, waited %6.1f us per step; card window %6.1f us, card waited %6.1f us\n", m, held, E.lay_jobs[m] / st, 1000 * E.lay_ms[m] / st, 1000 * E.lay_wait[m] / st, E.lay_win[m], E.lay_cwait[m]);
        }
    }
    if (E.tl_cnt) fprintf(stderr, "timeline over %d steps: the card waited for the host %.0f us per step; first router to last MoE end %.0f us\n", E.tl_cnt, E.tl_sum[0] / E.tl_cnt, E.tl_sum[1] / E.tl_cnt);
    if (use_mtp) fprintf(stderr, "per step: trunk %.2f ms, MTP block %.2f ms\n", E.t_trunk / std::max<int64_t>(1, E.n_steps), E.t_mtp / std::max<int64_t>(1, E.n_steps));
    if (use_mtp) fprintf(stderr, "MTP: %lld drafts, %.1f %% accepted, %.2f tokens per step\n", (long long) n_draft, 100.0 * n_acc / std::max<int64_t>(1, n_draft), (double) n / std::max<int64_t>(1, E.n_steps));
    if (E.skip_max) fprintf(stderr, "expert skip: %.1f host experts skipped per token (%.1f %% of routed)\n", (double) E.n_skip / n, 100.0 * E.n_skip / std::max<int64_t>(1, E.n_used));
    if (E.pf_n) fprintf(stderr, "preload: %d guessed experts per layer, %.2f ms per token\n", E.pf_n, E.t_pf / n);
    if (E.pred && E.pr_n)
        fprintf(stderr, "prediction: %.1f %% of host experts in the guessed top 10, %.1f %% in the top 16; %.1f guessed experts not in VRAM per layer, %.1f host experts per layer\n",
                100.0 * E.pr_hit10 / std::max<int64_t>(1, E.pr_miss), 100.0 * E.pr_hit16 / std::max<int64_t>(1, E.pr_miss), (double) E.pr_out / E.pr_n, (double) E.pr_miss / E.pr_n);
    if (E.trace) fclose(E.trace);
    if (E.prof_on) {
        static const char* nm[] = {"gdp in", "gdp ring", "gdp conv", "gdp scan", "gdp out", "mqa in", "mqa kvput", "mqa att1", "mqa att2", "mqa out",
                                   "route gemv", "k_route", "shared w1+w2", "-", "experts", "moe_fin", "latent up", "k_wr", "dense ffn", "head", "argmax", "between steps"};
        double tot = 0; for (int i = 0; i < 22; ++i) tot += E.cat_ms[i];
        for (int i = 0; i < 22; ++i) if (E.cat_ms[i] > 0) fprintf(stderr, "  %-14s %6.3f ms/token %5.1f %%\n", nm[i], E.cat_ms[i] / n, 100 * E.cat_ms[i] / tot);
        fprintf(stderr, "  total          %6.3f ms/token\n", tot / n);
    }
    if (!E.prof_out.empty()) {
        // the profile is read with fresh counts added: an existing file is accumulated into
        std::vector<float> old(E.prof_out.size(), 0.f);
        if (FILE* f = fopen(getenv("NC_PROFILE_OUT"), "rb")) { fread(old.data(), 4, old.size(), f); fclose(f); }
        for (size_t i = 0; i < old.size(); ++i) old[i] += E.prof_out[i];
        FILE* f = fopen(getenv("NC_PROFILE_OUT"), "wb"); fwrite(old.data(), 4, old.size(), f); fclose(f);
    }
    fflush(stdout); fflush(stderr); _exit(0);
}
