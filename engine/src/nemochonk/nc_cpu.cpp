// src/nemochonk/nc_cpu.cpp - see nc_cpu.hpp.  AVX-512 VNNI only: the engine checks the CPU at start.
#include "nc_cpu.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <malloc.h>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace nemochonk {
namespace {

#ifndef NC_PF
#define NC_PF 2048   // bytes of software prefetch ahead
#endif

// 2*value + 12 for the 16 E2M1 codes: 0 .5 1 1.5 2 3 4 6 and their negatives, as an unsigned byte
alignas(64) const uint8_t kTab[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

/// An activation quantized per block of 32 columns: int8 values, the block's scale / 2 and 12 * its sum.
template <int N> struct Act {
    alignas(64) int8_t q[N];
    alignas(64) float s[N / 32];
    alignas(64) int32_t c[N / 32];
};
using Act1 = Act<kLat>;
using Act2 = Act<kHid>;

template <int N> void quant(const float* x, Act<N>& a) {
    const __m512 sgn = _mm512_set1_ps(-0.f);
    for (int b = 0; b < N / 32; ++b) {
        const __m512 x0 = _mm512_loadu_ps(x + 32 * b), x1 = _mm512_loadu_ps(x + 32 * b + 16);
        const float m = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_andnot_ps(sgn, x0), _mm512_andnot_ps(sgn, x1)));
        const float s = m / 127.f, inv = m > 0.f ? 127.f / m : 0.f;
        const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, _mm512_set1_ps(inv)));
        const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(x1, _mm512_set1_ps(inv)));
        _mm_store_si128((__m128i*) (a.q + 32 * b), _mm512_cvtsepi32_epi8(i0));
        _mm_store_si128((__m128i*) (a.q + 32 * b + 16), _mm512_cvtsepi32_epi8(i1));
        a.s[b] = 0.5f * s;
        a.c[b] = 12 * (_mm512_reduce_add_epi32(i0) + _mm512_reduce_add_epi32(i1));
    }
}

/// Quantize one 32-value non-negative block (h0 = [0..15], h1 = [16..31]) directly from registers into Act<N>.
template <int N> inline void quant_block_pos(__m512 h0, __m512 h1, Act<N>& a, int b) {
    const float m = _mm512_reduce_max_ps(_mm512_max_ps(h0, h1));
    if (m <= 0.f) {
        _mm256_store_si256((__m256i*) (a.q + 32 * b), _mm256_setzero_si256());
        a.s[b] = 0.f;
        a.c[b] = 0;
        return;
    }
    const float s = m / 127.f, inv = 127.f / m;
    const __m512 vinv = _mm512_set1_ps(inv);
    const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(h0, vinv));
    const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(h1, vinv));
    _mm_store_si128((__m128i*) (a.q + 32 * b), _mm512_cvtsepi32_epi8(i0));
    _mm_store_si128((__m128i*) (a.q + 32 * b + 16), _mm512_cvtsepi32_epi8(i1));
    a.s[b] = 0.5f * s;
    a.c[b] = 12 * (_mm512_reduce_add_epi32(i0) + _mm512_reduce_add_epi32(i1));
}

/// One row-group `g` (16 rows) of a matrix with `CB` blocks of 32 columns, for NT activations; emit(t, y) per token.
/// When CONTIG is true, act[t] is base + t (only 1 base pointer needed, avoiding GPR spills in MSVC).
template <int NT, int CB, bool PREFETCH, bool SKIP_ZERO, bool CONTIG, class A, class Emit>
inline void row_group(const uint8_t* __restrict codes, const uint8_t* __restrict scales, const A* __restrict base, const A* const* __restrict act, int g, Emit&& emit) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTab));
    const __m512i lo4 = _mm512_set1_epi8(15);
    const uint8_t* c = codes + (size_t) g * CB * 256;
    const uint8_t* sc = scales + (size_t) g * CB * 16;
    auto at = [&](int t) -> const A* { return CONTIG ? (base + t) : act[t]; };
    __m512 y[NT];
    for (int t = 0; t < NT; ++t) y[t] = _mm512_setzero_ps();
    for (int b = 0; b < CB; ++b, c += 256, sc += 16) {
        if constexpr (SKIP_ZERO && NT <= 2) {
            bool any = false;
            for (int t = 0; t < NT; ++t) any |= at(t)->s[b] != 0.f;
            if (!any) continue;
        }
        __m512i acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_set1_epi32(-at(t)->c[b]);
        for (int k = 0; k < 4; ++k) {
            if constexpr (PREFETCH) _mm_prefetch((const char*) c + NC_PF + 64 * k, _MM_HINT_T0);
            const __m512i z = _mm512_load_si512(c + 64 * k);
            const __m512i l = _mm512_shuffle_epi8(tab, _mm512_and_si512(z, lo4));
            const __m512i h = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(z, 4), lo4));
            const int off = 32 * b + 8 * k;
            // Separate l and h loops + memory broadcast: hides VNNI latency & avoids GPR->SIMD stalls
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm512_dpbusd_epi32(acc[t], l, _mm512_broadcastd_epi32(_mm_loadu_si32(at(t)->q + off)));
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm512_dpbusd_epi32(acc[t], h, _mm512_broadcastd_epi32(_mm_loadu_si32(at(t)->q + off + 4)));
        }
        const __m512 s = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) sc)), 23));
        for (int t = 0; t < NT; ++t)
            y[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[t]), _mm512_mul_ps(s, _mm512_broadcastss_ps(_mm_load_ss(&at(t)->s[b]))), y[t]);
    }
    for (int t = 0; t < NT; ++t) emit(t, y[t]);
}

/// (16 tanh(max(x,0) / 16))^2; tanh(u) = 1 - 2 / (e^(2u) + 1)
inline __m512 crelu2(__m512 x) {
    x = _mm512_max_ps(x, _mm512_setzero_ps());
    // e^(x/8) = 2^(x / (8 ln 2))
    const __m512 z = _mm512_min_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.18033688f)), _mm512_set1_ps(60.f));
    const __m512 n = _mm512_roundscale_ps(z, 0);
    const __m512 f = _mm512_mul_ps(_mm512_sub_ps(z, n), _mm512_set1_ps(0.69314718f));
    // expm1 of the fraction, so that small x keeps its precision
    __m512 p = _mm512_set1_ps(1.f / 720.f);
    for (float k : {1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f}) p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(k));
    p = _mm512_mul_ps(p, f);
    const __m512 e2 = _mm512_scalef_ps(_mm512_set1_ps(1.f), n);
    const __m512 em1 = _mm512_fmadd_ps(p, e2, _mm512_sub_ps(e2, _mm512_set1_ps(1.f)));   // e^(x/8) - 1
    const __m512 t = _mm512_mul_ps(_mm512_set1_ps(16.f), _mm512_div_ps(em1, _mm512_add_ps(em1, _mm512_set1_ps(2.f))));
    return _mm512_mul_ps(t, t);
}

constexpr int kG1 = kHid / 16, kG2 = kLat / 16;   // row groups of w1 and w2
constexpr int kC1 = 16, kC2 = 4;                  // groups per task
constexpr int kT1 = kG1 / kC1, kT2 = kG2 / kC2;

struct alignas(64) Slot {                         // one job's intermediate state: its rows in the shared pool
    Act2* a2 = nullptr;
    std::atomic<int> left{0};                     // w1 tasks not finished
    std::atomic<int> ready{0};
};

struct alignas(64) Worker {
    alignas(64) float out[kMaxT][kLat];
    uint32_t zero_ep = 0;
    int sink = 0;
};

std::vector<int> physical_cores() {
    std::vector<int> r;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> v(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (GetLogicalProcessorInformation(v.data(), &len))
        for (auto& i : v)
            if (i.Relationship == RelationProcessorCore)
                for (int b = 0; b < 64; ++b)
                    if (i.ProcessorMask >> b & 1) { r.push_back(b); break; }
#endif
    return r;
}

void pin(int cpu) {
#if defined(_WIN32)
    if (cpu >= 0) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
}

}  // namespace

struct CpuPool::Impl {
    std::vector<std::thread> th;
    std::vector<Worker> w;
    std::unique_ptr<Slot[]> slot;
    std::unique_ptr<Act1[]> a1;
    const CpuJob* jobs = nullptr;
    int n = 0, T = 0, total = 0;
    static constexpr int kPfBytes = 65536, kPfChunks = (int) (kRec / kPfBytes);
    static_assert(kRec % kPfBytes == 0);
    int mode = 0;                                  // 0 = experts, 1 = prefetch, 2 = parallel reduce
    uint32_t moe_ep = 0;
    float* out_dst = nullptr;
    const uint8_t* const* pf = nullptr;
    const volatile uint32_t* pf_stop = nullptr;
    uint32_t pf_val = 0;
    alignas(64) std::atomic<uint64_t> head{0};    // epoch << 32 | next task
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> quit{false}, hot{false};
    std::mutex mu;
    std::condition_variable cv;
    uint32_t epoch = 0;

    // the jobs' quantized intermediate rows: at most kMaxT * kTopK per layer, wherever the jobs split them
    Act2* a2pool = new Act2[(size_t) kMaxT * kTopK];
    Impl() : slot(new Slot[kMaxJobs]), a1(new Act1[kMaxT]) {}

    /// tokens t0 .. t0 + NT - 1 of job j on row-group pair (g, g + 1): fused crelu2 + int8 quant directly into S.a2
    template <int NT, bool PF, bool CONTIG> void up_pair(const CpuJob& J, Slot& S, const Act1* la, int t0, int g) {
        const Act1* a[NT];
        if constexpr (!CONTIG) for (int t = 0; t < NT; ++t) a[t] = &a1[J.tok[t0 + t]];
        __m512 h0[NT];
        row_group<NT, kLat / 32, PF, false, CONTIG>(J.rec, J.rec + kW1Codes, la, a, g,
            [&](int t, __m512 y) { h0[t] = crelu2(y); });
        const int b = g >> 1;
        row_group<NT, kLat / 32, PF, false, CONTIG>(J.rec, J.rec + kW1Codes, la, a, g + 1,
            [&](int t, __m512 y) { quant_block_pos<kHid>(h0[t], crelu2(y), S.a2[t0 + t], b); });
    }
    template <bool PF> void up_pair_n(const CpuJob& J, Slot& S, const Act1* la, int t0, int nt, int g) {
        switch (nt) {
            case 1: up_pair<1, PF, true>(J, S, la, t0, g); break;
            case 2: up_pair<2, PF, true>(J, S, la, t0, g); break;
            case 3: up_pair<3, PF, true>(J, S, la, t0, g); break;
            case 4: up_pair<4, PF, true>(J, S, la, t0, g); break;
            case 5: up_pair<5, PF, true>(J, S, la, t0, g); break;
            case 6: up_pair<6, PF, true>(J, S, la, t0, g); break;
            case 7: up_pair<7, PF, true>(J, S, la, t0, g); break;
            default: up_pair<8, PF, true>(J, S, la, t0, g); break;
        }
    }
    void up(int j, int c) {
        const CpuJob& J = jobs[j];
        Slot& S = slot[j];
        if (J.nt <= 2) {
            for (int g = c * kC1; g < (c + 1) * kC1; g += 2) {
                if (J.nt == 1) up_pair<1, true, false>(J, S, nullptr, 0, g);
                else up_pair<2, true, false>(J, S, nullptr, 0, g);
            }
        } else {
            Act1 la[kJobT];
            for (int t = 0; t < J.nt; ++t) la[t] = a1[J.tok[t]];
            for (int g = c * kC1; g < (c + 1) * kC1; g += 2) {
                up_pair_n<true>(J, S, la, 0, std::min(8, J.nt), g);
                for (int t0 = 8; t0 < J.nt; t0 += 8)
                    up_pair_n<false>(J, S, la + t0, t0, std::min(8, J.nt - t0), g);
            }
        }
        if (S.left.fetch_sub(1, std::memory_order_acq_rel) == 1)
            S.ready.store(1, std::memory_order_release);
    }
    template <int NT, bool PF> void down_g(const CpuJob& J, Slot& S, int t0, int g, Worker& W) {
        const uint8_t* r = J.rec + kW1Codes + kW1Scales;
        row_group<NT, kHid / 32, PF, true, true>(r, r + kW1Codes, &S.a2[t0], (const Act2* const*) nullptr, g,
            [&](int t, __m512 y) {
                float* o = W.out[J.tok[t0 + t]] + 16 * g;
                _mm512_store_ps(o, _mm512_fmadd_ps(y, _mm512_set1_ps(J.w[t0 + t]), _mm512_load_ps(o)));
            });
    }
    template <bool PF> void down_g_n(const CpuJob& J, Slot& S, int t0, int nt, int g, Worker& W) {
        switch (nt) {
            case 1: down_g<1, PF>(J, S, t0, g, W); break;
            case 2: down_g<2, PF>(J, S, t0, g, W); break;
            case 3: down_g<3, PF>(J, S, t0, g, W); break;
            case 4: down_g<4, PF>(J, S, t0, g, W); break;
            case 5: down_g<5, PF>(J, S, t0, g, W); break;
            case 6: down_g<6, PF>(J, S, t0, g, W); break;
            case 7: down_g<7, PF>(J, S, t0, g, W); break;
            default: down_g<8, PF>(J, S, t0, g, W); break;
        }
    }
    void down(int j, int c, Worker& W) {
        const CpuJob& J = jobs[j];
        Slot& S = slot[j];
        if (W.zero_ep != moe_ep) { memset(W.out, 0, sizeof(float) * (size_t) T * kLat); W.zero_ep = moe_ep; }
        while (!S.ready.load(std::memory_order_acquire)) _mm_pause();
        // One row-group of w2 (32 KB) stays in Zen 5's 48 KB L1D across all 8-token batches
        for (int g = c * kC2; g < (c + 1) * kC2; ++g) {
            down_g_n<true>(J, S, 0, std::min(8, J.nt), g, W);
            for (int t0 = 8; t0 < J.nt; t0 += 8)
                down_g_n<false>(J, S, t0, std::min(8, J.nt - t0), g, W);
        }
    }
    void task(int i, Worker& W) {
        if (mode == 1) {
            if (*pf_stop == pf_val) return;
            const uint8_t* p = pf[i / kPfChunks] + (size_t) (i % kPfChunks) * kPfBytes;
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < kPfBytes; k += 256)
                acc = _mm512_or_si512(_mm512_or_si512(acc, _mm512_load_si512(p + k)),
                                      _mm512_or_si512(_mm512_or_si512(_mm512_load_si512(p + k + 64), _mm512_load_si512(p + k + 128)), _mm512_load_si512(p + k + 192)));
            W.sink = _mm512_reduce_or_epi32(acc);
            return;
        }
        if (mode == 2) {
            const int nw = (int) w.size();
            const int t0 = i * T / nw, t1 = (i + 1) * T / nw;
            for (int t = t0; t < t1; ++t)
                for (int c = 0; c < kLat; c += 16) {
                    __m512 s = _mm512_setzero_ps();
                    for (size_t k = 0; k < w.size(); ++k)
                        if (w[k].zero_ep == moe_ep) s = _mm512_add_ps(s, _mm512_load_ps(w[k].out[t] + c));
                    _mm512_storeu_ps(out_dst + (size_t) t * kLat + c, s);
                }
            return;
        }
        if (i < n * kT1) {
            up(i / kT1, i % kT1);
        } else {
            i -= n * kT1;
            down(i / kT2, i % kT2, W);
        }
    }
    /// Claims tasks of batch `ep` until there are none left.  A late worker's claim fails on the epoch.
    void drain(uint32_t ep, Worker& W) {
        for (;;) {
            uint64_t h = head.load(std::memory_order_acquire);
            if ((uint32_t) (h >> 32) != ep) return;
            const int i = (int) (uint32_t) h;
            if (i >= total) return;
            if (!head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel)) continue;
            task(i, W);
            done.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void worker(int id, int cpu) {
        pin(cpu);
        uint32_t seen = 0;
        for (;;) {
            const uint32_t e = (uint32_t) (head.load(std::memory_order_acquire) >> 32);
            if (e != seen) {
                seen = e;
                drain(e, w[(size_t) id]);
                continue;
            }
            if (quit.load(std::memory_order_relaxed)) return;
            if (hot.load(std::memory_order_relaxed)) { _mm_pause(); continue; }
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit.load() || hot.load() || (uint32_t) (head.load() >> 32) != seen; });
        }
    }
};

CpuPool::CpuPool(int threads) : p_(new Impl) {
    const std::vector<int> cores = physical_cores();
    if (threads <= 0) threads = cores.empty() ? (int) std::thread::hardware_concurrency() / 2 : (int) cores.size();
    p_->w.resize((size_t) threads);
    memset((void*) p_->w.data(), 0, sizeof(Worker) * p_->w.size());
    pin(cores.empty() ? -1 : cores[0]);
    for (int i = 1; i < threads; ++i) p_->th.emplace_back([this, i, c = i < (int) cores.size() ? cores[(size_t) i] : -1] { p_->worker(i, c); });
}
CpuPool::~CpuPool() {
    { std::lock_guard<std::mutex> lk(p_->mu); p_->quit = true; }
    p_->cv.notify_all();
    for (auto& t : p_->th) t.join();
}
int CpuPool::threads() const { return (int) p_->w.size(); }
void CpuPool::awake(bool on) {
    { std::lock_guard<std::mutex> lk(p_->mu); p_->hot = on; }
    if (on) p_->cv.notify_all();
}

void CpuPool::prefetch(const uint8_t* const* recs, int n, const volatile uint32_t* stop, uint32_t stop_val) {
    Impl& P = *p_;
    if (n <= 0) return;
    P.mode = 1; P.pf = recs; P.pf_stop = stop; P.pf_val = stop_val;
    P.total = n * Impl::kPfChunks;
    P.done.store(0, std::memory_order_relaxed);
    ++P.epoch;
    P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
    if (!P.hot.load(std::memory_order_relaxed)) { std::lock_guard<std::mutex> lk(P.mu); P.cv.notify_all(); }
    P.drain(P.epoch, P.w[0]);
    while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
    P.mode = 0;
}

void CpuPool::run(const float* x, int T, const CpuJob* jobs, int n, float* out) {
    Impl& P = *p_;
    if (n <= 0) { memset(out, 0, sizeof(float) * (size_t) T * kLat); return; }
    for (int t = 0; t < T; ++t) quant<kLat>(x + (size_t) t * kLat, P.a1[t]);
    for (int j = 0, off = 0; j < n; ++j) {
        P.slot[j].a2 = P.a2pool + off; off += jobs[j].nt;
        P.slot[j].left.store(kT1, std::memory_order_relaxed);
        P.slot[j].ready.store(0, std::memory_order_relaxed);
    }
    P.mode = 0;
    P.jobs = jobs; P.n = n; P.T = T; P.total = n * (kT1 + kT2);
    P.done.store(0, std::memory_order_relaxed);
    ++P.epoch;
    P.moe_ep = P.epoch;
    if (!P.hot.load(std::memory_order_relaxed)) {
        { std::lock_guard<std::mutex> lk(P.mu); P.head.store((uint64_t) P.epoch << 32, std::memory_order_release); }
        P.cv.notify_all();
    } else {
        P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
    }
    P.drain(P.epoch, P.w[0]);
    while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
    if (T >= 16 && P.w.size() > 1) {
        P.mode = 2; P.out_dst = out; P.total = (int) P.w.size();
        P.done.store(0, std::memory_order_relaxed);
        ++P.epoch;
        if (!P.hot.load(std::memory_order_relaxed)) {
            { std::lock_guard<std::mutex> lk(P.mu); P.head.store((uint64_t) P.epoch << 32, std::memory_order_release); }
            P.cv.notify_all();
        } else {
            P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
        }
        P.drain(P.epoch, P.w[0]);
        while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
        P.mode = 0;
    } else {
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < kLat; i += 16) {
                __m512 s = _mm512_setzero_ps();
                for (size_t k = 0; k < P.w.size(); ++k)
                    if (P.w[k].zero_ep == P.moe_ep) s = _mm512_add_ps(s, _mm512_load_ps(P.w[k].out[t] + i));
                _mm512_storeu_ps(out + (size_t) t * kLat + i, s);
            }
    }
}

}  // namespace nemochonk
