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

/// Rows [g0, g1) * 16 of a matrix with `cb` blocks of 32 columns, for NT activations; emit(t, g, zmm of 16 rows).
template <int NT, int CB, class A, class F>
inline void rows(const uint8_t* codes, const uint8_t* scales, const A* const* act, int g0, int g1, F&& emit) {
    const __m512i tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kTab));
    const __m512i lo4 = _mm512_set1_epi8(15);
    for (int g = g0; g < g1; ++g) {
        const uint8_t* c = codes + (size_t) g * CB * 256;
        const uint8_t* sc = scales + (size_t) g * CB * 16;
        __m512 y[NT];
        for (int t = 0; t < NT; ++t) y[t] = _mm512_setzero_ps();
        for (int b = 0; b < CB; ++b, c += 256, sc += 16) {
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_set1_epi32(-act[t]->c[b]);
            for (int k = 0; k < 4; ++k) {
                _mm_prefetch((const char*) c + NC_PF + 64 * k, _MM_HINT_T0);
                const __m512i z = _mm512_load_si512(c + 64 * k);
                const __m512i l = _mm512_shuffle_epi8(tab, _mm512_and_si512(z, lo4));
                const __m512i h = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(z, 4), lo4));
                for (int t = 0; t < NT; ++t) {
                    const int32_t* q = (const int32_t*) (act[t]->q + 32 * b + 8 * k);
                    acc[t] = _mm512_dpbusd_epi32(acc[t], l, _mm512_set1_epi32(q[0]));
                    acc[t] = _mm512_dpbusd_epi32(acc[t], h, _mm512_set1_epi32(q[1]));
                }
            }
            const __m512 s = _mm512_castsi512_ps(
                _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) sc)), 23));
            for (int t = 0; t < NT; ++t)
                y[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[t]), _mm512_mul_ps(s, _mm512_set1_ps(act[t]->s[b])), y[t]);
        }
        for (int t = 0; t < NT; ++t) emit(t, g, y[t]);
    }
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

struct alignas(64) Slot {                         // one job's intermediate state: its rows in the shared pools
    float (*h)[kHid] = nullptr;
    Act2* a2 = nullptr;
    std::atomic<int> left{0};                     // w1 tasks not finished
    std::atomic<int> ready{0};
};

struct alignas(64) Worker {
    alignas(64) float out[kMaxT][kLat];
    int sink;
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
    bool pf_mode = false;
    const uint8_t* const* pf = nullptr;
    const volatile uint32_t* pf_stop = nullptr;
    uint32_t pf_val = 0;
    alignas(64) std::atomic<uint64_t> head{0};    // epoch << 32 | next task
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> quit{false}, hot{false};
    std::mutex mu;
    std::condition_variable cv;
    uint32_t epoch = 0;

    // the jobs' rows: at most kMaxT * kTopK per layer, wherever the jobs split them
    float (*hpool)[kHid] = (float (*)[kHid]) _aligned_malloc(sizeof(float) * kHid * (size_t) kMaxT * kTopK, 64);
    Act2* a2pool = new Act2[(size_t) kMaxT * kTopK];
    Impl() : slot(new Slot[kMaxJobs]), a1(new Act1[kMaxT]) {}

    /// tokens t0 .. t0 + NT - 1 of job j on the rows of task c (the rows stay in the caches from one group of tokens to the next)
    template <int NT> void up_n(const CpuJob& J, Slot& S, int t0, int c) {
        const Act1* a[NT];
        for (int t = 0; t < NT; ++t) a[t] = &a1[J.tok[t0 + t]];
        rows<NT, kLat / 32>(J.rec, J.rec + kW1Codes, a, c * kC1, (c + 1) * kC1,
                            [&](int t, int g, __m512 y) { _mm512_store_ps(S.h[t0 + t] + 16 * g, crelu2(y)); });
    }
    void up(int j, int c) {
        const CpuJob& J = jobs[j];
        Slot& S = slot[j];
        for (int t0 = 0; t0 < J.nt; t0 += 4)
            switch (std::min(4, J.nt - t0)) { case 1: up_n<1>(J, S, t0, c); break; case 2: up_n<2>(J, S, t0, c); break;
                                              case 3: up_n<3>(J, S, t0, c); break; default: up_n<4>(J, S, t0, c); }
        if (S.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int t = 0; t < J.nt; ++t) quant<kHid>(S.h[t], S.a2[t]);
            S.ready.store(1, std::memory_order_release);
        }
    }
    template <int NT> void down_n(const CpuJob& J, Slot& S, int t0, int c, Worker& W) {
        const Act2* a[NT];
        __m512 wt[NT];
        for (int t = 0; t < NT; ++t) a[t] = &S.a2[t0 + t], wt[t] = _mm512_set1_ps(J.w[t0 + t]);
        const uint8_t* r = J.rec + kW1Codes + kW1Scales;
        rows<NT, kHid / 32>(r, r + kW1Codes, a, c * kC2, (c + 1) * kC2, [&](int t, int g, __m512 y) {
            float* o = W.out[J.tok[t0 + t]] + 16 * g;
            _mm512_store_ps(o, _mm512_fmadd_ps(y, wt[t], _mm512_load_ps(o)));
        });
    }
    void down(int j, int c, Worker& W) {
        const CpuJob& J = jobs[j];
        Slot& S = slot[j];
        while (!S.ready.load(std::memory_order_acquire)) _mm_pause();
        for (int t0 = 0; t0 < J.nt; t0 += 4)
            switch (std::min(4, J.nt - t0)) { case 1: down_n<1>(J, S, t0, c, W); break; case 2: down_n<2>(J, S, t0, c, W); break;
                                              case 3: down_n<3>(J, S, t0, c, W); break; default: down_n<4>(J, S, t0, c, W); }
    }
    void task(int i, Worker& W) {
        if (pf_mode) {
            if (*pf_stop == pf_val) return;
            const uint8_t* p = pf[i / kPfChunks] + (size_t) (i % kPfChunks) * kPfBytes;
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < kPfBytes; k += 256)
                acc = _mm512_or_si512(_mm512_or_si512(acc, _mm512_load_si512(p + k)),
                                      _mm512_or_si512(_mm512_or_si512(_mm512_load_si512(p + k + 64), _mm512_load_si512(p + k + 128)), _mm512_load_si512(p + k + 192)));
            W.sink = _mm512_reduce_or_epi32(acc);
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
    P.pf_mode = true; P.pf = recs; P.pf_stop = stop; P.pf_val = stop_val;
    P.total = n * Impl::kPfChunks;
    P.done.store(0, std::memory_order_relaxed);
    ++P.epoch;
    P.head.store((uint64_t) P.epoch << 32, std::memory_order_release);
    if (!P.hot.load(std::memory_order_relaxed)) { std::lock_guard<std::mutex> lk(P.mu); P.cv.notify_all(); }
    P.drain(P.epoch, P.w[0]);
    while (P.done.load(std::memory_order_acquire) != P.total) _mm_pause();
    P.pf_mode = false;
}

void CpuPool::run(const float* x, int T, const CpuJob* jobs, int n, float* out) {
    Impl& P = *p_;
    if (n <= 0) { memset(out, 0, sizeof(float) * (size_t) T * kLat); return; }
    for (int t = 0; t < T; ++t) quant<kLat>(x + (size_t) t * kLat, P.a1[t]);
    for (auto& w : P.w) memset(w.out, 0, sizeof(float) * (size_t) T * kLat);
    for (int j = 0, off = 0; j < n; ++j) {
        P.slot[j].h = P.hpool + off; P.slot[j].a2 = P.a2pool + off; off += jobs[j].nt;
        P.slot[j].left.store(kT1, std::memory_order_relaxed);
        P.slot[j].ready.store(0, std::memory_order_relaxed);
    }
    P.jobs = jobs; P.n = n; P.T = T; P.total = n * (kT1 + kT2);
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
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < kLat; i += 16) {
            __m512 s = _mm512_load_ps(P.w[0].out[t] + i);
            for (size_t k = 1; k < P.w.size(); ++k) s = _mm512_add_ps(s, _mm512_load_ps(P.w[k].out[t] + i));
            _mm512_storeu_ps(out + (size_t) t * kLat + i, s);
        }
}

}  // namespace nemochonk
