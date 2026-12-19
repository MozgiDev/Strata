// src/nemochonk/nc_cpu.hpp - NemoChonk's routed experts on the CPU (the ones that are not in VRAM).
//
// An expert is w2(clamped_relu2(w1 x)), w1 4096 x 768, w2 768 x 4096, both MXFP4.  The record layout is nc_pack.py's:
// 16 rows interleaved, so one zmm holds 8 columns of 16 rows and the dot products accumulate vertically.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace nemochonk {

constexpr int kLat = 768, kHid = 4096, kExperts = 512, kTopK = 10, kMaxT = 1024;
constexpr int kJobT = 64;  // tokens per host job (computed 4 at a time on the same rows): more tokens of the window get several jobs
constexpr int kMaxJobs = kExperts + kMaxT * kTopK / kJobT;   // per MoE layer: every expert, plus one more job per kJobT tokens
constexpr size_t kW1Codes = (size_t) kHid * kLat / 2, kW1Scales = (size_t) kHid * kLat / 32;
constexpr size_t kRec = 2 * (kW1Codes + kW1Scales);   // 3 342 336
static_assert(kRec == 3342336);

/// One expert and the tokens of the window routed to it.
struct CpuJob {
    const uint8_t* rec = nullptr;
    int nt = 0;
    int tok[kJobT] = {};
    float w[kJobT] = {};
};

class CpuPool {
public:
    /// `threads` workers including the caller; each pinned to its own physical core.
    explicit CpuPool(int threads);
    ~CpuPool();
    /// out[t][768] = sum over the jobs of w * expert(x[t]).  x: [T][768].
    void run(const float* x, int T, const CpuJob* jobs, int n, float* out);
    /// Reads n expert records so that they sit in the caches, all workers sharing the work; it stops early once
    /// *stop == stop_val.  For the experts of the next layer while the card is still busy.
    void prefetch(const uint8_t* const* recs, int n, const volatile uint32_t* stop, uint32_t stop_val);
    /// keeps the workers spinning (decode) or lets them sleep (idle)
    void awake(bool on);
    int threads() const;
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace nemochonk
