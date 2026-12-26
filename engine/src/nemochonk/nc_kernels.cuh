// src/nemochonk/nc_kernels.cuh - the trunk's kernels other than the dense products (nc_gemv.cuh).
#pragma once
#include "nc_cpu.hpp"
#include "nc_gemv.cuh"

namespace nemochonk {
constexpr int kDim = 3072, kHeads = 24, kKd = 128, kVd = 64, kHh = 3;
constexpr int kRaw = 18528, kRawGate = 16896, kRawA = 18432, kRawB = 18456;   // q | k | v | gate | alpha | beta
constexpr int kQkv = 712;                       // per head: q 128 | k 3x128 | v 3x64 | decay | beta x3 | pad
constexpr int kRing = 32;                       // positions kept for the conv's history and the commit (safe for T=16 LOOK rejects)
constexpr int kMqaRows = 4096 + 256 + 256 + 128 + 32;   // q | k | v | indexer k | indexer weights (4, padded)
constexpr int kEnt = kTopK * kMaxT;
constexpr float kEps = 1e-5f;

/// The step's variables, read by the kernels: the launches themselves are recorded once in a CUDA graph.
struct Ctl {
    int pos, spos;      // first position of the window; first position not yet in the recurrent states
    uint32_t seq;
    float lthr;         // sampling: a candidate's logit is at least the best one's + lthr (temperature * ln min_p)
    int commit;         // the window's tokens are final (a prompt): the GDP states are stored after its last token
};
constexpr int kHeadRows = 16;   // rows with logits (a larger window gets the head on its last row only)

/// What a MoE layer tells the host (mapped memory, written by the GPU), and the host's answer.
struct HostOut {
    Act1 a1[kMaxT];
    float w[kMaxT][kTopK];
    int32_t id[kMaxT][kTopK];      // expert, or -1 - expert when it is in VRAM
    volatile uint32_t seq[kMaxT];
    volatile unsigned long long t_route;   // %globaltimer when the router signalled (row 0)
    uint32_t pad[10];
};
/// The card's guess at the next MoE layer's experts (its router applied to this layer's routing stream), ranked.
constexpr int kPred = 16;
struct HostPred {
    int32_t id[kMaxT][kPred];
    volatile uint32_t seq;
    uint32_t pad[15];
};
struct HostIn {
    float y[kMaxT][kLat];
    volatile uint32_t seq;
    uint32_t pad0;
    volatile unsigned long long t_fin0, t_fin1;   // %globaltimer: k_moe_fin starts waiting, sees the host
    uint32_t pad[10];
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

struct Wr {                        // a residual write followed by one or two reads
    float r[3], w[3], a1[3], a2[3];
    const float *n1, *n2;          // norm weights; n2 == nullptr: one read
};
/// R = r R + w (u + u2); out1 = rms(a1 . R) n1; out2 = rms(a2 . R) n2.  r[0] < 0: R = u for every stream.
__global__ void k_wr(float* __restrict__ R, const float* __restrict__ u, const float* __restrict__ u2, int ldu, Wr c,
                     float* __restrict__ o1, float* __restrict__ o2) {
    __shared__ float2 s[8];
    const int t = blockIdx.x, id = threadIdx.x;
    float v1[kDim / 256], v2[kDim / 256], s1 = 0.f, s2 = 0.f;
    float* Rt = R + (size_t) t * 3 * kDim;
#pragma unroll
    for (int j = 0; j < kDim / 256; ++j) {
        const int i = j * 256 + id;
        float q = 0.f;
        if (u) q = u[t * ldu + i];
        if (u2) q += u2[t * ldu + i];
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float z = q;
            if (c.r[0] >= 0.f) {
                z = Rt[k * kDim + i];
                if (u) z = c.r[k] * z + c.w[k] * q;
            }
            if (u) Rt[k * kDim + i] = z;
            a += c.a1[k] * z;
            b += c.a2[k] * z;
        }
        v1[j] = a; v2[j] = b;
        s1 += a * a; s2 += b * b;
    }
    s1 = warp_sum(s1);
    if (c.n2) s2 = warp_sum(s2);
    if ((id & 31) == 0) s[id >> 5] = make_float2(s1, s2);
    __syncthreads();
    s1 = s2 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s1 += s[k].x, s2 += s[k].y;
    s1 = rsqrtf(s1 / kDim + kEps);
    s2 = rsqrtf(s2 / kDim + kEps);
#pragma unroll
    for (int j = 0; j < kDim / 256; ++j) {
        const int i = j * 256 + id;
        o1[t * kDim + i] = v1[j] * s1 * c.n1[i];
        if (c.n2) o2[t * kDim + i] = v2[j] * s2 * c.n2[i];
    }
}
template <int NT>
__global__ void __launch_bounds__(NT) k_wrT(float* __restrict__ R, const float* __restrict__ u, const float* __restrict__ u2, int ldu, Wr c,
                     float* __restrict__ o1, float* __restrict__ o2) {
    static_assert(NT == 768 && kDim == 768 * 4);
    __shared__ float2 s[24];
    const int t = blockIdx.x, id = threadIdx.x;
    float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
    if (u) q = ((const float4*) (u + (size_t) t * ldu))[id];
    if (u2) {
        const float4 q2 = ((const float4*) (u2 + (size_t) t * ldu))[id];
        q.x += q2.x; q.y += q2.y; q.z += q2.z; q.w += q2.w;
    }
    float4* Rt = (float4*) (R + (size_t) t * 3 * kDim);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float4 z = q;
        if (c.r[0] >= 0.f) {
            z = Rt[k * 768 + id];
            if (u) {
                const float rk = c.r[k], wk = c.w[k];
                z.x = fmaf(rk, z.x, wk * q.x); z.y = fmaf(rk, z.y, wk * q.y);
                z.z = fmaf(rk, z.z, wk * q.z); z.w = fmaf(rk, z.w, wk * q.w);
            }
        }
        if (u) Rt[k * 768 + id] = z;
        const float a1k = c.a1[k], a2k = c.a2[k];
        a.x = fmaf(a1k, z.x, a.x); a.y = fmaf(a1k, z.y, a.y); a.z = fmaf(a1k, z.z, a.z); a.w = fmaf(a1k, z.w, a.w);
        if (c.n2) { b.x = fmaf(a2k, z.x, b.x); b.y = fmaf(a2k, z.y, b.y); b.z = fmaf(a2k, z.z, b.z); b.w = fmaf(a2k, z.w, b.w); }
    }
    float s1 = warp_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w);
    float s2 = c.n2 ? warp_sum(b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w) : 0.f;
    if ((id & 31) == 0) s[id >> 5] = make_float2(s1, s2);
    __syncthreads();
    if (id < 32) {
        const float2 v = id < 24 ? s[id] : make_float2(0.f, 0.f);
        const float r1 = rsqrtf(warp_sum(v.x) / kDim + kEps);
        const float r2 = c.n2 ? rsqrtf(warp_sum(v.y) / kDim + kEps) : 0.f;
        if (id == 0) s[0] = make_float2(r1, r2);
    }
    __syncthreads();
    const float2 rs = s[0];
    const float4 n1 = ((const float4*) c.n1)[id];
    ((float4*) (o1 + (size_t) t * kDim))[id] = make_float4(a.x * rs.x * n1.x, a.y * rs.x * n1.y, a.z * rs.x * n1.z, a.w * rs.x * n1.w);
    if (c.n2) {
        const float4 n2 = ((const float4*) c.n2)[id];
        ((float4*) (o2 + (size_t) t * kDim))[id] = make_float4(b.x * rs.y * n2.x, b.y * rs.y * n2.y, b.z * rs.y * n2.z, b.w * rs.y * n2.w);
    }
}
/// o = rms(x) n, over D columns; D % 256 == 0
__global__ void k_rms(const float* __restrict__ x, int ldx, const float* __restrict__ n, int D, float* __restrict__ o, int ldo) {
    __shared__ float s[8];
    const int t = blockIdx.x, id = threadIdx.x;
    float a = 0.f;
    for (int i = id; i < D; i += 256) { const float v = x[t * ldx + i]; a += v * v; }
    a = warp_sum(a);
    if ((id & 31) == 0) s[id >> 5] = a;
    __syncthreads();
    a = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) a += s[k];
    a = rsqrtf(a / D + kEps);
    for (int i = id; i < D; i += 256) o[t * ldo + i] = x[t * ldx + i] * a * n[i];
}

// ---- Gated DeltaProduct ------------------------------------------------------------------------------------------
/// After the scan: the window's last (up to 16) raw and qkv rows go to the rings, for the next windows' conv history and
/// for re-scanning positions that were not committed.  Grid: rows x 36 blocks (19 x 1024 raw, 17 x 1024 qkv columns).
constexpr int kQkvRow = kHeads * kQkv;   // 17088
__global__ void k_ring2(const float* __restrict__ lin, const float* __restrict__ qlin, const Ctl* C, int r0,
                        float* __restrict__ ring, float* __restrict__ qring) {
    const int t = r0 + blockIdx.x / 36, b = blockIdx.x % 36, p = (C->pos + t) & (kRing - 1);
    if (b < 19) {
        float* r = ring + (size_t) p * kRaw;
        for (int i = b * 1024 + threadIdx.x; i < min(kRaw, (b + 1) * 1024); i += 256) r[i] = lin[(size_t) t * kRaw + i];
    } else {
        float* r = qring + (size_t) p * kQkvRow;
        for (int i = (b - 19) * 1024 + threadIdx.x; i < min(kQkvRow, (b - 18) * 1024); i += 256) r[i] = qlin[(size_t) t * kQkvRow + i];
    }
}
/// The causal convolutions, SiLU, the L2 norms of q and k, the decay and the betas of one (token, head).
/// When RING_OUT is true (decode T <= 8), writes directly to l.qkv ring and updates l.raw ring (eliminates k_ring2!).
template <bool RING_OUT = false>
__global__ void k_conv(float* __restrict__ raw, const float* __restrict__ lin, const float4* __restrict__ cw, const float* __restrict__ Alog,
                       const float* __restrict__ dtb, const Ctl* C, float* __restrict__ qout) {
    const int pos = C->pos;
    __shared__ float s[4][4];
    const int h = blockIdx.x % kHeads, t = blockIdx.x / kHeads, p = pos + t, i = threadIdx.x;
    const float* r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = p - 3 + j;   // the window's rows from the linear buffer, the history from the ring
        r[j] = q >= pos ? lin + (size_t) (q - pos) * kRaw : raw + (size_t) (q & (kRing - 1)) * kRaw;
    }
    const int rp = p & (kRing - 1);
    float* o = qout + (size_t) (RING_OUT ? rp : t) * kQkvRow + h * kQkv;
    float* rw = RING_OUT ? raw + (size_t) rp * kRaw : nullptr;
    const auto cv = [&](int c) {
        const float4 w = cw[c];
        const float x3 = r[3][c];
        if constexpr (RING_OUT) rw[c] = x3;
        return silu(r[0][c] * w.x + r[1][c] * w.y + r[2][c] * w.z + x3 * w.w);
    };
    float v[4], n[4];
    v[0] = cv(h * kKd + i);
#pragma unroll
    for (int j = 0; j < 3; ++j) v[1 + j] = cv(3072 + h * 384 + j * 128 + i);
#pragma unroll
    for (int j = 0; j < 4; ++j) n[j] = warp_sum(v[j] * v[j]);
    if ((i & 31) == 0)
#pragma unroll
        for (int j = 0; j < 4; ++j) s[i >> 5][j] = n[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j * 128 + i] = v[j] * rsqrtf(s[0][j] + s[1][j] + s[2][j] + s[3][j] + 1e-6f);
    if (i < kVd)
#pragma unroll
        for (int j = 0; j < 3; ++j) o[512 + j * 64 + i] = cv(12288 + h * 192 + j * 64 + i);
    if (i == 64) {
        const float a = r[3][kRawA + h] + dtb[h];
        const float sp = a > 20.f ? a : log1pf(expf(a));
        o[704] = expf(-expf(Alog[h]) * sp);
    }
    if (i >= 65 && i < 68) o[640 + i] = 1.f / (1.f + expf(-r[3][kRawB + h * 3 + i - 65]));
}
/// pred[8] = S_warp k, the state's 8 rows of this warp spread over its lanes (4 consecutive columns as float4 each)
__device__ __forceinline__ void st_mul(const float4 (&S)[8], float4 k, float (&p)[8]) {
#pragma unroll
    for (int a = 0; a < 8; ++a) p[a] = fmaf(S[a].x, k.x, fmaf(S[a].y, k.y, fmaf(S[a].z, k.z, S[a].w * k.w)));
#pragma unroll
    for (int a = 0; a < 8; ++a) p[a] = warp_sum(p[a]);
}
/// Advances one head's state over the committed positions [spos, pos), stores it, then runs the window's T tokens
/// without storing them: a rejected draft leaves no trace.  y = the gated, normed output.
__global__ void k_scan(float* __restrict__ St, const float* __restrict__ qkv, const float* __restrict__ qlin, const float* __restrict__ lin,
                       const float* __restrict__ onorm, const Ctl* C, int T, float* __restrict__ y) {
    const int spos = C->spos, pos = C->pos;
    __shared__ float o[kVd];
    const int h = blockIdx.x, id = threadIdx.x, w = id >> 5, l = id & 31;
    float4* Sh = (float4*) (St + (size_t) h * kVd * kKd);
    float4 S[8];
    float p[8];
#pragma unroll
    for (int a = 0; a < 8; ++a) S[a] = Sh[(w * 8 + a) * 32 + l];
    const int end = pos + T;
    for (int q = spos; q < end; ++q) {
        const float* e = (qlin && q >= pos ? qlin + (size_t) (q - pos) * kQkvRow : qkv + (size_t) (q & (kRing - 1)) * kQkvRow) + h * kQkv;
        const float dec = e[704];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float be = e[705 + j];
            const float4 k = ((const float4*) (e + 128 + j * 128))[l];
            if (j == 0)
#pragma unroll
                for (int a = 0; a < 8; ++a) { S[a].x *= dec; S[a].y *= dec; S[a].z *= dec; S[a].w *= dec; }
            st_mul(S, k, p);
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const float d = (e[512 + j * 64 + w * 8 + a] - p[a]) * be;
                S[a].x = fmaf(d, k.x, S[a].x); S[a].y = fmaf(d, k.y, S[a].y);
                S[a].z = fmaf(d, k.z, S[a].z); S[a].w = fmaf(d, k.w, S[a].w);
            }
        }
        if (q == pos - 1 || (q == end - 1 && C->commit))
#pragma unroll
            for (int a = 0; a < 8; ++a) Sh[(w * 8 + a) * 32 + l] = S[a];
        if (q < pos) continue;
        const float4 k = ((const float4*) e)[l];
        st_mul(S, k, p);
        if (l < 8) {
            const float g = lin[(size_t) (q - pos) * kRaw + kRawGate + h * kVd + w * 8 + l];
            o[w * 8 + l] = p[l] * 0.08838834764831845f * silu(g);
        }
        __syncthreads();
        float m2 = id < 64 ? o[id] * o[id] : 0.f;
        m2 = warp_sum(m2);
        __shared__ float m[2];
        if (id < 64 && l == 0) m[w] = m2;
        __syncthreads();
        if (id < 64) y[(q - pos) * 1536 + h * kVd + id] = o[id] * rsqrtf((m[0] + m[1]) / kVd + kEps) * onorm[h * kVd + id];
        __syncthreads();
    }
}

/// Version 2 (NC_SCAN2): each row of a head's state follows its own delta rule, so one warp takes RPW rows (32 threads)
/// with vectorized float4 state, key & meta loads and interleaved warp_sum reductions (no barrier per token).
template <int RPW>
__global__ void __launch_bounds__(32) k_scan2(float* __restrict__ St, const float* __restrict__ qkv, const float* __restrict__ qlin,
                                              const float* __restrict__ lin, const Ctl* C, int T, float* __restrict__ y) {
    constexpr int NW = kVd / RPW;
    const int spos = C->spos, pos = C->pos;
    const int h = blockIdx.x / NW, r0 = (blockIdx.x % NW) * RPW, l = threadIdx.x;
    float4* Sh = (float4*) (St + (size_t) h * kVd * kKd);
    float4 S[RPW];
    float p[RPW];
#pragma unroll
    for (int a = 0; a < RPW; ++a) S[a] = Sh[(r0 + a) * 32 + l];
    const int end = pos + T;
    for (int q = spos; q < end; ++q) {
        const float* e = (qlin && q >= pos ? qlin + (size_t) (q - pos) * kQkvRow : qkv + (size_t) (q & (kRing - 1)) * kQkvRow) + h * kQkv;
        const float4 meta = __ldg((const float4*) (e + 704));
        const float bes[3] = {meta.y, meta.z, meta.w};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float be = bes[j];
            const float4 k = __ldg((const float4*) (e + 128 + j * 128) + l);
            if (j == 0)
#pragma unroll
                for (int a = 0; a < RPW; ++a) { S[a].x *= meta.x; S[a].y *= meta.x; S[a].z *= meta.x; S[a].w *= meta.x; }
#pragma unroll
            for (int a = 0; a < RPW; ++a) p[a] = fmaf(S[a].x, k.x, S[a].y * k.y) + fmaf(S[a].z, k.z, S[a].w * k.w);
#pragma unroll
            for (int d = 16; d; d >>= 1)
#pragma unroll
                for (int a = 0; a < RPW; ++a) p[a] += __shfl_xor_sync(0xffffffffu, p[a], d);
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                const float d = (__ldg(e + 512 + j * 64 + r0 + a) - p[a]) * be;
                S[a].x = fmaf(d, k.x, S[a].x); S[a].y = fmaf(d, k.y, S[a].y);
                S[a].z = fmaf(d, k.z, S[a].z); S[a].w = fmaf(d, k.w, S[a].w);
            }
        }
        if (q == pos - 1 || (q == end - 1 && C->commit))
#pragma unroll
            for (int a = 0; a < RPW; ++a) Sh[(r0 + a) * 32 + l] = S[a];
        if (q < pos) continue;
        const float4 k = __ldg((const float4*) e + l);
#pragma unroll
        for (int a = 0; a < RPW; ++a) p[a] = fmaf(S[a].x, k.x, S[a].y * k.y) + fmaf(S[a].z, k.z, S[a].w * k.w);
#pragma unroll
        for (int d = 16; d; d >>= 1)
#pragma unroll
            for (int a = 0; a < RPW; ++a) p[a] += __shfl_xor_sync(0xffffffffu, p[a], d);
        if (l < RPW) {
            float pv = p[0];
#pragma unroll
            for (int a = 1; a < RPW; ++a) if (l == a) pv = p[a];
            const float g = lin[(size_t) (q - pos) * kRaw + kRawGate + h * kVd + r0 + l];
            y[(size_t) (q - pos) * 1536 + h * kVd + r0 + l] = pv * 0.08838834764831845f * silu(g);
        }
    }
}
/// The RMS norm of each head's 64 outputs (k_scan2), in place.  One block of 64 threads per token and head.
__global__ void k_scan_norm(float* __restrict__ y, const float* __restrict__ onorm) {
    const int t = blockIdx.x / kHeads, h = blockIdx.x % kHeads, id = threadIdx.x;
    float* o = y + (size_t) t * 1536 + h * kVd;
    const float v = o[id];
    __shared__ float m[2];
    const float s = warp_sum(v * v);
    if ((id & 31) == 0) m[id >> 5] = s;
    __syncthreads();
    o[id] = v * rsqrtf((m[0] + m[1]) / kVd + kEps) * onorm[h * kVd + id];
}

// ---- multi-query attention without positions ---------------------------------------------------------------------
/// The keys of every MQA layer share one array, position-major: K (256 halves), V (256) and IK (128) of a layer are
/// 640 halves at the layer's offset, and position p is c_kvs halves after position p - 1 (negative when the array grows
/// down from the top of the expert pool, NC_KV_ELASTIC).
__constant__ long long c_kvs;
/// NC_KV8: the keys in 8 bits, 656 bytes per layer and position: K int8[256], V int8[256], IK int8[128], then one float
/// scale each (absmax / 127 of the row) at bytes 640, 644, 648.  c_kvs then counts bytes.  l.V = l.K + 256 bytes,
/// l.IK = l.K + 512 bytes, so the scales are at V + 388 and IK + 136.
__constant__ int c_kv8;
constexpr int kKv8Row = 656, kKsOff = 640, kVsOff = 388, kIsOff = 136;
/// Two dims (cw: dims 2 cw, 2 cw + 1) of the row of B (K or V) at position `row`, as a half2 word.
__device__ __forceinline__ uint32_t kv_word(const __half* B, long long row, int cw, int soff) {
    if (!c_kv8) return ((const uint32_t*) (B + row * c_kvs))[cw];
    const int8_t* p = (const int8_t*) B + row * c_kvs;
    const float sc = __ldg((const float*) (p + soff));
    const char2 c = ((const char2*) p)[cw];
    __half2 h = __floats2half2_rn((float) c.x * sc, (float) c.y * sc);
    return *(uint32_t*) &h;
}
/// 8 dims (from d) of the indexer key at position n, as floats.
__device__ __forceinline__ void ik_dims8(const __half* IK, long long n, int d, float* f) {
    if (c_kv8) {
        const int8_t* p = (const int8_t*) IK + n * c_kvs;
        const uint2 u = __ldg((const uint2*) (p + d));
        const float sc = __ldg((const float*) (p + kIsOff));
        const int8_t* b = (const int8_t*) &u;
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = (float) b[j] * sc;
    } else {
        const uint4 v = __ldg((const uint4*) (IK + n * c_kvs + d));
        const __half2* h = (const __half2*) &v;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 t = __half22float2(h[j]); f[2 * j] = t.x; f[2 * j + 1] = t.y; }
    }
}
constexpr int kMaxBatch = 8;
struct BatchGdpPtrs { float *S[kMaxBatch], *R[kMaxBatch], *Q[kMaxBatch]; };
struct BatchKvPtrs  { uint8_t* base[kMaxBatch]; uint8_t* sh_base[kMaxBatch]; int sh_len[kMaxBatch]; };
struct BatchPtrs    { BatchGdpPtrs gdp[32]; BatchKvPtrs kv[16]; };
/// Parallel batched k_conv for B concurrent decode slots (1 token each, RING_OUT=true): grid = B * kHeads.
__global__ void k_conv_b(const BatchPtrs* __restrict__ BP, int gi, const float* __restrict__ lin_all, const float4* __restrict__ cw, const float* __restrict__ Alog,
                         const float* __restrict__ dtb, const Ctl* C_b) {
    const int b = blockIdx.x / kHeads, h = blockIdx.x % kHeads, i = threadIdx.x;
    const int pos = C_b[b].pos, rp = pos & (kRing - 1);
    const BatchGdpPtrs& bp = BP->gdp[gi];
    float* __restrict__ raw = bp.R[b];
    const float* __restrict__ lin = lin_all + (size_t) b * kRaw;
    __shared__ float s[4][4];
    const float* r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = pos - 3 + j;
        r[j] = q >= pos ? lin : raw + (size_t) (q & (kRing - 1)) * kRaw;
    }
    float* o = bp.Q[b] + (size_t) rp * kQkvRow + h * kQkv;
    float* rw = raw + (size_t) rp * kRaw;
    const auto cv = [&](int c) {
        const float4 w = cw[c];
        const float x3 = r[3][c];
        rw[c] = x3;
        return silu(r[0][c] * w.x + r[1][c] * w.y + r[2][c] * w.z + x3 * w.w);
    };
    float v[4], n[4];
    v[0] = cv(h * kKd + i);
#pragma unroll
    for (int j = 0; j < 3; ++j) v[1 + j] = cv(3072 + h * 384 + j * 128 + i);
#pragma unroll
    for (int j = 0; j < 4; ++j) n[j] = warp_sum(v[j] * v[j]);
    if ((i & 31) == 0)
#pragma unroll
        for (int j = 0; j < 4; ++j) s[i >> 5][j] = n[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j * 128 + i] = v[j] * rsqrtf(s[0][j] + s[1][j] + s[2][j] + s[3][j] + 1e-6f);
    if (i < kVd)
#pragma unroll
        for (int j = 0; j < 3; ++j) o[512 + j * 64 + i] = cv(12288 + h * 192 + j * 64 + i);
    if (i == 64) {
        const float a = r[3][kRawA + h] + dtb[h];
        const float sp = a > 20.f ? a : log1pf(expf(a));
        o[704] = expf(-expf(Alog[h]) * sp);
    }
    if (i >= 65 && i < 68) o[640 + i] = 1.f / (1.f + expf(-r[3][kRawB + h * 3 + i - 65]));
}
/// Parallel batched k_scan2 (warp-per-RPW-rows, zero barriers, __ldg): grid = B * kHeads * (kVd / RPW), 32 threads.
template <int RPW>
__global__ void __launch_bounds__(32) k_scan2_b(const BatchPtrs* __restrict__ BP, int gi, const float* __restrict__ lin_all,
                                                const Ctl* C_b, float* __restrict__ y_all) {
    constexpr int NW = kVd / RPW;
    const int b = blockIdx.x / (kHeads * NW), rem = blockIdx.x % (kHeads * NW);
    const int h = rem / NW, r0 = (rem % NW) * RPW, l = threadIdx.x;
    const int spos = C_b[b].spos, pos = C_b[b].pos;
    const BatchGdpPtrs& bp = BP->gdp[gi];
    float4* Sh = (float4*) (bp.S[b] + (size_t) h * kVd * kKd);
    const float* __restrict__ qkv = bp.Q[b];
    const float* __restrict__ lin = lin_all + (size_t) b * kRaw;
    float* __restrict__ y = y_all + (size_t) b * 1536;
    float4 S[RPW];
    float p[RPW];
#pragma unroll
    for (int a = 0; a < RPW; ++a) S[a] = Sh[(r0 + a) * 32 + l];
    const int end = pos + 1;
    for (int q = spos; q < end; ++q) {
        const float* e = qkv + (size_t) (q & (kRing - 1)) * kQkvRow + h * kQkv;
        const float4 meta = __ldg((const float4*) (e + 704));
        const float bes[3] = {meta.y, meta.z, meta.w};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float be = bes[j];
            const float4 k = __ldg((const float4*) (e + 128 + j * 128) + l);
            if (j == 0)
#pragma unroll
                for (int a = 0; a < RPW; ++a) { S[a].x *= meta.x; S[a].y *= meta.x; S[a].z *= meta.x; S[a].w *= meta.x; }
#pragma unroll
            for (int a = 0; a < RPW; ++a) p[a] = fmaf(S[a].x, k.x, S[a].y * k.y) + fmaf(S[a].z, k.z, S[a].w * k.w);
#pragma unroll
            for (int d = 16; d; d >>= 1)
#pragma unroll
                for (int a = 0; a < RPW; ++a) p[a] += __shfl_xor_sync(0xffffffffu, p[a], d);
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                const float d = (__ldg(e + 512 + j * 64 + r0 + a) - p[a]) * be;
                S[a].x = fmaf(d, k.x, S[a].x); S[a].y = fmaf(d, k.y, S[a].y);
                S[a].z = fmaf(d, k.z, S[a].z); S[a].w = fmaf(d, k.w, S[a].w);
            }
        }
        if (q == pos - 1 || q == end - 1)
#pragma unroll
            for (int a = 0; a < RPW; ++a) Sh[(r0 + a) * 32 + l] = S[a];
        if (q < pos) continue;
        const float4 k = __ldg((const float4*) e + l);
#pragma unroll
        for (int a = 0; a < RPW; ++a) p[a] = fmaf(S[a].x, k.x, S[a].y * k.y) + fmaf(S[a].z, k.z, S[a].w * k.w);
#pragma unroll
        for (int d = 16; d; d >>= 1)
#pragma unroll
            for (int a = 0; a < RPW; ++a) p[a] += __shfl_xor_sync(0xffffffffu, p[a], d);
        if (l < RPW) {
            float pv = p[0];
#pragma unroll
            for (int a = 1; a < RPW; ++a) if (l == a) pv = p[a];
            const float g = lin[kRawGate + h * kVd + r0 + l];
            y[h * kVd + r0 + l] = pv * 0.08838834764831845f * silu(g);
        }
    }
}
/// Parallel batched k_scan for B concurrent decode slots (1 token each, committed): grid = B * kHeads.
__global__ void k_scan_b(const BatchPtrs* __restrict__ BP, int gi, const float* __restrict__ lin_all, const float* __restrict__ onorm, const Ctl* C_b, float* __restrict__ y_all) {
    const int b = blockIdx.x / kHeads, h = blockIdx.x % kHeads, id = threadIdx.x, w = id >> 5, l = id & 31;
    const int spos = C_b[b].spos, pos = C_b[b].pos;
    const BatchGdpPtrs& bp = BP->gdp[gi];
    __shared__ float o[kVd];
    float4* Sh = (float4*) (bp.S[b] + (size_t) h * kVd * kKd);
    const float* __restrict__ qkv = bp.Q[b];
    const float* __restrict__ lin = lin_all + (size_t) b * kRaw;
    float* __restrict__ y = y_all + (size_t) b * 1536;
    float4 S[8];
    float p[8];
#pragma unroll
    for (int a = 0; a < 8; ++a) S[a] = Sh[(w * 8 + a) * 32 + l];
    const int end = pos + 1;
    for (int q = spos; q < end; ++q) {
        const float* e = qkv + (size_t) (q & (kRing - 1)) * kQkvRow + h * kQkv;
        const float dec = e[704];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float be = e[705 + j];
            const float4 k = ((const float4*) (e + 128 + j * 128))[l];
            if (j == 0)
#pragma unroll
                for (int a = 0; a < 8; ++a) { S[a].x *= dec; S[a].y *= dec; S[a].z *= dec; S[a].w *= dec; }
            st_mul(S, k, p);
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const float d = (e[512 + j * 64 + w * 8 + a] - p[a]) * be;
                S[a].x = fmaf(d, k.x, S[a].x); S[a].y = fmaf(d, k.y, S[a].y);
                S[a].z = fmaf(d, k.z, S[a].z); S[a].w = fmaf(d, k.w, S[a].w);
            }
        }
        if (q == pos - 1 || q == end - 1)
#pragma unroll
            for (int a = 0; a < 8; ++a) Sh[(w * 8 + a) * 32 + l] = S[a];
        if (q < pos) continue;
        const float4 k = ((const float4*) e)[l];
        st_mul(S, k, p);
        if (l < 8) {
            const float g = lin[kRawGate + h * kVd + w * 8 + l];
            o[w * 8 + l] = p[l] * 0.08838834764831845f * silu(g);
        }
        __syncthreads();
        float m2 = id < 64 ? o[id] * o[id] : 0.f;
        m2 = warp_sum(m2);
        __shared__ float m[2];
        if (id < 64 && l == 0) m[w] = m2;
        __syncthreads();
        if (id < 64) y[h * kVd + id] = o[id] * rsqrtf((m[0] + m[1]) / kVd + kEps) * onorm[h * kVd + id];
        __syncthreads();
    }
}
/// Parallel batched k_kvput for B concurrent decode slots (1 token each): grid = B, 128 threads.
__global__ void k_kvput_b(const float* __restrict__ raw, int ldr, const float* __restrict__ kn, const float* __restrict__ kb,
                          const Ctl* C_b, const BatchPtrs* __restrict__ BP, int ai) {
    const int b = blockIdx.x, i = threadIdx.x, pos = C_b[b].pos;
    __shared__ float s[4][2], mx[4][3];
    const float* r = raw + (size_t) b * ldr + 4096;
    const float x = r[512 + i];
    const float a = warp_sum(x), bb = warp_sum(x * x);
    if ((i & 31) == 0) s[i >> 5][0] = a, s[i >> 5][1] = bb;
    __syncthreads();
    const float mean = (s[0][0] + s[1][0] + s[2][0] + s[3][0]) / 128.f;
    const float var = (s[0][1] + s[1][1] + s[2][1] + s[3][1]) / 128.f - mean * mean;
    const float ik = (x - mean) * rsqrtf(fmaxf(var, 0.f) + 1e-6f) * kn[i] + kb[i];
    const BatchKvPtrs& kp = BP->kv[ai];
    const long long row = (long long) (pos - kp.sh_len[b]) * c_kvs;
    uint8_t* base = kp.base[b];
    if (!c_kv8) {
        __half* K = (__half*) base;
        __half* V = (__half*) (base + 512);
        __half* IK = (__half*) (base + 1024);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            K[row + j * 128 + i] = __float2half(r[j * 128 + i]);
            V[row + j * 128 + i] = __float2half(r[256 + j * 128 + i]);
        }
        IK[row + i] = __float2half(ik);
        return;
    }
    const float k0 = r[i], k1 = r[128 + i], v0 = r[256 + i], v1 = r[384 + i];
    float m[3] = {fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(v0), fabsf(v1)), fabsf(ik)};
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int o = 16; o; o >>= 1) m[j] = fmaxf(m[j], __shfl_xor_sync(0xffffffffu, m[j], o));
    if ((i & 31) == 0) mx[i >> 5][0] = m[0], mx[i >> 5][1] = m[1], mx[i >> 5][2] = m[2];
    __syncthreads();
    float sc[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) sc[j] = fmaxf(fmaxf(mx[0][j], mx[1][j]), fmaxf(mx[2][j], mx[3][j])) / 127.f;
    int8_t* p = (int8_t*) base + row;
    auto q8 = [](float v, float scv) { return (int8_t) __float2int_rn(scv > 0.f ? fminf(fmaxf(v / scv, -127.f), 127.f) : 0.f); };
    p[i] = q8(k0, sc[0]); p[128 + i] = q8(k1, sc[0]);
    p[256 + i] = q8(v0, sc[1]); p[384 + i] = q8(v1, sc[1]);
    p[512 + i] = q8(ik, sc[2]);
    if (i < 3) ((float*) (p + 640))[i] = sc[i];
}
/// Stores the window's k, v and indexer keys (LayerNorm) at their positions.
__global__ void k_kvput(const float* __restrict__ raw, int ldr, const float* __restrict__ kn, const float* __restrict__ kb, const Ctl* C,
                        __half* __restrict__ K, __half* __restrict__ V, __half* __restrict__ IK) {
    const int pos = C->pos;
    __shared__ float s[4][2], mx[4][3];
    const int t = blockIdx.x, i = threadIdx.x;   // 128 threads
    const float* r = raw + (size_t) t * ldr + 4096;
    const float x = r[512 + i];
    const float a = warp_sum(x), b = warp_sum(x * x);
    if ((i & 31) == 0) s[i >> 5][0] = a, s[i >> 5][1] = b;
    __syncthreads();
    const float mean = (s[0][0] + s[1][0] + s[2][0] + s[3][0]) / 128.f;
    const float var = (s[0][1] + s[1][1] + s[2][1] + s[3][1]) / 128.f - mean * mean;
    const float ik = (x - mean) * rsqrtf(fmaxf(var, 0.f) + 1e-6f) * kn[i] + kb[i];
    const long long row = (long long) (pos + t) * c_kvs;
    if (!c_kv8) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            K[row + j * 128 + i] = __float2half(r[j * 128 + i]);
            V[row + j * 128 + i] = __float2half(r[256 + j * 128 + i]);
        }
        IK[row + i] = __float2half(ik);
        return;
    }
    const float k0 = r[i], k1 = r[128 + i], v0 = r[256 + i], v1 = r[384 + i];
    float m[3] = {fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(v0), fabsf(v1)), fabsf(ik)};
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int o = 16; o; o >>= 1) m[j] = fmaxf(m[j], __shfl_xor_sync(0xffffffffu, m[j], o));
    if ((i & 31) == 0) mx[i >> 5][0] = m[0], mx[i >> 5][1] = m[1], mx[i >> 5][2] = m[2];
    __syncthreads();
    float sc[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) sc[j] = fmaxf(fmaxf(mx[0][j], mx[1][j]), fmaxf(mx[2][j], mx[3][j])) / 127.f;
    int8_t* p = (int8_t*) K + row;
    auto q8 = [](float v, float s) { return (int8_t) __float2int_rn(s > 0.f ? fminf(fmaxf(v / s, -127.f), 127.f) : 0.f); };
    p[i] = q8(k0, sc[0]); p[128 + i] = q8(k1, sc[0]);
    p[256 + i] = q8(v0, sc[1]); p[384 + i] = q8(v1, sc[1]);
    p[512 + i] = q8(ik, sc[2]);
    if (i < 3) ((float*) (p + kKsOff))[i] = sc[i];
}
constexpr int kAttChunk = 32;    // keys per block
constexpr int kAttPart = 16 * 258;
constexpr int kTopAtt = 2048;    // the sparse attention's budget: every key up to there
constexpr int kAttBlocks = kTopAtt / kAttChunk;
// ---- the sparse attention's indexer (only past kTopAtt keys) ----------------------------------------------------
/// LayerNorm (eps 1e-6, weight and bias) of x[T][3072].  256 threads per row.
__global__ void k_ln(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y) {
    __shared__ float2 s[8];
    const int t = blockIdx.x, id = threadIdx.x;
    float v[kDim / 256], a = 0.f, q = 0.f;
#pragma unroll
    for (int j = 0; j < kDim / 256; ++j) { v[j] = x[t * kDim + j * 256 + id]; a += v[j]; q += v[j] * v[j]; }
    a = warp_sum(a); q = warp_sum(q);
    if ((id & 31) == 0) s[id >> 5] = make_float2(a, q);
    __syncthreads();
    a = q = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) a += s[k].x, q += s[k].y;
    const float mean = a / kDim, r = rsqrtf(fmaxf(q / kDim - mean * mean, 0.f) + 1e-6f);
#pragma unroll
    for (int j = 0; j < kDim / 256; ++j) { const int i = j * 256 + id; y[t * kDim + i] = (v[j] - mean) * r * w[i] + b[i]; }
}
/// score[t][n] = sum over the 4 heads of w_h relu(iq_h . IK[n]), n < pos + t + 1.  64 blocks per row, one key per thread.
constexpr int kIdxBlocks = 64;
__global__ void __launch_bounds__(256) k_iscore(const float* __restrict__ iq, const float* __restrict__ mq, int ldr, const __half* __restrict__ IK,
                                                const Ctl* C, float* __restrict__ sc, int ctx, int t0 = 0) {
    const int t = blockIdx.x / kIdxBlocks, b = blockIdx.x % kIdxBlocks, nk = C->pos + t0 + t + 1;
    if (nk <= kTopAtt) return;
    __shared__ float q[512], w[4];
    for (int i = threadIdx.x; i < 512; i += 256) q[i] = iq[t * 512 + i];
    if (threadIdx.x < 4) w[threadIdx.x] = mq[(size_t) t * ldr + 4736 + threadIdx.x] * 0.044194173824159216f;   // 1 / sqrt(512)
    __syncthreads();
    for (int n = b * 256 + threadIdx.x; n < nk; n += kIdxBlocks * 256) {
        const __half2* k = (const __half2*) (IK + (long long) n * c_kvs);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
        for (int i = 0; i < 64; ++i) {
            const float2 x = __half22float2(__ldg(k + i));
#pragma unroll
            for (int h = 0; h < 4; ++h) d[h] = fmaf(x.x, q[h * 128 + 2 * i], fmaf(x.y, q[h * 128 + 2 * i + 1], d[h]));
        }
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) s = fmaf(w[h], fmaxf(d[h], 0.f), s);
        sc[(size_t) t * ctx + n] = s;
    }
}
/// k_iscore for up to 4 rows (decode, MTP check): 16 lanes per key, each with 8 of its 128 dims (one 256-byte read per
/// key, every key read once for all the rows); the queries' matching dims stay in registers, sums over the 16 lanes.
constexpr int kIs4Blocks = 112;
template <int R>
__global__ void __launch_bounds__(256) k_iscore4(const float* __restrict__ iq, const float* __restrict__ mq, int ldr, const __half* __restrict__ IK,
                                                 const Ctl* C, float* __restrict__ sc, int ctx, int t0) {
    const int p0 = C->pos + t0, nkmax = p0 + R;
    if (nkmax <= kTopAtt) return;
    const int l = threadIdx.x & 15, half = (threadIdx.x >> 4) & 1, warp = threadIdx.x >> 5;
    float q[R][4][8], w[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            w[r][h] = mq[(size_t) r * ldr + 4736 + h] * 0.044194173824159216f;
            const float4* x = (const float4*) (iq + (size_t) r * 512 + h * 128 + l * 8);
            const float4 a = x[0], b = x[1];
            q[r][h][0] = a.x; q[r][h][1] = a.y; q[r][h][2] = a.z; q[r][h][3] = a.w; q[r][h][4] = b.x; q[r][h][5] = b.y; q[r][h][6] = b.z; q[r][h][7] = b.w;
        }
    for (int base = (blockIdx.x * 8 + warp) * 2; base < nkmax; base += gridDim.x * 16) {   // the same trips for the whole warp
        const int n = base + half;
        float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (n < nkmax) ik_dims8(IK, n, l * 8, f);
        float d[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(f[j], q[r][h][j], a);
#pragma unroll
                for (int o = 8; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                d[r][h] = a;
            }
        if (l == 0)
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (n < p0 + r + 1) {
                    float s = 0.f;
#pragma unroll
                    for (int h = 0; h < 4; ++h) s = fmaf(w[r][h], fmaxf(d[r][h], 0.f), s);
                    sc[(size_t) r * ctx + n] = s;
                }
    }
}
/// k_iscore4 in integers (NC_IDXQ, 8-bit keys): quantizes each query head once in registers across the 16 lanes,
/// reads each 8-bit key as uint2 (8 bytes) + 1 scale on lane 0, computes 2 dp4a per (row, head).
template <int R, bool F16 = false>
__global__ void __launch_bounds__(256) k_iscore4q(const float* __restrict__ iq, const float* __restrict__ mq, int ldr, const __half* __restrict__ IK,
                                                  const Ctl* C, void* __restrict__ sc_v, int ctx, int t0) {
    const int p0 = C->pos + t0, nkmax = p0 + R;
    if (nkmax <= kTopAtt) return;
    const int l = threadIdx.x & 15, half = (threadIdx.x >> 4) & 1, warp = threadIdx.x >> 5;
    int2 qq[R][4];
    float w[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int q0 = 0, q1 = 0;
            float wr = 0.f;
            if (half == 0) {
                const float4* x = (const float4*) (iq + (size_t) r * 512 + h * 128 + l * 8);
                const float4 a = __ldg(x), b = __ldg(x + 1);
                float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                                fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
                for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0x0000ffffu, m, o));
                const float inv = m > 1e-30f ? 127.f / m : 0.f;
                q0 = (__float2int_rn(a.x * inv) & 0xff) | ((__float2int_rn(a.y * inv) & 0xff) << 8)
                   | ((__float2int_rn(a.z * inv) & 0xff) << 16) | ((__float2int_rn(a.w * inv) & 0xff) << 24);
                q1 = (__float2int_rn(b.x * inv) & 0xff) | ((__float2int_rn(b.y * inv) & 0xff) << 8)
                   | ((__float2int_rn(b.z * inv) & 0xff) << 16) | ((__float2int_rn(b.w * inv) & 0xff) << 24);
                wr = __ldg(mq + (size_t) r * ldr + 4736 + h) * 0.044194173824159216f * (m * (1.f / 127.f));
            }
            qq[r][h] = make_int2(__shfl_sync(0xffffffffu, q0, l), __shfl_sync(0xffffffffu, q1, l));
            w[r][h] = __shfl_sync(0xffffffffu, wr, l);
        }
    for (int base = (blockIdx.x * 8 + warp) * 2; base < nkmax; base += gridDim.x * 16) {
        const int n = base + half;
        int2 kv = make_int2(0, 0);
        float ksc = 0.f;
        if (n < nkmax) {
            const int8_t* p = (const int8_t*) IK + (long long) n * c_kvs;
            kv = __ldg((const int2*) (p + l * 8));
            if (l == 0) ksc = __ldg((const float*) (p + kIsOff));
        }
        int d[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int a = __dp4a(kv.x, qq[r][h].x, __dp4a(kv.y, qq[r][h].y, 0));
#pragma unroll
                for (int o = 8; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                d[r][h] = a;
            }
        if (l == 0)
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (n < p0 + r + 1) {
                    float s = 0.f;
#pragma unroll
                    for (int h = 0; h < 4; ++h) s = fmaf(w[r][h], (float) max(d[r][h], 0), s);
                    const float val = s * ksc;
                    if constexpr (F16) ((uint16_t*) sc_v)[(size_t) r * ctx + n] = __half_as_ushort(__float2half_rn(fmaxf(0.f, val)));
                    else ((float*) sc_v)[(size_t) r * ctx + n] = val;
                }
    }
}
/// Batched k_iscore4q for B concurrent decode slots (kv8=true, supports shared read-only prefix KV): grid = B * kIs4Blocks.
__global__ void __launch_bounds__(256) k_iscore4q_b(const float* __restrict__ iq, const float* __restrict__ mq, int ldr,
                                                    const BatchPtrs* __restrict__ BP, int ai, const Ctl* C_b, float* __restrict__ sc, int ctx) {
    const int b = blockIdx.x / kIs4Blocks, blk = blockIdx.x % kIs4Blocks;
    const int nkmax = C_b[b].pos + 1;
    if (nkmax <= kTopAtt) return;
    const int l = threadIdx.x & 15, half = (threadIdx.x >> 4) & 1, warp = threadIdx.x >> 5;
    int2 qq[4];
    float w[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        int q0 = 0, q1 = 0;
        float wr = 0.f;
        if (half == 0) {
            const float4* x = (const float4*) (iq + (size_t) b * 512 + h * 128 + l * 8);
            const float4 a = __ldg(x), bb = __ldg(x + 1);
            float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                            fmaxf(fmaxf(fabsf(bb.x), fabsf(bb.y)), fmaxf(fabsf(bb.z), fabsf(bb.w))));
#pragma unroll
            for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0x0000ffffu, m, o));
            const float inv = m > 1e-30f ? 127.f / m : 0.f;
            q0 = (__float2int_rn(a.x * inv) & 0xff) | ((__float2int_rn(a.y * inv) & 0xff) << 8)
               | ((__float2int_rn(a.z * inv) & 0xff) << 16) | ((__float2int_rn(a.w * inv) & 0xff) << 24);
            q1 = (__float2int_rn(bb.x * inv) & 0xff) | ((__float2int_rn(bb.y * inv) & 0xff) << 8)
               | ((__float2int_rn(bb.z * inv) & 0xff) << 16) | ((__float2int_rn(bb.w * inv) & 0xff) << 24);
            wr = __ldg(mq + (size_t) b * ldr + 4736 + h) * 0.044194173824159216f * (m * (1.f / 127.f));
        }
        qq[h] = make_int2(__shfl_sync(0xffffffffu, q0, l), __shfl_sync(0xffffffffu, q1, l));
        w[h] = __shfl_sync(0xffffffffu, wr, l);
    }
    const BatchKvPtrs& kp = BP->kv[ai];
    const int sh_len = kp.sh_len[b];
    const int8_t* IK_priv = (const int8_t*) kp.base[b] + 512;
    const int8_t* IK_sh = kp.sh_base[b] ? ((const int8_t*) kp.sh_base[b] + 512) : nullptr;
    for (int base = (blk * 8 + warp) * 2; base < nkmax; base += kIs4Blocks * 16) {
        const int n = base + half;
        int2 kv = make_int2(0, 0);
        float ksc = 0.f;
        if (n < nkmax) {
            const int8_t* p = (n < sh_len) ? (IK_sh + (long long) n * c_kvs) : (IK_priv + (long long) (n - sh_len) * c_kvs);
            kv = __ldg((const int2*) (p + l * 8));
            if (l == 0) ksc = __ldg((const float*) (p + kIsOff));
        }
        int d[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int a = __dp4a(kv.x, qq[h].x, __dp4a(kv.y, qq[h].y, 0));
#pragma unroll
            for (int o = 8; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            d[h] = a;
        }
        if (l == 0 && n < nkmax) {
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) s = fmaf(w[h], (float) max(d[h], 0), s);
            sc[(size_t) b * ctx + n] = s * ksc;
        }
    }
}
/// k_iscore for a window's chunk of up to 16 rows: tiles of 128 keys, read once for all the rows (the one-key-per-thread
/// kernel reads every key once per row).  Thread = (8 keys, 1 row), the 4 heads of its row: 32 sums over the 128 dims.
/// The queries stay in shared memory; the keys pass through it 32 dims at a time, dims-major.  Grid-stride over tiles.
constexpr int kItKeys = 128, kItDims = 32, kItBlocks = 84;
__global__ void __launch_bounds__(256) k_iscore16(const float* __restrict__ iq, const float* __restrict__ mq, int ldr, const __half* __restrict__ IK,
                                                  const Ctl* C, float* __restrict__ sc, int ctx, int t0, int n) {
    const int p0 = C->pos + t0, nkmax = p0 + n;          // row r sees the keys < p0 + r + 1
    if (nkmax <= kTopAtt) return;
    __shared__ float4 qs[16 * 128];                       // [row][dim]: the 4 heads (32 KB)
    __shared__ __align__(16) __half ks[kItDims * kItKeys]; // [dim][key] (8 KB)
    __shared__ float w[16][4];
    const int id = threadIdx.x, row = id >> 4, kg = id & 15;
    for (int i = id; i < 16 * 128; i += 256) {
        const int r = i >> 7, d = i & 127;
        const float* q = iq + (size_t) r * 512 + d;
        qs[i] = r < n ? make_float4(q[0], q[128], q[256], q[384]) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (id < 64) { const int r = id >> 2, h = id & 3; w[r][h] = r < n ? mq[(size_t) r * ldr + 4736 + h] * 0.044194173824159216f : 0.f; }
    const int nkr = p0 + row + 1;
    for (int tile = blockIdx.x; tile * kItKeys < nkmax; tile += gridDim.x) {
        const int k0 = tile * kItKeys;
        float a[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j][0] = a[j][1] = a[j][2] = a[j][3] = 0.f;
        for (int d0 = 0; d0 < 128; d0 += kItDims) {
            __syncthreads();
            // 128 keys x 32 dims: 512 pieces of 8 halves, key-fastest (the stores to ks do not collide)
            for (int i = id; i < kItKeys * (kItDims / 8); i += 256) {
                const int kk = i & (kItKeys - 1), c8 = i / kItKeys, key = k0 + kk;
                float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (key < nkmax) ik_dims8(IK, key, d0 + c8 * 8, f);
#pragma unroll
                for (int j = 0; j < 8; ++j) ks[(c8 * 8 + j) * kItKeys + kk] = __float2half(f[j]);
            }
            __syncthreads();
#pragma unroll 4
            for (int d = 0; d < kItDims; ++d) {
                const float4 q = qs[row * 128 + d0 + d];
                const uint4 kv = *(const uint4*) (ks + d * kItKeys + kg * 8);
                const __half2* kh = (const __half2*) &kv;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(kh[j]);
                    a[2 * j][0] = fmaf(f.x, q.x, a[2 * j][0]); a[2 * j][1] = fmaf(f.x, q.y, a[2 * j][1]);
                    a[2 * j][2] = fmaf(f.x, q.z, a[2 * j][2]); a[2 * j][3] = fmaf(f.x, q.w, a[2 * j][3]);
                    a[2 * j + 1][0] = fmaf(f.y, q.x, a[2 * j + 1][0]); a[2 * j + 1][1] = fmaf(f.y, q.y, a[2 * j + 1][1]);
                    a[2 * j + 1][2] = fmaf(f.y, q.z, a[2 * j + 1][2]); a[2 * j + 1][3] = fmaf(f.y, q.w, a[2 * j + 1][3]);
                }
            }
        }
        if (row < n) {
            float* o = sc + (size_t) row * ctx;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = k0 + kg * 8 + j;
                if (key < nkr) {
                    float s = 0.f;
#pragma unroll
                    for (int h = 0; h < 4; ++h) s = fmaf(w[row][h], fmaxf(a[j][h], 0.f), s);
                    o[key] = s;
                }
            }
        }
    }
}
/// k_iscore16 in integers (NC_IDXQ, 8-bit keys only): each row's 4 query heads quantized to int8 (one scale per head),
/// the keys' int8 codes as stored, dp4a over the 128 dims; score = sum_h w_h relu(dot) sq_h sk.  Tiles of 128 keys,
/// thread = (8 keys, 1 row) as in k_iscore16.
template <bool F16 = false>
__global__ void __launch_bounds__(256) k_iscore16q(const float* __restrict__ iq, const float* __restrict__ mq, int ldr, const __half* __restrict__ IK,
                                                   const Ctl* C, void* __restrict__ sc_v, int ctx, int t0, int n) {
    const int p0 = C->pos + t0, nkmax = p0 + n;
    if (nkmax <= kTopAtt) return;
    __shared__ int4 qs4[16 * 32];          // [row][dim word 0..31]: the 4 heads' words (int4 = heads 0..3)
    __shared__ __align__(16) int ks[32 * kItKeys];   // [dim word][key]
    __shared__ float kd[kItKeys], w[16][4];
    const int id = threadIdx.x, row = id >> 4, kg = id & 15;
    // queries: thread = (row, head) for id < 64, 128 dims each -> 32 words and a scale
    if (id < 64) {
        const int r = id >> 2, h = id & 3;
        const float* q = iq + (size_t) r * 512 + h * 128;
        float m = 0.f;
        if (r < n) for (int d = 0; d < 128; ++d) m = fmaxf(m, fabsf(q[d]));
        const float inv = m > 1e-30f ? 127.f / m : 0.f;
        int* dst = (int*) qs4;
        for (int c = 0; c < 32; ++c) {
            int v = 0;
            if (r < n)
#pragma unroll
                for (int j = 0; j < 4; ++j) v |= (__float2int_rn(q[c * 4 + j] * inv) & 0xff) << (8 * j);
            dst[(r * 32 + c) * 4 + h] = v;
        }
        w[r][h] = r < n ? mq[(size_t) r * ldr + 4736 + h] * 0.044194173824159216f * (m / 127.f) : 0.f;   // the head weight times its scale
    }
    const int nkr = p0 + row + 1;
    for (int tile = blockIdx.x; tile * kItKeys < nkmax; tile += gridDim.x) {
        const int k0 = tile * kItKeys;
        __syncthreads();
        // keys: 128 keys x 32 words (8 consecutive threads read one 128 B key -> 100% coalesced); one scale per key
        for (int i = id; i < kItKeys * 8; i += 256) {
            const int kk = i >> 3, c4 = i & 7, key = k0 + kk;   // c4: 4 words (16 dims)
            int4 v = make_int4(0, 0, 0, 0);
            if (key < nkmax) v = __ldg((const int4*) ((const int8_t*) IK + (long long) key * c_kvs) + c4);
            ks[(c4 * 4 + 0) * kItKeys + kk] = v.x; ks[(c4 * 4 + 1) * kItKeys + kk] = v.y;
            ks[(c4 * 4 + 2) * kItKeys + kk] = v.z; ks[(c4 * 4 + 3) * kItKeys + kk] = v.w;
            if (c4 == 0) kd[kk] = key < nkmax ? __ldg((const float*) ((const int8_t*) IK + (long long) key * c_kvs + kIsOff)) : 0.f;
        }
        __syncthreads();
        int a[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j][0] = a[j][1] = a[j][2] = a[j][3] = 0;
#pragma unroll 4
        for (int c = 0; c < 32; ++c) {
            const int4 qv = qs4[row * 32 + c];
            const int4 k0v = *(const int4*) (ks + c * kItKeys + kg * 8), k1v = *(const int4*) (ks + c * kItKeys + kg * 8 + 4);
            const int kv[8] = {k0v.x, k0v.y, k0v.z, k0v.w, k1v.x, k1v.y, k1v.z, k1v.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a[j][0] = __dp4a(kv[j], qv.x, a[j][0]); a[j][1] = __dp4a(kv[j], qv.y, a[j][1]);
                a[j][2] = __dp4a(kv[j], qv.z, a[j][2]); a[j][3] = __dp4a(kv[j], qv.w, a[j][3]);
            }
        }
        if (row < n) {
            if constexpr (F16) {
                uint16_t* o = (uint16_t*) sc_v + (size_t) row * ctx;
                const int kb = k0 + kg * 8;
                if (kb + 7 < nkr) {
                    uint16_t hv[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float s = 0.f;
#pragma unroll
                        for (int h = 0; h < 4; ++h) s = fmaf(w[row][h], (float) max(a[j][h], 0), s);
                        hv[j] = __half_as_ushort(__float2half_rn(fmaxf(0.f, s * kd[kg * 8 + j])));
                    }
                    uint4 v;
                    v.x = (uint32_t) hv[0] | ((uint32_t) hv[1] << 16);
                    v.y = (uint32_t) hv[2] | ((uint32_t) hv[3] << 16);
                    v.z = (uint32_t) hv[4] | ((uint32_t) hv[5] << 16);
                    v.w = (uint32_t) hv[6] | ((uint32_t) hv[7] << 16);
                    *(uint4*) (o + kb) = v;
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int key = kb + j;
                        if (key < nkr) {
                            float s = 0.f;
#pragma unroll
                            for (int h = 0; h < 4; ++h) s = fmaf(w[row][h], (float) max(a[j][h], 0), s);
                            o[key] = __half_as_ushort(__float2half_rn(fmaxf(0.f, s * kd[kg * 8 + j])));
                        }
                    }
                }
            } else {
                float* o = (float*) sc_v + (size_t) row * ctx;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int key = k0 + kg * 8 + j;
                    if (key < nkr) {
                        const float d = kd[kg * 8 + j];
                        float s = 0.f;
#pragma unroll
                        for (int h = 0; h < 4; ++h) s = fmaf(w[row][h], (float) max(a[j][h], 0), s);
                        o[key] = s * d;
                    }
                }
            }
        }
    }
}
/// The kTopAtt best keys of each row, exactly: a radix select over the order-preserving bits (12 + 12 + 8), then one
/// pass that takes everything above the threshold and as many ties as are needed.  One block of 1024 threads per row.
__device__ __forceinline__ uint32_t ord_key(float f) { const uint32_t u = __float_as_uint(f); return u & 0x80000000u ? ~u : u | 0x80000000u; }
/// Zoomed 12-bit bin over positive floats [2^-16, 2^15) (16x finer than u>>20 -> 16x less atomic contention and fewer ties).
__device__ __forceinline__ uint32_t zoom_bin(uint32_t u) {
    constexpr uint32_t kLo = 0xb7800000u, kHi = 0xc7000000u;
    if (u < kLo) return 0u;
    if (u >= kHi) return 4095u;
    return 1u + ((u - kLo) >> 16);
}
__global__ void __launch_bounds__(1024) k_topsel(const float* __restrict__ sc, const Ctl* C, int ctx, int* __restrict__ sels, int t0 = 0) {
    const int t = blockIdx.x, nk = C->pos + t0 + t + 1, id = threadIdx.x, lane = id & 31;
    if (nk <= kTopAtt) return;
    const float* s = sc + (size_t) t * ctx;
    int* sel = sels + (size_t) t * kTopAtt;
    constexpr int kTieMax = 3072;
    __shared__ int hist[4096], tie_n[kTieMax];
    __shared__ uint32_t tie_u[kTieMax];
    __shared__ uint32_t prefix, mask, bin0_s, hi8_s, lo8_s;
    __shared__ int need, cnt, eq, ntie, eq0_cnt, dummy_c;
    if (id == 0) { prefix = 0; mask = 0; need = kTopAtt; cnt = 0; eq = 0; ntie = 0; eq0_cnt = 0; }
    auto pick_bin_simple = [&](int bins_p, uint32_t& out_bin, int& out_cnt) {
        if (id < 32) {
            int base = 0;
            for (int hi = bins_p; hi > 0; hi -= 32) {
                const int b = hi - 1 - id, c = hist[b];
                int incl = c;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, incl, d); if (id >= d) incl += o; }
                const int tot = __shfl_sync(0xffffffffu, incl, 31);
                if (base + tot >= need) {
                    const unsigned m = __ballot_sync(0xffffffffu, base + incl >= need);
                    const int ln = __ffs(m) - 1, bin = hi - 1 - ln;
                    const int before = __shfl_sync(0xffffffffu, incl - c, ln);
                    const int c_bin = __shfl_sync(0xffffffffu, c, ln);
                    if (id == 0) { need -= base + before; out_bin = (uint32_t) bin; out_cnt = c_bin; }
                    break;
                }
                base += tot;
            }
        }
    };
    // Pass 0 (global scan 1): float4 vectorized scan into zoomed 12-bit bins with warp-aggregated bin 0 (zeros/negatives)
    for (int i = id; i < 4096; i += 1024) hist[i] = 0;
    __syncthreads();
    const int nk4 = nk >> 2;
    int z_loc = 0;
    for (int i = id; i < nk4; i += 1024) {
        const float4 v = __ldg((const float4*) s + i);
        const uint32_t b0 = zoom_bin(ord_key(v.x));
        const uint32_t b1 = zoom_bin(ord_key(v.y));
        const uint32_t b2 = zoom_bin(ord_key(v.z));
        const uint32_t b3 = zoom_bin(ord_key(v.w));
        if (b0) atomicAdd(&hist[b0], 1); else ++z_loc;
        if (b1) atomicAdd(&hist[b1], 1); else ++z_loc;
        if (b2) atomicAdd(&hist[b2], 1); else ++z_loc;
        if (b3) atomicAdd(&hist[b3], 1); else ++z_loc;
    }
    for (int n = nk4 * 4 + id; n < nk; n += 1024) {
        const uint32_t b = zoom_bin(ord_key(__ldg(s + n)));
        if (b) atomicAdd(&hist[b], 1); else ++z_loc;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) z_loc += __shfl_xor_sync(0xffffffffu, z_loc, d);
    if (lane == 0 && z_loc) atomicAdd(&hist[0], z_loc);
    __syncthreads();
    pick_bin_simple(4096, bin0_s, eq0_cnt);
    __syncthreads();

    const uint32_t b0 = bin0_s;
    if (eq0_cnt <= kTieMax && b0 > 0u && b0 < 4095u) {
        // Fast 2-scan path: float4 reads + warp-aggregated emit for > b0 and gather for == b0 (full-warp convergent)
        auto emit_one = [&](int idx, uint32_t u, uint32_t b, bool valid) {
            const bool gt = valid && b > b0;
            const bool eqb = valid && b == b0;
            const unsigned mg = __ballot_sync(0xffffffffu, gt);
            if (mg) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&cnt, __popc(mg));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (gt) sel[base + __popc(mg & ((1u << lane) - 1u))] = idx;
            }
            const unsigned me = __ballot_sync(0xffffffffu, eqb);
            if (me) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&ntie, __popc(me));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (eqb) { const int k = base + __popc(me & ((1u << lane) - 1u)); tie_n[k] = idx; tie_u[k] = u; }
            }
        };
        const int nk4_w = (nk4 + 31) & ~31;
        for (int i = id; i < nk4_w; i += 1024) {
            const bool valid = i < nk4;
            uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            if (valid) {
                const float4 v = __ldg((const float4*) s + i);
                u0 = ord_key(v.x); u1 = ord_key(v.y); u2 = ord_key(v.z); u3 = ord_key(v.w);
            }
            emit_one(i * 4 + 0, u0, valid ? zoom_bin(u0) : 0u, valid);
            emit_one(i * 4 + 1, u1, valid ? zoom_bin(u1) : 0u, valid);
            emit_one(i * 4 + 2, u2, valid ? zoom_bin(u2) : 0u, valid);
            emit_one(i * 4 + 3, u3, valid ? zoom_bin(u3) : 0u, valid);
        }
        if (nk4 * 4 < nk) {
            const int n = nk4 * 4 + id;
            if (n < nk) {
                const uint32_t u = ord_key(__ldg(s + n)), b = zoom_bin(u);
                if (b > b0) sel[atomicAdd(&cnt, 1)] = n;
                else if (b == b0) { const int k = atomicAdd(&ntie, 1); tie_n[k] = n; tie_u[k] = u; }
            }
        }
        __syncthreads();
        const int nt = ntie;
        if (need > 0 && nt > 0) {
            // Only 16 low bits remain inside one zoomed bin: two tiny 256-bin passes in shared memory
            for (int i = id; i < 256; i += 1024) hist[i] = 0;
            __syncthreads();
            for (int k = id; k < nt; k += 1024) atomicAdd(&hist[(tie_u[k] >> 8) & 255u], 1);
            __syncthreads();
            pick_bin_simple(256, hi8_s, dummy_c);
            __syncthreads();
            const uint32_t h8 = hi8_s;
            for (int i = id; i < 256; i += 1024) hist[i] = 0;
            __syncthreads();
            for (int k = id; k < nt; k += 1024) {
                const uint32_t u = tie_u[k];
                if (((u >> 8) & 255u) == h8) atomicAdd(&hist[u & 255u], 1);
            }
            __syncthreads();
            pick_bin_simple(256, lo8_s, dummy_c);
            __syncthreads();
            const uint32_t thr16 = (h8 << 8) | lo8_s;
            const int nd = need;
            for (int k = id; k < nt; k += 1024) {
                const uint32_t low16 = tie_u[k] & 0xffffu;
                if (low16 > thr16) sel[atomicAdd(&cnt, 1)] = tie_n[k];
                else if (low16 == thr16 && atomicAdd(&eq, 1) < nd) sel[atomicAdd(&cnt, 1)] = tie_n[k];
            }
        }
        return;
    }
    // Exact full-range 32-bit global radix fallback (handles out-of-range scores or > 3072 ties)
    if (id == 0) { prefix = 0; mask = 0; need = kTopAtt; }
    __syncthreads();
    const int shifts[3] = {20, 8, 0}, bins[3] = {4096, 4096, 256};
    for (int p = 0; p < 3; ++p) {
        for (int i = id; i < bins[p]; i += 1024) hist[i] = 0;
        __syncthreads();
        const uint32_t pf = prefix, mk = mask;
        for (int n = id; n < nk; n += 1024) {
            const uint32_t u = ord_key(__ldg(s + n));
            if ((u & mk) == pf) atomicAdd(&hist[(u >> shifts[p]) & (bins[p] - 1)], 1);
        }
        __syncthreads();
        pick_bin_simple(bins[p], hi8_s, dummy_c);
        __syncthreads();
        if (id == 0) { prefix |= hi8_s << shifts[p]; mask |= (uint32_t) (bins[p] - 1) << shifts[p]; }
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int nd = need;
    for (int n = id; n < nk; n += 1024) {
        const uint32_t u = ord_key(__ldg(s + n));
        if (u > thr) sel[atomicAdd(&cnt, 1)] = n;
        else if (u == thr && atomicAdd(&eq, 1) < nd) sel[atomicAdd(&cnt, 1)] = n;
    }
}
/// Batched exact top-kTopAtt selection for B concurrent decode slots: grid = B, 1024 threads.
__global__ void __launch_bounds__(1024) k_topsel_b(const float* __restrict__ sc, const Ctl* C_b, int ctx, int* __restrict__ sels) {
    const int t = blockIdx.x, nk = C_b[t].pos + 1, id = threadIdx.x, lane = id & 31;
    if (nk <= kTopAtt) return;
    const float* s = sc + (size_t) t * ctx;
    int* sel = sels + (size_t) t * kTopAtt;
    constexpr int kTieMax = 3072;
    __shared__ int hist[4096], tie_n[kTieMax];
    __shared__ uint32_t tie_u[kTieMax];
    __shared__ uint32_t prefix, mask, bin0_s, hi8_s, lo8_s;
    __shared__ int need, cnt, eq, ntie, eq0_cnt, dummy_c;
    if (id == 0) { prefix = 0; mask = 0; need = kTopAtt; cnt = 0; eq = 0; ntie = 0; eq0_cnt = 0; }
    auto pick_bin_simple = [&](int bins_p, uint32_t& out_bin, int& out_cnt) {
        if (id < 32) {
            int base = 0;
            for (int hi = bins_p; hi > 0; hi -= 32) {
                const int b = hi - 1 - id, c = hist[b];
                int incl = c;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, incl, d); if (id >= d) incl += o; }
                const int tot = __shfl_sync(0xffffffffu, incl, 31);
                if (base + tot >= need) {
                    const unsigned m = __ballot_sync(0xffffffffu, base + incl >= need);
                    const int ln = __ffs(m) - 1, bin = hi - 1 - ln;
                    const int before = __shfl_sync(0xffffffffu, incl - c, ln);
                    const int c_bin = __shfl_sync(0xffffffffu, c, ln);
                    if (id == 0) { need -= base + before; out_bin = (uint32_t) bin; out_cnt = c_bin; }
                    break;
                }
                base += tot;
            }
        }
    };
    for (int i = id; i < 4096; i += 1024) hist[i] = 0;
    __syncthreads();
    const int nk4 = nk >> 2;
    int z_loc = 0;
    for (int i = id; i < nk4; i += 1024) {
        const float4 v = __ldg((const float4*) s + i);
        const uint32_t b0 = zoom_bin(ord_key(v.x)), b1 = zoom_bin(ord_key(v.y));
        const uint32_t b2 = zoom_bin(ord_key(v.z)), b3 = zoom_bin(ord_key(v.w));
        if (b0) atomicAdd(&hist[b0], 1); else ++z_loc;
        if (b1) atomicAdd(&hist[b1], 1); else ++z_loc;
        if (b2) atomicAdd(&hist[b2], 1); else ++z_loc;
        if (b3) atomicAdd(&hist[b3], 1); else ++z_loc;
    }
    for (int n = nk4 * 4 + id; n < nk; n += 1024) {
        const uint32_t b = zoom_bin(ord_key(__ldg(s + n)));
        if (b) atomicAdd(&hist[b], 1); else ++z_loc;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) z_loc += __shfl_xor_sync(0xffffffffu, z_loc, d);
    if (lane == 0 && z_loc) atomicAdd(&hist[0], z_loc);
    __syncthreads();
    pick_bin_simple(4096, bin0_s, eq0_cnt);
    __syncthreads();
    const uint32_t b0 = bin0_s;
    if (eq0_cnt <= kTieMax && b0 > 0u && b0 < 4095u) {
        auto emit_one = [&](int idx, uint32_t u, uint32_t b, bool valid) {
            const bool gt = valid && b > b0, eqb = valid && b == b0;
            const unsigned mg = __ballot_sync(0xffffffffu, gt);
            if (mg) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&cnt, __popc(mg));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (gt) sel[base + __popc(mg & ((1u << lane) - 1u))] = idx;
            }
            const unsigned me = __ballot_sync(0xffffffffu, eqb);
            if (me) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&ntie, __popc(me));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (eqb) { const int k = base + __popc(me & ((1u << lane) - 1u)); tie_n[k] = idx; tie_u[k] = u; }
            }
        };
        const int nk4_w = (nk4 + 31) & ~31;
        for (int i = id; i < nk4_w; i += 1024) {
            const bool valid = i < nk4;
            uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            if (valid) {
                const float4 v = __ldg((const float4*) s + i);
                u0 = ord_key(v.x); u1 = ord_key(v.y); u2 = ord_key(v.z); u3 = ord_key(v.w);
            }
            emit_one(i * 4 + 0, u0, valid ? zoom_bin(u0) : 0u, valid);
            emit_one(i * 4 + 1, u1, valid ? zoom_bin(u1) : 0u, valid);
            emit_one(i * 4 + 2, u2, valid ? zoom_bin(u2) : 0u, valid);
            emit_one(i * 4 + 3, u3, valid ? zoom_bin(u3) : 0u, valid);
        }
        if (nk4 * 4 < nk) {
            const int n = nk4 * 4 + id;
            if (n < nk) {
                const uint32_t u = ord_key(__ldg(s + n)), b = zoom_bin(u);
                if (b > b0) sel[atomicAdd(&cnt, 1)] = n;
                else if (b == b0) { const int k = atomicAdd(&ntie, 1); tie_n[k] = n; tie_u[k] = u; }
            }
        }
        __syncthreads();
        const int nt = ntie;
        if (need > 0 && nt > 0) {
            for (int i = id; i < 256; i += 1024) hist[i] = 0;
            __syncthreads();
            for (int k = id; k < nt; k += 1024) atomicAdd(&hist[(tie_u[k] >> 8) & 255u], 1);
            __syncthreads();
            pick_bin_simple(256, hi8_s, dummy_c);
            __syncthreads();
            const uint32_t h8 = hi8_s;
            for (int i = id; i < 256; i += 1024) hist[i] = 0;
            __syncthreads();
            for (int k = id; k < nt; k += 1024) {
                const uint32_t u = tie_u[k];
                if (((u >> 8) & 255u) == h8) atomicAdd(&hist[u & 255u], 1);
            }
            __syncthreads();
            pick_bin_simple(256, lo8_s, dummy_c);
            __syncthreads();
            const uint32_t thr16 = (h8 << 8) | lo8_s;
            const int nd = need;
            for (int k = id; k < nt; k += 1024) {
                const uint32_t low16 = tie_u[k] & 0xffffu;
                if (low16 > thr16) sel[atomicAdd(&cnt, 1)] = tie_n[k];
                else if (low16 == thr16 && atomicAdd(&eq, 1) < nd) sel[atomicAdd(&cnt, 1)] = tie_n[k];
            }
        }
        return;
    }
    if (id == 0) { prefix = 0; mask = 0; need = kTopAtt; }
    __syncthreads();
    const int shifts[3] = {20, 8, 0}, bins[3] = {4096, 4096, 256};
    for (int p = 0; p < 3; ++p) {
        for (int i = id; i < bins[p]; i += 1024) hist[i] = 0;
        __syncthreads();
        const uint32_t pf = prefix, mk = mask;
        for (int n = id; n < nk; n += 1024) {
            const uint32_t u = ord_key(__ldg(s + n));
            if ((u & mk) == pf) atomicAdd(&hist[(u >> shifts[p]) & (bins[p] - 1)], 1);
        }
        __syncthreads();
        pick_bin_simple(bins[p], hi8_s, dummy_c);
        __syncthreads();
        if (id == 0) { prefix |= hi8_s << shifts[p]; mask |= (uint32_t) (bins[p] - 1) << shifts[p]; }
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int nd = need;
    for (int n = id; n < nk; n += 1024) {
        const uint32_t u = ord_key(__ldg(s + n));
        if (u > thr) sel[atomicAdd(&cnt, 1)] = n;
        else if (u == thr && atomicAdd(&eq, 1) < nd) sel[atomicAdd(&cnt, 1)] = n;
    }
}
/// Exact top-kTopAtt selection over non-negative FP16 (uint16_t) indexer scores: 2x less VRAM traffic (uint4 = 8 scores/load),
/// 12-bit top bin (h >> 3) + 3-bit sub-bin (h & 7) -> guaranteed exact in 2 scans (or 3 if >3072 ties in threshold bin).
__global__ void __launch_bounds__(1024) k_topsel16(const uint16_t* __restrict__ sc, const Ctl* C, int ctx, int* __restrict__ sels, int t0 = 0) {
    const int t = blockIdx.x, nk = C->pos + t0 + t + 1, id = threadIdx.x, lane = id & 31;
    if (nk <= kTopAtt) return;
    const uint16_t* s = sc + (size_t) t * ctx;
    int* sel = sels + (size_t) t * kTopAtt;
    constexpr int kTieMax = 3072;
    __shared__ int hist[4096], tie_n[kTieMax];
    __shared__ uint8_t tie_lo[kTieMax];
    __shared__ uint32_t bin0_s, sub0_s;
    __shared__ int need, cnt, eq, ntie, eq0_cnt, dummy_c;
    if (id == 0) { need = kTopAtt; cnt = 0; eq = 0; ntie = 0; eq0_cnt = 0; }
    for (int i = id; i < 4096; i += 1024) hist[i] = 0;
    __syncthreads();
    // Pass 1: uint4 vectorized scan (8 uint16 scores per 128-bit load)
    const int nk8 = nk >> 3;
    int z_loc = 0;
    auto bin_one = [&](uint32_t h) {
        const uint32_t b = h >> 3;
        if (b) atomicAdd(&hist[b], 1); else ++z_loc;
    };
    for (int i = id; i < nk8; i += 1024) {
        const uint4 v = __ldg((const uint4*) s + i);
        bin_one(v.x & 0xffffu); bin_one(v.x >> 16);
        bin_one(v.y & 0xffffu); bin_one(v.y >> 16);
        bin_one(v.z & 0xffffu); bin_one(v.z >> 16);
        bin_one(v.w & 0xffffu); bin_one(v.w >> 16);
    }
    for (int n = nk8 * 8 + id; n < nk; n += 1024) bin_one(__ldg(s + n));
#pragma unroll
    for (int d = 16; d; d >>= 1) z_loc += __shfl_xor_sync(0xffffffffu, z_loc, d);
    if (lane == 0 && z_loc) atomicAdd(&hist[0], z_loc);
    __syncthreads();
    if (id < 32) {
        int base = 0;
        for (int hi = 4096; hi > 0; hi -= 32) {
            const int b = hi - 1 - id, c = hist[b];
            int incl = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, incl, d); if (id >= d) incl += o; }
            const int tot = __shfl_sync(0xffffffffu, incl, 31);
            if (base + tot >= need) {
                const unsigned m = __ballot_sync(0xffffffffu, base + incl >= need);
                const int ln = __ffs(m) - 1, bin = hi - 1 - ln;
                const int before = __shfl_sync(0xffffffffu, incl - c, ln);
                const int c_bin = __shfl_sync(0xffffffffu, c, ln);
                if (id == 0) { need -= base + before; bin0_s = (uint32_t) bin; eq0_cnt = c_bin; }
                break;
            }
            base += tot;
        }
    }
    __syncthreads();
    const uint32_t b0 = bin0_s;
    const bool gather = eq0_cnt <= kTieMax;
    if (!gather && id < 8) hist[id] = 0;
    __syncthreads();
    // Pass 2: emit > b0 via warp-aggregated writes; gather == b0 (or count 8 sub-bins if > kTieMax ties)
    auto emit_one = [&](int idx, uint32_t h, bool valid) {
        const uint32_t b = h >> 3;
        const bool gt = valid && b > b0;
        const bool eqb = valid && b == b0;
        const unsigned mg = __ballot_sync(0xffffffffu, gt);
        if (mg) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&cnt, __popc(mg));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (gt) sel[base + __popc(mg & ((1u << lane) - 1u))] = idx;
        }
        if (gather) {
            const unsigned me = __ballot_sync(0xffffffffu, eqb);
            if (me) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&ntie, __popc(me));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (eqb) { const int k = base + __popc(me & ((1u << lane) - 1u)); tie_n[k] = idx; tie_lo[k] = (uint8_t) (h & 7u); }
            }
        } else if (eqb) {
            atomicAdd(&hist[h & 7u], 1);
        }
    };
    const int nk8_w = (nk8 + 31) & ~31;
    for (int i = id; i < nk8_w; i += 1024) {
        const bool valid = i < nk8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (valid) v = __ldg((const uint4*) s + i);
        const int b_idx = i * 8;
        emit_one(b_idx + 0, v.x & 0xffffu, valid); emit_one(b_idx + 1, v.x >> 16, valid);
        emit_one(b_idx + 2, v.y & 0xffffu, valid); emit_one(b_idx + 3, v.y >> 16, valid);
        emit_one(b_idx + 4, v.z & 0xffffu, valid); emit_one(b_idx + 5, v.z >> 16, valid);
        emit_one(b_idx + 6, v.w & 0xffffu, valid); emit_one(b_idx + 7, v.w >> 16, valid);
    }
    if (nk8 * 8 < nk) {
        const int n = nk8 * 8 + id;
        if (n < nk) {
            const uint32_t h = __ldg(s + n), b = h >> 3;
            if (b > b0) sel[atomicAdd(&cnt, 1)] = n;
            else if (b == b0) {
                if (gather) { const int k = atomicAdd(&ntie, 1); tie_n[k] = n; tie_lo[k] = (uint8_t) (h & 7u); }
                else atomicAdd(&hist[h & 7u], 1);
            }
        }
    }
    __syncthreads();
    if (need <= 0) return;
    if (gather) {
        const int nt = ntie;
        if (nt <= 0) return;
        if (id < 8) hist[id] = 0;
        __syncthreads();
        for (int k = id; k < nt; k += 1024) atomicAdd(&hist[tie_lo[k]], 1);
        __syncthreads();
        if (id == 0) {
            int rem = need;
            for (int sb = 7; sb >= 0; --sb) {
                if (hist[sb] >= rem) { sub0_s = (uint32_t) sb; need = rem; break; }
                rem -= hist[sb];
            }
        }
        __syncthreads();
        const uint32_t s0 = sub0_s;
        const int nd = need;
        for (int k = id; k < nt; k += 1024) {
            const uint32_t lo = tie_lo[k];
            if (lo > s0) sel[atomicAdd(&cnt, 1)] = tie_n[k];
            else if (lo == s0 && atomicAdd(&eq, 1) < nd) sel[atomicAdd(&cnt, 1)] = tie_n[k];
        }
    } else {
        if (id == 0) {
            int rem = need;
            for (int sb = 7; sb >= 0; --sb) {
                if (hist[sb] >= rem) { sub0_s = (uint32_t) sb; need = rem; break; }
                rem -= hist[sb];
            }
        }
        __syncthreads();
        const uint32_t thr16 = (b0 << 3) | sub0_s;
        const int nd = need;
        for (int n = id; n < nk; n += 1024) {
            const uint32_t h = __ldg(s + n);
            if ((h >> 3) == b0) {
                if (h > thr16) sel[atomicAdd(&cnt, 1)] = n;
                else if (h == thr16 && atomicAdd(&eq, 1) < nd) sel[atomicAdd(&cnt, 1)] = n;
            }
        }
    }
}
/// One block: 64 keys for the 16 query heads (8 warps, 2 heads each).  part: [chunk][head][max, sum, sum p v]
__global__ void k_att1(const float* __restrict__ qr, int ldr, const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ sels,
                       const Ctl* C, float* __restrict__ parts) {
    const int id = threadIdx.x, w = id >> 5, l = id & 31, c = blockIdx.x % kAttBlocks, t = blockIdx.x / kAttBlocks;
    const int nk = C->pos + t + 1, n = min(nk, kTopAtt);
    const int* sel = nk > kTopAtt ? sels + (size_t) t * kTopAtt : nullptr;
    const float* q = qr + (size_t) t * ldr;
    float* part = parts + (size_t) t * kAttBlocks * kAttPart;
    const int n0 = min(n, c * kAttChunk), n1 = min(n, n0 + kAttChunk);
    if (n0 >= n1) return;
    __shared__ float sc[16][kAttChunk];
    float q0[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) q0[h][j] = q[(w * 2 + h) * 256 + j * 32 + l];
    for (int i = n0; i < n1; ++i) {
        const __half* k = K + (long long) (sel ? sel[i] : i) * c_kvs;
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { const float x = __half2float(k[j * 32 + l]); a += x * q0[0][j]; b += x * q0[1][j]; }
        a = warp_sum(a); b = warp_sum(b);
        if (l == 0) sc[w * 2][i - n0] = a * 0.0625f, sc[w * 2 + 1][i - n0] = b * 0.0625f;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float* s = sc[w * 2 + h];
        float m = -INFINITY;
        for (int i = 0; i < n1 - n0; ++i) m = fmaxf(m, s[i]);
        float tot = 0.f, v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = 0.f;
        for (int i = n0; i < n1; ++i) {
            const float p = expf(s[i - n0] - m);
            const __half* x = V + (long long) (sel ? sel[i] : i) * c_kvs;
            tot += p;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] += p * __half2float(x[j * 32 + l]);
        }
        float* o = part + (size_t) c * kAttPart + (w * 2 + h) * 258;
        if (l == 0) o[0] = m, o[1] = tot;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[2 + j * 32 + l] = v[j];
    }
}
/// Version 2 of the chunk kernel: the chunk's 32 keys go to shared memory (rows of 129 words: no bank conflicts); lane =
/// key for the scores and the softmax of each warp's two heads, then thread = dimension for the values.  256 threads.
__global__ void __launch_bounds__(256) k_att1v(const float* __restrict__ qr, int ldr, const __half* __restrict__ K, const __half* __restrict__ V,
                                               const int* __restrict__ sels, const Ctl* C, float* __restrict__ parts, int t0 = 0) {
    const int id = threadIdx.x, w = id >> 5, l = id & 31, c = blockIdx.x % kAttBlocks, t = blockIdx.x / kAttBlocks;
    const int nk = C->pos + t0 + t + 1, n = min(nk, kTopAtt);
    const int* sel = nk > kTopAtt ? sels + (size_t) t * kTopAtt : nullptr;
    const int n0 = c * kAttChunk, cnt = min(n - n0, kAttChunk);
    if (cnt <= 0) return;
    __shared__ uint32_t kv[kAttChunk * 129];
    __shared__ float4 q4[16 * 64];
    __shared__ float p[16][kAttChunk];
    const float* q = qr + (size_t) t * ldr;
    for (int i = id; i < 16 * 64; i += 256) q4[i] = *(const float4*) (q + i * 4);
    for (int i = id; i < kAttChunk * 128; i += 256) {
        const int r = i >> 7, cw = i & 127;
        kv[r * 129 + cw] = r < cnt ? kv_word(K, sel ? sel[n0 + r] : n0 + r, cw, kKsOff) : 0u;
    }
    __syncthreads();
    {
        const float* qa = (const float*) q4 + (w * 2) * 256, *qb = qa + 256;
        const uint32_t* kr = kv + l * 129;
        float a = 0.f, b = 0.f;
#pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            const float2 x = __half22float2(*(const __half2*) (kr + d));
            a = fmaf(x.x, qa[2 * d], fmaf(x.y, qa[2 * d + 1], a));
            b = fmaf(x.x, qb[2 * d], fmaf(x.y, qb[2 * d + 1], b));
        }
        a = l < cnt ? a * 0.0625f : -INFINITY; b = l < cnt ? b * 0.0625f : -INFINITY;
        float ma = a, mb = b;
#pragma unroll
        for (int d = 16; d; d >>= 1) { ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, d)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, d)); }
        const float ea = l < cnt ? expf(a - ma) : 0.f, eb = l < cnt ? expf(b - mb) : 0.f;
        p[w * 2][l] = ea; p[w * 2 + 1][l] = eb;
        const float ta = warp_sum(ea), tb = warp_sum(eb);
        float* o = parts + (size_t) t * kAttBlocks * kAttPart + (size_t) c * kAttPart;
        if (l == 0) { o[(w * 2) * 258] = ma; o[(w * 2) * 258 + 1] = ta; o[(w * 2 + 1) * 258] = mb; o[(w * 2 + 1) * 258 + 1] = tb; }
    }
    __syncthreads();
    for (int i = id; i < kAttChunk * 128; i += 256) {
        const int r = i >> 7, cw = i & 127;
        kv[r * 129 + cw] = r < cnt ? kv_word(V, sel ? sel[n0 + r] : n0 + r, cw, kVsOff) : 0u;
    }
    __syncthreads();
    float v[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) v[h] = 0.f;
    const __half* vh = (const __half*) kv;
    for (int r = 0; r < cnt; ++r) {
        const float x = __half2float(vh[r * 258 + id]);
#pragma unroll
        for (int h = 0; h < 16; ++h) v[h] = fmaf(p[h][r], x, v[h]);
    }
    float* o = parts + (size_t) t * kAttBlocks * kAttPart + (size_t) c * kAttPart;
#pragma unroll
    for (int h = 0; h < 16; ++h) o[h * 258 + 2 + id] = v[h];
}
/// Version 3 (NC_ATT_SUB): a block takes SUB chunks of 32 keys in turn with a running softmax (max and sum per head,
/// the value sums rescaled), so a row writes kTopAtt / (32 SUB) partial results instead of 64.
template <int SUB>
__global__ void __launch_bounds__(256) k_att1s(const float* __restrict__ qr, int ldr, const __half* __restrict__ K, const __half* __restrict__ V,
                                               const int* __restrict__ sels, const Ctl* C, float* __restrict__ parts, int t0 = 0) {
    constexpr int NB = kTopAtt / (kAttChunk * SUB);
    const int id = threadIdx.x, w = id >> 5, l = id & 31, c = blockIdx.x % NB, t = blockIdx.x / NB;
    const int nk = C->pos + t0 + t + 1, n = min(nk, kTopAtt);
    const int* sel = nk > kTopAtt ? sels + (size_t) t * kTopAtt : nullptr;
    const int base = c * kAttChunk * SUB;
    if (base >= n) return;
    __shared__ uint32_t kv[kAttChunk * 129];
    __shared__ float4 q4[16 * 64];
    __shared__ float p[16][kAttChunk], al[16];
    const float* q = qr + (size_t) t * ldr;
    for (int i = id; i < 16 * 64; i += 256) q4[i] = *(const float4*) (q + i * 4);
    float v[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) v[h] = 0.f;
    float Ma = -INFINITY, Mb = -INFINITY, La = 0.f, Lb = 0.f;
    for (int s = 0; s < SUB; ++s) {
        const int n0 = base + s * kAttChunk, cnt = min(n - n0, kAttChunk);
        if (cnt <= 0) break;
        __syncthreads();
        for (int i = id; i < kAttChunk * 128; i += 256) {
            const int r = i >> 7, cw = i & 127;
            kv[r * 129 + cw] = r < cnt ? kv_word(K, sel ? sel[n0 + r] : n0 + r, cw, kKsOff) : 0u;
        }
        __syncthreads();
        {
            const float* qa = (const float*) q4 + (w * 2) * 256, *qb = qa + 256;
            const uint32_t* kr = kv + l * 129;
            float a = 0.f, b = 0.f;
#pragma unroll 8
            for (int d = 0; d < 128; ++d) {
                const float2 x = __half22float2(*(const __half2*) (kr + d));
                a = fmaf(x.x, qa[2 * d], fmaf(x.y, qa[2 * d + 1], a));
                b = fmaf(x.x, qb[2 * d], fmaf(x.y, qb[2 * d + 1], b));
            }
            a = l < cnt ? a * 0.0625f : -INFINITY; b = l < cnt ? b * 0.0625f : -INFINITY;
            float ma = a, mb = b;
#pragma unroll
            for (int d = 16; d; d >>= 1) { ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, d)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, d)); }
            const float na = fmaxf(Ma, ma), nb = fmaxf(Mb, mb);
            const float aa = expf(Ma - na), ab = expf(Mb - nb);   // 0 on the first chunk (Ma = -inf)
            const float ea = l < cnt ? expf(a - na) : 0.f, eb = l < cnt ? expf(b - nb) : 0.f;
            p[w * 2][l] = ea; p[w * 2 + 1][l] = eb;
            La = La * aa + warp_sum(ea); Lb = Lb * ab + warp_sum(eb);
            Ma = na; Mb = nb;
            if (l == 0) { al[w * 2] = aa; al[w * 2 + 1] = ab; }
        }
        __syncthreads();
        for (int i = id; i < kAttChunk * 128; i += 256) {
            const int r = i >> 7, cw = i & 127;
            kv[r * 129 + cw] = r < cnt ? kv_word(V, sel ? sel[n0 + r] : n0 + r, cw, kVsOff) : 0u;
        }
        __syncthreads();
        const __half* vh = (const __half*) kv;
#pragma unroll
        for (int h = 0; h < 16; ++h) v[h] *= al[h];
        for (int r = 0; r < cnt; ++r) {
            const float x = __half2float(vh[r * 258 + id]);
#pragma unroll
            for (int h = 0; h < 16; ++h) v[h] = fmaf(p[h][r], x, v[h]);
        }
    }
    float* o = parts + (size_t) t * kAttBlocks * kAttPart + (size_t) c * kAttPart;
    if (l == 0) { o[(w * 2) * 258] = Ma; o[(w * 2) * 258 + 1] = La; o[(w * 2 + 1) * 258] = Mb; o[(w * 2 + 1) * 258 + 1] = Lb; }
#pragma unroll
    for (int h = 0; h < 16; ++h) o[h * 258 + 2 + id] = v[h];
}
/// Version 4 (NC_ATTQ, 8-bit keys): the 16 query heads quantized per head to int8, scores by dp4a against the stored int8
/// keys; values: thread = (quarter of the chunk's keys, 4 dims) with the 16 heads' sums in registers.  Running softmax
/// over SUB chunks of 32 keys as in version 3.
template <int SUB>
__global__ void __launch_bounds__(256) k_att1q(const float* __restrict__ qr, int ldr, const __half* __restrict__ K, const __half* __restrict__ V,
                                               const int* __restrict__ sels, const Ctl* C, float* __restrict__ parts, int t0 = 0) {
    constexpr int NB = kTopAtt / (kAttChunk * SUB), KL = 68;
    const int id = threadIdx.x, w = id >> 5, l = id & 31, c = blockIdx.x % NB, t = blockIdx.x / NB;
    const int nk = C->pos + t0 + t + 1, n = min(nk, kTopAtt);
    const int* sel = nk > kTopAtt ? sels + (size_t) t * kTopAtt : nullptr;
    const int base = c * kAttChunk * SUB;
    if (base >= n) return;
    __shared__ __align__(16) int qq[16 * 64];          // [head][word] (4 KB)
    __shared__ __align__(16) uint32_t pq[16][8];       // [head][4-key group]: uint8 (0..255) quantized p*vsc (512 B)
    __shared__ float qsc[16], ksc[kAttChunk], vsc[kAttChunk], al[16], psc[16];
    __shared__ __align__(16) int kk[kAttChunk * KL];   // 8.7 KB
    __shared__ __align__(16) int vv[kAttChunk * 64];   // 8.2 KB (total smem ~21.8 KB -> 4 blocks/SM)
    {   // queries: thread = (head id / 16, 16 dims)
        const int h = id >> 4, part = id & 15;
        const float* q = qr + (size_t) t * ldr + h * 256 + part * 16;
        float v[16], m = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] = q[j]; m = fmaxf(m, fabsf(v[j])); }
#pragma unroll
        for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float inv = m > 1e-30f ? 127.f / m : 0.f;
#pragma unroll
        for (int wd = 0; wd < 4; ++wd) {
            int x = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) x |= (__float2int_rn(v[wd * 4 + j] * inv) & 0xff) << (8 * j);
            qq[h * 64 + part * 4 + wd] = x;
        }
        if (part == 0) qsc[h] = m / 127.f * 0.0625f;
    }
    float acc[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) acc[h] = 0.f;
    float Ma = -INFINITY, Mb = -INFINITY, La = 0.f, Lb = 0.f;
    const int dw = id >> 2;
    const uint32_t dsel = (uint32_t) (id & 3) | ((uint32_t) ((id & 3) + 4) << 4);   // 1 output dim per thread (0..255)
    for (int s = 0; s < SUB; ++s) {
        const int n0 = base + s * kAttChunk, cnt = min(n - n0, kAttChunk);
        if (cnt <= 0) break;
        __syncthreads();
        for (int i = id; i < kAttChunk * 16; i += 256) {   // 32 keys x 16 int4 (256 bytes) for K and for V
            const int r = i >> 4, c4 = i & 15;
            int4 kv4 = make_int4(0, 0, 0, 0), vv4 = make_int4(0, 0, 0, 0);
            if (r < cnt) {
                const long long row = (long long) (sel ? sel[n0 + r] : n0 + r) * c_kvs;
                kv4 = __ldg((const int4*) ((const int8_t*) K + row) + c4);
                vv4 = __ldg((const int4*) ((const int8_t*) V + row) + c4);
                if (c4 == 0) { ksc[r] = __ldg((const float*) ((const int8_t*) K + row + kKsOff)); vsc[r] = __ldg((const float*) ((const int8_t*) V + row + kVsOff)); }
            }
            *(int4*) (kk + r * KL + c4 * 4) = kv4;
            *(int4*) (vv + r * 64 + c4 * 4) = vv4;
        }
        __syncthreads();
        {   // scores: warp w = heads 2w, 2w + 1; lane = key
            const int* kr = kk + l * KL;
            const int* qa = qq + (w * 2) * 64, *qb = qa + 64;
            int a = 0, b = 0;
#pragma unroll 4
            for (int c4 = 0; c4 < 16; ++c4) {
                const int4 x = *(const int4*) (kr + c4 * 4), ya = *(const int4*) (qa + c4 * 4), yb = *(const int4*) (qb + c4 * 4);
                a = __dp4a(x.x, ya.x, __dp4a(x.y, ya.y, __dp4a(x.z, ya.z, __dp4a(x.w, ya.w, a))));
                b = __dp4a(x.x, yb.x, __dp4a(x.y, yb.y, __dp4a(x.z, yb.z, __dp4a(x.w, yb.w, b))));
            }
            const float sk = l < cnt ? ksc[l] : 0.f;
            float fa = l < cnt ? (float) a * qsc[w * 2] * sk : -INFINITY, fb = l < cnt ? (float) b * qsc[w * 2 + 1] * sk : -INFINITY;
            float ma = fa, mb = fb;
#pragma unroll
            for (int d = 16; d; d >>= 1) { ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, d)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, d)); }
            const float na = fmaxf(Ma, ma), nb = fmaxf(Mb, mb);
            const float aa = expf(Ma - na), ab = expf(Mb - nb);
            const float ea = l < cnt ? expf(fa - na) : 0.f, eb = l < cnt ? expf(fb - nb) : 0.f;
            const float vs = l < cnt ? vsc[l] : 0.f;
            const float pa = ea * vs, pb = eb * vs;
            float pma = pa, pmb = pb;
#pragma unroll
            for (int d = 16; d; d >>= 1) { pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, d)); pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, d)); }
            uint32_t qa8 = (uint32_t) __float2int_rn(pma > 1e-30f ? pa * (255.f / pma) : 0.f);
            uint32_t qb8 = (uint32_t) __float2int_rn(pmb > 1e-30f ? pb * (255.f / pmb) : 0.f);
            qa8 |= __shfl_down_sync(0xffffffffu, qa8, 1) << 8;
            qa8 |= __shfl_down_sync(0xffffffffu, qa8, 2) << 16;
            qb8 |= __shfl_down_sync(0xffffffffu, qb8, 1) << 8;
            qb8 |= __shfl_down_sync(0xffffffffu, qb8, 2) << 16;
            if ((l & 3) == 0) { pq[w * 2][l >> 2] = qa8; pq[w * 2 + 1][l >> 2] = qb8; }
            La = La * aa + warp_sum(ea); Lb = Lb * ab + warp_sum(eb);
            Ma = na; Mb = nb;
            if (l == 0) { al[w * 2] = aa; al[w * 2 + 1] = ab; psc[w * 2] = pma * (1.f / 255.f); psc[w * 2 + 1] = pmb * (1.f / 255.f); }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 16; ++h) acc[h] *= al[h];
        int sum[16];
#pragma unroll
        for (int h = 0; h < 16; ++h) sum[h] = 0;
        const int nkg = (cnt + 3) >> 2;
        for (int kg = 0; kg < nkg; ++kg) {
            const uint32_t r0 = (uint32_t) vv[(kg * 4 + 0) * 64 + dw];
            const uint32_t r1 = (uint32_t) vv[(kg * 4 + 1) * 64 + dw];
            const uint32_t r2 = (uint32_t) vv[(kg * 4 + 2) * 64 + dw];
            const uint32_t r3 = (uint32_t) vv[(kg * 4 + 3) * 64 + dw];
            const uint32_t b01 = __byte_perm(r0, r1, dsel);
            const uint32_t b23 = __byte_perm(r2, r3, dsel);
            const int v4 = (int) __byte_perm(b01, b23, 0x5410u);
#pragma unroll
            for (int h = 0; h < 16; ++h) sum[h] = nc_dp4a_su(v4, pq[h][kg], sum[h]);
        }
#pragma unroll
        for (int h = 0; h < 16; ++h) acc[h] = fmaf((float) sum[h], psc[h], acc[h]);
    }
    float* o = parts + (size_t) t * kAttBlocks * kAttPart + (size_t) c * kAttPart;
    if (l == 0) { o[(w * 2) * 258] = Ma; o[(w * 2) * 258 + 1] = La; o[(w * 2 + 1) * 258] = Mb; o[(w * 2 + 1) * 258 + 1] = Lb; }
#pragma unroll
    for (int h = 0; h < 16; ++h) o[h * 258 + 2 + id] = acc[h];
}
/// Zeroes one layer's keys (K, V, IK and their scales: `bytes` per position) at positions C->pos .. C->pos + T - 1.
__global__ void k_kvzero(__half* __restrict__ K, const Ctl* C, int bytes) {
    int8_t* p = (int8_t*) K + (long long) (C->pos + blockIdx.x) * c_kvs * (c_kv8 ? 1 : 2);
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) ((int*) p)[i] = 0;
}
/// Joins the chunks: o[16 * 256].  One block per head, 256 threads (warp 0 computes expf/norm once in smem).
__global__ void k_att2(const float* __restrict__ parts, const Ctl* C, float* __restrict__ os, int t0 = 0, int per = kAttChunk) {
    const int h = blockIdx.x % 16, t = blockIdx.x / 16, i = threadIdx.x;
    const int nc = (min(C->pos + t0 + t + 1, kTopAtt) + per - 1) / per;
    const float* part = parts + (size_t) t * kAttBlocks * kAttPart + h * 258;
    float* o = os + (size_t) t * 4096;
    __shared__ float w[kAttBlocks];
    if (i < 32) {
        float m = -INFINITY;
        for (int c = i; c < nc; c += 32) m = fmaxf(m, part[(size_t) c * kAttPart]);
#pragma unroll
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        float tot = 0.f;
        for (int c = i; c < nc; c += 32) {
            const float* p = part + (size_t) c * kAttPart;
            const float e = expf(p[0] - m);
            w[c] = e;
            tot += e * p[1];
        }
        tot = warp_sum(tot);
        const float inv = tot > 0.f ? 1.f / tot : 0.f;
        for (int c = i; c < nc; c += 32) w[c] *= inv;
    }
    __syncthreads();
    float v = 0.f;
    for (int c = 0; c < nc; ++c) v = fmaf(w[c], part[(size_t) c * kAttPart + 2 + i], v);
    o[h * 256 + i] = v;
}
/// Parallel batched k_att1q<4> for B concurrent decode slots (kv8=true, supports shared read-only prefix KV): grid = B * NB.
template <int SUB>
__global__ void __launch_bounds__(256) k_att1q_b(const float* __restrict__ qr, int ldr, const BatchPtrs* __restrict__ BP, int ai,
                                                 const int* __restrict__ sels, const Ctl* C_b, float* __restrict__ parts) {
    constexpr int NB = kTopAtt / (kAttChunk * SUB), KL = 68;
    const int id = threadIdx.x, w = id >> 5, l = id & 31, c = blockIdx.x % NB, t = blockIdx.x / NB;
    const int nk = C_b[t].pos + 1, n = min(nk, kTopAtt);
    const int* sel = nk > kTopAtt ? sels + (size_t) t * kTopAtt : nullptr;
    const int base = c * kAttChunk * SUB;
    if (base >= n) return;
    const BatchKvPtrs& kp = BP->kv[ai];
    const int sh_len = kp.sh_len[t];
    const int8_t* K_priv = (const int8_t*) kp.base[t];
    const int8_t* V_priv = K_priv + 256;
    const int8_t* K_sh = kp.sh_base[t] ? (const int8_t*) kp.sh_base[t] : nullptr;
    const int8_t* V_sh = K_sh ? (K_sh + 256) : nullptr;
    __shared__ __align__(16) int qq[16 * 64];
    __shared__ __align__(16) uint32_t pq[16][8];
    __shared__ float qsc[16], ksc[kAttChunk], vsc[kAttChunk], al[16], psc[16];
    __shared__ __align__(16) int kk[kAttChunk * KL];
    __shared__ __align__(16) int vv[kAttChunk * 64];
    {
        const int h = id >> 4, part = id & 15;
        const float* q = qr + (size_t) t * ldr + h * 256 + part * 16;
        float v[16], m = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] = q[j]; m = fmaxf(m, fabsf(v[j])); }
#pragma unroll
        for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float inv = m > 1e-30f ? 127.f / m : 0.f;
#pragma unroll
        for (int wd = 0; wd < 4; ++wd) {
            int x = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) x |= (__float2int_rn(v[wd * 4 + j] * inv) & 0xff) << (8 * j);
            qq[h * 64 + part * 4 + wd] = x;
        }
        if (part == 0) qsc[h] = m / 127.f * 0.0625f;
    }
    float acc[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) acc[h] = 0.f;
    float Ma = -INFINITY, Mb = -INFINITY, La = 0.f, Lb = 0.f;
    const int dw = id >> 2;
    const uint32_t dsel = (uint32_t) (id & 3) | ((uint32_t) ((id & 3) + 4) << 4);
    for (int s = 0; s < SUB; ++s) {
        const int n0 = base + s * kAttChunk, cnt = min(n - n0, kAttChunk);
        if (cnt <= 0) break;
        __syncthreads();
        for (int i = id; i < kAttChunk * 16; i += 256) {
            const int r = i >> 4, c4 = i & 15;
            int4 kv4 = make_int4(0, 0, 0, 0), vv4 = make_int4(0, 0, 0, 0);
            if (r < cnt) {
                const int idx = sel ? sel[n0 + r] : (n0 + r);
                const bool in_sh = idx < sh_len;
                const long long row = (long long) (in_sh ? idx : (idx - sh_len)) * c_kvs;
                const int8_t* Kr = in_sh ? K_sh : K_priv;
                const int8_t* Vr = in_sh ? V_sh : V_priv;
                kv4 = __ldg((const int4*) (Kr + row) + c4);
                vv4 = __ldg((const int4*) (Vr + row) + c4);
                if (c4 == 0) { ksc[r] = __ldg((const float*) (Kr + row + kKsOff)); vsc[r] = __ldg((const float*) (Vr + row + kVsOff)); }
            }
            *(int4*) (kk + r * KL + c4 * 4) = kv4;
            *(int4*) (vv + r * 64 + c4 * 4) = vv4;
        }
        __syncthreads();
        {
            const int* kr = kk + l * KL;
            const int* qa = qq + (w * 2) * 64, *qb = qa + 64;
            int a = 0, b = 0;
#pragma unroll 4
            for (int c4 = 0; c4 < 16; ++c4) {
                const int4 x = *(const int4*) (kr + c4 * 4), ya = *(const int4*) (qa + c4 * 4), yb = *(const int4*) (qb + c4 * 4);
                a = __dp4a(x.x, ya.x, __dp4a(x.y, ya.y, __dp4a(x.z, ya.z, __dp4a(x.w, ya.w, a))));
                b = __dp4a(x.x, yb.x, __dp4a(x.y, yb.y, __dp4a(x.z, yb.z, __dp4a(x.w, yb.w, b))));
            }
            const float sk = l < cnt ? ksc[l] : 0.f;
            float fa = l < cnt ? (float) a * qsc[w * 2] * sk : -INFINITY, fb = l < cnt ? (float) b * qsc[w * 2 + 1] * sk : -INFINITY;
            float ma = fa, mb = fb;
#pragma unroll
            for (int d = 16; d; d >>= 1) { ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, d)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, d)); }
            const float na = fmaxf(Ma, ma), nb = fmaxf(Mb, mb);
            const float aa = expf(Ma - na), ab = expf(Mb - nb);
            const float ea = l < cnt ? expf(fa - na) : 0.f, eb = l < cnt ? expf(fb - nb) : 0.f;
            const float vs = l < cnt ? vsc[l] : 0.f;
            const float pa = ea * vs, pb = eb * vs;
            float pma = pa, pmb = pb;
#pragma unroll
            for (int d = 16; d; d >>= 1) { pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, d)); pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, d)); }
            uint32_t qa8 = (uint32_t) __float2int_rn(pma > 1e-30f ? pa * (255.f / pma) : 0.f);
            uint32_t qb8 = (uint32_t) __float2int_rn(pmb > 1e-30f ? pb * (255.f / pmb) : 0.f);
            qa8 |= __shfl_down_sync(0xffffffffu, qa8, 1) << 8;
            qa8 |= __shfl_down_sync(0xffffffffu, qa8, 2) << 16;
            qb8 |= __shfl_down_sync(0xffffffffu, qb8, 1) << 8;
            qb8 |= __shfl_down_sync(0xffffffffu, qb8, 2) << 16;
            if ((l & 3) == 0) { pq[w * 2][l >> 2] = qa8; pq[w * 2 + 1][l >> 2] = qb8; }
            La = La * aa + warp_sum(ea); Lb = Lb * ab + warp_sum(eb);
            Ma = na; Mb = nb;
            if (l == 0) { al[w * 2] = aa; al[w * 2 + 1] = ab; psc[w * 2] = pma * (1.f / 255.f); psc[w * 2 + 1] = pmb * (1.f / 255.f); }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 16; ++h) acc[h] *= al[h];
        int sum[16];
#pragma unroll
        for (int h = 0; h < 16; ++h) sum[h] = 0;
        const int nkg = (cnt + 3) >> 2;
        for (int kg = 0; kg < nkg; ++kg) {
            const uint32_t r0 = (uint32_t) vv[(kg * 4 + 0) * 64 + dw];
            const uint32_t r1 = (uint32_t) vv[(kg * 4 + 1) * 64 + dw];
            const uint32_t r2 = (uint32_t) vv[(kg * 4 + 2) * 64 + dw];
            const uint32_t r3 = (uint32_t) vv[(kg * 4 + 3) * 64 + dw];
            const uint32_t b01 = __byte_perm(r0, r1, dsel);
            const uint32_t b23 = __byte_perm(r2, r3, dsel);
            const int v4 = (int) __byte_perm(b01, b23, 0x5410u);
#pragma unroll
            for (int h = 0; h < 16; ++h) sum[h] = nc_dp4a_su(v4, pq[h][kg], sum[h]);
        }
#pragma unroll
        for (int h = 0; h < 16; ++h) acc[h] = fmaf((float) sum[h], psc[h], acc[h]);
    }
    float* o = parts + (size_t) t * kAttBlocks * kAttPart + (size_t) c * kAttPart;
    if (l == 0) { o[(w * 2) * 258] = Ma; o[(w * 2) * 258 + 1] = La; o[(w * 2 + 1) * 258] = Mb; o[(w * 2 + 1) * 258 + 1] = Lb; }
#pragma unroll
    for (int h = 0; h < 16; ++h) o[h * 258 + 2 + id] = acc[h];
}
/// Parallel batched k_att2 for B concurrent decode slots: grid = B * 16, 256 threads (warp 0 computes expf/norm once in smem).
__global__ void k_att2_b(const float* __restrict__ parts, const Ctl* C_b, float* __restrict__ os, int per = kAttChunk) {
    const int h = blockIdx.x % 16, t = blockIdx.x / 16, i = threadIdx.x;
    const int nc = (min(C_b[t].pos + 1, kTopAtt) + per - 1) / per;
    const float* part = parts + (size_t) t * kAttBlocks * kAttPart + h * 258;
    float* o = os + (size_t) t * 4096;
    __shared__ float w[kAttBlocks];
    if (i < 32) {
        float m = -INFINITY;
        for (int c = i; c < nc; c += 32) m = fmaxf(m, part[(size_t) c * kAttPart]);
#pragma unroll
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        float tot = 0.f;
        for (int c = i; c < nc; c += 32) {
            const float* p = part + (size_t) c * kAttPart;
            const float e = expf(p[0] - m);
            w[c] = e;
            tot += e * p[1];
        }
        tot = warp_sum(tot);
        const float inv = tot > 0.f ? 1.f / tot : 0.f;
        for (int c = i; c < nc; c += 32) w[c] *= inv;
    }
    __syncthreads();
    float v = 0.f;
    for (int c = 0; c < nc; ++c) v = fmaf(w[c], part[(size_t) c * kAttPart + 2 + i], v);
    o[h * 256 + i] = v;
}

// ---- the latent MoE ----------------------------------------------------------------------------------------------
/// NC_TL timing test: (kind, %globaltimer) pairs, kind 0 = a router signalled, 1 = k_moe_fin starts, 2 = it saw the host.
__device__ unsigned long long g_tl[4096][2];
__device__ int g_tl_n;
__device__ int g_tl_on;
__device__ __forceinline__ void tl_mark(int kind) {
    if (!g_tl_on) return;
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    const int i = atomicAdd(&g_tl_n, 1);
    if (i < 4096) { g_tl[i][0] = (unsigned long long) kind; g_tl[i][1] = t; }
}
/// Top 10 of sigmoid(logit) + bias, the weights, the split between VRAM and the host, and the message to the host.
/// rt: [T][1280], 512 logits then the latent.  ent_slot / ent_w: [T][10]; acc is cleared.
__global__ void k_route(const float* __restrict__ rt, const float* __restrict__ bias, const int16_t* __restrict__ slot, HostOut* H,
                        const Ctl* C, int* __restrict__ ent_slot, float* __restrict__ ent_w, float* __restrict__ acc, int* __restrict__ ent_exp = nullptr, bool sig = true,
                        float skip_thr = 0.f, int max_skip = 0, bool renorm = false, int* __restrict__ rt_q = nullptr, float* __restrict__ rt_d = nullptr) {
    __shared__ float sk[4], sv[kTopK];
    __shared__ int si[4], top[kTopK];
    const int t = blockIdx.x, id = threadIdx.x;   // 128 threads
    const float* r = rt + (size_t) t * 1280;
#ifdef NC_ROUTE_V1
    float key[4], val[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        val[j] = 1.f / (1.f + expf(-r[j * 128 + id]));
        key[j] = val[j] + bias[j * 128 + id];
    }
    for (int n = 0; n < kTopK; ++n) {
        int b = 0;
#pragma unroll
        for (int j = 1; j < 4; ++j) if (key[j] > key[b]) b = j;
        float k = key[b];
        int e = b * 128 + id;
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float k2 = __shfl_xor_sync(0xffffffffu, k, d);
            const int e2 = __shfl_xor_sync(0xffffffffu, e, d);
            if (k2 > k || (k2 == k && e2 < e)) k = k2, e = e2;
        }
        if ((id & 31) == 0) sk[id >> 5] = k, si[id >> 5] = e;
        __syncthreads();
        k = sk[0]; e = si[0];
#pragma unroll
        for (int g = 1; g < 4; ++g) if (sk[g] > k || (sk[g] == k && si[g] < e)) k = sk[g], e = si[g];
        if ((e & 127) == id) {
            top[n] = e; sv[n] = val[e >> 7];
            key[e >> 7] = -INFINITY;
        }
        __syncthreads();
    }
#else
    // version 2: warp 0 picks the 10 best keys (16 per lane, no barrier between picks) while warps 1-3 copy the latent
    // input to the host; same order and ties as version 1 (the larger key, then the lower expert)
    __shared__ float skey[512], sval[512];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = 1.f / (1.f + expf(-r[j * 128 + id]));
        sval[j * 128 + id] = v; skey[j * 128 + id] = v + bias[j * 128 + id];
    }
    __syncthreads();
    if (id < 32) {
        uint64_t u[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = j * 32 + id;
            const uint32_t kb = __float_as_uint(skey[e]), ok = kb & 0x80000000u ? ~kb : kb | 0x80000000u;
            u[j] = ((uint64_t) ok << 32) | (uint32_t) (511 - e);
        }
        uint64_t best = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) best = u[j] > best ? u[j] : best;
        for (int n = 0; n < kTopK; ++n) {
            uint64_t m = best;
#pragma unroll
            for (int d = 16; d; d >>= 1) { const uint64_t o = __shfl_xor_sync(0xffffffffu, m, d); m = o > m ? o : m; }
            const int e = 511 - (int) (uint32_t) m;
            if (id == 0) { top[n] = e; sv[n] = sval[e]; }
            if ((e & 31) == id) {   // the owner drops it and finds its next best
                best = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) { if (u[j] == m) u[j] = 0; best = u[j] > best ? u[j] : best; }
            }
        }
    } else {
        // Fused int8 quantization once on GPU -> written directly as Act1 (960 B/tok vs 3072 B FP32: 3.2x less PCIe, zero CPU quant<kLat>!)
        // and to rt_q/rt_d for VRAM experts (eliminates k_quant_rt & 16x quant_x8 in k_exp1q).
        int* hq4 = (int*) H->a1[t].q;
        const float4* r4 = (const float4*) (r + 512);
        float4* a4 = (float4*) (acc + t * kLat);
        const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
        int* rq = rt_q ? rt_q + (size_t) t * (kLat / 4) : nullptr;
        float* rd = rt_d ? rt_d + (size_t) t * (kLat / 32) : nullptr;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = (id - 32) + pass * 96;
            const float4 v = r4[i];
            a4[i] = z4;
            float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            const float inv = m > 1e-30f ? 127.f / m : 0.f;
            const int a = __float2int_rn(v.x * inv), b = __float2int_rn(v.y * inv), c = __float2int_rn(v.z * inv), e = __float2int_rn(v.w * inv);
            const int q4 = (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((e & 0xff) << 24);
            hq4[i] = q4;
            if (rq) {
                rq[i] = q4;
                if ((i & 7) == 0) rd[i >> 3] = m * (1.f / 127.f);
            }
            int sq = a + b + c + e;
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            if ((i & 7) == 0) {
                H->a1[t].s[i >> 3] = m * (0.5f / 127.f);
                H->a1[t].c[i >> 3] = 12 * sq;
            }
        }
    }
    __syncthreads();
#endif
    // Warp 0 finishes the kTopK = 10 weights & writes H->id/w/t_route without extra block barriers.
    if (id < 32) {
        float w = 0.f;
        int e = 0, sl = -1;
        if (id < kTopK) {
            e = top[id]; sl = slot[e];
            float s = 0.f;
#pragma unroll
            for (int n = 0; n < kTopK; ++n) s += sv[n];
            w = sv[id] / s * 3.16f;
        }
        if (max_skip > 0) {
            __shared__ float sw[kTopK];
            __shared__ int scand[kTopK], sskip[kTopK];
            if (id < kTopK) { sw[id] = w; scand[id] = sl < 0 && w < skip_thr; }
            __syncwarp();
            if (id < kTopK) {
                int rank = 0;
#pragma unroll
                for (int n = 0; n < kTopK; ++n) rank += scand[n] && (sw[n] < sw[id] || (sw[n] == sw[id] && n < id));
                sskip[id] = scand[id] && rank < max_skip;
            }
            __syncwarp();
            if (id < kTopK) {
                float kept = 0.f;
#pragma unroll
                for (int n = 0; n < kTopK; ++n) kept += sskip[n] ? 0.f : sw[n];
                w = sskip[id] ? 0.f : sw[id] * (renorm ? 3.16f / kept : 1.f);
            }
        }
        if (id < kTopK) {
            ent_slot[t * kTopK + id] = sl;
            if (ent_exp) ent_exp[t * kTopK + id] = e;
            ent_w[t * kTopK + id] = w;
            H->w[t][id] = w;
            H->id[t][id] = sl >= 0 ? -1 - e : e;
        }
        if (id == 0 && t == 0) { tl_mark(0); unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); H->t_route = g; }
    }
#ifdef NC_ROUTE_V1
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        H->lat[t][j * 128 + id] = r[512 + j * 128 + id];
        acc[t * kLat + j * 128 + id] = 0.f;
    }
#endif
    __threadfence_system();
    __syncthreads();
    if (id == 0 && sig) H->seq[t] = C->seq;
}
/// Top kPred experts by routing key (sigmoid + bias) for each token, then the signal.  128 threads per token.
__global__ void k_pred(const float* __restrict__ rt, const float* __restrict__ bias, HostPred* P, const Ctl* C, int T) {
    __shared__ float sk[4];
    __shared__ int si[4];
    const int id = threadIdx.x;
    for (int t = 0; t < T; ++t) {
        const float* r = rt + (size_t) t * 1280;
        float key[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) key[j] = 1.f / (1.f + expf(-r[j * 128 + id])) + bias[j * 128 + id];
        for (int n = 0; n < kPred; ++n) {
            int b = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j) if (key[j] > key[b]) b = j;
            float k = key[b];
            int e = b * 128 + id;
#pragma unroll
            for (int d = 16; d; d >>= 1) {
                const float k2 = __shfl_xor_sync(0xffffffffu, k, d);
                const int e2 = __shfl_xor_sync(0xffffffffu, e, d);
                if (k2 > k || (k2 == k && e2 < e)) k = k2, e = e2;
            }
            if ((id & 31) == 0) sk[id >> 5] = k, si[id >> 5] = e;
            __syncthreads();
            k = sk[0]; e = si[0];
#pragma unroll
            for (int g = 1; g < 4; ++g) if (sk[g] > k || (sk[g] == k && si[g] < e)) k = sk[g], e = si[g];
            if ((e & 127) == id) key[e >> 7] = -INFINITY;
            if (id == 0) P->id[t][n] = e;
            __syncthreads();
        }
    }
    __threadfence_system();
    if (id == 0) P->seq = C->seq;
}
/// The card's PCIe lane: up to Z experts the host would compute (the first misses, by order) are read by the card from
/// page-locked host memory instead, while the host computes the rest.  Their entries get kZcBase + expert; then the
/// message to the host goes out.  One thread.
constexpr int kZcBase = 100000;
__global__ void k_zc(int* __restrict__ ent_slot, const int* __restrict__ ent_exp, HostOut* H, const Ctl* C, int T, int Z, int lim) {
    if (threadIdx.x != 0) return;
    int ch[8], n = 0;
    for (int e = 0; e < T * kTopK && n < Z; ++e) {
        const int x = ent_exp[e];
        if (ent_slot[e] >= 0 || x >= lim) continue;
        bool dup = false;
        for (int j = 0; j < n; ++j) dup |= ch[j] == x;
        if (!dup) ch[n++] = x;
    }
    for (int e = 0; e < T * kTopK; ++e) {
        if (ent_slot[e] >= 0) continue;
        const int x = ent_exp[e];
        for (int j = 0; j < n; ++j)
            if (ch[j] == x) { ent_slot[e] = kZcBase + x; H->id[e / kTopK][e % kTopK] = -1 - x; }
    }
    __threadfence_system();
    for (int t = 0; t < T; ++t) H->seq[t] = C->seq;
}
/// The host records are registered in pieces of kZcPiece experts, each with its own card address (zt).
constexpr int kZcPiece = 320;
__device__ __forceinline__ const uint8_t* rec_of(const uint8_t* pool, const uint8_t* const* zt, int lb, int sl) {
    if (sl < kZcBase) return pool + (size_t) sl * kRec;
    const int i = lb + sl - kZcBase;
    return zt[i / kZcPiece] + (size_t) (i % kZcPiece) * kRec;
}
/// The MXFP4 code in the low nibble `s` bits up as value * 2^-126 (exact: the small codes are subnormal floats)
__device__ __forceinline__ float fp4(uint32_t w, int s) {
    const uint32_t m = s <= 22 ? w << (22 - s) : w >> (s - 22), g = w << (28 - s);
    return __uint_as_float((m & 0x01c00000u) | (g & 0x80000000u));
}
/// One row's blocks [b0, b1) of an expert matrix with CB blocks per row.  x is scaled by 2^100; so is the result / 2^26.
__device__ __forceinline__ float exp_row(const uint8_t* codes, const uint8_t* sc, int CB, int row, int b0, int b1, const float* x) {
    const uint32_t* c = (const uint32_t*) (codes + (size_t) (row >> 4) * CB * 256) + (row & 15) + b0 * 64;
    const uint8_t* s = sc + (size_t) (row >> 4) * CB * 16 + (row & 15) + b0 * 16;
    float y = 0.f;
    for (int b = b0; b < b1; ++b, c += 64, s += 16) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = c[16 * k];
            const float4 l = *(const float4*) (x + b * 32 + k * 8), h = *(const float4*) (x + b * 32 + k * 8 + 4);
            a = fmaf(fp4(w, 0), l.x, fmaf(fp4(w, 8), l.y, fmaf(fp4(w, 16), l.z, fmaf(fp4(w, 24), l.w, a))));
            a = fmaf(fp4(w, 4), h.x, fmaf(fp4(w, 12), h.y, fmaf(fp4(w, 20), h.z, fmaf(fp4(w, 28), h.w, a))));
        }
        y += a * __uint_as_float((uint32_t) *s << 23);
    }
    return y;
}
constexpr float kUp = 1.2676506002282294e30f, kDown = 67108864.f;   // 2^100, 2^26
__global__ void k_exp1(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ rt, float* __restrict__ h) {
    const int e = blockIdx.x / 16, sl = ent_slot[e];
    if (sl < 0) return;
    __shared__ float4 x4[kLat / 4];
    float* x = (float*) x4;
    const float* r = rt + (size_t) (e / kTopK) * 1280 + 512;
    for (int i = threadIdx.x; i < kLat; i += 256) x[i] = r[i] * kUp;
    __syncthreads();
    const int row = (blockIdx.x % 16) * 256 + threadIdx.x;
    const uint8_t* p = pool + (size_t) sl * kRec;
    h[(size_t) e * kHid + row] = crelu2(exp_row(p, p + kW1Codes, 24, row, 0, 24, x) * kDown);
}
constexpr int kE2Parts = 4;
__global__ void k_exp2(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ ent_w,
                       const float* __restrict__ h, float* __restrict__ acc) {
    const int e = blockIdx.x / (3 * kE2Parts), sl = ent_slot[e], z = blockIdx.x % (3 * kE2Parts);
    if (sl < 0) return;
    __shared__ float4 x4[kHid / kE2Parts / 4];
    float* x = (float*) x4;
    constexpr int n = kHid / kE2Parts, nb = n / 32;
    const int part = z / 3, row = (z % 3) * 256 + threadIdx.x;
    const float* hh = h + (size_t) e * kHid + part * n;
    for (int i = threadIdx.x; i < n; i += 256) x[i] = hh[i] * kUp;
    __syncthreads();
    const uint8_t* p = pool + (size_t) sl * kRec + kRec / 2;
    const float y = exp_row(p, p + kW1Codes, 128, row, part * nb, (part + 1) * nb, x - part * n);
    atomicAdd(acc + (size_t) (e / kTopK) * kLat + row, y * kDown * ent_w[e]);
}
/// Shared experts across the window's tokens: one block group per distinct expert (the first entry that names it), its
/// weights read and decoded once for the n <= kGrp tokens that chose it.  x: [kGrp][ldx], y[j] for token j of the list.
constexpr int kGrp = 8, kGrpMax = 32;   // tokens per expert read: the float kernels / the dp4a GEMM kernels (NC_GRP)
#ifndef EXP_UNROLL
#define EXP_UNROLL 1
#endif
template <int N>
__device__ __forceinline__ void exp_rowsN(const uint8_t* codes, const uint8_t* sc, int CB, int row, int b0, int b1, const float* x, int ldx,
                                          float (&y)[kGrp]) {
    const uint32_t* c = (const uint32_t*) (codes + (size_t) (row >> 4) * CB * 256) + (row & 15) + b0 * 64;
    const uint8_t* s = sc + (size_t) (row >> 4) * CB * 16 + (row & 15) + b0 * 16;
#pragma unroll
    for (int j = 0; j < kGrp; ++j) y[j] = 0.f;
#pragma unroll EXP_UNROLL
    for (int b = b0; b < b1; ++b, c += 64, s += 16) {
        float a[N];
#pragma unroll
        for (int j = 0; j < N; ++j) a[j] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = c[16 * k];
            const float f0 = fp4(w, 0), f1 = fp4(w, 8), f2 = fp4(w, 16), f3 = fp4(w, 24), f4 = fp4(w, 4), f5 = fp4(w, 12), f6 = fp4(w, 20), f7 = fp4(w, 28);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                    const float* xj = x + j * ldx + b * 32 + k * 8;
                    const float4 l = *(const float4*) xj, h = *(const float4*) (xj + 4);
                    a[j] = fmaf(f0, l.x, fmaf(f1, l.y, fmaf(f2, l.z, fmaf(f3, l.w, a[j]))));
                    a[j] = fmaf(f4, h.x, fmaf(f5, h.y, fmaf(f6, h.z, fmaf(f7, h.w, a[j]))));
                }
        }
        const float sv = __uint_as_float((uint32_t) *s << 23);
#pragma unroll
        for (int j = 0; j < N; ++j) y[j] = fmaf(a[j], sv, y[j]);
    }
}
__device__ __forceinline__ void exp_rows(const uint8_t* codes, const uint8_t* sc, int CB, int row, int b0, int b1, const float* x, int ldx, int n,
                                         float (&y)[kGrp]) {
    switch (n) {
        case 1: exp_rowsN<1>(codes, sc, CB, row, b0, b1, x, ldx, y); break;
        case 2: exp_rowsN<2>(codes, sc, CB, row, b0, b1, x, ldx, y); break;
        case 3: exp_rowsN<3>(codes, sc, CB, row, b0, b1, x, ldx, y); break;
        case 4: exp_rowsN<4>(codes, sc, CB, row, b0, b1, x, ldx, y); break;
        case 5: case 6: exp_rowsN<6>(codes, sc, CB, row, b0, b1, x, ldx, y); break;
        default: exp_rowsN<8>(codes, sc, CB, row, b0, b1, x, ldx, y); break;
    }
}
/// The entries that share entry e's slot, if e starts a group of up to kGrp of them (the 1st, 9th, ... to name the
/// slot); 0 otherwise.  ne = T * kTopK.
/// Long windows: the groups of up to GS entries per VRAM slot, compacted into [0, *grp_cnt) (one block of 1024 threads):
/// grp_slot[g] = VRAM slot, grp_n[g] = group size (1..GS), grp_e[g * kGrpMax + j] = entry indices.
template <int GS>
__global__ void __launch_bounds__(1024) k_groups(const int* __restrict__ ent_slot, int ne, int* __restrict__ grp_n, int* __restrict__ grp_e,
                                                 int* __restrict__ ord, int* __restrict__ rk, int* __restrict__ grp_slot = nullptr, int* __restrict__ grp_cnt = nullptr) {
    // version 2 + compaction: rank of each entry among the entries of its slot (shared atomics), prefix sum over slots,
    // then compact groups of GS consecutive ranks so k_exp1/2 only launch over active groups instead of all `ne` entries.
    constexpr int kS = 4096;   // slot ids (the pool has <= 2500 slots; a larger id stays alone)
    __shared__ int cnt[kS], off[kS];
    __shared__ int part[1024];
    __shared__ int out_cnt;
    const int tid = threadIdx.x;
    if (tid == 0) out_cnt = 0;
    for (int i = tid; i < kS; i += 1024) cnt[i] = 0;
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) {
        const int s = ent_slot[e];
        rk[e] = s >= 0 && s < kS ? atomicAdd(&cnt[s], 1) : -1;
    }
    __syncthreads();
    // exclusive prefix sum of cnt: kS/1024 per thread, then over the 1024 partial sums
    int loc[kS / 1024], sum = 0;
#pragma unroll
    for (int j = 0; j < kS / 1024; ++j) { loc[j] = sum; sum += cnt[tid * (kS / 1024) + j]; }
    part[tid] = sum;
    __syncthreads();
    for (int d = 1; d < 1024; d <<= 1) {
        const int v = tid >= d ? part[tid - d] : 0;
        __syncthreads();
        part[tid] += v;
        __syncthreads();
    }
    const int base = part[tid] - sum;
#pragma unroll
    for (int j = 0; j < kS / 1024; ++j) off[tid * (kS / 1024) + j] = base + loc[j];
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) if (rk[e] >= 0) ord[off[ent_slot[e]] + rk[e]] = e;
    __syncthreads();
    if (grp_cnt) {
        for (int e = tid; e < ne; e += 1024) {
            const int s = ent_slot[e], r = rk[e];
            if (s >= 0 && r < 0) {
                const int g = atomicAdd(&out_cnt, 1);
                grp_slot[g] = s; grp_n[g] = 1; grp_e[g * kGrpMax] = e;
            } else if (r >= 0 && r % GS == 0) {
                const int n = min(GS, cnt[s] - r);
                const int g = atomicAdd(&out_cnt, 1);
                grp_slot[g] = s; grp_n[g] = n;
                for (int j = 0; j < n; ++j) grp_e[g * kGrpMax + j] = ord[off[s] + r + j];
            }
        }
        __syncthreads();
        if (tid == 0) *grp_cnt = out_cnt;
    } else {
        for (int e = tid; e < ne; e += 1024) {
            const int s = ent_slot[e], r = rk[e];
            int n = 0;
            if (s >= 0 && r < 0) { grp_e[e * kGrpMax] = e; n = 1; }
            else if (r >= 0 && r % GS == 0) {
                n = min(GS, cnt[s] - r);
                for (int j = 0; j < n; ++j) grp_e[e * kGrpMax + j] = ord[off[s] + r + j];
            }
            grp_n[e] = n;
        }
    }
}
template <int G>
__device__ __forceinline__ int exp_group(const int* __restrict__ ent_slot, int e, int ne, int (&ents)[kGrpMax], const int* grp_n = nullptr, const int* grp_e = nullptr) {
    if (grp_n) {
        const int n = grp_n[e];
        for (int j = 0; j < n; ++j) ents[j] = grp_e[e * kGrpMax + j];
        return n;
    }
    const int sl = ent_slot[e];
    if (sl < 0) return 0;
    int before = 0;
    for (int i = 0; i < e; ++i) before += ent_slot[i] == sl;
    if (before % G) return 0;
    int n = 0;
    for (int i = e; i < ne && n < G; ++i) if (ent_slot[i] == sl) ents[n++] = i;
    return n;
}
template <int G>
__global__ void k_exp1m(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ rt, float* __restrict__ h,
                        const uint8_t* const* zt = nullptr, int lb = 0, const int* grp_n = nullptr, const int* grp_e = nullptr) {
    const int e = blockIdx.x / 16, ne = gridDim.x / 16;
    int ents[kGrpMax];
    const int n = exp_group<G>(ent_slot, e, ne, ents, grp_n, grp_e);
    if (!n) return;
    __shared__ float4 x4[G * kLat / 4];
    float* x = (float*) x4;
    for (int j = 0; j < n; ++j) {
        const float* r = rt + (size_t) (ents[j] / kTopK) * 1280 + 512;
        for (int i = threadIdx.x; i < kLat; i += 256) x[j * kLat + i] = r[i] * kUp;
    }
    __syncthreads();
    const int row = (blockIdx.x % 16) * 256 + threadIdx.x;
    const uint8_t* p = rec_of(pool, zt, lb, ent_slot[e]);
    float y[kGrp];
    exp_rows(p, p + kW1Codes, 24, row, 0, 24, x, kLat, n, y);
    for (int j = 0; j < n; ++j) h[(size_t) ents[j] * kHid + row] = crelu2(y[j] * kDown);
}
template <int G>
__global__ void k_exp2m(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ ent_w,
                        const float* __restrict__ h, float* __restrict__ acc, const uint8_t* const* zt = nullptr, int lb = 0,
                        const int* grp_n = nullptr, const int* grp_e = nullptr) {
    const int per = 3 * kE2Parts, e = blockIdx.x / per, z = blockIdx.x % per, ne = gridDim.x / per;
    int ents[kGrpMax];
    const int n = exp_group<G>(ent_slot, e, ne, ents, grp_n, grp_e);
    if (!n) return;
    constexpr int m = kHid / kE2Parts, nb = m / 32;
    __shared__ float4 x4[G * m / 4];
    float* x = (float*) x4;
    const int part = z / 3, row = (z % 3) * 256 + threadIdx.x;
    for (int j = 0; j < n; ++j) {
        const float* hh = h + (size_t) ents[j] * kHid + part * m;
        for (int i = threadIdx.x; i < m; i += 256) x[j * m + i] = hh[i] * kUp;
    }
    __syncthreads();
    const uint8_t* p = rec_of(pool, zt, lb, ent_slot[e]) + kRec / 2;
    float y[kGrp];
    exp_rows(p, p + kW1Codes, 128, row, part * nb, (part + 1) * nb, x - part * nb * 32, m, n, y);
    for (int j = 0; j < n; ++j) atomicAdd(acc + (size_t) (ents[j] / kTopK) * kLat + row, y[j] * kDown * ent_w[ents[j]]);
}
/// Version 4 of the expert kernels (NC_EXP=4): integer dot products.  The MXFP4 codes become int8 (twice the e2m1
/// value: 0 1 2 3 4 6 8 12 and negatives) by byte permutes, the input is int8 with one scale per block of 32, and dp4a
/// sums 4 products at a time: about 4x fewer instructions than decoding each code to a float.
__device__ __forceinline__ int2 mx4_int8(uint32_t q4) {
    // the 16 values, 4 per word: {0,1,2,3} {4,6,8,12} {0,-1,-2,-3} {-4,-6,-8,-12}
    const uint32_t t0 = 0x03020100u, t1 = 0x0c080604u, t2 = 0xfdfeff00u, t3 = 0xf4f8fafcu;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t0, t1, q4 >> sh), hi = __byte_perm(t2, t3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    // even nibbles (the low nibble of each byte) first, then the odd ones
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
/// x[n] (floats) -> q (int8, 4 per word) and d[n / 32] (scales); nthreads threads, one word each.
__device__ __forceinline__ void quant_x8(const float* __restrict__ x, int n, int* __restrict__ q, float* __restrict__ d, int nthreads) {
    for (int w = threadIdx.x; w < n / 4; w += nthreads) {
        const float4 v = *(const float4*) (x + 4 * w);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        const float dd = m / 127.f, id = m > 1e-30f ? 127.f / m : 0.f;
        const int a = __float2int_rn(v.x * id), b = __float2int_rn(v.y * id), c = __float2int_rn(v.z * id), e = __float2int_rn(v.w * id);
        q[w] = (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((e & 0xff) << 24);
        if ((w & 7) == 0) d[w >> 3] = dd;
    }
}
/// Signed int8 (4 bytes in a) dot unsigned uint8 (4 bytes in b), accumulated into c (native sm_61 instruction).
__device__ __forceinline__ int dp4a_su(int s8, uint32_t u8, int c) {
    int r;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(s8), "r"(u8), "r"(c));
    return r;
}
/// Store crelu2(v) quantized directly to uint8 (0..255) per 32-lane warp (32 consecutive rows).
__device__ __forceinline__ void store_hu8(float v, uint8_t* __restrict__ hq, float* __restrict__ hd, int entry, int row) {
    v = crelu2(v);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float inv = m > 1e-30f ? 255.f / m : 0.f;
    hq[(size_t) entry * kHid + row] = (uint8_t) __float2int_rn(v * inv);
    if ((threadIdx.x & 31) == 0) hd[(size_t) entry * (kHid / 32) + (row >> 5)] = m * (1.f / 255.f);
}
/// Untransposes one expert's w2 from host block-column-major (kW2ColBlk) back to VRAM row-major MXFP4 (~8 us on cp stream).
__global__ void __launch_bounds__(128) k_w2_col_to_row(const uint8_t* __restrict__ col_w2, uint8_t* __restrict__ row_w2) {
    const int bid = blockIdx.x, s = bid / 128, b = bid % 128, tid = threadIdx.x;
    const uint8_t* sb = col_w2 + (size_t) bid * kW2ColBlk;
    const int q = tid >> 5, half = (tid >> 4) & 1, r = tid & 15, rg = s * 8 + q * 2 + half;
    row_w2[kW1Codes + ((size_t) rg * 128 + b) * 16 + r] = sb[tid];
    __shared__ __align__(16) uint8_t sm[2048];
    ((uint4*) sm)[tid] = ((const uint4*) (sb + 128))[tid];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t blo = sm[(k * 8 + j) * 64 + q * 16 + r];
            const uint8_t bhi = sm[(k * 8 + 4 + j) * 64 + q * 16 + r];
            const uint32_t byte = half == 0 ? ((blo & 15u) | ((bhi & 15u) << 4)) : ((blo >> 4) | (bhi & 0xf0u));
            word |= byte << (8 * j);
        }
        ((uint32_t*) (row_w2 + ((size_t) rg * 128 + b) * 256 + k * 64))[r] = word;
    }
}
/// One row's blocks [b0, b1) for N inputs: xq (int8 or uint8 words, ldq words per input, from block 0), xd (scales, ldd per input).
template <int N, int G, bool XU8>
__device__ __forceinline__ void exp_rowsQ(const uint8_t* codes, const uint8_t* sc, int CB, int row, int b0, int b1, const int* xq, int ldq,
                                          const float* xd, int ldd, float (&y)[G]) {
    const uint32_t* c = (const uint32_t*) (codes + (size_t) (row >> 4) * CB * 256) + (row & 15) + b0 * 64;
    const uint8_t* s = sc + (size_t) (row >> 4) * CB * 16 + (row & 15) + b0 * 16;
#pragma unroll
    for (int j = 0; j < G; ++j) y[j] = 0.f;
    for (int b = b0; b < b1; ++b, c += 64, s += 16) {
        int a[N];
#pragma unroll
        for (int j = 0; j < N; ++j) a[j] = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = mx4_int8(__ldg(c + 16 * k));
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int2 xx = *(const int2*) (xq + j * ldq + b * 8 + 2 * k);
                if constexpr (XU8) a[j] = dp4a_su(v.x, (uint32_t) xx.x, dp4a_su(v.y, (uint32_t) xx.y, a[j]));
                else a[j] = __dp4a(v.x, xx.x, __dp4a(v.y, xx.y, a[j]));
            }
        }
        const float sv = __uint_as_float((uint32_t) __ldg(s) << 23) * 0.5f;
#pragma unroll
        for (int j = 0; j < N; ++j) y[j] = fmaf((float) a[j], sv * xd[j * ldd + b], y[j]);
    }
}
template <int G, bool XU8>
__device__ __forceinline__ void exp_rowsQn(const uint8_t* codes, const uint8_t* sc, int CB, int row, int b0, int b1, const int* xq, int ldq,
                                           const float* xd, int ldd, int n, float (&y)[G]) {
    if (n == 1) { exp_rowsQ<1, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y); return; }
    if constexpr (G >= 2) if (n == 2) { exp_rowsQ<2, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y); return; }
    if constexpr (G >= 4) {
        if (n == 3) { exp_rowsQ<3, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y); return; }
        if (n == 4) { exp_rowsQ<4, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y); return; }
    }
    if constexpr (G >= 8) {
        if (n <= 6) { exp_rowsQ<6, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y); return; }
        if (n <= 8) { exp_rowsQ<8, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y); return; }
    }
    if constexpr (G >= 16) {
        if (n <= 12) { exp_rowsQ<12, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y); return; }
        exp_rowsQ<16, G, XU8>(codes, sc, CB, row, b0, b1, xq, ldq, xd, ldd, y);
    }
}
template <int G>
__global__ void __launch_bounds__(256) k_exp1q(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ rt,
                                               uint8_t* __restrict__ hq, float* __restrict__ hd,
                                               const uint8_t* const* zt = nullptr, int lb = 0, const int* grp_n = nullptr, const int* grp_e = nullptr,
                                               const int* grp_slot = nullptr, const int* grp_cnt = nullptr,
                                               const int* __restrict__ rt_q = nullptr, const float* __restrict__ rt_d = nullptr) {
    const int g = blockIdx.x / 16, ne = gridDim.x / 16;
    int ents[kGrpMax], n, sl;
    if (grp_cnt) {
        if (g >= *grp_cnt) return;
        n = grp_n[g]; sl = grp_slot[g];
        for (int j = 0; j < n; ++j) ents[j] = grp_e[g * kGrpMax + j];
    } else {
        n = exp_group<G>(ent_slot, g, ne, ents, grp_n, grp_e);
        if (!n) return;
        sl = ent_slot[g];
    }
    __shared__ __align__(16) int xq[G * kLat / 4];
    __shared__ float xd[G * kLat / 32];
    if (rt_q) {
        for (int i = threadIdx.x; i < n * (kLat / 16); i += 256) {
            const int j = i / (kLat / 16), c4 = i - j * (kLat / 16);
            ((int4*) (xq + j * (kLat / 4)))[c4] = __ldg((const int4*) (rt_q + (size_t) (ents[j] / kTopK) * (kLat / 4)) + c4);
        }
        for (int i = threadIdx.x; i < n * (kLat / 32); i += 256) {
            const int j = i / (kLat / 32), b = i - j * (kLat / 32);
            xd[j * (kLat / 32) + b] = __ldg(rt_d + (size_t) (ents[j] / kTopK) * (kLat / 32) + b);
        }
    } else {
        for (int j = 0; j < n; ++j) {
            if (threadIdx.x < kLat / 4) quant_x8(rt + (size_t) (ents[j] / kTopK) * 1280 + 512, kLat, xq + j * (kLat / 4), xd + j * (kLat / 32), kLat / 4);
        }
    }
    __syncthreads();
    const int row = (blockIdx.x % 16) * 256 + threadIdx.x;
    const uint8_t* p = rec_of(pool, zt, lb, sl);
    float y[G];
    exp_rowsQn<G, false>(p, p + kW1Codes, 24, row, 0, 24, xq, kLat / 4, xd, kLat / 32, n, y);
    for (int j = 0; j < n; ++j) store_hu8(y[j], hq, hd, ents[j], row);
}
template <int G, int PARTS = kE2Parts>
__global__ void __launch_bounds__(256) k_exp2q(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ ent_w,
                                               const uint8_t* __restrict__ hq, const float* __restrict__ hd, float* __restrict__ acc,
                                               const uint8_t* const* zt = nullptr, int lb = 0,
                                               const int* grp_n = nullptr, const int* grp_e = nullptr,
                                               const int* grp_slot = nullptr, const int* grp_cnt = nullptr) {
    const int per = 3 * PARTS, g = blockIdx.x / per, z = blockIdx.x % per, ne = gridDim.x / per;
    int ents[kGrpMax], n, sl;
    if (grp_cnt) {
        if (g >= *grp_cnt) return;
        n = grp_n[g]; sl = grp_slot[g];
        for (int j = 0; j < n; ++j) ents[j] = grp_e[g * kGrpMax + j];
    } else {
        n = exp_group<G>(ent_slot, g, ne, ents, grp_n, grp_e);
        if (!n) return;
        sl = ent_slot[g];
    }
    constexpr int m = kHid / PARTS, nb = m / 32;
    __shared__ __align__(16) int xq[G * m / 4];
    __shared__ float xd[G * nb];
    const int part = z / 3, row = (z % 3) * 256 + threadIdx.x;
    for (int i = threadIdx.x; i < n * (m / 16); i += 256) {
        const int j = i / (m / 16), c4 = i % (m / 16);
        ((uint4*) (xq + j * (m / 4)))[c4] = __ldg((const uint4*) (hq + (size_t) ents[j] * kHid + part * m) + c4);
    }
    for (int i = threadIdx.x; i < n * nb; i += 256) {
        const int j = i / nb, b = i % nb;
        xd[j * nb + b] = __ldg(hd + (size_t) ents[j] * (kHid / 32) + part * nb + b);
    }
    __syncthreads();
    const uint8_t* p = rec_of(pool, zt, lb, sl) + kRec / 2;
    float y[G];
    exp_rowsQn<G, true>(p, p + kW1Codes, 128, row, part * nb, (part + 1) * nb, xq - part * nb * 8, m / 4, xd - part * nb, nb, n, y);
    for (int j = 0; j < n; ++j) atomicAdd(acc + (size_t) (ents[j] / kTopK) * kLat + row, y[j] * ent_w[ents[j]]);
}
/// k_exp1q with two rows per thread (NC_EXPR2, long windows): each input word read from shared memory serves both rows.
template <int N, int G, bool XU8>
__device__ __forceinline__ void exp_rowsQ2(const uint8_t* codes, const uint8_t* sc, int CB, int r0, int r1, int b0, int b1, const int* xq, int ldq,
                                           const float* xd, int ldd, float (&y0)[G], float (&y1)[G]) {
    const uint32_t* c0 = (const uint32_t*) (codes + (size_t) (r0 >> 4) * CB * 256) + (r0 & 15) + b0 * 64;
    const uint32_t* c1 = (const uint32_t*) (codes + (size_t) (r1 >> 4) * CB * 256) + (r1 & 15) + b0 * 64;
    const uint8_t* s0 = sc + (size_t) (r0 >> 4) * CB * 16 + (r0 & 15) + b0 * 16;
    const uint8_t* s1 = sc + (size_t) (r1 >> 4) * CB * 16 + (r1 & 15) + b0 * 16;
#pragma unroll
    for (int j = 0; j < G; ++j) y0[j] = y1[j] = 0.f;
    for (int b = b0; b < b1; ++b, c0 += 64, c1 += 64, s0 += 16, s1 += 16) {
        int a0[N], a1[N];
#pragma unroll
        for (int j = 0; j < N; ++j) a0[j] = a1[j] = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v0 = mx4_int8(__ldg(c0 + 16 * k)), v1 = mx4_int8(__ldg(c1 + 16 * k));
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int2 xx = *(const int2*) (xq + j * ldq + b * 8 + 2 * k);
                if constexpr (XU8) {
                    a0[j] = dp4a_su(v0.x, (uint32_t) xx.x, dp4a_su(v0.y, (uint32_t) xx.y, a0[j]));
                    a1[j] = dp4a_su(v1.x, (uint32_t) xx.x, dp4a_su(v1.y, (uint32_t) xx.y, a1[j]));
                } else {
                    a0[j] = __dp4a(v0.x, xx.x, __dp4a(v0.y, xx.y, a0[j]));
                    a1[j] = __dp4a(v1.x, xx.x, __dp4a(v1.y, xx.y, a1[j]));
                }
            }
        }
        const float sv0 = __uint_as_float((uint32_t) __ldg(s0) << 23) * 0.5f, sv1 = __uint_as_float((uint32_t) __ldg(s1) << 23) * 0.5f;
#pragma unroll
        for (int j = 0; j < N; ++j) { const float d = xd[j * ldd + b]; y0[j] = fmaf((float) a0[j], sv0 * d, y0[j]); y1[j] = fmaf((float) a1[j], sv1 * d, y1[j]); }
    }
}
template <int G, bool XU8>
__device__ __forceinline__ void exp_rowsQ2n(const uint8_t* codes, const uint8_t* sc, int CB, int r0, int r1, int b0, int b1, const int* xq, int ldq,
                                            const float* xd, int ldd, int n, float (&y0)[G], float (&y1)[G]) {
    if (n == 1) { exp_rowsQ2<1, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1); return; }
    if constexpr (G >= 2) if (n == 2) { exp_rowsQ2<2, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1); return; }
    if constexpr (G >= 4) {
        if (n == 3) { exp_rowsQ2<3, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1); return; }
        if (n == 4) { exp_rowsQ2<4, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1); return; }
    }
    if constexpr (G >= 8) {
        if (n <= 6) { exp_rowsQ2<6, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1); return; }
        if (n <= 8) { exp_rowsQ2<8, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1); return; }
    }
    if constexpr (G >= 16) {
        if (n <= 12) { exp_rowsQ2<12, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1); return; }
        exp_rowsQ2<16, G, XU8>(codes, sc, CB, r0, r1, b0, b1, xq, ldq, xd, ldd, y0, y1);
    }
}
template <int G>
__global__ void __launch_bounds__(256) k_exp1q2(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ rt,
                                                uint8_t* __restrict__ hq, float* __restrict__ hd,
                                                const uint8_t* const* zt = nullptr, int lb = 0, const int* grp_n = nullptr, const int* grp_e = nullptr,
                                                const int* grp_slot = nullptr, const int* grp_cnt = nullptr,
                                                const int* __restrict__ rt_q = nullptr, const float* __restrict__ rt_d = nullptr) {
    const int g = blockIdx.x / 8, ne = gridDim.x / 8;
    int ents[kGrpMax], n, sl;
    if (grp_cnt) {
        if (g >= *grp_cnt) return;
        n = grp_n[g]; sl = grp_slot[g];
        for (int j = 0; j < n; ++j) ents[j] = grp_e[g * kGrpMax + j];
    } else {
        n = exp_group<G>(ent_slot, g, ne, ents, grp_n, grp_e);
        if (!n) return;
        sl = ent_slot[g];
    }
    __shared__ __align__(16) int xq[G * kLat / 4];
    __shared__ float xd[G * kLat / 32];
    if (rt_q) {
        for (int i = threadIdx.x; i < n * (kLat / 16); i += 256) {
            const int j = i / (kLat / 16), c4 = i - j * (kLat / 16);
            ((int4*) (xq + j * (kLat / 4)))[c4] = __ldg((const int4*) (rt_q + (size_t) (ents[j] / kTopK) * (kLat / 4)) + c4);
        }
        for (int i = threadIdx.x; i < n * (kLat / 32); i += 256) {
            const int j = i / (kLat / 32), b = i - j * (kLat / 32);
            xd[j * (kLat / 32) + b] = __ldg(rt_d + (size_t) (ents[j] / kTopK) * (kLat / 32) + b);
        }
    } else {
        for (int j = 0; j < n; ++j)
            if (threadIdx.x < kLat / 4) quant_x8(rt + (size_t) (ents[j] / kTopK) * 1280 + 512, kLat, xq + j * (kLat / 4), xd + j * (kLat / 32), kLat / 4);
    }
    __syncthreads();
    const int r0 = (blockIdx.x % 8) * 512 + threadIdx.x, r1 = r0 + 256;
    const uint8_t* p = rec_of(pool, zt, lb, sl);
    float y0[G], y1[G];
    exp_rowsQ2n<G, false>(p, p + kW1Codes, 24, r0, r1, 0, 24, xq, kLat / 4, xd, kLat / 32, n, y0, y1);
    for (int j = 0; j < n; ++j) { store_hu8(y0[j], hq, hd, ents[j], r0); store_hu8(y1[j], hq, hd, ents[j], r1); }
}
template <int G>
__global__ void __launch_bounds__(192) k_exp2q2(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ ent_w,
                                                const uint8_t* __restrict__ hq, const float* __restrict__ hd, float* __restrict__ acc,
                                                const uint8_t* const* zt = nullptr, int lb = 0,
                                                const int* grp_n = nullptr, const int* grp_e = nullptr,
                                                const int* grp_slot = nullptr, const int* grp_cnt = nullptr) {
    const int per = 2 * kE2Parts, g = blockIdx.x / per, z = blockIdx.x % per, ne = gridDim.x / per;
    int ents[kGrpMax], n, sl;
    if (grp_cnt) {
        if (g >= *grp_cnt) return;
        n = grp_n[g]; sl = grp_slot[g];
        for (int j = 0; j < n; ++j) ents[j] = grp_e[g * kGrpMax + j];
    } else {
        n = exp_group<G>(ent_slot, g, ne, ents, grp_n, grp_e);
        if (!n) return;
        sl = ent_slot[g];
    }
    constexpr int m = kHid / kE2Parts, nb = m / 32;
    __shared__ __align__(16) int xq[G * m / 4];
    __shared__ float xd[G * nb];
    const int part = z / 2, r0 = (z % 2) * 384 + threadIdx.x, r1 = r0 + 192;
    for (int i = threadIdx.x; i < n * (m / 16); i += 192) {
        const int j = i / (m / 16), c4 = i % (m / 16);
        ((uint4*) (xq + j * (m / 4)))[c4] = __ldg((const uint4*) (hq + (size_t) ents[j] * kHid + part * m) + c4);
    }
    for (int i = threadIdx.x; i < n * nb; i += 192) {
        const int j = i / nb, b = i % nb;
        xd[j * nb + b] = __ldg(hd + (size_t) ents[j] * (kHid / 32) + part * nb + b);
    }
    __syncthreads();
    const uint8_t* p = rec_of(pool, zt, lb, sl) + kRec / 2;
    float y0[G], y1[G];
    exp_rowsQ2n<G, true>(p, p + kW1Codes, 128, r0, r1, part * nb, (part + 1) * nb, xq - part * nb * 8, m / 4, xd - part * nb, nb, n, y0, y1);
    for (int j = 0; j < n; ++j) {
        const float wt = ent_w[ents[j]];
        atomicAdd(acc + (size_t) (ents[j] / kTopK) * kLat + r0, y0[j] * wt);
        atomicAdd(acc + (size_t) (ents[j] / kTopK) * kLat + r1, y1[j] * wt);
    }
}
/// Pre-quantize rt[t][512..1279] once per MoE layer for k_exp1_gemm (avoids redundant per-block re-quantization).
__global__ void __launch_bounds__(192) k_quant_rt(const float* __restrict__ rt, int* __restrict__ rt_q, float* __restrict__ rt_d) {
    const int t = blockIdx.x;
    quant_x8(rt + (size_t) t * 1280 + 512, kLat, rt_q + (size_t) t * (kLat / 4), rt_d + (size_t) t * (kLat / 32), kLat / 4);
}
/// 2D register-tiled double-buffered dp4a GEMM for GPU w1 in prefill (T > 4, groups of up to 32 tokens):
/// 64 threads = 16 row-lanes x 4 token-tiles, 4 rows x 8 tokens = 32 accumulators/thread, 1 __syncthreads() per 32 cols.
__global__ void __launch_bounds__(64) k_exp1_gemm(const uint8_t* __restrict__ pool, const int* __restrict__ rt_q, const float* __restrict__ rt_d,
                                                  uint8_t* __restrict__ hq, float* __restrict__ hd,
                                                  const uint8_t* const* zt, int lb, const int* grp_n, const int* grp_e,
                                                  const int* grp_slot, const int* grp_cnt) {
    const int g = blockIdx.x >> 6;
    if (g >= *grp_cnt) return;
    const int n = grp_n[g], sl = grp_slot[g], rbase = (blockIdx.x & 63) << 6;
    const int tid = threadIdx.x, rl = tid & 15, tl = tid >> 4;
    __shared__ int s_ents[32];
    __shared__ union { int2 w[2][4][64]; float out[4][64]; } sm;
    __shared__ float s_sc[2][64];
    __shared__ int2 s_x[2][4][32];
    __shared__ float s_xd[2][32];
    if (tid < n) s_ents[tid] = grp_e[g * kGrpMax + tid];
    __syncthreads();
    const uint8_t* p = rec_of(pool, zt, lb, sl);
    const uint8_t* sc_base = p + kW1Codes;
    float y[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = 0.f;
    const int xt = tid >> 1, xh = tid & 1;
    const int x_tok = xt < n ? s_ents[xt] / kTopK : 0;
    const int w_rg = (rbase + tid) >> 4, w_lr = tid & 15;
    const uint32_t* w_c0 = (const uint32_t*) (p + (size_t) w_rg * 24 * 256) + w_lr;
    const uint8_t* w_s0 = sc_base + (size_t) w_rg * 24 * 16 + w_lr;

    auto load_g = [&](int b, int2& xv0, int2& xv1, float& xdv, uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint8_t& sb) {
        if (xt < n) {
            const int* xp = rt_q + (size_t) x_tok * (kLat / 4) + b * 8 + xh * 4;
            xv0 = __ldg((const int2*) xp);
            xv1 = __ldg((const int2*) (xp + 2));
            if (xh == 0) xdv = __ldg(rt_d + (size_t) x_tok * (kLat / 32) + b);
        } else {
            xv0 = make_int2(0, 0); xv1 = make_int2(0, 0);
            if (xh == 0) xdv = 0.f;
        }
        const uint32_t* wc = w_c0 + b * 64;
        c0 = __ldg(wc); c1 = __ldg(wc + 16); c2 = __ldg(wc + 32); c3 = __ldg(wc + 48);
        sb = __ldg(w_s0 + b * 16);
    };
    auto store_s = [&](int buf, int2 xv0, int2 xv1, float xdv, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint8_t sb) {
        s_x[buf][xh * 2 + 0][xt] = xv0;
        s_x[buf][xh * 2 + 1][xt] = xv1;
        if (xh == 0) s_xd[buf][xt] = xdv;
        sm.w[buf][0][tid] = mx4_int8(c0);
        sm.w[buf][1][tid] = mx4_int8(c1);
        sm.w[buf][2][tid] = mx4_int8(c2);
        sm.w[buf][3][tid] = mx4_int8(c3);
        s_sc[buf][tid] = __uint_as_float((uint32_t) sb << 23) * 0.5f;
    };

    int2 xv0, xv1; float xdv = 0.f; uint32_t c0, c1, c2, c3; uint8_t sb;
    load_g(0, xv0, xv1, xdv, c0, c1, c2, c3, sb);
    store_s(0, xv0, xv1, xdv, c0, c1, c2, c3, sb);
    __syncthreads();

    for (int b = 0; b < 24; ++b) {
        const int cur = b & 1, nxt = cur ^ 1;
        if (b + 1 < 24) load_g(b + 1, xv0, xv1, xdv, c0, c1, c2, c3, sb);
        if (tl * 8 < n) {
            int a[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) a[i][j] = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int2 w0 = sm.w[cur][k][rl], w1 = sm.w[cur][k][rl + 16], w2 = sm.w[cur][k][rl + 32], w3 = sm.w[cur][k][rl + 48];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int2 xj = s_x[cur][k][tl * 8 + j];
                    a[0][j] = __dp4a(w0.x, xj.x, __dp4a(w0.y, xj.y, a[0][j]));
                    a[1][j] = __dp4a(w1.x, xj.x, __dp4a(w1.y, xj.y, a[1][j]));
                    a[2][j] = __dp4a(w2.x, xj.x, __dp4a(w2.y, xj.y, a[2][j]));
                    a[3][j] = __dp4a(w3.x, xj.x, __dp4a(w3.y, xj.y, a[3][j]));
                }
            }
            const float ws[4] = {s_sc[cur][rl], s_sc[cur][rl + 16], s_sc[cur][rl + 32], s_sc[cur][rl + 48]};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xd = s_xd[cur][tl * 8 + j];
#pragma unroll
                for (int i = 0; i < 4; ++i) y[i][j] = fmaf((float) a[i][j], ws[i] * xd, y[i][j]);
            }
        }
        if (b + 1 < 24) {
            store_s(nxt, xv0, xv1, xdv, c0, c1, c2, c3, sb);
            __syncthreads();
        }
    }
    __syncthreads();
    // Transpose 8 passes of 4 tokens x 64 rows through sm.out so the 2 warps quantize 32 consecutive rows each via store_hu8
    const int wp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        sm.out[tl][rl +  0] = y[0][u];
        sm.out[tl][rl + 16] = y[1][u];
        sm.out[tl][rl + 32] = y[2][u];
        sm.out[tl][rl + 48] = y[3][u];
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int tj = p * 8 + u;
            if (tj < n) store_hu8(sm.out[p][wp * 32 + lane], hq, hd, s_ents[tj], rbase + wp * 32 + lane);
        }
        __syncthreads();
    }
}
/// 2D register-tiled double-buffered dp4a.s32.u32 GEMM for GPU w2 in prefill (T > 4, groups of up to 32 tokens):
/// 64 threads = 16 row-lanes x 4 token-tiles, 4 rows x 8 tokens = 32 accumulators/thread, 2 K-parts, 1 __syncthreads() per 32 cols.
constexpr int kE2GemmParts = 2;
__global__ void __launch_bounds__(64) k_exp2_gemm(const uint8_t* __restrict__ pool, const float* __restrict__ ent_w,
                                                  const uint8_t* __restrict__ hq, const float* __restrict__ hd, float* __restrict__ acc,
                                                  const uint8_t* const* zt, int lb, const int* grp_n, const int* grp_e,
                                                  const int* grp_slot, const int* grp_cnt) {
    constexpr int per = 12 * kE2GemmParts, nb = 128 / kE2GemmParts;
    const int g = blockIdx.x / per, z = blockIdx.x % per;
    if (g >= *grp_cnt) return;
    const int n = grp_n[g], sl = grp_slot[g], part = z / 12, rbase = (z % 12) << 6;
    const int tid = threadIdx.x, rl = tid & 15, tl = tid >> 4;
    __shared__ int s_ents[32];
    __shared__ int2 s_w[2][4][64];
    __shared__ float s_sc[2][64];
    __shared__ int2 s_x[2][4][32];
    __shared__ float s_xd[2][32];
    if (tid < n) s_ents[tid] = grp_e[g * kGrpMax + tid];
    __syncthreads();
    const uint8_t* p = rec_of(pool, zt, lb, sl) + kRec / 2;
    const uint8_t* sc_base = p + kW1Codes;
    float y[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = 0.f;
    const int xt = tid >> 1, xh = tid & 1;
    const int x_ent = xt < n ? s_ents[xt] : 0;
    const int w_rg = (rbase + tid) >> 4, w_lr = tid & 15;
    const int b0 = part * nb;
    const uint32_t* w_c0 = (const uint32_t*) (p + (size_t) w_rg * 128 * 256) + b0 * 64 + w_lr;
    const uint8_t* w_s0 = sc_base + (size_t) w_rg * 128 * 16 + b0 * 16 + w_lr;

    auto load_g = [&](int bi, int2& xv0, int2& xv1, float& xdv, uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint8_t& sb) {
        const int b = b0 + bi;
        if (xt < n) {
            const uint8_t* hp = hq + (size_t) x_ent * kHid + b * 32 + xh * 16;
            xv0 = __ldg((const int2*) hp);
            xv1 = __ldg((const int2*) (hp + 8));
            if (xh == 0) xdv = __ldg(hd + (size_t) x_ent * (kHid / 32) + b);
        } else {
            xv0 = make_int2(0, 0); xv1 = make_int2(0, 0);
            if (xh == 0) xdv = 0.f;
        }
        const uint32_t* wc = w_c0 + bi * 64;
        c0 = __ldg(wc); c1 = __ldg(wc + 16); c2 = __ldg(wc + 32); c3 = __ldg(wc + 48);
        sb = __ldg(w_s0 + bi * 16);
    };
    auto store_s = [&](int buf, int2 xv0, int2 xv1, float xdv, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint8_t sb) {
        s_x[buf][xh * 2 + 0][xt] = xv0;
        s_x[buf][xh * 2 + 1][xt] = xv1;
        if (xh == 0) s_xd[buf][xt] = xdv;
        s_w[buf][0][tid] = mx4_int8(c0);
        s_w[buf][1][tid] = mx4_int8(c1);
        s_w[buf][2][tid] = mx4_int8(c2);
        s_w[buf][3][tid] = mx4_int8(c3);
        s_sc[buf][tid] = __uint_as_float((uint32_t) sb << 23) * 0.5f;
    };

    int2 xv0, xv1; float xdv = 0.f; uint32_t c0, c1, c2, c3; uint8_t sb;
    load_g(0, xv0, xv1, xdv, c0, c1, c2, c3, sb);
    store_s(0, xv0, xv1, xdv, c0, c1, c2, c3, sb);
    __syncthreads();

    for (int bi = 0; bi < nb; ++bi) {
        const int cur = bi & 1, nxt = cur ^ 1;
        if (bi + 1 < nb) load_g(bi + 1, xv0, xv1, xdv, c0, c1, c2, c3, sb);
        if (tl * 8 < n) {
            int a[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) a[i][j] = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int2 w0 = s_w[cur][k][rl], w1 = s_w[cur][k][rl + 16], w2 = s_w[cur][k][rl + 32], w3 = s_w[cur][k][rl + 48];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int2 xj = s_x[cur][k][tl * 8 + j];
                    a[0][j] = dp4a_su(w0.x, (uint32_t) xj.x, dp4a_su(w0.y, (uint32_t) xj.y, a[0][j]));
                    a[1][j] = dp4a_su(w1.x, (uint32_t) xj.x, dp4a_su(w1.y, (uint32_t) xj.y, a[1][j]));
                    a[2][j] = dp4a_su(w2.x, (uint32_t) xj.x, dp4a_su(w2.y, (uint32_t) xj.y, a[2][j]));
                    a[3][j] = dp4a_su(w3.x, (uint32_t) xj.x, dp4a_su(w3.y, (uint32_t) xj.y, a[3][j]));
                }
            }
            const float ws[4] = {s_sc[cur][rl], s_sc[cur][rl + 16], s_sc[cur][rl + 32], s_sc[cur][rl + 48]};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xd = s_xd[cur][tl * 8 + j];
#pragma unroll
                for (int i = 0; i < 4; ++i) y[i][j] = fmaf((float) a[i][j], ws[i] * xd, y[i][j]);
            }
        }
        if (bi + 1 < nb) {
            store_s(nxt, xv0, xv1, xdv, c0, c1, c2, c3, sb);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int t = tl * 8 + j;
        if (t < n) {
            const int e = s_ents[t], tok = e / kTopK;
            const float wt = ent_w[e];
            float* dst = acc + (size_t) tok * kLat + rbase + rl;
            atomicAdd(dst +  0, y[0][j] * wt);
            atomicAdd(dst + 16, y[1][j] * wt);
            atomicAdd(dst + 32, y[2][j] * wt);
            atomicAdd(dst + 48, y[3][j] * wt);
        }
    }
}
/// Version 2 of the expert kernels: one warp per group of 16 rows, each lane reads 16 bytes of codes per step.
/// Lane q holds rows r0..r0+3 (r0 = 4 (q & 3)), columns kk*8..kk*8+7 (kk = (q >> 2) & 3) of column block 2 it + (q >> 4).
template <int CB, int NIT>
__device__ __forceinline__ void exp_warp(const uint8_t* codes, const uint8_t* sc, int rg, int it0, const float* x, float (&y)[4]) {
    const int q = threadIdx.x & 31, half = q >> 4, kk = (q >> 2) & 3, r0 = (q & 3) * 4;
    const uint4* c = (const uint4*) (codes + (size_t) rg * CB * 256) + it0 * 32 + q;
    const uint8_t* s = sc + (size_t) rg * CB * 16 + r0;
    y[0] = y[1] = y[2] = y[3] = 0.f;
    uint4 w[NIT]; uint32_t sv[NIT];
#pragma unroll
    for (int i = 0; i < NIT; ++i) { w[i] = c[i * 32]; sv[i] = *(const uint32_t*) (s + (size_t) (2 * (it0 + i) + half) * 16); }
#pragma unroll
    for (int i = 0; i < NIT; ++i) {
        const float* xs = x + (2 * (it0 + i) + half) * 32 + kk * 8;
        const float4 l = *(const float4*) xs, h = *(const float4*) (xs + 4);
        const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = ws[j];
            float a = fmaf(fp4(u, 0), l.x, fmaf(fp4(u, 8), l.y, fmaf(fp4(u, 16), l.z, fp4(u, 24) * l.w)));
            a = fmaf(fp4(u, 4), h.x, fmaf(fp4(u, 12), h.y, fmaf(fp4(u, 20), h.z, fmaf(fp4(u, 28), h.w, a))));
            y[j] = fmaf(a, __uint_as_float(((sv[i] >> (8 * j)) & 0xffu) << 23), y[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j] += __shfl_xor_sync(0xffffffffu, y[j], 4);
        y[j] += __shfl_xor_sync(0xffffffffu, y[j], 8);
        y[j] += __shfl_xor_sync(0xffffffffu, y[j], 16);
    }
}
/// w1: 256 groups of 16 rows per entry, 8 per block: 32 blocks per entry.
__global__ void __launch_bounds__(256) k_exp1v(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ rt, float* __restrict__ h) {
    const int e = blockIdx.x / 32, sl = ent_slot[e];
    if (sl < 0) return;
    __shared__ float4 x4[kLat / 4];
    float* x = (float*) x4;
    const float* r = rt + (size_t) (e / kTopK) * 1280 + 512;
    for (int i = threadIdx.x; i < kLat; i += 256) x[i] = r[i] * kUp;
    __syncthreads();
    const int rg = (blockIdx.x % 32) * 8 + (threadIdx.x >> 5), q = threadIdx.x & 31;
    const uint8_t* p = pool + (size_t) sl * kRec;
    float y[4];
    exp_warp<24, 12>(p, p + kW1Codes, rg, 0, x, y);
    if (q < 4)
#pragma unroll
        for (int j = 0; j < 4; ++j) h[(size_t) e * kHid + rg * 16 + q * 4 + j] = crelu2(y[j] * kDown);
}
/// w2: 48 groups of 16 rows, the 128 column blocks cut in kE2vParts: 8 groups per block, 6 blocks per part.
constexpr int kE2vParts = 4;
__global__ void __launch_bounds__(256) k_exp2v(const uint8_t* __restrict__ pool, const int* __restrict__ ent_slot, const float* __restrict__ ent_w,
                        const float* __restrict__ h, float* __restrict__ acc) {
    constexpr int per = 6 * kE2vParts, n = kHid / kE2vParts;
    const int e = blockIdx.x / per, sl = ent_slot[e], z = blockIdx.x % per, part = z / 6;
    if (sl < 0) return;
    __shared__ float4 x4[kHid / 4];
    float* x = (float*) x4;
    const float* hh = h + (size_t) e * kHid;
    for (int i = threadIdx.x; i < n; i += 256) x[part * n + i] = hh[part * n + i] * kUp;
    __syncthreads();
    const int rg = (z % 6) * 8 + (threadIdx.x >> 5), q = threadIdx.x & 31;
    const uint8_t* p = pool + (size_t) sl * kRec + kRec / 2;
    float y[4];
    exp_warp<128, 64 / kE2vParts>(p, p + kW1Codes, rg, part * (64 / kE2vParts), x, y);
    if (q < 4) {
        const float wt = kDown * ent_w[e];
#pragma unroll
        for (int j = 0; j < 4; ++j) atomicAdd(acc + (size_t) (e / kTopK) * kLat + rg * 16 + q * 4 + j, y[j] * wt);
    }
}
/// Waits for the host's share, adds it (coalesced 16-byte ld.global.cv.v4.f32 PCIe reads) and applies the latent norm.  192 threads/token.
__global__ void __launch_bounds__(192) k_moe_fin(const float* __restrict__ acc, const HostIn* I, const Ctl* C, const float* __restrict__ n, float* __restrict__ z) {
    __shared__ float s[6];
    const int t = blockIdx.x, id = threadIdx.x;
    if (id == 0) {
        unsigned long long g0, g1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
        if (t == 0) tl_mark(1);
        const uint32_t seq = C->seq; while (*(volatile const uint32_t*) &I->seq != seq) {}
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
        if (t == 0) { tl_mark(2); HostIn* w = (HostIn*) I; w->t_fin0 = g0; w->t_fin1 = g1; }
    }
    __syncthreads();
    const float4 a4 = ((const float4*) (acc + (size_t) t * kLat))[id];
    float4 h4;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(h4.x), "=f"(h4.y), "=f"(h4.z), "=f"(h4.w) : "l"(&I->y[t][id * 4]));
    const float4 v = make_float4(a4.x + h4.x, a4.y + h4.y, a4.z + h4.z, a4.w + h4.w);
    float a = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if ((id & 31) == 0) s[id >> 5] = a;
    __syncthreads();
    a = s[0] + s[1] + s[2] + s[3] + s[4] + s[5];
    const float rs = rsqrtf(a / kLat + kEps);
    const float4 n4 = ((const float4*) n)[id];
    ((float4*) (z + (size_t) t * kLat))[id] = make_float4(v.x * rs * n4.x, v.y * rs * n4.y, v.z * rs * n4.z, v.w * rs * n4.w);
}
/// NC_FINUP: k_moe_fin and the latent up product in one kernel (decode, T <= 2): every block waits for the host's
/// share, builds the normed latent rows in shared memory, then takes its rows of the product (as k_gemv2).
__device__ unsigned int g_finup_flag[32];   // k_finup: block 0 has written z of MoE layer mi for step C->seq
template <int B, int T, int KS>
__global__ void __launch_bounds__(kGvThreads) k_finup(const uint32_t* __restrict__ W, const float* __restrict__ acc, const HostIn* I, const Ctl* C,
                                                      const float* __restrict__ ln, float* __restrict__ z, float* __restrict__ y, int ldy, int rows, int nsb, int mi) {
    extern __shared__ float4 sx[];
    float* xs = (float*) sx;
    __shared__ float sm[8];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const uint32_t seq = C->seq;
    if (blockIdx.x == 0) {
        // block 0 alone waits for the host and reads its share over PCIe, then writes the normed rows to z
        if (tid == 0) {
            unsigned long long g0, g1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
            tl_mark(1);
            while (*(volatile const uint32_t*) &I->seq != seq) {}
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
            tl_mark(2); HostIn* w = (HostIn*) I; w->t_fin0 = g0; w->t_fin1 = g1;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v[3], a = 0.f;
#pragma unroll
            for (int j = 0; j < 3; ++j) { v[j] = acc[t * kLat + j * 256 + tid] + *(volatile const float*) &I->y[t][j * 256 + tid]; a += v[j] * v[j]; }
            a = warp_sum(a);
            if (lane == 0) sm[wp] = a;
            __syncthreads();
            a = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) a += sm[k];
            a = rsqrtf(a / kLat + kEps);
#pragma unroll
            for (int j = 0; j < 3; ++j) { const float o = v[j] * a * ln[j * 256 + tid]; xs[t * kLat + j * 256 + tid] = o; z[t * kLat + j * 256 + tid] = o; }
            __syncthreads();
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicExch(&g_finup_flag[mi], seq);
    } else {
        if (tid == 0) while (*(volatile unsigned int*) &g_finup_flag[mi] != seq) {}
        __syncthreads();
        for (int i = tid; i < T * kLat; i += kGvThreads) xs[i] = *(volatile const float*) &z[i];
        __syncthreads();
    }
    const int g = blockIdx.x * (8 / KS) + wp / KS, k = wp % KS, n = nsb * 64;
    const int sb0 = nsb * k / KS, sb1 = nsb * (k + 1) / KS;
    const bool ok = g * 32 < rows;
    float a[T];
#pragma unroll
    for (int t = 0; t < T; ++t) a[t] = 0.f;
    if (ok) {
        const uint32_t* w = W + ((size_t) g * nsb + sb0) * sb_words(B) * 32 + lane;
        gemv_rows<B, T>(w, (const float*) xs + 64 * sb0, n, sb1 - sb0, a);
    }
    if (KS > 1) {
        float* red = xs;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) red[(wp * T + t) * 32 + lane] = a[t];
        __syncthreads();
        if (k != 0) return;
#pragma unroll
        for (int j = 1; j < KS; ++j)
#pragma unroll
            for (int t = 0; t < T; ++t) a[t] += red[((wp + j) * T + t) * 32 + lane];
    }
    const int row = g * 32 + lane;
    if (ok && row < rows)
#pragma unroll
        for (int t = 0; t < T; ++t) y[t * ldy + row] = a[t];
}
/// Sampling candidates: every token whose logit is at least the row's best + C->lthr, into page-locked host memory
/// (at most kCand per row; the count may pass kCand, the host then keeps the first kCand).
constexpr int kCand = 8192;
struct HostCand {
    int n[kHeadRows];
    int id[kHeadRows][kCand];
    float lg[kHeadRows][kCand];
};
__global__ void k_cand(const float* __restrict__ y, int ldy, int V, const unsigned long long* __restrict__ best, const Ctl* C, int* __restrict__ cnt,
                       HostCand* H, float margin = 0.f) {
    const int nb = V / 8192, t = blockIdx.x / nb, b = blockIdx.x % nb;
    const uint32_t k = (uint32_t) (best[t] >> 32);
    const float mx = __uint_as_float(k & 0x80000000u ? k & 0x7fffffffu : ~k), thr = mx + C->lthr - margin;
    for (int i = threadIdx.x; i < 8192; i += 256) {
        const float v = y[(size_t) t * ldy + b * 8192 + i];
        if (v >= thr) {
            const int j = atomicAdd(cnt + t, 1);
            if (j < kCand) { H->id[t][j] = b * 8192 + i; H->lg[t][j] = v; }
        }
    }
}
/// NC_HEAD2: the rows the head read, for the host's exact logits.
__global__ void k_hidput(const float* __restrict__ x, float* __restrict__ h, int T) {
    for (int i = threadIdx.x; i < T * kDim; i += blockDim.x) h[i] = x[i];
    __threadfence_system();
}
__global__ void k_cand_n(int* cnt, HostCand* H, int T) {
    if (threadIdx.x < T) { H->n[threadIdx.x] = cnt[threadIdx.x]; cnt[threadIdx.x] = 0; }
    __threadfence_system();
}
/// The best token of each row: two stages in one kernel through an atomic max on (logit, ~id).
__device__ __forceinline__ uint64_t arg_key(float v, uint32_t i) {
    uint32_t u = __float_as_uint(v);
    u = u & 0x80000000u ? ~u : u | 0x80000000u;
    return (uint64_t) u << 32 | (0xffffffffu - i);
}
__global__ void k_argmax(const float* __restrict__ y, int ldy, int V, unsigned long long* __restrict__ best) {
    const int nb = V / 8192, t = blockIdx.x / nb, b = blockIdx.x % nb;
    __shared__ unsigned long long m[8];
    unsigned long long k = 0;
    for (int i = threadIdx.x; i < 8192; i += 256) {
        const unsigned long long q = arg_key(y[(size_t) t * ldy + b * 8192 + i], b * 8192 + i);
        if (q > k) k = q;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) { const unsigned long long q = __shfl_xor_sync(0xffffffffu, k, d); if (q > k) k = q; }
    if ((threadIdx.x & 31) == 0) m[threadIdx.x >> 5] = k;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < 8; ++j) if (m[j] > k) k = m[j];
        atomicMax(best + t, k);
    }
}
}  // namespace nemochonk
