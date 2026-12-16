// expert_stage.cuh - STRATA_EXPERT_STAGE=1 (opt-in, CUDA, mode 8): the verify window's routed-expert calls of an n_embd 2048,
// n_ff 512 model with Q4_K / Q5_K gate/up and Q5_K / Q6_K down rows (Unsloth UD-Q4_K_XL of Qwen4-35B-A3B / Qwen3.6-35B-A3B),
// with the weights staged in shared memory by 16-byte loads before the dots.
//
// Why: native_gu_fused_kernel / native_down_lds_kernel (NT 256) read the weights with the dot's own loads: 4-6 small loads per
// lane per item, at most two rows per warp in flight between dots.  On a GTX 1080 Ti (sm_61, 64 registers, 4 blocks per SM)
// that leaves too few bytes in flight: 255 GB/s for a T = 1..5 window (gate/up ~310, down ~205), where a plain 16-byte read of
// the same bytes with the same grid gets ~395.  Here a block first loads its rows with one 16-byte load per thread and step
// (gate/up: a pass's 16 rows, the next pass's loads in flight during this pass's dots; down: the block's 64 rows at once),
// then each warp runs the SAME Split<T>::load / apply on the SAME bytes, now in shared memory, for the same (row, entry)
// pairs in the same order, and the same warp_sum tree: the outputs are the old kernels' bits.  Also the down chunk's q8_1 rows
// by 16-byte loads and its destinations in shared memory (no global load before each pass's stores), and the down sums'
// first butterfly level transposed (row r0 kept by lanes 0-15, r1 by 16-31: own + partner's, warp_sum's operands and order).
//
// Measured (expbench-1216, real UD-Q4_K_XL blobs, layers 0 / 16 / 24, cold weights, T = 1..5 windows of 6-18 VRAM groups):
// the call 49-145 us -> 45-122 us (-7 % at T = 1, -14..-16 % at T = 2..5), 0 differing bytes.
// Included inside namespace strata::kernels by iq_kernels.cu, after the mode-8 kernels it reuses (Split, Fmt, warp_sum).
#pragma once

// a blob's 16-byte aligned rows (cache slots are 256-aligned) by 16-byte loads; any other address byte by byte (the same bytes)
template<int PER, int NT>
__device__ __forceinline__ void xs_ld(const uint8_t* src, int n16, int tid, uint4 (&v)[PER]) {
    if (((uintptr_t) src & 15u) == 0) {
        const uint4* s4 = (const uint4*) src;
#pragma unroll
        for (int u = 0; u < PER; ++u) if (tid + u * NT < n16) v[u] = __ldg(s4 + tid + u * NT);
    } else {
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            if (tid + u * NT < n16) {
                uint8_t b[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) b[i] = src[(size_t) (tid + u * NT) * 16 + i];
                memcpy(&v[u], b, 16);
            }
        }
    }
}
template<int PER, int NT>
__device__ __forceinline__ void xs_st(uint4* dst, int n16, int tid, const uint4 (&v)[PER]) {
#pragma unroll
    for (int u = 0; u < PER; ++u) if (tid + u * NT < n16) dst[tid + u * NT] = v[u];
}

// gate/up + SwiGLU + q8_1 (native_gu_fused_kernel<TG, 256>'s outputs): GROW = the gate/up row's bytes at n_embd 2048
template<int TG, int GROW>
__global__ void __launch_bounds__(256) native_gu_stage_kernel(const unsigned long long* grp_ptr_, const int32_t* grp_start_,
                                                              const int32_t* n_groups_, const int32_t* ent_tok_,
                                                              const block_q8_1* xq_, NativeExpertLayout L, block_q8_1* hq_) {
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    using F = Fmt<TG>;
    constexpr int NT = 256, LNT = LDS_NT;
    constexpr int kWarps = NT / 32, kPasses = 32 / kWarps;
    constexpr int P16 = 2 * kWarps * GROW / 16, PER = (P16 + NT - 1) / NT;   // a pass's 16 rows in 16-byte groups
    static_assert((2 * kWarps * GROW) % 16 == 0, "native_gu_stage_kernel: a pass's rows must be whole 16-byte groups");
    __shared__ float res[LNT][64];
    __shared__ __align__(16) uint4 sw[P16];
    extern __shared__ __align__(16) int sx_raw[];
    const int n_total = *n_groups;
    if ((int) blockIdx.y >= n_total) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = (int) blockIdx.y;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int r0 = blockIdx.x * 32;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    // pass p's rows i = 16 p .. 16 p + 15 (gate rows r0.. for p < 2, up rows for p >= 2): one contiguous range
    auto psrc = [&](int p) { return blob + (p < 2 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (p & 1) * 16) * GROW; };
    const uint8_t* wb = (const uint8_t*) sw;
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        uint4 v[PER];
        xs_ld<PER, NT>(psrc(0), P16, tid, v);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        xs_st<PER, NT>(sw, P16, tid, v);
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            if (p + 1 < kPasses) xs_ld<PER, NT>(psrc(p + 1), P16, tid, v);   // in flight during this pass's dots
            const int i0 = p * (2 * kWarps) + warp, i1 = i0 + kWarps;
            const uint8_t* w0 = wb + warp * GROW;
            const uint8_t* w1 = wb + (warp + kWarps) * GROW;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < nb * F::ipb; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TG>::load(w0, kbx, iqs, nullptr);
                    const auto rw1 = Split<TG>::load(w1, kbx, iqs, nullptr);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                        s0[j] += Split<TG>::apply(rw0, xk, iqs);
                        s1[j] += Split<TG>::apply(rw1, xk, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                    if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                xs_st<PER, NT>(sw, P16, tid, v);
                __syncthreads();
            }
        }
        __syncthreads();
        if (warp < cn) {   // native_gu_fused_kernel's epilogue (s_gate = s_up = 1 off NVFP4)
            const float gg = res[warp][lane] * 1.0f, uu = res[warp][32 + lane] * 1.0f;
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// down (native_down_lds_kernel<TD, 256>'s outputs): DROW = the down row's bytes at n_ff 512, 64 rows a block
template<int TD, int DROW>
__global__ void __launch_bounds__(256) native_down_stage_kernel(const unsigned long long* grp_ptr_, const int32_t* grp_start_,
                                                                const int32_t* n_groups_, const int32_t* ent_dst_,
                                                                const block_q8_1* hq_, NativeExpertLayout L, float* out_) {
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;
    using F = Fmt<TD>;
    using W = typename Split<TD>::W;
    constexpr int NT = 256, kWarps = NT / 32, LNT = LDS_NT, RB = LDS_RB;
    constexpr int KI = 512 / F::qk * F::ipb / 32;   // items per lane and row at n_ff 512: Q5_K 1, Q6_K 2
    constexpr int W16 = RB * DROW / 16, PER = (W16 + NT - 1) / NT;
    static_assert((RB * DROW) % 16 == 0 && KI * 32 == 512 / F::qk * F::ipb, "native_down_stage_kernel: n_ff 512 rows");
    __shared__ int sdst[LNT];
    __shared__ __align__(16) uint4 sw[W16];
    extern __shared__ __align__(16) int sh_raw[];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int hb = (int) (L.n_ff / 32);
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    {
        uint4 v[PER];
        xs_ld<PER, NT>(blob + L.down_off + (size_t) blockIdx.x * RB * DROW, W16, tid, v);
        xs_st<PER, NT>(sw, W16, tid, v);
    }
    const uint8_t* wb = (const uint8_t*) sw;
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        __syncthreads();
        {
            const int n4 = cn * hb * 9 / 4;   // hb % 4 == 0: the chunk's q8_1 rows, contiguous, in 16-byte groups
            const int4* src = (const int4*) (hq + (size_t) c0 * hb);
            for (int i = tid; i < n4; i += NT) ((int4*) sh_raw)[i] = src[i];
            if (tid < cn) sdst[tid] = ent_dst[c0 + tid];
        }
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < RB / (2 * kWarps); ++p) {
            const int q0 = p * (2 * kWarps) + warp, q1 = q0 + kWarps;
            const int r0 = blockIdx.x * RB + q0, r1 = blockIdx.x * RB + q1;
            const uint8_t* w0 = wb + q0 * DROW;
            const uint8_t* w1 = wb + q1 * DROW;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
#pragma unroll
                for (int kk = 0; kk < KI; ++kk) {
                    const int k = lane + 32 * kk, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const W rw0 = Split<TD>::load(w0, kbx, iqs, nullptr), rw1 = Split<TD>::load(w1, kbx, iqs, nullptr);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                        s0[j] += Split<TD>::apply(rw0, xk, iqs);
                        s1[j] += Split<TD>::apply(rw1, xk, iqs);
                    }
                }
                // warp_sum with its first level transposed: lanes 0-15 add r0's partner value, 16-31 r1's
                const bool up = (lane & 16) != 0;
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float keep = up ? s1[j] : s0[j], send = up ? s0[j] : s1[j];
                    float t = keep + __shfl_xor_sync(0xffffffffu, send, 16);
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
                    if ((lane & 15) == 0) out[(size_t) sdst[j] * L.n_embd + (up ? r1 : r0)] = t;
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
    }
}
