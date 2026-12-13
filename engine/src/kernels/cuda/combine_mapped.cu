// src/kernels/cuda/combine_mapped.cu - STRATA_CCF=1 (opt-in): the verify window's "copy + combine" in one launch.
//
// The default device-hits path ends each MoE layer with three dependent kernels after the CPU rows' flag:
//   copy_rows_from_mapped  (elementwise.cu):     parts[r] = hit(r) ? 0 : mapped[r]          (r = token * K + rank)
//   moe_hit_add            (s2_expert_grouped.cu): parts[dst[h]] += hit_out[dst[h]]  for h < *count
//   native_moe_combine_multi -> combine_k10_vec4 (native_moe.cu): out = fma chain over the K parts + shared
// This kernel reads each part where it lives (the CPU's row straight from the mapped buffer, a GPU hit as 0.0f + hit,
// the add moe_hit_add rounded) and runs combine_k10_vec4's arithmetic in its order: p0 * w0 rounded, one fmaf per
// rank in order, then + shared.  parts_ is not written (nothing reads it after the combine).
// Compile with the same flags as native_moe.cu (--use_fast_math) so the combine's FTZ behaviour is the same.
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::kernels {
namespace {
constexpr int KC = static_cast<int>(strata::core::kCompiledGeometry.n_expert_used);   // combine_k10_vec4's KU
static_assert(KC >= 1 && KC <= 16, "combine_mapped: top-k must be 1..16");

__global__ void combine_vec4_mapped(const float4* src4, const float4* __restrict__ hits4,
                                    const int32_t* __restrict__ dst, const int32_t* __restrict__ count,
                                    const float* __restrict__ weights, const float4* __restrict__ shared4,
                                    float4* __restrict__ output4, int64_t n4) {
    const int64_t tk = blockIdx.y;
    __shared__ int hit_mask;
    if (threadIdx.x == 0) hit_mask = 0;
    __syncthreads();
    const int nh = *count;
    for (int h = threadIdx.x; h < nh; h += blockDim.x) {
        const int r = dst[h];
        if (r / KC == (int) tk) atomicOr(&hit_mask, 1 << (r % KC));
    }
    __syncthreads();
    const int mask = hit_mask;
    src4 += tk * KC * n4;
    hits4 += tk * KC * n4;
    weights += tk * KC;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    // every rank's part first (the mapped reads cross PCIe: issue them together), then the arithmetic
    float4 p[KC];
#pragma unroll
    for (int e = 0; e < KC; ++e) {
        if ((mask >> e) & 1) {
            const float4 hh = hits4[int64_t(e) * n4 + c4];
            p[e] = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);   // the zeroed row + moe_hit_add
        } else {
            p[e] = src4[int64_t(e) * n4 + c4];   // copy_rows_from_mapped's load (plain, as it casts the volatile away)
        }
    }
    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(p[0].x * w0, p[0].y * w0, p[0].z * w0, p[0].w * w0);
#pragma unroll
    for (int e = 1; e < KC; ++e) {
        const float w = __ldg(weights + e);
        sum.x = fmaf(p[e].x, w, sum.x);
        sum.y = fmaf(p[e].y, w, sum.y);
        sum.z = fmaf(p[e].z, w, sum.z);
        sum.w = fmaf(p[e].w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}
}  // namespace

// mapped: the CPU rows (m_ymiss_, n_tok * k rows of n_embd); hits: the GPU's rows in the same layout; dst / count: the
// plan's hit entries (p_dst, p_counts + 1).  False (nothing launched): a shape combine_k10_vec4 would not take - the
// caller keeps the three launches.
bool native_moe_combine_mapped(const float* mapped, const float* hits, const int32_t* dst, const int32_t* count,
                               const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                               int n_tok, void* stream) {
    if (stream == nullptr || k != KC || shared == nullptr || n_tok < 1 || n_embd <= 0 || (n_embd & 3) != 0 ||
        (((uintptr_t) mapped | (uintptr_t) hits | (uintptr_t) shared | (uintptr_t) output) & 15u) != 0)
        return false;
    const int64_t n4 = n_embd >> 2;
    combine_vec4_mapped<<<dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), 128, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(mapped), reinterpret_cast<const float4*>(hits), dst, count, weights,
        reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4);
    return cudaPeekAtLastError() == cudaSuccess;
}
}  // namespace strata::kernels
