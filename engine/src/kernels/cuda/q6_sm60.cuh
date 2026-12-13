// src/kernels/cuda/q6_sm60.cuh - STRATA_Q6_SM60=1 (opt-in): a Q6_K decode GEMV for Pascal (written for the GTX 1080 Ti's
// Q6_K output head, 248320 x 2048) on a layout rewritten IN PLACE: no byte of VRAM is added.  Included by native_mmvq.cu
// (inside its anonymous namespace, after q8_sm60.cuh), whose Q81Block, WARP, warp_sum, sub32_bytes and STRATA_DP4A it uses.
//
// Layout.  A row's Q6_K blocks are taken eight at a time (a "chunk": 2048 weights, 8 x 210 = 1680 bytes, so a row of
// n_in = 2048 c weights is c chunks) and each chunk's 1680 bytes are permuted inside the chunk:
//     [   0, 1024)  ql   int4 (h * 32 + x)  = word x of ql of blocks 4h .. 4h+3        (h = 0, 1; x = 0..31)
//     [1024, 1536)  qh   int4 (h * 16 + j)  = word j of qh of blocks 4h .. 4h+3        (j = 0..15)
//     [1536, 1664)  sc   int4 k             = for blocks 0..7: scales[so], scales[so + 4], so = 8 (k / 4) + k % 4
//     [1664, 1680)  d    the 8 blocks' fp16 d
// so a row stays row-local (a row subset gathered from the matrix - the MTP draft head - is the same layout) and every
// load of the kernel is a 16-byte load, lanes of a warp reading consecutive or broadcast 16-byte words.
//
// Arithmetic.  native_q6_k_mmvq_kernel<false> (one column) and native_mmvq_multi_kernel<Q6KTraits> / the interleaved
// IlQ6K kernels (2..8 columns, bitwise the one-column kernel) give an output as: thread (warp y, lane x) of a 4-warp
// workgroup sums, over the row's blocks y, y + 4, y + 8, ... in that order, tmp += q6_q8_dot_impl(word x of the block)
// = d * (0 + d8[0] * (dp0 * sc0) + d8[1] * (dp1 * sc1)); warp 0 then adds warps 1, 2, 3 in that order and the 32 lanes
// are reduced by the xor tree (16, 8, 4, 2, 1).  Here ONE warp computes a row: lane x keeps the four virtual warps' sums
// tmp[y] apart (block 8 c + 4 h + y is virtual warp y's (2 c + h)-th block, the generic order), adds them y = 0..3 and
// runs the same xor tree.  Per dot, the integer dp * sc is formed exactly as a float: dp4a with the accumulator
// 0x4B400000 gives the bits of 1.5 * 2^23 + dp (|dp| <= 16384), and fma(that, sc, -1.5 * 2^23 * sc) is dp * sc exactly
// (|dp * sc| < 2^22, +0 for 0), which is what the generic kernel's I2F gives; then the same FFMA chain in the same order.
// The weight codes are decoded once a row (sub32_bytes is __vsubss4(x, 0x20202020) for the codes' 0..63), the scales
// converted once a row, and the window's activations are staged in shared memory once a workgroup, per lane in the
// order its dots read them.  So every output is the generic kernel's bits (q6_sm60_parity checks it, T = 1..8).
#pragma once

namespace q6sm60 {

constexpr int CHUNK = 1680;                 // bytes of 8 Q6_K blocks, either layout
constexpr int THREADS = 256;                // 8 warps, one row per warp at a time
constexpr int WPB = THREADS / 32;
constexpr int MAX_COLS = 8;                 // columns of one launch (more run in passes: each column is independent)
constexpr int COL_SMEM = 2048 + 256;        // a chunk's staged activations, one column: u [4][32] int4, d8 [8][8] float
constexpr int COL_WORDS = COL_SMEM / 4;     // 576
constexpr std::size_t SMEM_CAP = 40 * 1024; // below the 48 KB static limit: no attribute to set, graph-capture safe

inline std::size_t smem_bytes(int ncols, int nchunks) { return std::size_t(ncols) * std::size_t(nchunks) * COL_SMEM; }

// packed byte p of a chunk <- GGUF byte src_byte(p) of the same chunk
__host__ __device__ inline int src_byte(int p) {
    if (p < 1024) {
        const int q = p >> 4, h = q >> 5, x = q & 31, y = (p & 15) >> 2, e = p & 3;
        return 210 * (4 * h + y) + 4 * x + e;
    }
    if (p < 1536) {
        const int r = p - 1024, q = r >> 4, h = q >> 4, j = q & 15, y = (r & 15) >> 2, e = r & 3;
        return 210 * (4 * h + y) + 128 + 4 * j + e;
    }
    if (p < 1664) {
        const int r = p - 1536, k = r >> 4, b = (r & 15) >> 1, s = r & 1;
        const int so = 8 * (k >> 2) + (k & 3);
        return 210 * b + 192 + so + 4 * s;
    }
    const int r = p - 1664, b = r >> 1, e = r & 1;
    return 210 * b + 208 + e;
}
// GGUF byte g of a chunk <- packed byte dst_byte(g) (the inverse of src_byte)
__host__ __device__ inline int dst_byte(int g) {
    const int b = g / 210, off = g % 210, h = b >> 2, y = b & 3;
    if (off < 128) return ((h * 32 + (off >> 2)) << 4) + 4 * y + (off & 3);
    if (off < 192) return 1024 + ((h * 16 + ((off - 128) >> 2)) << 4) + 4 * y + (off & 3);
    if (off < 208) {
        const int si = off - 192, s = (si >> 2) & 1, so = si - 4 * s, k = 4 * (so >> 3) + (so & 7);
        return 1536 + 16 * k + 2 * b + s;
    }
    return 1664 + 2 * b + (off - 208);
}

// In place, one chunk at a time per workgroup: the chunk is read whole into shared memory before any byte is written,
// and chunks are disjoint, so no temporary buffer is needed.  PACK: GGUF -> packed; else packed -> GGUF.
template<bool PACK>
__global__ void repack_kernel(uint8_t* __restrict__ w, std::size_t nchunks) {
    __shared__ __align__(16) uint8_t buf[CHUNK];
    uint16_t* b16 = reinterpret_cast<uint16_t*>(buf);
    for (std::size_t c = blockIdx.x; c < nchunks; c += gridDim.x) {
        uint16_t* p16 = reinterpret_cast<uint16_t*>(w + c * CHUNK);   // the GGUF layout is 2-byte aligned
        for (int i = int(threadIdx.x); i < CHUNK / 2; i += int(blockDim.x)) b16[i] = p16[i];
        __syncthreads();
        for (int i = int(threadIdx.x); i < CHUNK / 2; i += int(blockDim.x)) {
            const int lo = PACK ? src_byte(2 * i) : dst_byte(2 * i);
            const int hi = PACK ? src_byte(2 * i + 1) : dst_byte(2 * i + 1);
            p16[i] = uint16_t(buf[lo] | (buf[hi] << 8));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ int4 ldg16(const uint8_t* p) { return __ldg(reinterpret_cast<const int4*>(p)); }
__device__ __forceinline__ int sbyte(int word, int k) { return int(unsigned(word) << (24 - 8 * k)) >> 24; }   // signed byte k
__device__ __forceinline__ float half_of(int word, int k) {
    return __half2float(__ushort_as_half((unsigned short) (unsigned(word) >> (16 * k))));
}

template<int NC>
__launch_bounds__(THREADS, 2)
__global__ void kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                       int n_in, int n_out, int nchunks) {
    extern __shared__ int4 q6sm60_smem[];
    int* sw = reinterpret_cast<int*>(q6sm60_smem);
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int x_stride = n_in / 32;   // q8_1 blocks per column

    // stage: column j, chunk c at words (j * nchunks + c) * COL_WORDS.  u: word (q * 32 + l) * 4 + e holds lane l's
    // activation word for dot s = 4 q + e (block b = s / 2 of the chunk, half i = s % 2); d8: word 512 + r * 8 + b holds
    // the d of q8_1 block 8 b + r of the chunk
    for (int t = int(threadIdx.x); t < NC * nchunks * COL_WORDS; t += THREADS) {
        const int jc = t / COL_WORDS, k = t - jc * COL_WORDS;
        const int j = jc / nchunks, c = jc - j * nchunks;
        const Q81Block* xc = x + std::size_t(j) * x_stride + c * 64;
        if (k < 512) {
            const int q = k >> 7, l = (k >> 2) & 31, e = k & 3;
            const int s = 4 * q + e, b = s >> 1, i = s & 1;
            const int bq8 = 4 * (l / 16) + (l % 16) / 8;
            sw[t] = reinterpret_cast<const int*>(xc[8 * b + bq8 + 2 * i].qs)[l % 8];
        } else {
            const int r = (k - 512) >> 3, b = (k - 512) & 7;
            reinterpret_cast<float*>(sw)[t] = __low2float(xc[8 * b + r].ds);
        }
    }
    __syncthreads();

    const int jw = 8 * (lane / 16) + lane % 8;            // the qh word of the lane (Q6KTraits::load)
    const int kw = 4 * (lane / 16) + (lane % 16) / 4;     // its scale pair group
    const int vh_shift = 2 * ((lane % 16) / 8);
    const int bq8 = 4 * (lane / 16) + (lane % 16) / 8;    // its first q8_1 block of a Q6_K block
    const std::size_t row_bytes = std::size_t(nchunks) * CHUNK;
    for (int row = int(blockIdx.x) * WPB + warp; row < n_out; row += int(gridDim.x) * WPB) {
        float tmp[NC][4];
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) tmp[j][v] = 0.0f;
        const uint8_t* wr = w + std::size_t(row) * row_bytes;
        for (int c = 0; c < nchunks; ++c) {
            const uint8_t* wc = wr + std::size_t(c) * CHUNK;
            const int4 ql0 = ldg16(wc + 16 * lane), ql1 = ldg16(wc + 512 + 16 * lane);
            const int4 qh0 = ldg16(wc + 1024 + 16 * jw), qh1 = ldg16(wc + 1280 + 16 * jw);
            const int4 scv = ldg16(wc + 1536 + 16 * kw);
            const int4 dv = ldg16(wc + 1664);
            const int scw[4] = {scv.x, scv.y, scv.z, scv.w};
            const int dw[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int4 qlh = h ? ql1 : ql0;
                const int4 qhh = h ? qh1 : qh0;
                const int vl[4] = {qlh.x, qlh.y, qlh.z, qlh.w};
                const int vhr[4] = {qhh.x, qhh.y, qhh.z, qhh.w};
                int vi[4][2];
                float fs[4][2], nc[4][2], dd[4];
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int b = 4 * h + v;
                    const int vh = vhr[v] >> vh_shift;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int vil = (vl[v] >> (4 * i)) & 0x0f0f0f0f;
                        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
                        vi[v][i] = sub32_bytes(vil | vih);
                        const int sc = sbyte(scw[b >> 1], 2 * (b & 1) + i);
                        fs[v][i] = float(sc);
                        nc[v][i] = -12582912.0f * fs[v][i];   // exact: |sc| <= 128
                    }
                    dd[v] = half_of(dw[b >> 1], b & 1);
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4* su = q6sm60_smem + (j * nchunks + c) * (COL_SMEM / 16);
                    const int4 ua = su[(2 * h) * 32 + lane], ub = su[(2 * h + 1) * 32 + lane];
                    const float4 da = reinterpret_cast<const float4*>(su + 128)[bq8 * 2 + h];
                    const float4 db = reinterpret_cast<const float4*>(su + 128)[(bq8 + 2) * 2 + h];
                    const int u[4][2] = {{ua.x, ua.y}, {ua.z, ua.w}, {ub.x, ub.y}, {ub.z, ub.w}};
                    const float d8a[4] = {da.x, da.y, da.z, da.w};
                    const float d8b[4] = {db.x, db.y, db.z, db.w};
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const float p0 = __fmaf_rn(__int_as_float(STRATA_DP4A(vi[v][0], u[v][0], 0x4B400000)), fs[v][0], nc[v][0]);
                        const float p1 = __fmaf_rn(__int_as_float(STRATA_DP4A(vi[v][1], u[v][1], 0x4B400000)), fs[v][1], nc[v][1]);
                        float sumf = 0.0f;   // q6_q8_dot_impl's expression, in its order
                        sumf += d8a[v] * p0;
                        sumf += d8b[v] * p1;
                        tmp[j][v] += dd[v] * sumf;
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float a = tmp[j][0];   // warp 0's sum, then warps 1, 2, 3 added in that order
            a += tmp[j][1];
            a += tmp[j][2];
            a += tmp[j][3];
            a = warp_sum(a);
            if (lane == 0) y[std::size_t(j) * n_out + row] = a;
        }
    }
}

inline int blocks_per_sm() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q6_SM60_BPS");
        const int n = e ? std::atoi(e) : 0;
        return n >= 1 && n <= 8 ? n : 2;
    }();
    return v;
}

template<int NC>
void launch_nc(const uint8_t* w, const Q81Block* x, float* y, int n_in, int n_out, int nchunks, cudaStream_t s) {
    const int groups = (n_out + WPB - 1) / WPB;
    const int grid = (std::min)(groups, q8sm60::sm_count() * blocks_per_sm());
    kernel<NC><<<unsigned(grid), THREADS, smem_bytes(NC, nchunks), s>>>(w, x, y, n_in, n_out, nchunks);
}

// any column count, in passes of at most MAX_COLS (and what fits the shared-memory cap)
inline void launch(const void* w, const Q81Block* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int nchunks = n_in / 2048;
    int per = MAX_COLS;
    while (per > 1 && smem_bytes(per, nchunks) > SMEM_CAP) --per;
    const auto* wb = static_cast<const uint8_t*>(w);
    for (int j0 = 0; j0 < ncols; j0 += per) {
        const int nj = (std::min)(per, ncols - j0);
        const Q81Block* xj = x + std::size_t(j0) * std::size_t(n_in / 32);
        float* yj = y + std::size_t(j0) * std::size_t(n_out);
        switch (nj) {
            case 1: launch_nc<1>(wb, xj, yj, n_in, n_out, nchunks, s); break;
            case 2: launch_nc<2>(wb, xj, yj, n_in, n_out, nchunks, s); break;
            case 3: launch_nc<3>(wb, xj, yj, n_in, n_out, nchunks, s); break;
            case 4: launch_nc<4>(wb, xj, yj, n_in, n_out, nchunks, s); break;
            case 5: launch_nc<5>(wb, xj, yj, n_in, n_out, nchunks, s); break;
            case 6: launch_nc<6>(wb, xj, yj, n_in, n_out, nchunks, s); break;
            case 7: launch_nc<7>(wb, xj, yj, n_in, n_out, nchunks, s); break;
            default: launch_nc<8>(wb, xj, yj, n_in, n_out, nchunks, s); break;
        }
    }
}

// the shapes this layout takes: whole chunks a row, 16-byte aligned rows (1680 = 105 * 16), a staged chunk that fits
inline bool eligible(const void* w, int n_in, int n_out) {
    return w != nullptr && n_in > 0 && n_in % 2048 == 0 && n_out > 0 && reinterpret_cast<std::uintptr_t>(w) % 16 == 0 &&
           smem_bytes(1, n_in / 2048) <= SMEM_CAP;
}

} // namespace q6sm60
