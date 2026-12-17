// src/nemochonk/nc_quant.hpp - the dense matrices' layout in VRAM, and the quantizer (host).
//
// 32 rows are interleaved (one warp reads one 128-byte line per word).  A super-block holds 64 columns:
//   B = 4, 5, 6, 8: [32 rows x 2 half scales] then, for each 32 columns, B words per row: values packed LSB first as
//                   signed B-bit integers; value = q * scale / 4096
//   B = 16        : 32 words per row, two BF16 values each
#pragma once
#include <cstdint>
#include <cstddef>

namespace nemochonk {
constexpr float kScaleMul = 4096.f;
constexpr int sb_words(int B) { return B == 16 ? 32 : 1 + 2 * B; }
inline size_t mat_bytes(int B, int64_t rows, int64_t cols) {
    return (size_t) ((rows + 31) / 32) * (size_t) (cols / 64) * (size_t) sb_words(B) * 128;
}
/// src: BF16, rows first.  Multi-threaded.  rows need not be a multiple of 32 (the rest is zero); cols % 64 == 0.
void quantize_bf16(const uint16_t* src, int64_t rows, int64_t cols, int B, uint32_t* dst, int threads);
}  // namespace nemochonk
