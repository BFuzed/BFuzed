#pragma once
// The vision tower's device kernels (launchers on a stream). The residual x is FP32 [n][1536] in window order (preprocess.hpp); order[i] is the raster index of row i. Weights
// arrive as the file holds them: matrices in planes (dense/planes_codec.hpp), decoded here once a pass to FP16 times a power of two, vectors in BF16. A product's input is FP16;
// where `lo` is given, in two parts, x = h + lo with lo the FP16 value of what rounding to h left over.
#include "dense/planes_codec.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed::muse::tower {
inline constexpr int kWide = 1536, kInner = 8960, kHeadsV = 16, kHeadV = 96, kTable = 32;
inline constexpr int kPatchValues = 2 * 3 * 14 * 14;          // frame, channel, row, column
inline constexpr int kPairsV = kHeadV / 2;                    // rotated pairs of a head: 24 by the column, 24 by the row

// out[r][c] = w[r][c] * scale, FP16 [rows][cols]: exact when `scale` is the power of two that brings the largest weight just under 2^15.
void decode_fp16(const planes::Planes& w, uint32_t rows, uint32_t cols, float scale, uint16_t* out, cudaStream_t s);
void widen_fp16(const uint16_t* bf16, size_t count, float scale, uint16_t* out, cudaStream_t s);

// The patches of a picture in raster order, [n][1176], as whole numbers 2 v - 255 (255 times what the model reads; exact in FP16). `a`, `b`: the two frames, RGB, gw * 14 wide.
void patch_rows(const uint8_t* a, const uint8_t* b, int gw, int n, uint16_t* rows, cudaStream_t s);

// x[i] = LayerNorm(e[order[i]] + the position table read for that patch); `table` FP16 [32 * 32][1536] times 1 / table_scale, read bilinearly, nothing outside it.
void embed(const float* e, const int32_t* order, const uint16_t* table, float table_scale, const uint16_t* w, const uint16_t* b, float* x, int n, int gh, int gw, cudaStream_t s);

// h (+ lo) = LayerNorm(x), FP16, for `rows` rows; `add` not null: x += add + bias first.
void norm_rows(float* x, const float* add, const uint16_t* bias, const uint16_t* w, const uint16_t* b, uint16_t* h, uint16_t* lo, int rows, cudaStream_t s);
void add_rows(float* x, const float* add, const uint16_t* bias, int rows, cudaStream_t s);          // x += add + bias

// g [rows][3 * 1536] (the products q, k, v of rows r0 ..) + bias -> FP16 [16][n][96] each, q and k turned by the row's patch: `turns` = (cos, sin) [positions][24]. qkv = q, k, v
// and the second parts of q and k, one behind the other.
void split_qkv(const float* g, const uint16_t* const bias[3], const int32_t* order, const float2* turns, int gw, int r0, int rows, int n, uint16_t* qkv, cudaStream_t s);

struct Span { int q0, q1, k0, k1; };                          // queries [q0, q1), at most 64, over the keys [k0, k1)
void attention(const uint16_t* qkv, const Span* spans, int count, int n, uint16_t* out, uint16_t* lo, cudaStream_t s);                          // out (+ lo) FP16 [n][1536]

void gelu_rows(const float* g, const uint16_t* bias, int rows, int cols, uint16_t* h, uint16_t* lo, cudaStream_t s);   // h (+ lo) = gelu(g + bias), the exact (erf) form

// The last norm, a group's 2 x 2 average (pool 2), the merge: y [cells][4 * 1536], FP16, cells in raster order, value c of the four patches of a cell side by side. at[r]: raster
// patch r's row in x.
void merge_rows(const float* x, const int32_t* at, const uint16_t* w, const uint16_t* b, int gh, int gw, int pool, uint16_t* y, cudaStream_t s);
void unit_rows(float* y, int rows, int cols, float eps, cudaStream_t s);                                         // y / sqrt(mean(y^2) + eps)

}  // namespace bfuzed::muse::tower
