#pragma once
// Device side of an operand (the layout: dense/matrix.hpp): the last step of every kernel that computes the input of a product. A warp holds 128 consecutive columns of one
// row, lane l the columns first + 4 l + {0, 1, 2, 3}. The operations are spelled out (round to nearest, no contraction), so every kernel that ends here gives the same bits.
#include "dense/matrix.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed::dense {
__device__ __forceinline__ void had_stage(float (&v)[4], int lane, int k) {       // the partner o lies 4 k columns away: o + v in one half, o - v in the other, rounded once
    const float sign = (lane & k) ? -1.f : 1.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmaf_rn(v[j], sign, __shfl_xor_sync(0xFFFFFFFFu, v[j], k));
}

// v = H v, H the Hadamard matrix of 128 with entries +-1, over the strides 1, 2, 4 .. 64 in this order
__device__ __forceinline__ void had128_sums(float (&v)[4], int lane) {
    const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]), a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[2] = __fsub_rn(a0, a2);
    v[3] = __fsub_rn(a1, a3);
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) had_stage(v, lane, k);
}
__device__ __forceinline__ void over_root128(float (&v)[4], float times) {         // times 1 / sqrt(128) and a power of two
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], 0.08838834764831845f * times);
}
// v = H v: the Hadamard transform of the warp's 128 values over sqrt(128), times a power of two
__device__ __forceinline__ void had128(float (&v)[4], int lane, float times = 1.f) {
    had128_sums(v, lane);
    over_root128(v, times);
}

__device__ __forceinline__ void scale_fp16(float (&v)[4], const uint16_t* s) {    // times four fp16 values
    const uint2 p = *reinterpret_cast<const uint2*>(s);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&p.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
    v[0] = __fmul_rn(v[0], a.x);
    v[1] = __fmul_rn(v[1], a.y);
    v[2] = __fmul_rn(v[2], b.x);
    v[3] = __fmul_rn(v[3], b.y);
}

// h = silu(gate) * up
__device__ __forceinline__ void silu_times(const float (&gate)[4], const float (&up)[4], float (&h)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __fmul_rn(__fmul_rn(gate[j], __frcp_rn(__fadd_rn(1.f, expf(-gate[j])))), up[j]);
}

__device__ __forceinline__ void parts_bf16(float x, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat16 h = __float2bfloat16_rn(x);
    hi = __bfloat16_as_ushort(h);
    lo = __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(x, __bfloat162float(h))));
}
__device__ __forceinline__ uint32_t pair_fp16(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.f), 65504.f), fminf(fmaxf(b, -65504.f), 65504.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// The same as plain FP16 rows (RowForm::Fp16). Warp-collective.
__device__ __forceinline__ void store_rows(const Target& t, const float (&x)[4], int lane, int row, int first, int cols) {
    float v[4] = {x[0], x[1], x[2], x[3]};
    if (t.su) {
        scale_fp16(v, t.su + first + 4 * lane);
        had128(v, lane, kPromptRowsScale);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kPlainRowsScale);
    }
    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(t.operand) + static_cast<size_t>(row) * static_cast<size_t>(cols) + first + 4 * lane) = make_uint2(pair_fp16(v[0], v[1]), pair_fp16(v[2], v[3]));
}

// ---- rows in INT8 (RowForm::Int8). Bytes from the start of a row: the code of input c; the scale and the sum of the inputs 128 g .. 128 g + 127
__host__ __device__ constexpr int int8_pair_at(int g) { return 256 * g + 128; }

inline constexpr float kInt8Scale = 0.08838834764831845f / 127.0f;                    // times the largest sum of a Hadamard transform: the scale of its codes
inline constexpr uint32_t kInt8Least = 27u << 23;             // 2^-100 as bits: 128 values that all lie below it are zeros
struct Int8Group {
    uint32_t codes;                                           // the lane's four, the first in the low byte
    float scale;                                              // on all lanes, like
    int sum;                                                  // that of the 128 codes
};
// The warp's 128 sums of a Hadamard transform (had128_sums) in 8 bits; its factor 1 / sqrt(128) goes into the scale. The largest is found by its bits, a whole number, in one instruction for the
// warp. A code is the low byte of 1.5 x 2^23 + value x 127 / largest: rounded once, to the nearest, ties to even. What is not finite stays so through the scale (one NaN makes all 128 sums NaN).
// Warp-collective.
__device__ __forceinline__ Int8Group int8_group(const float (&v)[4]) {
    const uint32_t most = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))));
    const bool some = most >= kInt8Least;
    const float top = __uint_as_float(most), times = some ? __fdiv_rn(127.f, top) : 0.f;
    uint32_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = __float_as_uint(__fmaf_rn(v[j], times, 12582912.f));
    Int8Group g;
    g.codes = __byte_perm(__byte_perm(q[0], q[1], 0x0040u), __byte_perm(q[2], q[3], 0x0040u), 0x5410u);
    g.scale = some ? __fmul_rn(top, kInt8Scale) : 0.f;
    g.sum = __reduce_add_sync(0xFFFFFFFFu, __dp4a(static_cast<int>(g.codes), 0x01010101, 0));
    return g;
}
// The warp's group into its 256 bytes. A lane trades half a word with the one that has the inputs 8 further on or back. Warp-collective.
__device__ __forceinline__ void put_int8(uint8_t* to, const Int8Group& g, int lane) {
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, g.codes, 2);
    *reinterpret_cast<uint32_t*>(to + 16 * (lane >> 2) + 8 * (lane & 1) + 2 * (lane & 2)) = __byte_perm(g.codes, other, lane & 2 ? 0x3276u : 0x5410u);
    if (!lane) *reinterpret_cast<uint2*>(to + int8_pair_at(0)) = make_uint2(__float_as_uint(g.scale), static_cast<uint32_t>(g.sum));
}
// store_rows for such a row. Warp-collective.
__device__ __forceinline__ void store_int8(const Target& t, const float (&x)[4], int lane, int row, int first, int cols) {
    float v[4] = {x[0], x[1], x[2], x[3]};
    scale_fp16(v, t.su + first + 4 * lane);
    had128_sums(v, lane);
    put_int8(static_cast<uint8_t*>(t.operand) + 2u * (static_cast<size_t>(row) * static_cast<size_t>(cols) + first), int8_group(v), lane);
}

// ---- a window's operand in INT8 (RowForm::Bytes). For every eight rows and 128 inputs the 2,048 bytes that are theirs in FP16, and in them: four times 256 bytes, the codes of eight rows and 32 inputs as
// operand B of mma.m16n8k32 (lane l: row l / 4, of either sixteen the inputs 2 (l % 4) + {0, 1, 8, 9}, the order of the weights in a lane that opens a tile); then for every row an FP32 pair: what a sum of
// products of codes with the weights' bytes is worth, and what the constant part of the weights adds to every output.
inline constexpr float kByteStep = 4 * 1774.f / 262144, kByteBase = 1025.5f * 1774 / 262144 - 1329.f / 128;   // a weight (1024 + S) U + V as 4 U (S >> 2) + the middle of what the two lost bits can be
inline constexpr int kWindowCodes = 1024, kWindowGroup = kWindowCodes + 64, kWindowApart = 2048;              // bytes of the codes, of all that belongs to eight rows and 128 inputs, from one to the next
static_assert(operand_bytes(128, 8, kExl3Record) == kWindowApart);
// The warp's 128 sums of a Hadamard transform (had128_sums) there. Warp-collective.
__device__ __forceinline__ void put_window_int8(void* operand, const float (&v)[4], int lane, int row, int first, int cols) {
    const Int8Group g = int8_group(v);
    uint8_t* const to = static_cast<uint8_t*>(operand) + (static_cast<size_t>(row >> 3) * static_cast<size_t>(cols >> 7) + static_cast<size_t>(first >> 7)) * kWindowApart;
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, g.codes, 2);
    const int tile = lane >> 2, q = 2 * (lane & 1) + ((lane & 2) >> 1);
    *reinterpret_cast<uint32_t*>(to + (tile >> 1) * 256 + ((row & 7) * 4 + q) * 8 + (tile & 1) * 4) = __byte_perm(g.codes, other, lane & 2 ? 0x3276u : 0x5410u);
    if (lane == 0) {
        const float scale = __fmul_rn(g.scale, kRowsScale);
        *reinterpret_cast<float2*>(to + kWindowCodes + (row & 7) * 8) = make_float2(__fmul_rn(scale, kByteStep), __fmul_rn(__fmul_rn(scale, kByteBase), static_cast<float>(g.sum)));
    }
}

// The warp's columns first .. first + 127 (first a multiple of 128) of row `row` of a matrix with `cols` inputs, as target t's operand. Warp-collective.
__device__ __forceinline__ void store_operand(const Target& t, const float (&x)[4], int lane, int row, int first, int cols) {
    // the four columns: pairs 0 and 1 go to two neighbouring lanes' records, the same half of each
    const int k = first + 4 * lane, half = (k >> 3) & 1, m = (k & 7) >> 1;
    const size_t record = (static_cast<size_t>(row >> 3) * static_cast<size_t>(cols >> 4) + static_cast<size_t>(k >> 4)) * 32u + static_cast<size_t>((row & 7) * 4 + m);
    if (t.su) {
        float v[4] = {x[0], x[1], x[2], x[3]};
        scale_fp16(v, t.su + first + 4 * lane);
        had128_sums(v, lane);
        if (t.rows == RowForm::Bytes) return put_window_int8(t.operand, v, lane, row, first, cols);
        over_root128(v, kRowsScale);
        uint32_t* const rec = static_cast<uint32_t*>(t.operand) + record * (kExl3Record / 4u);
        rec[half] = pair_fp16(v[0], v[1]);
        rec[2 + half] = pair_fp16(v[2], v[3]);
        return;
    }
    uint32_t h[4], l[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) parts_bf16(x[j], h[j], l[j]);
    uint32_t* const rec = static_cast<uint32_t*>(t.operand) + record * (kPlanesRecord / 4u);
    rec[half] = h[0] | h[1] << 16;
    rec[2 + half] = l[0] | l[1] << 16;
    rec[4 + half] = h[2] | h[3] << 16;
    rec[6 + half] = l[2] | l[3] << 16;
}

}  // namespace bfuzed::dense
