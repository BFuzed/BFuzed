#pragma once
// Shared Tensor Core fragment contract.
//
// Swap-AB orientation for small-batch decode (T in 1..8):
//   A = 16 output weight rows x 16 K  (BF16, row-major)
//   B = 8 batch rows x 16 K           (BF16, col-major in MMA = row-major [8][16] of activations, rows >= T zero-padded)
//   D = C + A * B                     (FP32, 16 output rows x 8 batch rows)
//
// Works on sm_80 / sm_86 / sm_89 / sm_120 (no WGMMA / tcgen05).
// I1 invariance: fixed split/grid independent of T, zero-padded rows t >= T, fixed-order reduction only.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace mma {
// Single-instruction BF16 Tensor Core MMA: D[16x8 f32] = A[16x16 bf16 row] * B[16x8 bf16 col] + C[16x8 f32].
// Per-lane mapping (g = lane >> 2 in 0..7, q = lane & 3 in 0..3):
//   a0 = (row g,   k 2q..2q+1),   a1 = (row g+8, k 2q..2q+1)
//   a2 = (row g,   k 2q+8..2q+9), a3 = (row g+8, k 2q+8..2q+9)
//   b0 = (col g,   k 2q..2q+1),   b1 = (col g,   k 2q+8..2q+9)
//   d0 = (row g,   col 2q),       d1 = (row g,   col 2q+1)
//   d2 = (row g+8, col 2q),       d3 = (row g+8, col 2q+1)
__device__ __forceinline__ void m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1,
                                              float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// Explicit round-to-nearest-even FP32 -> BF16 split (hi + lo), safe under global --use_fast_math.
// Weights are already exact BF16, so SplitBf16x2 splits ONLY activations B:
//   hi = bf16_rn(x), lo = bf16_rn(__fsub_rn(x, float(hi))).
// Accumulation order is fixed: D = mma(A, hi, D); D = mma(A, lo, D).
__device__ __forceinline__ void split_fp32_to_bf16x2(float x, uint16_t& hi_bits, uint16_t& lo_bits) {
    const __nv_bfloat16 h = __float2bfloat16_rn(x);
    const float hf = __bfloat162float(h);
    const __nv_bfloat16 l = __float2bfloat16_rn(__fsub_rn(x, hf));
    hi_bits = __bfloat16_as_ushort(h);
    lo_bits = __bfloat16_as_ushort(l);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float x0, float x1) {
    const uint16_t h0 = __bfloat16_as_ushort(__float2bfloat16_rn(x0));
    const uint16_t h1 = __bfloat16_as_ushort(__float2bfloat16_rn(x1));
    return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}

__device__ __forceinline__ void pack_split_bf16x2(float x0, float x1, uint32_t& hi_pair, uint32_t& lo_pair) {
    uint16_t h0, l0, h1, l1;
    split_fp32_to_bf16x2(x0, h0, l0);
    split_fp32_to_bf16x2(x1, h1, l1);
    hi_pair = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    lo_pair = static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16);
}

// K-permutation for register-direct RawBf16 / RawOrderBf16 / Hcc13 loading (zero smem, zero shuffles):
//   In a 64-K chunk (4 MMA steps s = 0..3), thread (g = lane >> 2, q = lane & 3) loads 16 contiguous K values
//   at K = chunk + 16*q + [0..15] (8 uint32_t bf16x2 words w[0..7] for row g and w8[0..7] for row g+8).
//   Step s uses: a0 = w[2*s], a1 = w8[2*s], a2 = w[2*s+1], a3 = w8[2*s+1].
//   Matching B load for batch row g: b0 = x_bf16x2[g][chunk/2 + 8*q + 2*s], b1 = x_bf16x2[g][chunk/2 + 8*q + 2*s + 1].
//   Because the K-permutation maps (q, s, half) -> (16*q + 4*s + 2*half) identically for A and B across all T,
//   dot products are exact and I1-invariant.

// Load four 8x8 BF16 tiles (one 16x16 A operand for mma.sync.m16n8k16) from shared memory.
// Thread addressing: lane 0..7 -> rows 0..7 k=0..7, 8..15 -> rows 8..15 k=0..7,
//                    16..23 -> rows 0..7 k=8..15, 24..31 -> rows 8..15 k=8..15 (each pointer 16-byte aligned).
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

}  // namespace mma
}  // namespace bfuzed
