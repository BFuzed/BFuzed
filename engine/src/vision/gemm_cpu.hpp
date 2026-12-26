#pragma once
// Matrix products of the CPU vision encoder: Y[M][N] = X[M][K] . W[N][K]^T, row-major, with one fixed arithmetic order per output
// element (eight fused-multiply-add partial sums over k mod 8, then a fixed addition tree), whatever the tiling or thread count.
#include <cstdint>

namespace bfuzed::vision {
/// W holds bf16 bit patterns (widened exactly). `round_x`: X is first rounded to bf16 (nearest even) element by element.
/// Does nothing unless M > 0, N > 0, K >= 0 and K % 8 == 0 (K == 0 fills Y with zeros). `threads` <= 0 means 1.
void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, int threads, bool round_x);

/// W is float32; X is used as it is.
void gemm_f32w(const float* X, const float* W, float* Y, int M, int N, int K, int threads);

/// AVX2 and FMA present, and the OS keeps the 256-bit registers across task switches.
bool cpu_gemm_supported();

}  // namespace bfuzed::vision
