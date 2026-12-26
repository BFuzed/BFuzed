#pragma once
// The GPU encoder's own kernels (elementwise pieces and the fused attention). Half-precision storage is passed as uint16_t bit patterns.
// Compiled with -fmad=false -prec-div=true -prec-sqrt=true -ftz=false: the arithmetic order of every kernel is part of the
// result.
#include <cuda_runtime.h>

#include <cstdint>

namespace bfuzed::vision::kern {
/// x[t][c] += bpatch[c] + (the bilinear mix of the 48x48 position table around patch t). x: [n][1152].
void embed_finish(float* x, const float* bpatch, const float* pos, int n, int gx, int gy, cudaStream_t s);

/// A warp per row: out[r] = bf16(LayerNorm(x[r]) * w + b). x: [n][1152] fp32; out: bf16 bits.
void layer_norm(const float* x, const float* w, const float* b, uint16_t* out, int n, cudaStream_t s);

/// g: [n][3456] product output. Rotated q, k and v, fp16 bits, head-major [16][n][80]; columns 72..79 are never written.
/// rope_y / rope_x: [count][18][2] (cos, sin) of the patch row / column index.
void qkv_epilogue(const float* g, const float* bqkv, const float* rope_y, const float* rope_x, int n, int gx, uint16_t* q, uint16_t* k, uint16_t* v, cudaStream_t s);

/// Fused attention over all keys. q, k, v: fp16 [16][n][80]; out: bf16 bits [n][1152]. scale_log2 = (1 / sqrt(72)) * log2(e).
void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, float scale_log2, uint16_t* out, cudaStream_t s);

/// x[r][c] += g[r][c] + bias[c]; x, g: [n][1152].
void bias_residual(float* x, const float* g, const float* bias, int n, cudaStream_t s);

/// out[r][c] = bf16(gelu(g[r][c] + bias[c])), the tanh form (blocks) or the erf form (merger).
void bias_gelu(const float* g, const float* bias, uint16_t* out, int rows, int width, bool erf_form, cudaStream_t s);

/// y = g + bias: fp32 into out32 and its bf16 bits into out16.
void bias_out(const float* g, const float* bias, float* out32, uint16_t* out16, int rows, int width, cudaStream_t s);

/// One empty launch (a device without code for this build fails here).
void probe(cudaStream_t s);

}  // namespace bfuzed::vision::kern
