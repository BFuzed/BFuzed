#pragma once
// Tensor Core mma.sync.m16n8k16 dense/window GEMV implementations: win_gemv (delegated from gemv_window.cu), GDN out-proj MMA and
// shared gate/up MMA.
#include <cuda_runtime.h>
#include <cstdint>

#include "weights/weight_matrix.hpp"

namespace bfuzed {
// Exact FP32 SIMT fallback kept in gemv_window.cu for sensitive small/head ops and unaligned shapes.
void win_gemv_simt(const WeightMatrix& W, const float* x, int x_stride, float* y, int y_stride, int T, cudaStream_t s);

namespace winmma {
// Top-level win_gemv dispatcher: keeps sensitive small/indexer/lm_head ops on exact FP32 SIMT,
// dispatches heavy dense projections to mma.sync.m16n8k16.
void dispatch_win_gemv(const WeightMatrix& W, const float* x, int x_stride, float* y, int y_stride, int T,
                       cudaStream_t s);

// Fused GDN out-norm + out_proj [2048, 4096] via mma.sync.m16n8k16 (Dense16 or RawOrderBf16).
void launch_gdn_outproj(const WeightMatrix& out_proj, const float* o, const float* z, const uint16_t* norm,
                        float* y, int T, float eps, bool split_bf16x2, cudaStream_t s);

// Fused shared expert SiLU(gate(x)) * up(x) [512, 2048] via interleaved M=8+8 mma.sync.m16n8k16
// (Dense16, RawOrderBf16, or RawBf16).
void launch_shared_gateup(const WeightMatrix& sh_gate, const WeightMatrix& sh_up, const float* mixed,
                          float* sh_mid, int T, bool split_bf16x2, cudaStream_t s);

}  // namespace winmma
}  // namespace bfuzed
