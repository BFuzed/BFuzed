#pragma once
// Prefill utility launchers (prefill/pf_ops.cu): small element-wise / per-row kernels around the cuBLAS GEMMs of the chunked prefill.
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
void launch_f32_to_bf16(const float* src, uint16_t* dst, int n, cudaStream_t stream);
// Replicate BF16 embedding rows [T][n_embd] -> FP32 R[T][hc][n_embd]
void launch_embed_to_hc_batch(const uint16_t* emb_bf16, float* R_f32, int T, int n_embd, int hc, cudaStream_t stream);
// PLE block post-projection ops for T tokens (layer 1, dilation 3, hist 9): updates R and ple_hist in place
void launch_ple_postops_batch(float* R, float* ple_hist, const float* key_raw, const float* value_raw,
                              const uint16_t* norm_key, const uint16_t* norm_query, const uint16_t* norm_conv,
                              const uint16_t* conv1d_w, float* ws_key, float* ws_query, float* ws_gated, float* ws_norm,
                              int T, float eps, cudaStream_t stream);
// Router top-8 softmax for T rows of 256 logits
void launch_router_top8_batch(const float* logits, int32_t* top_ids, float* top_w, int T, cudaStream_t stream);

}  // namespace bfuzed
