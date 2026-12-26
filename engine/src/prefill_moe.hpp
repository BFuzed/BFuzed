#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
// Prefill MoE device helpers (grouped expert GEMM path, see prefill_v2.cpp).
constexpr int kPfmMaxGroup = 16;   // experts decoded together into one BF16 scratch slot

struct PfmDecodeJob {
    const uint8_t* gu[kPfmMaxGroup];
    const uint8_t* dn[kPfmMaxGroup];
    int n;
    uint8_t codec;   // ExpertCodec of the blobs (0 = Dict3B pages, 1 = quantized levels: coded units or a lossless Dict3B matrix)
};

// counts[e] = #routed (token,k) pairs of expert e; offsets[0..256] = exclusive scan of counts.
void launch_pfm_count(const int32_t* top_ids, int P, int32_t* counts, cudaStream_t stream);
void launch_pfm_scan(const int32_t* counts, int32_t* offsets, cudaStream_t stream);
// Packed (expert-major, token-ascending) row lists: row_tok[r], row_w[r], slot_of[t*8+k] = r.
void launch_pfm_compact(const int32_t* top_ids, const float* top_w, int P, const int32_t* offsets,
                        int32_t* row_tok, float* row_w, int32_t* slot_of, cudaStream_t stream);
// Decode job.n experts: out_gu[j] = [1024, 2048] BF16, out_dn[j] = [2048, 512] BF16 (contiguous per expert).
void launch_pfm_decode(const PfmDecodeJob& job, uint16_t* out_gu, uint16_t* out_dn, cudaStream_t stream);
// mid[r, 0..511] = bf16(silu(gu[r, 0..511]) * gu[r, 512..1023])
void launch_pfm_silu(const float* gu, uint16_t* mid, int rows, cudaStream_t stream);

}  // namespace bfuzed
