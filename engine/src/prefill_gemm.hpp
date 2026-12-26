#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
// Prefill grouped expert GEMMs (prefill_gemm.cu). A group = up to kPfgMaxExp experts whose rows are contiguous
// (expert-major) starting at group-relative row 0.
constexpr int kPfgMaxExp = 16;

struct PfgGroup {
    int n_exp = 0;
    int bm = 128;                         // row tile: 64 or 128
    int row_off[kPfgMaxExp + 1] = {};     // group-relative first row of each expert (+ total)
    int mt_off[kPfgMaxExp + 1] = {};      // first m-tile index of each expert (+ total)
    const uint16_t* w[kPfgMaxExp] = {};   // decoded BF16 weights of the expert: gate_up [1024, 2048] or down [2048, 512]
};

// counts[e] rows per expert (0 allowed), w[e] weight pointer. bm = 64 or 128.
void pfg_build_group(PfgGroup& g, int n_exp, const int* counts, const uint16_t* const* w, int bm);
// mid_out[row, 0..511] = bf16(silu(gate) * up) for the group's rows; row_tok_r0 = row_tok + r0 (token index per row).
void launch_pfg_gate_up(const PfgGroup& g, const uint16_t* x_bf16, const int32_t* row_tok_r0, uint16_t* mid_out,
                        cudaStream_t stream);
// out[row, 0..2047] = mid[row, :] x W_dn^T (fp32)
void launch_pfg_down(const PfgGroup& g, const uint16_t* mid_in, float* out, cudaStream_t stream);

}  // namespace bfuzed
