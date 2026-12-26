#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed {
// Chunked gated delta rule for prefill (prefill_gdn.cu). Same inputs/outputs as the sequential batch recurrence kernel:
// state [128 k][32 h][128 v] (updated in place), qkv_act [T, 8192] (q l2-normed+scaled | k l2-normed | v), gate/beta [T, 32],
// o_out [T, 4096] (pre-norm output). scratch: gdn_chunked_scratch_floats() floats of device memory.
size_t gdn_chunked_scratch_floats();
void launch_gdn_chunked(float* state, const float* qkv_act, const float* gate, const float* beta, float* o_out, int T,
                        float* scratch, cudaStream_t stream);

}  // namespace bfuzed
