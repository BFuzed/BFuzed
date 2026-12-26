// DFlash2 aux taps (draft/dflash_tap.hpp): the hidden state of a tapped layer of every window / prefill row as BF16.
#include "draft/dflash_tap.hpp"

#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>

namespace bfuzed {
namespace {
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}

__global__ void capture_dflash_aux_kernel(const float* __restrict__ R,
                                          const float* __restrict__ mixed_f32,
                                          uint16_t* __restrict__ aux_bf16_out,
                                          int T, int layer_slot, int tap_mode) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 2048) return;
    const int t = idx / 2048;
    const int d = idx % 2048;

    float v = 0.0f;
    if (tap_mode == 1 && mixed_f32 != nullptr) {
        v = mixed_f32[idx];
    } else if (tap_mode == 2) {
        v = R[static_cast<size_t>(t) * 8192 + d];
    } else {
        const float* rt = R + static_cast<size_t>(t) * 8192;
        v = 0.25f * (rt[d] + rt[2048 + d] + rt[4096 + d] + rt[6144 + d]);
    }
    aux_bf16_out[static_cast<size_t>(t) * 10240 + layer_slot * 2048 + d] = f32_to_bf16(v);
}

}  // namespace

void launch_capture_dflash_aux(const float* R, const float* mixed_f32, uint16_t* aux_bf16_out,
                               int T, int layer_slot, int tap_mode, cudaStream_t stream) {
    capture_dflash_aux_kernel<<<(T * 2048 + 255) / 256, 256, 0, stream>>>(
        R, mixed_f32, aux_bf16_out, T, layer_slot, tap_mode);
}

}  // namespace bfuzed
