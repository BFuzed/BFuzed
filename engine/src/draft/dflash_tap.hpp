#pragma once
// DFlash2 aux tap: row t of the tapped layer's hidden state -> aux[t][layer_slot * 2048 + d] (BF16, row stride 5 * 2048).
//   tap_mode 1 (product): mixed_f32 [T][2048] (the layer's post-HC-read activations). mode 2: R stream 0. otherwise: mean of the four HC streams of R [T][8192].
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
void launch_capture_dflash_aux(const float* R, const float* mixed_f32, uint16_t* aux_bf16_out,
                               int T, int layer_slot, int tap_mode, cudaStream_t stream);

}  // namespace bfuzed
