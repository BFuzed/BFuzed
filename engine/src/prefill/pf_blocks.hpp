#pragma once
// Kernels of the prefill layer loop (pf_forward.cpp). All activations of a chunk are [T][stride] row-major.
// Math is that of the reference batch kernels; the fusion removes the intermediate FP32 buffers (xn, up) and the separate residual write.
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace pf {
// Residual write that is still pending when the next hyper-connection read starts.
//   None   : nothing to apply
//   Block  : R[c] += block_out * 2 sigmoid(inject[c] / 4)                       (after attention / GDN)
//   Moe    : bo = sum_k top_w[k] parts[slot_of[k]] + sh_out sigmoid(sh_router); R[c] += bo * 2 sigmoid(inject[c] / 4)
struct PendingWrite {
    enum Kind : int { None = 0, Block = 1, Moe = 2 };
    int kind = None;
    const float* block_out = nullptr;   // [T][2048]  (Block)
    const float* parts = nullptr;       // [rows][2048] expert outputs (Moe)
    const int32_t* slot_of = nullptr;   // [T][8] row of expert k of token t
    const float* top_w = nullptr;       // [T][8]
    const float* sh_out = nullptr;      // [T][2048]
    const float* sh_router = nullptr;   // [T]
    const float* inject = nullptr;      // [T][4]
};

// Apply the pending write to R, then (if w_norm != null) per stream: inv_rms[t][c] and xn_bf16[t][c*2048 + d] =
// bf16(R * inv_rms * (1 + w_norm)). One block per token.
void launch_hc_write_norm(float* R, const PendingWrite& p, const uint16_t* w_norm, float* inv_rms, uint16_t* xn_bf16, int T,
                          float eps, cudaStream_t s);
// out [T][stride]: lo_bf16 = bf16(silu(out[0..255] / 4)); inject[t][0..3] = out[256..259] when stride == 260.
void launch_hc_lo(const float* out, int stride, uint16_t* lo_bf16, float* inject, int T, cudaStream_t s);
// up = lo_bf16 x W_up^T (tensor cores, FP32 accumulate) fused with the gated stream mean:
//   mixed[t][d] = 1/4 sum_c xn(t, c, d) sigmoid(up[t][c*2048 + d]),  xn = R inv_rms (1 + w_norm).
void launch_hc_up_gate(const uint16_t* lo_bf16, const uint16_t* w_up, const float* R, const float* inv_rms,
                       const uint16_t* w_norm, uint16_t* mixed_bf16, float* mixed_f32, int T, cudaStream_t s);

// GDN input side: causal conv + SiLU + L2 norm of the q/k heads (q scaled by 1/sqrt(128)); reads qkv = proj[t][0..8191] and the
// conv history; a second launch then stores the last three raw rows as the new history.
void launch_gdn_prep(const float* proj, int stride, const float* conv_state, const uint16_t* conv_w, float* qkv_act, int T,
                     float eps, cudaStream_t s);
void launch_gdn_conv_state(const float* proj, int stride, float* conv_state, int T, cudaStream_t s);
// gate = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b); a = proj[t][a_off + h], b = proj[t][a_off + 32 + h].
void launch_gdn_gate_beta(const float* proj, int stride, int a_off, const uint16_t* A_log, const uint16_t* dt_bias,
                          float* gate, float* beta, int T, cudaStream_t s);
// y = rmsnorm(o) * ssm_norm * sigmoid(z), z = proj[t][z_off + ...]
void launch_gdn_out(const float* o, const float* proj, int stride, int z_off, const uint16_t* ssm_norm, uint16_t* y_bf16, int T,
                    float eps, cudaStream_t s);

}  // namespace pf
}  // namespace bfuzed
