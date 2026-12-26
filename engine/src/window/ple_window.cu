// PLE block for T rows, and its commit.
// win_ple = key GEMV + value GEMV (win_gemv, weights once) + 2 launches that do what the reference decode path does in 5 kernels (launch_ple_postops):
//   gate launch (grid 4 streams x T rows, 256 threads as the reference kernels): rms-norm(key), rms-norm(R),
//        gate = sigmoid(signed_sqrt(<k,q>/sqrt(2048))), gated = value * gate, rms-norm(gated) -> ng
//   conv launch (grid 32 x T): dilated conv over the history + SiLU, R += gated + conv
// Same expressions and reduction order as the reference. Two details matter for bit-identity: the embedding width stays a runtime value
// (the reference computes tot / n_embd and rsqrt(n_embd) on the device), and gated is a rounded product (__fmul_rn: the reference stores it to
// memory, so it is never merged into an FMA).
// The history is READ-ONLY here (I3). Row t's conv inputs are entries t, t + 3, t + 6 of [committed history (9) | ng of rows < t],
// which is why the gate launch for all rows has to finish before the conv launch.
#include "window/window_ops.hpp"
#include "window/gemv_window.cuh"
#include "window/ple_window.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace bfuzed {
namespace winple {
__device__ __forceinline__ float bf16_to_f32(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

// hc_rms_norm_kernel's reduction: warp sums of the 8 warps through smem, summed in warp 0.
__device__ __forceinline__ float block_sum(float v, float* s_red) {
    v = wing::warp_sum(v);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) {
        tot = wing::warp_sum(tot);
        if (threadIdx.x == 0) s_red[0] = tot;
    }
    __syncthreads();
    const float r = s_red[0];
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(256)
ple_gate_kernel(const float* __restrict__ R, const float* __restrict__ key_raw, const float* __restrict__ value_raw,
                float* __restrict__ ng, float* __restrict__ gate, const uint16_t* __restrict__ norm_key,
                const uint16_t* __restrict__ norm_query, const uint16_t* __restrict__ norm_conv, int n_embd, float eps) {
    __shared__ float s_red[8];
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(c) * kHidden;
    const float* key = key_raw + static_cast<size_t>(t) * kHcDim + base;
    const float* q = R + static_cast<size_t>(t) * kHcDim + base;
    const float* val = value_raw + static_cast<size_t>(t) * kHidden;
    float k8[8], q8[8], v8[8], wk[8], wq[8], wc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + 256 * i;
        k8[i] = key[d];
        q8[i] = q[d];
        v8[i] = val[d];
        wk[i] = bf16_to_f32(norm_key[base + d]);
        wq[i] = bf16_to_f32(norm_query[base + d]);
        wc[i] = bf16_to_f32(norm_conv[base + d]);
    }
    float sqk = 0.0f, sqq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sqk += k8[i] * k8[i];
        sqq += q8[i] * q8[i];
    }
    const float tk = block_sum(sqk, s_red);
    const float tq = block_sum(sqq, s_red);
    const float inv_k = rsqrtf(tk / static_cast<float>(n_embd) + eps);
    const float inv_q = rsqrtf(tq / static_cast<float>(n_embd) + eps);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float kn = k8[i] * inv_k * (1.0f + wk[i]);
        const float qn = q8[i] * inv_q * (1.0f + wq[i]);
        dot = fmaf(kn, qn, dot);
    }
    const float sd = block_sum(dot, s_red) * rsqrtf(static_cast<float>(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(sd), 1e-6f));
    const float signed_sqrt = (sd >= 0.0f) ? mag : -mag;
    const float g = sigmoid_f(signed_sqrt);
    float sqg = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v8[i] = __fmul_rn(v8[i], g);
        sqg += v8[i] * v8[i];
    }
    const float tg = block_sum(sqg, s_red);
    const float inv_c = rsqrtf(tg / static_cast<float>(n_embd) + eps);
    float* ngt = ng + static_cast<size_t>(t) * kHcDim + base;
#pragma unroll
    for (int i = 0; i < 8; ++i) ngt[tid + 256 * i] = v8[i] * inv_c * (1.0f + wc[i]);
    if (tid == 0) gate[t * kHcStreams + c] = g;
}

__global__ void __launch_bounds__(256)
ple_conv_kernel(float* __restrict__ R, const float* __restrict__ ple_hist, const float* __restrict__ value_raw,
                const float* __restrict__ ng, const float* __restrict__ gate, const uint16_t* __restrict__ kW) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;   // channel of the 8192-wide hyper-connection state
    auto entry = [&](int i) {
        return i < 9 ? ple_hist[static_cast<size_t>(c) * 9 + i] : ng[static_cast<size_t>(i - 9) * kHcDim + c];
    };
    const float h0 = entry(t), h3 = entry(t + 3), h6 = entry(t + 6);
    const float cur = ng[static_cast<size_t>(t) * kHcDim + c];
    const uint16_t* w = kW + static_cast<size_t>(c) * 4;
    const float conv = h0 * bf16_to_f32(w[0]) + h3 * bf16_to_f32(w[1]) +
                       h6 * bf16_to_f32(w[2]) + cur * bf16_to_f32(w[3]);
    const float gated = __fmul_rn(value_raw[static_cast<size_t>(t) * kHidden + (c % kHidden)], gate[t * kHcStreams + c / kHidden]);
    R[static_cast<size_t>(t) * kHcDim + c] += gated + silu_f(conv);
}

// new_hist[r] = entry r + n_keep of [committed history | ng rows]
__global__ void ple_commit_kernel(float* __restrict__ ple_hist, const float* __restrict__ ng, const int32_t* __restrict__ d_n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = *d_n_keep;
    float* hcol = ple_hist + static_cast<size_t>(c) * 9;
    float h[9];
#pragma unroll
    for (int r = 0; r < 9; ++r) h[r] = hcol[r];
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        const int i = r + n;
        float v;
        if (i < 9) {
            v = h[0];
#pragma unroll
            for (int q = 1; q < 9; ++q)
                if (q == i) v = h[q];
        } else {
            v = ng[static_cast<size_t>(i - 9) * kHcDim + c];
        }
        hcol[r] = v;
    }
}

}  // namespace winple

void win_ple(const PleWM& w, const float* ple_emb, float* R, const float* ple_hist, PleWindowScratch* scratch, int T, float eps,
             cudaStream_t s) {
    if (T < 1 || T > kWinMaxT) {
        std::fprintf(stderr, "win_ple: T must be 1..8 (got %d)\n", T);
        std::abort();
    }
    // member addresses of the device struct (no dereference on the host)
    float* key_raw = &scratch->key_raw[0][0];
    float* value_raw = &scratch->value_raw[0][0];
    float* ng = &scratch->ng[0][0];
    win_gemv(w.key_proj, ple_emb, kHidden, key_raw, kHcDim, T, s);
    win_gemv(w.value_proj, ple_emb, kHidden, value_raw, kHidden, T, s);
    float* gate = &scratch->gate[0][0];
    winple::ple_gate_kernel<<<dim3(kHcStreams, T), 256, 0, s>>>(R, key_raw, value_raw, ng, gate, w.norm_key.raw_bf16(),
                                                             w.norm_query.raw_bf16(), w.norm_conv.raw_bf16(), kHidden, eps);
    winple::ple_conv_kernel<<<dim3(kHcDim / 256, T), 256, 0, s>>>(R, ple_hist, value_raw, ng, gate, w.conv1d.raw_bf16());
}

void ple_commit(float* ple_hist, const PleWindowScratch* scratch, const int32_t* d_n_keep, int T, cudaStream_t s) {
    (void)T;   // rows >= n_keep are never read
    winple::ple_commit_kernel<<<kHcDim / 256, 256, 0, s>>>(ple_hist, &scratch->ng[0][0], d_n_keep);
}

}  // namespace bfuzed
