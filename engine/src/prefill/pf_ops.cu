// Prefill utility kernels of the chunked prefill (prefill/pf_ops.hpp).
#include "prefill/pf_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace bfuzed {
namespace {
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}
__global__ void embed_to_hc_batch_kernel(const uint16_t* __restrict__ emb, float* __restrict__ R,
                                         int T, int n_embd, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * n_embd) return;
    const int t = idx / n_embd;
    const int d = idx % n_embd;
    const float v = bf16_to_f32(emb[idx]);
    float* rt = R + static_cast<size_t>(t) * hc * n_embd;
    for (int c = 0; c < hc; ++c) rt[c * n_embd + d] = v;
}
// Grid: (4, T), Block: 256
__global__ void hc_rms_norm_batch_kernel(const float* __restrict__ R,
                                         const uint16_t* __restrict__ w_norm,
                                         float* __restrict__ xn_f32,
                                         uint16_t* __restrict__ xn_bf16,
                                         int n_embd,
                                         float eps) {
    __shared__ float s_sum[8];
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const size_t base = (static_cast<size_t>(t) * 4 + c) * n_embd;
    const float* rc = R + base;
    const uint16_t* wc = w_norm + static_cast<size_t>(c) * n_embd;
    float* oc = xn_f32 + base;
    uint16_t* ob = xn_bf16 ? xn_bf16 + base : nullptr;   // never form an offset from a null pointer: the null check below must see null

    float sq = 0.0f;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        float v = rc[d];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) s_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        float y = rc[d] * inv_rms * (1.0f + bf16_to_f32(wc[d]));
        oc[d] = y;
        if (ob) ob[d] = f32_to_bf16(y);
    }
}
// PLE batch postops: gate apply (Grid: (4, T)) + sequential causal dilated conv over T tokens (8192 threads!)
__global__ void ple_gate_apply_batch_kernel(const float* __restrict__ key_n,
                                            const float* __restrict__ query_n,
                                            const float* __restrict__ value,
                                            float* __restrict__ gated_out,
                                            int n_embd) {
    __shared__ float s_red[8];
    __shared__ float s_gate;
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const size_t off = (static_cast<size_t>(t) * 4 + c) * n_embd;
    const float* kc = key_n + off;
    const float* qc = query_n + off;
    const float* vt = value + static_cast<size_t>(t) * n_embd;
    float* gc = gated_out + off;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) dot = fmaf(kc[d], qc[d], dot);
    dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) {
            float s = tot * rsqrtf(static_cast<float>(n_embd));
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            s_gate = sigmoid_f((s >= 0.0f) ? mag : -mag);
        }
    }
    __syncthreads();
    const float g = s_gate;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) gc[d] = vt[d] * g;
}
__global__ void ple_conv_add_batch_kernel(float* __restrict__ R,
                                          float* __restrict__ ple_hist,
                                          const float* __restrict__ gated,
                                          const float* __restrict__ norm_gated,
                                          const uint16_t* __restrict__ kW,
                                          int T, int hc_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;

    float h[9];
    float* hcol = ple_hist + static_cast<size_t>(c) * 9;
#pragma unroll
    for (int r = 0; r < 9; ++r) h[r] = hcol[r];

    const uint16_t* w = kW + static_cast<size_t>(c) * 4;
    const float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]);
    const float w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);

    for (int t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm_gated[idx];
        const float conv = h[0] * w0 + h[3] * w1 + h[6] * w2 + cur * w3;
        R[idx] += gated[idx] + silu_f(conv);
#pragma unroll
        for (int r = 0; r < 8; ++r) h[r] = h[r + 1];
        h[8] = cur;
    }
#pragma unroll
    for (int r = 0; r < 9; ++r) hcol[r] = h[r];
}
// Router top-8 for T tokens (Grid: T, Block: 32)
__global__ void router_top8_batch_kernel(const float* __restrict__ logits,
                                         int32_t* __restrict__ top_ids,
                                         float* __restrict__ top_w) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const float* lg = logits + static_cast<size_t>(t) * 256;

    float vals[8];
    float mx = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = lg[lane + i * 32];
        mx = fmaxf(mx, vals[i]);
    }
    mx = warp_max(mx);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __expf(vals[i] - mx);
        sum += vals[i];
    }
    const float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    float sel_w[8];
    int sel_id[8];
    float w_sum = 0.0f;
    for (int r = 0; r < 8; ++r) {
        float best = vals[0];
        int eid = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (vals[i] > best) { best = vals[i]; eid = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ob = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, eid, mask);
            if (ob > best || (ob == best && oe < eid)) { best = ob; eid = oe; }
        }
        if ((eid & 31) == lane) vals[eid >> 5] = -FLT_MAX;
        sel_id[r] = eid;
        sel_w[r] = best;
        w_sum += best;
    }
    if (lane < 8) {
        top_ids[t * 8 + lane] = sel_id[lane];
        top_w[t * 8 + lane] = sel_w[lane] / w_sum;
    }
}
}
  // namespace

void launch_f32_to_bf16(const float* src, uint16_t* dst, int n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}
void launch_embed_to_hc_batch(const uint16_t* emb_bf16, float* R_f32, int T, int n_embd, int hc, cudaStream_t stream) {
    embed_to_hc_batch_kernel<<<(T * n_embd + 255) / 256, 256, 0, stream>>>(emb_bf16, R_f32, T, n_embd, hc);
}
void launch_ple_postops_batch(float* R, float* ple_hist, const float* key_raw, const float* value_raw,
                              const uint16_t* norm_key, const uint16_t* norm_query, const uint16_t* norm_conv,
                              const uint16_t* conv1d_w, float* ws_key, float* ws_query, float* ws_gated, float* ws_norm,
                              int T, float eps, cudaStream_t stream) {
    dim3 g(4, static_cast<unsigned>(T));
    hc_rms_norm_batch_kernel<<<g, 256, 0, stream>>>(key_raw, norm_key, ws_key, nullptr, 2048, eps);
    hc_rms_norm_batch_kernel<<<g, 256, 0, stream>>>(R, norm_query, ws_query, nullptr, 2048, eps);
    ple_gate_apply_batch_kernel<<<g, 256, 0, stream>>>(ws_key, ws_query, value_raw, ws_gated, 2048);
    hc_rms_norm_batch_kernel<<<g, 256, 0, stream>>>(ws_gated, norm_conv, ws_norm, nullptr, 2048, eps);
    ple_conv_add_batch_kernel<<<8192 / 256, 256, 0, stream>>>(R, ple_hist, ws_gated, ws_norm, conv1d_w, T, 8192);
}
void launch_router_top8_batch(const float* logits, int32_t* top_ids, float* top_w, int T, cudaStream_t stream) {
    router_top8_batch_kernel<<<T, 32, 0, stream>>>(logits, top_ids, top_w);
}
}
