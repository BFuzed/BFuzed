#pragma once
// The MTP drafter's fc and k / v / indexer products over several rows, in the arithmetic of its fused single-row draft-step kernels
// (draft/mtp_graph.cu mtp_fc_fused_kernel, mtp_kvi_gemv_kernel): a warp an output row, its weights loaded once for every row, per row the same
// chain over the 8-element chunks lane, lane + 32, .. and the same butterfly. Shared by the solo commit (mtp_graph.cu record_rows) and the batch's
// draft and commit passes (draft/mtp_batch.cu), so a row's values are the same whichever of them computes it. (win_gemv runs these RawBf16 matrices
// on tensor cores: other bits.) Included by one .cu file each: the kernels have internal linkage.
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace {
__device__ __forceinline__ float mtpr_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float mtpr_chain8(const uint4 wv, const float4 xa, const float4 xb, float acc) {
    acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
    acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), xa.y, acc);
    acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
    acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), xa.w, acc);
    acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
    acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), xb.y, acc);
    acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
    acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), xb.w, acc);
    return acc;
}

// R[t] = fc_embedding(x_e[t]) + fc_hidden(x_h[t]) per HC stream, t < n: x_e [n][2048] the normalized embeddings, x_h [n][8192] the normalized
// hidden inputs (4 streams), out_R [n][8192]. Grid kHidden / 8 blocks of 256 threads: warp w of block b = output row 8 b + w.
__global__ void __launch_bounds__(256) mtp_fc_rows_kernel(const float* __restrict__ x_e, const float* __restrict__ x_h, const uint16_t* __restrict__ w_fc_emb,
                                                          const uint16_t* __restrict__ w_fc_hid, float* __restrict__ out_R, int n) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint4* we = reinterpret_cast<const uint4*>(w_fc_emb) + static_cast<size_t>(row) * (kHidden / 8);
    const uint4* wh = reinterpret_cast<const uint4*>(w_fc_hid) + static_cast<size_t>(row) * (kHidden / 8);
    uint4 wve[8], wvh[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { wve[j] = we[lane + 32 * j]; wvh[j] = wh[lane + 32 * j]; }
    for (int t = 0; t < n; ++t) {
        const float* se = x_e + static_cast<size_t>(t) * kHidden;
        const float* sh = x_h + static_cast<size_t>(t) * kHcDim;
        float ae = 0.0f, ah[kHcStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ci = lane + 32 * j;
            ae = mtpr_chain8(wve[j], *reinterpret_cast<const float4*>(&se[8 * ci]), *reinterpret_cast<const float4*>(&se[8 * ci + 4]), ae);
#pragma unroll
            for (int c = 0; c < kHcStreams; ++c)
                ah[c] = mtpr_chain8(wvh[j], *reinterpret_cast<const float4*>(&sh[c * kHidden + 8 * ci]), *reinterpret_cast<const float4*>(&sh[c * kHidden + 8 * ci + 4]),
                                    ah[c]);
        }
        const float fe = mtpr_warp_sum(ae);
#pragma unroll
        for (int c = 0; c < kHcStreams; ++c) {
            const float fh = mtpr_warp_sum(ah[c]);
            if (lane == 0) out_R[static_cast<size_t>(t) * kHcDim + c * kHidden + row] = fe + fh;
        }
    }
}

// yk [n][512] = k_proj x, yv [n][512] = v_proj x, yi [n][640] = idx_qk_proj x for x = x_rows [n][2048]. Grid (512 + 512 + 640) / 8 blocks of 256
// threads: a warp a weight row.
__global__ void __launch_bounds__(256) mtp_kvi_rows_kernel(const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv_, const uint16_t* __restrict__ wi,
                                                           const float* __restrict__ x_rows, float* __restrict__ yk, float* __restrict__ yv,
                                                           float* __restrict__ yi, int n) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);   // 0 .. 1663
    const uint16_t* w;
    float* y;
    int ys;
    if (row < 512) { w = wk; y = yk; ys = 512; }
    else if (row < 1024) { w = wv_; y = yv; ys = 512; row -= 512; }
    else { w = wi; y = yi; ys = 640; row -= 1024; }
    const uint4* wr = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(row) * (kHidden / 8);
    uint4 wvv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) wvv[j] = wr[lane + 32 * j];
    for (int t = 0; t < n; ++t) {
        const float4* x4 = reinterpret_cast<const float4*>(x_rows + static_cast<size_t>(t) * kHidden);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ci = lane + 32 * j;
            acc = mtpr_chain8(wvv[j], x4[2 * ci], x4[2 * ci + 1], acc);
        }
        acc = mtpr_warp_sum(acc);
        if (lane == 0) y[static_cast<size_t>(t) * ys + row] = acc;
    }
}

}  // namespace
}  // namespace bfuzed
