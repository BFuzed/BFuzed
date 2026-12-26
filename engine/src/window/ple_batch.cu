// Segmented PLE window ops: the rows of a window belong to several sequences (kv/kv_batch.hpp tables); the PLE history is per slot.
// ple_gate_kernel is the solo kernel verbatim (it is per row and reads no history); ple_conv_kernel and ple_commit_kernel are the
// solo kernels with the history taken from the row's / segment's slot and the window's earlier rows counted inside the segment, so a row's
// result is bit for bit what the solo ops give that slot's rows alone.
#include "window/ple_batch.hpp"
#include "window/gemv_window.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace bfuzed {
namespace winple_seg {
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
ple_conv_seg_kernel(float* __restrict__ R, float* const* __restrict__ hist_of_slot, const QsaBatchTab* __restrict__ tab, const float* __restrict__ value_raw,
                    const float* __restrict__ ng, const float* __restrict__ gate, const uint16_t* __restrict__ kW) {
    const int t = blockIdx.y;                                  // window row
    const int sg = tab->row_seg[t];
    const int row0 = tab->seg_row0[sg];
    const int j = t - row0;                                    // row inside its segment
    const float* __restrict__ ple_hist = hist_of_slot[tab->seg_slot[sg]];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;   // channel of the 8192-wide hyper-connection state
    auto entry = [&](int i) {
        return i < 9 ? ple_hist[static_cast<size_t>(c) * 9 + i] : ng[static_cast<size_t>(row0 + i - 9) * kHcDim + c];
    };
    const float h0 = entry(j), h3 = entry(j + 3), h6 = entry(j + 6);
    const float cur = ng[static_cast<size_t>(t) * kHcDim + c];
    const uint16_t* w = kW + static_cast<size_t>(c) * 4;
    const float conv = h0 * bf16_to_f32(w[0]) + h3 * bf16_to_f32(w[1]) +
                       h6 * bf16_to_f32(w[2]) + cur * bf16_to_f32(w[3]);
    const float gated = __fmul_rn(value_raw[static_cast<size_t>(t) * kHidden + (c % kHidden)], gate[t * kHcStreams + c / kHidden]);
    R[static_cast<size_t>(t) * kHcDim + c] += gated + silu_f(conv);
}

// new_hist[r] = entry r + n_keep of [committed history | ng rows of the segment]; grid (kHcDim / 256, segments), d_n_keep [8]
__global__ void ple_commit_seg_kernel(float* const* __restrict__ hist_of_slot, const QsaBatchTab* __restrict__ tab, const float* __restrict__ ng,
                                      const int32_t* __restrict__ d_n_keep) {
    const int sg = blockIdx.y;
    if (sg >= tab->n_seg) return;                    // a launch with more grid rows than segments (one graph per row count): idle
    const int row0 = tab->seg_row0[sg];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = min(d_n_keep[sg], tab->seg_n[sg]);
    float* hcol = hist_of_slot[tab->seg_slot[sg]] + static_cast<size_t>(c) * 9;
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
            v = ng[static_cast<size_t>(row0 + i - 9) * kHcDim + c];
        }
        hcol[r] = v;
    }
}

}  // namespace winple_seg

size_t ple_batch_scratch_bytes(int rows) {
    return static_cast<size_t>(rows) * (static_cast<size_t>(kHcDim) + kHidden + kHcDim + kHcStreams) * sizeof(float);
}

bool ple_batch_scratch_create(PleBatchScratch& s, int rows) {
    s = PleBatchScratch{};
    rows = std::max(rows, kWinMaxT);
    const size_t bytes = ple_batch_scratch_bytes(rows);
    float* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemset(p, 0, bytes) != cudaSuccess) { cudaFree(p); cudaGetLastError(); return false; }
    s.key_raw = p;
    s.value_raw = s.key_raw + static_cast<size_t>(rows) * kHcDim;
    s.ng = s.value_raw + static_cast<size_t>(rows) * kHidden;
    s.gate = s.ng + static_cast<size_t>(rows) * kHcDim;
    s.rows = rows;
    return true;
}

void ple_batch_scratch_destroy(PleBatchScratch& s) {
    if (s.key_raw) cudaFree(s.key_raw);
    s = PleBatchScratch{};
}

void win_ple_seg(const PleWM& w, const float* ple_emb, float* R, float* const* d_hist_of_slot, const QsaBatchTab* d_tab, PleBatchScratch* scratch,
                 int n_rows, float eps, cudaStream_t s) {
    if (n_rows < 1 || n_rows > scratch->rows) {
        std::fprintf(stderr, "win_ple_seg: rows must be 1..%d (got %d)\n", scratch->rows, n_rows);
        std::abort();
    }
    float* key_raw = scratch->key_raw;
    float* value_raw = scratch->value_raw;
    float* ng = scratch->ng;
    win_gemv(w.key_proj, ple_emb, kHidden, key_raw, kHcDim, n_rows, s);
    win_gemv(w.value_proj, ple_emb, kHidden, value_raw, kHidden, n_rows, s);
    float* gate = scratch->gate;
    winple_seg::ple_gate_kernel<<<dim3(kHcStreams, n_rows), 256, 0, s>>>(R, key_raw, value_raw, ng, gate, w.norm_key.raw_bf16(),
                                                                       w.norm_query.raw_bf16(), w.norm_conv.raw_bf16(), kHidden, eps);
    winple_seg::ple_conv_seg_kernel<<<dim3(kHcDim / 256, n_rows), 256, 0, s>>>(R, d_hist_of_slot, d_tab, value_raw, ng, gate, w.conv1d.raw_bf16());
}

void ple_commit_seg(float* const* d_hist_of_slot, const QsaBatchTab* d_tab, const PleBatchScratch* scratch, const int32_t* d_n_keep, int n_seg,
                    cudaStream_t s) {
    winple_seg::ple_commit_seg_kernel<<<dim3(kHcDim / 256, n_seg), 256, 0, s>>>(d_hist_of_slot, d_tab, scratch->ng, d_n_keep);
}

}  // namespace bfuzed
