// Device kernels of the DFlash2 drafter.
// rmsnorm, conv, Q/K norm+RoPE and silu keep the arithmetic of the reference DFlash2 kernels (some with wider blocks). Attention is
// restructured (K/V shared by the queries of a block), so drafts match the reference drafter's up to rounding (gate: acceptance).
// New here: the candidate selector on the device and the context append (projections: window/gemv_window.cu).
#include "dflash2_gpu_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace bfuzed {
namespace dfg {
namespace {
constexpr int kAttnSmemBytes = (32 * 32 + 32 * 32 + 32 * 32) * 16 + 32 * 32 * 4;

__device__ __forceinline__ float bf16_f(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t f_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}
__device__ __forceinline__ float fp16_f(uint16_t u) {
    __half h;
    memcpy(&h, &u, 2);
    return __half2float(h);
}
__device__ __forceinline__ uint16_t f_fp16(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// --------------------------------------------------------------------------------------------------------------- forward

// The rows of each block of a batched pass (DFlash2Gpu::kPassListWords: the slots, then B): 2..8, an unset list 8.
__device__ __forceinline__ int pass_block(const int32_t* __restrict__ list) {
    const int b = list[DFlash2Gpu::kPassSlots];
    return (b >= 2 && b <= 8) ? b : 8;
}

// block rows: row 0 = embedding of *d_anchor (zero-copy read of the host table), rows 1..rows-1 = mask-token embedding (rows = 8 alone; a batched
// pass's block may be shorter). Also the cos/sin table [rows][64] of the block positions (double precision, as the original Q/K kernel).
__device__ __forceinline__ void init_block_body(const uint16_t* __restrict__ embed, const int32_t* __restrict__ d_anchor,
                                                const int32_t* __restrict__ d_ctx_len, const uint16_t* __restrict__ mask_row,
                                                uint16_t* __restrict__ out, float2* __restrict__ rope, const double* __restrict__ inv_freq,
                                                int rows = 8) {
    const int d = threadIdx.x;   // 0..255 uint4 = 8 BF16
    const int32_t a = *d_anchor;
    reinterpret_cast<uint4*>(out)[d] = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(a) * 2048)[d];
    const uint4 m = reinterpret_cast<const uint4*>(mask_row)[d];
#pragma unroll
    for (int t = 1; t < 8; ++t)
        if (t < rows) reinterpret_cast<uint4*>(out)[t * 256 + d] = m;
    const int ctx_len = *d_ctx_len;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = i * 256 + d;   // 0..511 = t * 64 + pair
        if ((e >> 6) >= rows) continue;
        const int pos = ctx_len + (e >> 6);
        const double ang = static_cast<double>(pos) * inv_freq[e & 63];
        rope[e] = make_float2(static_cast<float>(cos(ang)), static_cast<float>(sin(ang)));
    }
}

__global__ void init_block_kernel(const uint16_t* __restrict__ embed, const int32_t* __restrict__ d_anchor,
                                  const int32_t* __restrict__ d_ctx_len, const uint16_t* __restrict__ mask_row,
                                  uint16_t* __restrict__ out, float2* __restrict__ rope, const double* __restrict__ inv_freq) {
    init_block_body(embed, d_anchor, d_ctx_len, mask_row, out, rope, inv_freq);
}

// block i of a batched pass: its rows Bi .. Bi + B - 1, its rope rows [Bi .. Bi + B - 1][64]
__global__ void init_block_batch_kernel(const uint16_t* __restrict__ embed, const DFlash2SlotRefs* __restrict__ slots,
                                        const int32_t* __restrict__ list, const uint16_t* __restrict__ mask_row, uint16_t* __restrict__ out,
                                        float2* __restrict__ rope, const double* __restrict__ inv_freq) {
    const int i = blockIdx.x;
    const int B = pass_block(list);
    const DFlash2SlotRefs& r = slots[list[i]];
    init_block_body(embed, r.anchor, r.ctx_len, mask_row, out + static_cast<size_t>(i) * B * 2048, rope + i * B * 64, inv_freq, B);
}

__global__ void rmsnorm_bf16_kernel(const uint16_t* __restrict__ in, const uint16_t* __restrict__ w,
                                    uint16_t* __restrict__ out, int dim, float eps) {
    __shared__ float s_red[32];
    const int t = blockIdx.x;
    const uint16_t* x = in + static_cast<size_t>(t) * dim;
    uint16_t* y = out + static_cast<size_t>(t) * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = bf16_f(x[d]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = s_red[threadIdx.x];
        tot = warp_sum(tot);
        if (threadIdx.x == 0) s_red[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) y[d] = f_bf16(bf16_f(x[d]) * inv * bf16_f(w[d]));
}

__global__ void rmsnorm_f32_round_kernel(const float* __restrict__ in, const uint16_t* __restrict__ w,
                                   float* __restrict__ out, int dim, float eps) {
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    const float* x = in + static_cast<size_t>(t) * dim;
    float* y = out + static_cast<size_t>(t) * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x[d];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) s_red[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) y[d] = bf16_f(f_bf16(x[d] * inv * bf16_f(w[d])));   // the hidden state is BF16, widened for win_gemv
}

__global__ void conv_prepare_kernel(const uint16_t* __restrict__ proj_c, const uint16_t* __restrict__ h_in,
                                    const uint16_t* __restrict__ base0, uint16_t* __restrict__ out_h,
                                    uint16_t* __restrict__ d1_out, const int32_t* __restrict__ d_block = nullptr) {
    const int t = blockIdx.x;                                     // grid (rows, 8 segments of 256); row t - 1 is in t's block when t % B > 0
    const int B = d_block ? pass_block(d_block) : 8;
    const uint16_t* c_row = proj_c + static_cast<size_t>(t) * 512;
    {
        const int d = blockIdx.y * 256 + threadIdx.x;
        const int g = d >> 4;
        const float d0_0 = bf16_f(c_row[0 * 128 + g]);
        const float d0_1 = bf16_f(c_row[1 * 128 + g]);
        if ((d & 15) == 0) {
            d1_out[(t * 2 + 0) * 128 + g] = c_row[2 * 128 + g];
            d1_out[(t * 2 + 1) * 128 + g] = c_row[3 * 128 + g];
        }
        float acc = (bf16_f(base0[0 * 2048 + d]) + d0_0) * bf16_f(h_in[t * 2048 + d]);
        if ((t % B) >= 1) acc += (bf16_f(base0[1 * 2048 + d]) + d0_1) * bf16_f(h_in[(t - 1) * 2048 + d]);
        out_h[t * 2048 + d] = f_bf16(acc);
    }
}

__global__ void conv_finish_add_norm_kernel(const uint16_t* __restrict__ sub_out, const uint16_t* __restrict__ d1,
                                            const uint16_t* __restrict__ base1, uint16_t* __restrict__ residual,
                                            const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
                                            float eps, const int32_t* __restrict__ d_block = nullptr) {
    __shared__ float s_red[32];
    const int t = blockIdx.x;
    const int B = d_block ? pass_block(d_block) : 8;
    const uint16_t* d1_row = d1 + static_cast<size_t>(t) * 256;
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = threadIdx.x + i * 1024;
        const int g = d >> 4;
        float acc = (bf16_f(base1[0 * 2048 + d]) + bf16_f(d1_row[0 * 128 + g])) * bf16_f(sub_out[t * 2048 + d]);
        if ((t % B) >= 1)   // row t - 1 of the same block
            acc += (bf16_f(base1[1 * 2048 + d]) + bf16_f(d1_row[1 * 128 + g])) * bf16_f(sub_out[(t - 1) * 2048 + d]);
        float sum = bf16_f(f_bf16(acc)) + bf16_f(residual[t * 2048 + d]);   // conv output rounded to BF16 first
        residual[t * 2048 + d] = f_bf16(sum);
        float s_bf = bf16_f(residual[t * 2048 + d]);
        sq += s_bf * s_bf;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = s_red[threadIdx.x];
        tot = warp_sum(tot);
        if (threadIdx.x == 0) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = threadIdx.x + i * 1024;
        float r = bf16_f(residual[t * 2048 + d]);
        norm_out[t * 2048 + d] = f_bf16(r * inv * bf16_f(norm_w[d]));
    }
}

// Q/K RMSNorm + 128-dim RoPE, in place. Grid (18, 8), block 128.
__global__ void blk_qk_norm_rope_kernel(uint16_t* __restrict__ q_blk, uint16_t* __restrict__ k_blk,
                                        const uint16_t* __restrict__ q_norm_w, const uint16_t* __restrict__ k_norm_w,
                                        const float2* __restrict__ rope, float eps) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const bool is_q = (b < 16);
    const int h = is_q ? b : (b - 16);
    uint16_t* ptr = is_q ? (q_blk + static_cast<size_t>(t) * 2048 + h * 128) : (k_blk + static_cast<size_t>(t) * 256 + h * 128);
    const float x = bf16_f(ptr[d]);
    float sq = warp_sum(x * x);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? s_red[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    const uint16_t* nw = is_q ? q_norm_w : k_norm_w;
    s_buf[d] = x * s_red[0] * bf16_f(nw[d]);
    __syncthreads();
    const float2 cs = rope[t * 64 + (d & 63)];
    const float c = cs.x;
    const float s = cs.y;
    const float out_v = (d < 64) ? (s_buf[d] * c - s_buf[d + 64] * s) : (s_buf[d - 64] * s + s_buf[d] * c);
    ptr[d] = f_bf16(out_v);
}

// GQA causal + sliding-window attention of the 8 block rows.
// Positions are indexed u = 0 .. total-1 from the oldest context position any row sees: n_ctx context positions (ring), then the
// 8 block rows. Query row t sees context positions >= ctx_len + t - window + 1 and block rows 0..t.
// Pass 1, grid (2 KV heads, chunks of 64 positions, 2 row halves): one block serves the 32 queries (8 heads x 4 rows) of its KV
// head, so a K/V position is read twice per layer (not once per query). It streams its chunk as two 32-position tiles with an
// online softmax and writes per query (max, sum, weighted V). Warp = 4 queries (heads of one row); in the score loop
// lane = position, in the value loop lane = 4 head dims. Pass 2 merges the chunks of each query.
// rows: the block's rows (8 alone; a batched pass's block may be shorter: the positions past it are not there, its queries are not used).
__device__ __forceinline__ void blk_attend_part_body(const uint16_t* __restrict__ q_blk, const uint16_t* __restrict__ k_blk,
                                                     const uint16_t* __restrict__ v_blk, const uint16_t* __restrict__ ctx_k_ring,
                                                     const uint16_t* __restrict__ ctx_v_ring, const int32_t* __restrict__ d_ctx_len, int window,
                                                     float4* __restrict__ part_acc, float2* __restrict__ part_ml, int kv_h, int chunk, int half,
                                                     int rows = 8) {
    extern __shared__ __align__(16) float4 s_mem[];
    float4* s_q = s_mem;                                          // [32 queries][32 d4]
    float4* s_k = s_q + 32 * 32;                                  // [32 d4][32 positions]
    float4* s_v = s_k + 32 * 32;                                  // [32 positions][32 d4]
    float* s_p = reinterpret_cast<float*>(s_v + 32 * 32);         // [32 queries][32 positions]
    const int ctx_len = *d_ctx_len;
    const int win0 = (ctx_len - window + 1 > 0) ? (ctx_len - window + 1) : 0;
    const int n_ctx = ctx_len - win0;
    const int total = n_ctx + rows;
    if (chunk * 64 >= total || half * 4 >= rows) return;   // (a half of the block's rows that is not there)

    for (int i = threadIdx.x; i < 32 * 16; i += blockDim.x) {      // queries, scaled by 1 / sqrt(128)
        const int qi = half * 32 + (i >> 4);                       // t * 8 + head within the KV group
        const int x = i & 15;
        const uint4 r = reinterpret_cast<const uint4*>(q_blk + static_cast<size_t>(qi >> 3) * 2048 +
                                                       (kv_h * 8 + (qi & 7)) * 128)[x];
        const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float4 f;
            f.x = __uint_as_float(w[2 * h] << 16) * 0.0883883476f;
            f.y = __uint_as_float(w[2 * h] & 0xFFFF0000u) * 0.0883883476f;
            f.z = __uint_as_float(w[2 * h + 1] << 16) * 0.0883883476f;
            f.w = __uint_as_float(w[2 * h + 1] & 0xFFFF0000u) * 0.0883883476f;
            s_q[(i >> 4) * 32 + x * 2 + h] = f;
        }
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q0 = warp * 4;                                       // local queries of this warp
    const int t = half * 4 + (warp >> 1);                          // their block row
    float m[4], l[4];
    float4 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        m[j] = -INFINITY;
        l[j] = 0.0f;
        acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int tile = 0; tile < 2; ++tile) {
        const int u_base = chunk * 64 + tile * 32;
        if (u_base >= total) break;
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * 16; i += blockDim.x) {  // K and V of the tile
            const int j = i >> 4;
            const int x = i & 15;
            const int u = u_base + j;
            uint4 kr = make_uint4(0, 0, 0, 0), vr = make_uint4(0, 0, 0, 0);
            const bool ctx = u < n_ctx;
            if (ctx) {
                const size_t off = (static_cast<size_t>((win0 + u) % window) * 2 + kv_h) * 128;
                kr = reinterpret_cast<const uint4*>(ctx_k_ring + off)[x];
                vr = reinterpret_cast<const uint4*>(ctx_v_ring + off)[x];
            } else if (u < total) {
                const size_t off = (static_cast<size_t>(u - n_ctx) * 2 + kv_h) * 128;
                kr = reinterpret_cast<const uint4*>(k_blk + off)[x];
                vr = reinterpret_cast<const uint4*>(v_blk + off)[x];
            }
            const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
            const uint32_t vw[4] = {vr.x, vr.y, vr.z, vr.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float kf[4], vf[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int idx = h * 4 + e;
                    const uint16_t ku = static_cast<uint16_t>(kw[idx >> 1] >> (16 * (idx & 1)));
                    const uint16_t vu = static_cast<uint16_t>(vw[idx >> 1] >> (16 * (idx & 1)));
                    kf[e] = ctx ? fp16_f(ku) : bf16_f(ku);         // ring is FP16, block rows are BF16
                    vf[e] = ctx ? fp16_f(vu) : bf16_f(vu);
                }
                s_k[(x * 2 + h) * 32 + j] = make_float4(kf[0], kf[1], kf[2], kf[3]);
                s_v[j * 32 + x * 2 + h] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            }
        }
        __syncthreads();
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 8
        for (int x = 0; x < 32; ++x) {
            const float4 k = s_k[x * 32 + lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 q = s_q[(q0 + j) * 32 + x];
                sc[j] = fmaf(q.x, k.x, sc[j]);
                sc[j] = fmaf(q.y, k.y, sc[j]);
                sc[j] = fmaf(q.z, k.z, sc[j]);
                sc[j] = fmaf(q.w, k.w, sc[j]);
            }
        }
        const int u = u_base + lane;
        const bool valid = (u < n_ctx) ? (win0 + u >= ctx_len + t - window + 1) : (u < total && u - n_ctx <= t);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s = valid ? sc[j] : -INFINITY;
            float mt = s;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, off));
            const float mn = fmaxf(m[j], mt);
            const float keep = (l[j] > 0.0f) ? __expf(m[j] - mn) : 0.0f;
            const float p = valid ? __expf(s - mn) : 0.0f;
            s_p[(q0 + j) * 32 + lane] = p;
            l[j] = l[j] * keep + warp_sum(p);
            m[j] = mn;
            acc[j].x *= keep;
            acc[j].y *= keep;
            acc[j].z *= keep;
            acc[j].w *= keep;
        }
        __syncwarp();
#pragma unroll 8
        for (int pos = 0; pos < 32; ++pos) {
            const float4 v = s_v[pos * 32 + lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = s_p[(q0 + j) * 32 + pos];
                acc[j].x = fmaf(p, v.x, acc[j].x);
                acc[j].y = fmaf(p, v.y, acc[j].y);
                acc[j].z = fmaf(p, v.z, acc[j].z);
                acc[j].w = fmaf(p, v.w, acc[j].w);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t o = static_cast<size_t>(kv_h * 64 + half * 32 + q0 + j) * kAttnChunks + chunk;
        if (lane == 0) part_ml[o] = make_float2(m[j], l[j]);
        part_acc[o * 32 + lane] = acc[j];
    }
}

__global__ void __launch_bounds__(256) blk_attend_part_kernel(const uint16_t* __restrict__ q_blk,
                                                              const uint16_t* __restrict__ k_blk,
                                                              const uint16_t* __restrict__ v_blk,
                                                              const uint16_t* __restrict__ ctx_k_ring,
                                                              const uint16_t* __restrict__ ctx_v_ring,
                                                              const int32_t* __restrict__ d_ctx_len, int window,
                                                              float4* __restrict__ part_acc,   // [128][kAttnChunks][32]
                                                              float2* __restrict__ part_ml) {  // [128][kAttnChunks]
    blk_attend_part_body(q_blk, k_blk, v_blk, ctx_k_ring, ctx_v_ring, d_ctx_len, window, part_acc, part_ml, blockIdx.x, blockIdx.y, blockIdx.z);
}

// block i of a batched pass: grid (2 KV heads, chunks, 2 halves x m blocks); its B rows, its context (layer `layer` of its table entry), its partials
__global__ void __launch_bounds__(256) blk_attend_part_batch_kernel(const uint16_t* __restrict__ q_blk, const uint16_t* __restrict__ k_blk,
                                                                    const uint16_t* __restrict__ v_blk, const DFlash2SlotRefs* __restrict__ slots,
                                                                    const int32_t* __restrict__ list, int layer, int window,
                                                                    float4* __restrict__ part_acc, float2* __restrict__ part_ml) {
    const int i = blockIdx.z >> 1;
    const int B = pass_block(list);
    const DFlash2SlotRefs& r = slots[list[i]];
    blk_attend_part_body(q_blk + static_cast<size_t>(i) * B * 2048, k_blk + static_cast<size_t>(i) * B * 256, v_blk + static_cast<size_t>(i) * B * 256,
                         r.ring_k[layer], r.ring_v[layer], r.ctx_len, window, part_acc + static_cast<size_t>(i) * 128 * kAttnChunks * 32,
                         part_ml + static_cast<size_t>(i) * 128 * kAttnChunks, blockIdx.x, blockIdx.y, blockIdx.z & 1, B);
}

// Grid 128 queries (kv_h * 64 + t * 8 + head within the KV group), block 128 = head dim.
__device__ __forceinline__ void blk_attend_merge_body(const float4* __restrict__ part_acc, const float2* __restrict__ part_ml,
                                                      const int32_t* __restrict__ d_ctx_len, int window, uint16_t* __restrict__ attn_out, int qg,
                                                      int rows = 8) {
    __shared__ float s_w[kAttnChunks];
    __shared__ float s_l;
    if (((qg & 63) >> 3) >= rows) return;   // a query of a row the block does not have (the whole thread block: one query)
    const int ctx_len = *d_ctx_len;
    const int win0 = (ctx_len - window + 1 > 0) ? (ctx_len - window + 1) : 0;
    const int n_chunks = (ctx_len - win0 + rows + 63) / 64;
    __shared__ float2 s_ml[kAttnChunks];
    if (threadIdx.x < n_chunks) s_ml[threadIdx.x] = part_ml[static_cast<size_t>(qg) * kAttnChunks + threadIdx.x];
    __syncthreads();
    const float2* ml = s_ml;
    if (threadIdx.x == 0) {
        float gm = -INFINITY;
        for (int c = 0; c < n_chunks; ++c)
            if (ml[c].y > 0.0f) gm = fmaxf(gm, ml[c].x);
        float gl = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const float w = (ml[c].y > 0.0f) ? __expf(ml[c].x - gm) : 0.0f;
            s_w[c] = w;
            gl += ml[c].y * w;
        }
        s_l = gl;
    }
    __syncthreads();
    const int d = threadIdx.x;
    const float* acc = reinterpret_cast<const float*>(part_acc) + static_cast<size_t>(qg) * kAttnChunks * 128 + d;
    float ga = 0.0f;
    int c = 0;
    for (; c + 8 <= n_chunks; c += 8) {                            // 8 loads in flight; chunks with weight 0 hold stale data
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = acc[(c + j) * 128];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (s_w[c + j] > 0.0f) ga = fmaf(a[j], s_w[c + j], ga);
    }
    for (; c < n_chunks; ++c)
        if (s_w[c] > 0.0f) ga = fmaf(acc[c * 128], s_w[c], ga);
    const int t = (qg & 63) >> 3;
    const int h = (qg >> 6) * 8 + (qg & 7);
    attn_out[static_cast<size_t>(t) * 2048 + h * 128 + d] = f_bf16(ga / s_l);
}

__global__ void blk_attend_merge_kernel(const float4* __restrict__ part_acc, const float2* __restrict__ part_ml,
                                        const int32_t* __restrict__ d_ctx_len, int window, uint16_t* __restrict__ attn_out) {
    blk_attend_merge_body(part_acc, part_ml, d_ctx_len, window, attn_out, blockIdx.x);
}

// grid (128 queries, m blocks)
__global__ void blk_attend_merge_batch_kernel(const float4* __restrict__ part_acc, const float2* __restrict__ part_ml,
                                              const DFlash2SlotRefs* __restrict__ slots, const int32_t* __restrict__ list, int window,
                                              uint16_t* __restrict__ attn_out) {
    const int i = blockIdx.y;
    const int B = pass_block(list);
    blk_attend_merge_body(part_acc + static_cast<size_t>(i) * 128 * kAttnChunks * 32, part_ml + static_cast<size_t>(i) * 128 * kAttnChunks,
                          slots[list[i]].ctx_len, window, attn_out + static_cast<size_t>(i) * B * 2048, blockIdx.x, B);
}

__global__ void silu_mul_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                uint16_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = bf16_f(gate[i]);
        out[i] = f_bf16((x / (1.0f + __expf(-x))) * bf16_f(up[i]));
    }
}

// Top-16 of vals[0..n) by one warp (chunk pass): every lane keeps its 16 largest sorted (insertion), then 16 rounds pick the warp's largest
// head element by shuffles and the winning lane pops it. Equal values: the lower lane wins. id = base + index.
__device__ __forceinline__ void warp_top16(const float* __restrict__ vals, int base, int n,
                                           float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    float v[16];
    int32_t id[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) { v[k] = -FLT_MAX; id[k] = -1; }
    for (int j = threadIdx.x; j < n; j += 32) {
        const float x = vals[j];
        if (x > v[15]) {
            float cv = x;
            int32_t ci = base + j;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (cv > v[k]) {
                    const float tv = v[k];
                    const int32_t ti = id[k];
                    v[k] = cv;
                    id[k] = ci;
                    cv = tv;
                    ci = ti;
                }
            }
        }
    }
    for (int r = 0; r < 16; ++r) {
        float bv = v[0];
        int bl = threadIdx.x;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            const int ol = __shfl_xor_sync(0xFFFFFFFFu, bl, m);
            if (ov > bv || (ov == bv && ol < bl)) { bv = ov; bl = ol; }
        }
        if (threadIdx.x == bl) {
            out_v[r] = v[0];
            out_i[r] = id[0];
#pragma unroll
            for (int k = 0; k < 15; ++k) { v[k] = v[k + 1]; id[k] = id[k + 1]; }
            v[15] = -FLT_MAX;
        }
    }
}

__global__ void __launch_bounds__(32) topk16_chunk_kernel(const float* __restrict__ logits, int vocab,
                                                          int32_t* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
    const int row = blockIdx.x;
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int start = (vocab * chunk) / n_chunks;
    const int end = (vocab * (chunk + 1)) / n_chunks;
    const size_t o = (static_cast<size_t>(row) * n_chunks + chunk) * 16;
    warp_top16(logits + static_cast<size_t>(row) * vocab + start, start, end - start, tmp_vals + o, tmp_ids + o);
}

// The batched pass: candidate row r (0 .. 7m - 1) = row 1 + r % 7 of block r / 7 of the logits [Bm][vocab] (each block's row 0 is not a proposal;
// a block of B rows has B - 1 of them: the others return).
__global__ void __launch_bounds__(32) topk16_chunk_blocks_kernel(const float* __restrict__ logits, int vocab,
                                                                 int32_t* __restrict__ tmp_ids, float* __restrict__ tmp_vals,
                                                                 const int32_t* __restrict__ list) {
    const int row = blockIdx.x;
    const int B = pass_block(list);
    if (row % 7 >= B - 1) return;
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int start = (vocab * chunk) / n_chunks;
    const int end = (vocab * (chunk + 1)) / n_chunks;
    const size_t o = (static_cast<size_t>(row) * n_chunks + chunk) * 16;
    const int src = (row / 7) * B + 1 + row % 7;
    warp_top16(logits + static_cast<size_t>(src) * vocab + start, start, end - start, tmp_vals + o, tmp_ids + o);
}

// Merge of the chunk results (few blocks with a long dependent loop: a wide block with barriers beats one warp here).
// list (a batched pass, optional): a block's rows past its B - 1 proposals return
__global__ void topk16_merge_kernel(const int32_t* __restrict__ tmp_ids,
                                       const float* __restrict__ tmp_vals,
                                       int n_chunks,
                                       int32_t* __restrict__ out_ids,
                                       float* __restrict__ out_vals,
                                       const int32_t* __restrict__ list = nullptr) {
    const int row = blockIdx.x;
    if (list && row % 7 >= pass_block(list) - 1) return;
    const int total = n_chunks * 16;
    const int32_t* in_i = tmp_ids + static_cast<size_t>(row) * total;
    const float* in_v = tmp_vals + static_cast<size_t>(row) * total;

    __shared__ float s_v[1024];  // supports up to 64 chunks * 16 = 1024 candidates
    for (int j = threadIdx.x; j < total; j += blockDim.x) {
        s_v[j] = in_v[j];
    }
    __syncthreads();

    for (int r = 0; r < 16; ++r) {
        float bv = -FLT_MAX;
        int bi = -1;
        for (int j = threadIdx.x; j < total; j += blockDim.x) {
            if (s_v[j] > bv) { bv = s_v[j]; bi = j; }
        }
        __shared__ float sv[8];
        __shared__ int32_t si[8];
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float fv = -FLT_MAX;
            int fi = 0;
            for (int w = 0; w < 8; ++w) {
                if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
            }
            out_vals[row * 16 + r] = fv;
            out_ids[row * 16 + r] = in_i[fi];
            s_v[fi] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// --------------------------------------------------------------------------------------------------- candidate selector

// One warp per codebook row (256 BF16 = 32 x uint4). Rows 0..111: successor rows of candidate (e, c).
// Rows 112..208: predecessor rows of the anchor (112) and of every candidate of slots 0..5 (113 + e*16 + c), i.e. every
// token the walk can pick as a predecessor, so the whole PCIe read is one parallel round trip.
__device__ __forceinline__ void cb_gather_body(const uint16_t* __restrict__ succ_cb, const uint16_t* __restrict__ pred_cb,
                                               const int32_t* __restrict__ cand_local, const int32_t* __restrict__ head_ids,
                                               const int32_t* __restrict__ d_anchor, int32_t* __restrict__ cand_global,
                                               uint16_t* __restrict__ out_succ, uint16_t* __restrict__ out_pred, int row);

__global__ void cb_gather_kernel(const uint16_t* __restrict__ succ_cb, const uint16_t* __restrict__ pred_cb,
                                 const int32_t* __restrict__ cand_local, const int32_t* __restrict__ head_ids,
                                 const int32_t* __restrict__ d_anchor, int32_t* __restrict__ cand_global,
                                 uint16_t* __restrict__ out_succ, uint16_t* __restrict__ out_pred) {
    cb_gather_body(succ_cb, pred_cb, cand_local, head_ids, d_anchor, cand_global, out_succ, out_pred, blockIdx.x * 8 + (threadIdx.x >> 5));
}

// grid (27, m): block i's candidates [7][16], its anchor, its codebook rows
__global__ void cb_gather_batch_kernel(const uint16_t* __restrict__ succ_cb, const uint16_t* __restrict__ pred_cb,
                                       const int32_t* __restrict__ cand_local, const int32_t* __restrict__ head_ids,
                                       const DFlash2SlotRefs* __restrict__ slots, const int32_t* __restrict__ list,
                                       int32_t* __restrict__ cand_global, uint16_t* __restrict__ out_succ, uint16_t* __restrict__ out_pred) {
    const int i = blockIdx.y;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int pos = pass_block(list) - 1;   // the block's proposals: successor rows of slots e < pos, predecessor rows of the anchor and of slots e < pos - 1
    if ((row < 112 && row / 16 >= pos) || (row > 112 && (row - 113) / 16 >= pos - 1)) return;
    cb_gather_body(succ_cb, pred_cb, cand_local + i * 112, head_ids, slots[list[i]].anchor, cand_global + i * 112,
                   out_succ + static_cast<size_t>(i) * 112 * 256, out_pred + static_cast<size_t>(i) * 97 * 256, row);
}

__device__ __forceinline__ void cb_gather_body(const uint16_t* __restrict__ succ_cb, const uint16_t* __restrict__ pred_cb,
                                               const int32_t* __restrict__ cand_local, const int32_t* __restrict__ head_ids,
                                               const int32_t* __restrict__ d_anchor, int32_t* __restrict__ cand_global,
                                               uint16_t* __restrict__ out_succ, uint16_t* __restrict__ out_pred, int row) {
    const int lane = threadIdx.x & 31;
    if (row >= 209) return;
    int32_t tok;
    const uint16_t* src;
    uint16_t* dst;
    if (row < 112) {
        const int32_t local = cand_local[row];
        tok = head_ids ? head_ids[local] : local;
        if (lane == 0) cand_global[row] = tok;
        src = succ_cb;
        dst = out_succ + row * 256;
    } else {
        if (row == 112) tok = *d_anchor;
        else {
            const int32_t local = cand_local[row - 113];
            tok = head_ids ? head_ids[local] : local;
        }
        src = pred_cb;
        dst = out_pred + (row - 112) * 256;
    }
    reinterpret_cast<uint4*>(dst)[lane] = reinterpret_cast<const uint4*>(src + static_cast<size_t>(tok) * 256)[lane];
}

// The bigram lattice: score[e][a][c] = unary[e][c] + <pred_row(a) * h[e], succ_row(e, c)>, where a is the candidate chosen at
// slot e - 1 (slot 0: the anchor, a = 0). Block e, thread a * 16 + c: all pairs in parallel, then per predecessor a the best
// candidate and its softmax probability, so the walk is a chain of 7 lookups. The arithmetic reproduces the host loop of
// the reference draft_block arithmetic, operation by operation: products and sums rounded to nearest, the dot summed sequentially
// r = 0..255, no FMA contraction, first maximum wins, denominator summed in candidate order. Only exp differs in library (MSVC
// expf there, double exp rounded to float here).
__device__ __forceinline__ void lattice_body(const float* __restrict__ unary, const float* __restrict__ proj_h,
                                             const uint16_t* __restrict__ succ, const uint16_t* __restrict__ pred,
                                             int32_t* __restrict__ best_c, float* __restrict__ conf, int e);

__global__ void __launch_bounds__(256) lattice_kernel(const float* __restrict__ unary, const float* __restrict__ proj_h,
                                                      const uint16_t* __restrict__ succ, const uint16_t* __restrict__ pred,
                                                      int32_t* __restrict__ best_c, float* __restrict__ conf) {   // [7][16]
    lattice_body(unary, proj_h, succ, pred, best_c, conf, blockIdx.x);
}

// grid (7, m): block i's candidates, its rows Bi + 1 .. Bi + B - 1 of the selector projection [Bm][256], its codebook rows (slots e >= B - 1 return)
__global__ void __launch_bounds__(256) lattice_batch_kernel(const float* __restrict__ unary, const float* __restrict__ proj_h_rows,
                                                            const uint16_t* __restrict__ succ, const uint16_t* __restrict__ pred,
                                                            int32_t* __restrict__ best_c, float* __restrict__ conf, const int32_t* __restrict__ list) {
    const int i = blockIdx.y;
    const int B = pass_block(list);
    if (static_cast<int>(blockIdx.x) >= B - 1) return;
    lattice_body(unary + i * 112, proj_h_rows + static_cast<size_t>(i * B + 1) * 256, succ + static_cast<size_t>(i) * 112 * 256,
                 pred + static_cast<size_t>(i) * 97 * 256, best_c + i * 112, conf + i * 112, blockIdx.x);
}

__device__ __forceinline__ void lattice_body(const float* __restrict__ unary, const float* __restrict__ proj_h,
                                             const uint16_t* __restrict__ succ, const uint16_t* __restrict__ pred,
                                             int32_t* __restrict__ best_c, float* __restrict__ conf, int e) {
    __shared__ float s_mod[256][16];    // [r][a]
    __shared__ float s_succ[256][16];   // [r][c]
    __shared__ float s_exp[16][16];     // [a][c]
    const float* h = proj_h + e * 256;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int x = i * 256 + threadIdx.x;   // 0..4095 = n * 256 + r
        const int n = x >> 8;
        const int r = x & 255;
        const int prow = (e == 0) ? 0 : (1 + (e - 1) * 16 + n);
        s_mod[r][n] = __fmul_rn(bf16_f(pred[prow * 256 + r]), h[r]);
        s_succ[r][n] = bf16_f(succ[(e * 16 + n) * 256 + r]);
    }
    __syncthreads();
    const int a = threadIdx.x >> 4;
    const int c = threadIdx.x & 15;
    float dot = 0.0f;
    for (int r0 = 0; r0 < 256; r0 += 8) {
        float p[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = __fmul_rn(s_mod[r0 + j][a], s_succ[r0 + j][c]);
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = __fadd_rn(dot, p[j]);
    }
    const float score = __fadd_rn(unary[e * 16 + c], dot);
    float bv = score;
    int bc = c;
#pragma unroll
    for (int m = 8; m > 0; m >>= 1) {   // maximum of the 16 candidates of predecessor a (lanes sharing a >> 4)
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
        const int oc = __shfl_xor_sync(0xFFFFFFFFu, bc, m);
        if (ov > bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
    }
    s_exp[a][c] = static_cast<float>(exp(static_cast<double>(__fsub_rn(score, bv))));
    __syncwarp();
    if (c == 0) {
        float denom = 0.0f;
        for (int j = 0; j < 16; ++j) denom = __fadd_rn(denom, s_exp[a][j]);
        best_c[e * 16 + a] = bc;
        conf[e * 16 + a] = __fdiv_rn(1.0f, denom);
    }
}

// Greedy walk over the lattice, one thread. `steps` (7 alone; a batched pass's block of B rows: B - 1): the positions after them hold the anchor with
// chance 0 (no draft).
__device__ __forceinline__ void walk_body(const int32_t* __restrict__ best_c, const float* __restrict__ conf,
                                          const int32_t* __restrict__ cand_global, const int32_t* __restrict__ d_anchor,
                                          DFlash2DraftOut* __restrict__ d_out, volatile DFlash2DraftOut* mapped, int steps = 7);

__global__ void walk_kernel(const int32_t* __restrict__ best_c, const float* __restrict__ conf,
                            const int32_t* __restrict__ cand_global, const int32_t* __restrict__ d_anchor,
                            DFlash2DraftOut* __restrict__ d_out, volatile DFlash2DraftOut* mapped) {
    walk_body(best_c, conf, cand_global, d_anchor, d_out, mapped);
}

// grid m, one thread a block: block i's walk into its record
__global__ void walk_batch_kernel(const int32_t* __restrict__ best_c, const float* __restrict__ conf, const int32_t* __restrict__ cand_global,
                                  const DFlash2SlotRefs* __restrict__ slots, const int32_t* __restrict__ list) {
    const int i = blockIdx.x;
    const DFlash2SlotRefs& r = slots[list[i]];
    walk_body(best_c + i * 112, conf + i * 112, cand_global + i * 112, r.anchor, r.out, r.mapped, pass_block(list) - 1);
}

__device__ __forceinline__ void walk_body(const int32_t* __restrict__ best_c, const float* __restrict__ conf,
                                          const int32_t* __restrict__ cand_global, const int32_t* __restrict__ d_anchor,
                                          DFlash2DraftOut* __restrict__ d_out, volatile DFlash2DraftOut* mapped, int steps) {
    const int32_t anchor = *d_anchor;
    const uint32_t seq = d_out->seq + 1;
    d_out->block[0] = anchor;
    mapped->block[0] = anchor;
    int a = 0;
    for (int e = 0; e < 7; ++e) {
        if (e >= steps) {   // past the block: no draft
            d_out->block[e + 1] = anchor;
            mapped->block[e + 1] = anchor;
            d_out->conf[e] = 0.0f;
            mapped->conf[e] = 0.0f;
            continue;
        }
        const int c = best_c[e * 16 + a];
        const float p = conf[e * 16 + a];
        const int32_t tok = cand_global[e * 16 + c];
        d_out->block[e + 1] = tok;
        mapped->block[e + 1] = tok;
        d_out->conf[e] = p;
        mapped->conf[e] = p;
        a = c;
    }
    d_out->seq = seq;
    __threadfence_system();
    mapped->seq = seq;
}

// --------------------------------------------------------------------------------------------------- context append
// The projections are win_gemv (window/gemv_window.cu): weights read once for all T rows, one accumulator per row, so row t of a
// T-row append is bit-identical to the 1-row append (cuBLAS is not: its result for a row depends on the number of rows).

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int n8) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        const uint4 v = reinterpret_cast<const uint4*>(in)[i];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        float4 a, b;
        a.x = __uint_as_float(w[0] << 16); a.y = __uint_as_float(w[0] & 0xFFFF0000u);
        a.z = __uint_as_float(w[1] << 16); a.w = __uint_as_float(w[1] & 0xFFFF0000u);
        b.x = __uint_as_float(w[2] << 16); b.y = __uint_as_float(w[2] & 0xFFFF0000u);
        b.z = __uint_as_float(w[3] << 16); b.w = __uint_as_float(w[3] & 0xFFFF0000u);
        reinterpret_cast<float4*>(out)[2 * i] = a;
        reinterpret_cast<float4*>(out)[2 * i + 1] = b;
    }
}

// K RMSNorm + 128-dim RoPE, K/V -> FP16 ring. Grid (2 heads, T rows, 5 layers), block 128.
// kv_in [T][5 * 512] FP32 projections (rounded to BF16 here, as the drafter's K/V are BF16): per layer 256 K then 256 V.
// Rows t >= n_keep write nothing.
// ring_k / ring_v: layer `layer`'s window (one layer's K or V, [window][2][128]).
__device__ __forceinline__ void ctx_store_body(const float* __restrict__ kv_in, const KNormPtrs& k_norm, uint16_t* __restrict__ ring_k,
                                               uint16_t* __restrict__ ring_v, const int32_t* __restrict__ d_pos0, int pos_off,
                                               const int32_t* __restrict__ d_n_keep, int window, float rope_theta, float eps);

__global__ void ctx_store_kernel(const float* __restrict__ kv_in, KNormPtrs k_norm, uint16_t* __restrict__ ring_k,
                                 uint16_t* __restrict__ ring_v, const int32_t* __restrict__ d_pos0, int pos_off,
                                 const int32_t* __restrict__ d_n_keep, int window, float rope_theta, float eps) {
    const size_t layer_off = static_cast<size_t>(blockIdx.z) * window * 256;
    ctx_store_body(kv_in, k_norm, ring_k + layer_off, ring_v + layer_off, d_pos0, pos_off, d_n_keep, window, rope_theta, eps);
}

// a context whose ring is read from its table entry (pool pages, one range a layer); no ring bound: nothing written
__global__ void ctx_store_refs_kernel(const float* __restrict__ kv_in, KNormPtrs k_norm, const DFlash2SlotRefs* __restrict__ refs,
                                      const int32_t* __restrict__ d_pos0, int pos_off, const int32_t* __restrict__ d_n_keep, int window,
                                      float rope_theta, float eps) {
    uint16_t* rk = refs->ring_k[blockIdx.z];
    uint16_t* rv = refs->ring_v[blockIdx.z];
    if (!rk || !rv) return;
    ctx_store_body(kv_in, k_norm, rk, rv, d_pos0, pos_off, d_n_keep, window, rope_theta, eps);
}

__global__ void set_slot_refs_kernel(DFlash2SlotRefs* __restrict__ dst, DFlash2SlotRefs v) { *dst = v; }

__global__ void set_pass_list_kernel(int32_t* __restrict__ dst, PassList l, int m) {
    for (int i = 0; i < m; ++i) dst[i] = l.slot[i];
    dst[DFlash2Gpu::kPassSlots] = l.block;
    dst[DFlash2Gpu::kPassSlots + 1] = l.rows;
}

__device__ __forceinline__ void ctx_store_body(const float* __restrict__ kv_in, const KNormPtrs& k_norm, uint16_t* __restrict__ ring_k,
                                               uint16_t* __restrict__ ring_v, const int32_t* __restrict__ d_pos0, int pos_off,
                                               const int32_t* __restrict__ d_n_keep, int window, float rope_theta, float eps) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int layer = blockIdx.z;
    const int d = threadIdx.x;
    if (d_n_keep && t >= *d_n_keep) return;
    const int pos = (d_pos0 ? *d_pos0 : 0) + pos_off + t;
    const float* row = kv_in + static_cast<size_t>(t) * (5 * 512) + layer * 512;
    const float kv = bf16_f(f_bf16(row[h * 128 + d]));
    float sq = warp_sum(kv * kv);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? s_red[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_buf[d] = kv * s_red[0] * bf16_f(k_norm.w[layer][d]);
    __syncthreads();
    const int pair = d & 63;
    const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), static_cast<double>(2 * pair) / 128.0);
    const double ang = static_cast<double>(pos) * inv_freq;
    const float c = static_cast<float>(cos(ang));
    const float s = static_cast<float>(sin(ang));
    const float out_k = (d < 64) ? (s_buf[d] * c - s_buf[d + 64] * s) : (s_buf[d - 64] * s + s_buf[d] * c);
    const int slot = pos % window;
    const size_t dst = (static_cast<size_t>(slot) * 2 + h) * 128 + d;   // (ring_k / ring_v are the layer's window)
    ring_k[dst] = f_fp16(out_k);
    ring_v[dst] = f_fp16(bf16_f(f_bf16(row[256 + h * 128 + d])));
}

}  // namespace

void launch_init_block(const uint16_t* embed, const int32_t* d_anchor, const int32_t* d_ctx_len, const uint16_t* mask_row,
                       uint16_t* out, float2* rope, const double* inv_freq, cudaStream_t s) {
    init_block_kernel<<<1, 256, 0, s>>>(embed, d_anchor, d_ctx_len, mask_row, out, rope, inv_freq);
}
void launch_rmsnorm_bf16(const uint16_t* in, const uint16_t* w, uint16_t* out, int T, int dim, float eps, cudaStream_t s) {
    rmsnorm_bf16_kernel<<<T, 1024, 0, s>>>(in, w, out, dim, eps);
}
void launch_rmsnorm_f32_round(const float* in, const uint16_t* w, float* out, int T, int dim, float eps, cudaStream_t s) {
    rmsnorm_f32_round_kernel<<<T, 256, 0, s>>>(in, w, out, dim, eps);
}
void launch_bf16_to_f32(const uint16_t* in, float* out, int n, cudaStream_t s) {
    bf16_to_f32_kernel<<<(n / 8 + 255) / 256, 256, 0, s>>>(in, out, n / 8);
}
void launch_conv_prepare(const uint16_t* proj_c, const uint16_t* h_in, const uint16_t* base0, uint16_t* out_h,
                         uint16_t* d1_out, cudaStream_t s) {
    conv_prepare_kernel<<<dim3(8, 8), 256, 0, s>>>(proj_c, h_in, base0, out_h, d1_out);
}
void launch_conv_finish_add_norm(const uint16_t* sub_out, const uint16_t* d1, const uint16_t* base1, uint16_t* residual,
                                 const uint16_t* norm_w, uint16_t* norm_out, float eps, cudaStream_t s) {
    conv_finish_add_norm_kernel<<<8, 1024, 0, s>>>(sub_out, d1, base1, residual, norm_w, norm_out, eps);
}
void launch_blk_qk_norm_rope(uint16_t* q, uint16_t* k, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                             const float2* rope, float eps, cudaStream_t s) {
    blk_qk_norm_rope_kernel<<<dim3(18, 8), 128, 0, s>>>(q, k, q_norm_w, k_norm_w, rope, eps);
}
void set_attention_limits() {
    cudaFuncSetAttribute(blk_attend_part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmemBytes);
    cudaFuncSetAttribute(blk_attend_part_batch_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmemBytes);
}
void launch_blk_attend(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ring_k, const uint16_t* ring_v,
                       uint16_t* out, const int32_t* d_ctx_len, int window, float4* part_acc, float2* part_ml, cudaStream_t s) {
    blk_attend_part_kernel<<<dim3(2, kAttnChunks, 2), 256, kAttnSmemBytes, s>>>(q, k, v, ring_k, ring_v, d_ctx_len, window,
                                                                             part_acc, part_ml);
    blk_attend_merge_kernel<<<128, 128, 0, s>>>(part_acc, part_ml, d_ctx_len, window, out);
}
void launch_silu_mul(const uint16_t* gate, const uint16_t* up, uint16_t* out, int n, cudaStream_t s) {
    silu_mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, n);
}
void launch_topk16(const float* logits, int rows, int vocab, int32_t* tmp_ids, float* tmp_vals, int32_t* out_ids,
                   float* out_vals, cudaStream_t s) {
    topk16_chunk_kernel<<<dim3(rows, 64), 32, 0, s>>>(logits, vocab, tmp_ids, tmp_vals);
    topk16_merge_kernel<<<rows, 256, 0, s>>>(tmp_ids, tmp_vals, 64, out_ids, out_vals);
}
void launch_cb_gather(const uint16_t* succ_cb, const uint16_t* pred_cb, const int32_t* cand_local,
                      const int32_t* head_ids, const int32_t* d_anchor, int32_t* cand_global, uint16_t* out_succ,
                      uint16_t* out_pred, cudaStream_t s) {
    cb_gather_kernel<<<(209 + 7) / 8, 256, 0, s>>>(succ_cb, pred_cb, cand_local, head_ids, d_anchor, cand_global, out_succ,
                                                   out_pred);
}
void launch_lattice(const float* unary, const float* proj_h, const uint16_t* succ, const uint16_t* pred, int32_t* best_c,
                    float* conf, cudaStream_t s) {
    lattice_kernel<<<7, 256, 0, s>>>(unary, proj_h, succ, pred, best_c, conf);
}
void launch_walk(const int32_t* best_c, const float* conf, const int32_t* cand_global, const int32_t* d_anchor,
                 DFlash2DraftOut* d_out, DFlash2DraftOut* mapped, cudaStream_t s) {
    walk_kernel<<<1, 1, 0, s>>>(best_c, conf, cand_global, d_anchor, d_out, mapped);
}
void launch_ctx_store(const float* kv_in, const KNormPtrs& k_norm, uint16_t* ring_k, uint16_t* ring_v,
                      const int32_t* d_pos0, int pos_off, const int32_t* d_n_keep, int T, int window, float theta,
                      float eps, cudaStream_t s) {
    ctx_store_kernel<<<dim3(2, T, 5), 128, 0, s>>>(kv_in, k_norm, ring_k, ring_v, d_pos0, pos_off, d_n_keep, window, theta,
                                                   eps);
}

// ---- the batched pass
void launch_init_block_batch(const uint16_t* embed, const DFlash2SlotRefs* slots, const int32_t* list, int m, const uint16_t* mask_row,
                             uint16_t* out, float2* rope, const double* inv_freq, cudaStream_t s) {
    init_block_batch_kernel<<<m, 256, 0, s>>>(embed, slots, list, mask_row, out, rope, inv_freq);
}
void launch_conv_prepare_rows(const uint16_t* proj_c, const uint16_t* h_in, const uint16_t* base0, uint16_t* out_h, uint16_t* d1_out, int T,
                              cudaStream_t s, const int32_t* d_block) {
    conv_prepare_kernel<<<dim3(T, 8), 256, 0, s>>>(proj_c, h_in, base0, out_h, d1_out, d_block);
}
void launch_conv_finish_add_norm_rows(const uint16_t* sub_out, const uint16_t* d1, const uint16_t* base1, uint16_t* residual,
                                      const uint16_t* norm_w, uint16_t* norm_out, float eps, int T, cudaStream_t s, const int32_t* d_block) {
    conv_finish_add_norm_kernel<<<T, 1024, 0, s>>>(sub_out, d1, base1, residual, norm_w, norm_out, eps, d_block);
}
void launch_blk_qk_norm_rope_rows(uint16_t* q, uint16_t* k, const uint16_t* q_norm_w, const uint16_t* k_norm_w, const float2* rope, float eps,
                                  int T, cudaStream_t s) {
    blk_qk_norm_rope_kernel<<<dim3(18, T), 128, 0, s>>>(q, k, q_norm_w, k_norm_w, rope, eps);
}
void launch_blk_attend_batch(const uint16_t* q, const uint16_t* k, const uint16_t* v, const DFlash2SlotRefs* slots, const int32_t* list, int m,
                             int layer, uint16_t* out, int window, float4* part_acc, float2* part_ml, cudaStream_t s) {
    blk_attend_part_batch_kernel<<<dim3(2, kAttnChunks, 2 * m), 256, kAttnSmemBytes, s>>>(q, k, v, slots, list, layer, window, part_acc, part_ml);
    blk_attend_merge_batch_kernel<<<dim3(128, m), 128, 0, s>>>(part_acc, part_ml, slots, list, window, out);
}
void launch_topk16_blocks(const float* logits, int m, int vocab, int32_t* tmp_ids, float* tmp_vals, int32_t* out_ids, float* out_vals,
                          const int32_t* list, cudaStream_t s) {
    topk16_chunk_blocks_kernel<<<dim3(7 * m, 64), 32, 0, s>>>(logits, vocab, tmp_ids, tmp_vals, list);
    topk16_merge_kernel<<<7 * m, 256, 0, s>>>(tmp_ids, tmp_vals, 64, out_ids, out_vals, list);
}
void launch_cb_gather_batch(const uint16_t* succ_cb, const uint16_t* pred_cb, const int32_t* cand_local, const int32_t* head_ids,
                            const DFlash2SlotRefs* slots, const int32_t* list, int m, int32_t* cand_global, uint16_t* out_succ,
                            uint16_t* out_pred, cudaStream_t s) {
    cb_gather_batch_kernel<<<dim3((209 + 7) / 8, m), 256, 0, s>>>(succ_cb, pred_cb, cand_local, head_ids, slots, list, cand_global, out_succ,
                                                                 out_pred);
}
void launch_lattice_batch(const float* unary, const float* proj_h_rows, const uint16_t* succ, const uint16_t* pred, int32_t* best_c,
                          float* conf, const int32_t* list, int m, cudaStream_t s) {
    lattice_batch_kernel<<<dim3(7, m), 256, 0, s>>>(unary, proj_h_rows, succ, pred, best_c, conf, list);
}
void launch_walk_batch(const int32_t* best_c, const float* conf, const int32_t* cand_global, const DFlash2SlotRefs* slots, const int32_t* list,
                       int m, cudaStream_t s) {
    walk_batch_kernel<<<m, 1, 0, s>>>(best_c, conf, cand_global, slots, list);
}
void launch_ctx_store_refs(const float* kv_in, const KNormPtrs& k_norm, const DFlash2SlotRefs* refs, const int32_t* d_pos0, int pos_off,
                           const int32_t* d_n_keep, int T, int window, float theta, float eps, cudaStream_t s) {
    ctx_store_refs_kernel<<<dim3(2, T, 5), 128, 0, s>>>(kv_in, k_norm, refs, d_pos0, pos_off, d_n_keep, window, theta, eps);
}
void launch_set_slot_refs(DFlash2SlotRefs* dst, const DFlash2SlotRefs& value, cudaStream_t s) {
    set_slot_refs_kernel<<<1, 1, 0, s>>>(dst, value);
}
void launch_set_pass_list(int32_t* dst, const PassList& list, int m, cudaStream_t s) {
    set_pass_list_kernel<<<1, 1, 0, s>>>(dst, list, m);
}

// =====================================================================================================================
// W8A16 FP8 E4M3 DFlash2 GEMV-8 + Fused q|k|v + Fused gate|up+SiLU (sm_86/89/120 safe)
// =====================================================================================================================
namespace {
__device__ __forceinline__ float2 e4m3x2_to_f2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
#else
    auto dec = [](uint8_t b) -> float {
        const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
        const uint32_t e = (b >> 3) & 0x0Fu;
        const uint32_t m = b & 0x07u;
        if (e == 0u) {
            if (m == 0u) return __uint_as_float(s);
            const float v = static_cast<float>(m) * (1.0f / 512.0f);
            return s ? -v : v;
        }
        return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
    };
    return make_float2(dec(static_cast<uint8_t>(packed & 0xFFu)), dec(static_cast<uint8_t>(packed >> 8)));
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3_rn_dev(float v) {
    if (v > 448.0f) v = 448.0f;
    if (v < -448.0f) v = -448.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out2) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(out2 & 0xFFu);
#else
    const uint32_t u = __float_as_uint(v);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const float av = fabsf(v);
    if (av < (1.0f / 1024.0f)) return sign;
    if (av < (1.0f / 64.0f)) {
        // subnormal: m = round_to_nearest_even(av * 512)
        const int m = __float2int_rn(av * 512.0f);
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);   // smallest normal 2^-6
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    const uint32_t au = u & 0x7FFFFFFFu;
    int e = static_cast<int>((au >> 23) & 0xFFu) - 120;
    const uint32_t frac = au & 0x7FFFFFu;
    // round to 3-bit mantissa (bit 20) ties-to-even
    uint32_t m = (frac + 0x7FFFFu + ((frac >> 20) & 1u)) >> 20;
    if (m >= 8u) { m = 0u; ++e; }
    if (e >= 15) { e = 15; if (m > 6u) m = 6u; }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(m));
#endif
}

// Per-row BF16 -> FP8 E4M3 quantization kernel (used for chunked proposal head quantization <= 16 MiB transient).
__global__ void __launch_bounds__(256)
quantize_bf16_to_fp8_rowwise_kernel(const uint16_t* __restrict__ src, int rows, int cols, uint8_t* __restrict__ dst,
                                    float* __restrict__ scale_out) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const uint16_t* sr = src + static_cast<size_t>(row) * cols;
    uint8_t* dr = dst + static_cast<size_t>(row) * cols;
    float amax = 0.0f;
    for (int c = tid; c < cols; c += 256) amax = fmaxf(amax, fabsf(bf16_f(sr[c])));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_max[w]);
        s_max[0] = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 1.0f;
        s_max[1] = (m > 0.0f) ? (448.0f / m) : 0.0f;
        scale_out[row] = s_max[0];
    }
    __syncthreads();
    const float inv_s = s_max[1];
    for (int c = tid; c < cols; c += 256) dr[c] = f32_to_e4m3_rn_dev(bf16_f(sr[c]) * inv_s);
}

// Decode 8 FP8 weights (2x uint32) once into 4x float2 and accumulate across all T rows (8x fewer dequant instructions!).
__device__ __forceinline__ void unpack8_e4m3(uint32_t w0123, uint32_t w4567,
                                             float2& f0, float2& f1, float2& f2, float2& f3) {
    f0 = e4m3x2_to_f2(static_cast<uint16_t>(w0123 & 0xFFFFu));
    f1 = e4m3x2_to_f2(static_cast<uint16_t>(w0123 >> 16));
    f2 = e4m3x2_to_f2(static_cast<uint16_t>(w4567 & 0xFFFFu));
    f3 = e4m3x2_to_f2(static_cast<uint16_t>(w4567 >> 16));
}

__device__ __forceinline__ float dot8_w_bf16(const float2& f0, const float2& f1, const float2& f2, const float2& f3,
                                             const uint16_t* __restrict__ x8_ptr) {
    const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x8_ptr));
    float s = fmaf(f0.x, bf16_f(static_cast<uint16_t>(xb.x & 0xFFFFu)), 0.0f);
    s = fmaf(f0.y, bf16_f(static_cast<uint16_t>(xb.x >> 16)), s);
    s = fmaf(f1.x, bf16_f(static_cast<uint16_t>(xb.y & 0xFFFFu)), s);
    s = fmaf(f1.y, bf16_f(static_cast<uint16_t>(xb.y >> 16)), s);
    s = fmaf(f2.x, bf16_f(static_cast<uint16_t>(xb.z & 0xFFFFu)), s);
    s = fmaf(f2.y, bf16_f(static_cast<uint16_t>(xb.z >> 16)), s);
    s = fmaf(f3.x, bf16_f(static_cast<uint16_t>(xb.w & 0xFFFFu)), s);
    s = fmaf(f3.y, bf16_f(static_cast<uint16_t>(xb.w >> 16)), s);
    return s;
}

__device__ __forceinline__ float dot8_w_f32(const float2& f0, const float2& f1, const float2& f2, const float2& f3,
                                            const float* __restrict__ x8_ptr) {
    const float4 xa = __ldg(reinterpret_cast<const float4*>(x8_ptr));
    const float4 xb = __ldg(reinterpret_cast<const float4*>(x8_ptr + 4));
    float s = fmaf(f0.x, xa.x, 0.0f);
    s = fmaf(f0.y, xa.y, s);
    s = fmaf(f1.x, xa.z, s);
    s = fmaf(f1.y, xa.w, s);
    s = fmaf(f2.x, xb.x, s);
    s = fmaf(f2.y, xb.y, s);
    s = fmaf(f3.x, xb.z, s);
    s = fmaf(f3.y, xb.w, s);
    return s;
}

// General W8A16 FP8 GEMV: 2 warps per block (1 warp per output row -> high occupancy even at N=512).
// Weight decode is hoisted outside the T loop (8x fewer FP8->FP32 conversions for T=8).
// K must be a multiple of 512 (DFlash2 K is 2048, 6144, or 10240).
// d_rows (optional, device): the rows in use of a batched pass - a row group of T at or past them returns at once (its weights are not read).
template <int T, bool OUT_F32, bool IN_F32>
__global__ void __launch_bounds__(64)
fp8_gemv_kernel(const uint8_t* __restrict__ W, const float* __restrict__ sc, const void* __restrict__ X,
                void* __restrict__ Y, int N, int K, const int32_t* __restrict__ d_rows = nullptr) {
    if (d_rows && static_cast<int>(blockIdx.y) * T >= *d_rows) return;
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= N) return;
    {   // the batched pass: row group blockIdx.y = rows T * y .. T * y + T - 1 of X and Y (0 alone); a row's arithmetic does not change
        const size_t r0 = static_cast<size_t>(blockIdx.y) * T;
        if constexpr (IN_F32) X = static_cast<const float*>(X) + r0 * K;
        else X = static_cast<const uint16_t*>(X) + r0 * K;
        if constexpr (OUT_F32) Y = static_cast<float*>(Y) + r0 * N;
        else Y = static_cast<uint16_t*>(Y) + r0 * N;
    }
    const int lane = threadIdx.x & 31;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    const int n16 = K >> 4;
    for (int i = lane; i < n16; i += 32) {
        const uint4 w16 = __ldg(w_row + i);
        const int k0 = i << 4;
        float2 f0, f1, f2, f3;
        unpack8_e4m3(w16.x, w16.y, f0, f1, f2, f3);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (IN_F32) acc[t] += dot8_w_f32(f0, f1, f2, f3, static_cast<const float*>(X) + static_cast<size_t>(t) * K + k0);
            else acc[t] += dot8_w_bf16(f0, f1, f2, f3, static_cast<const uint16_t*>(X) + static_cast<size_t>(t) * K + k0);
        }
        unpack8_e4m3(w16.z, w16.w, f0, f1, f2, f3);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (IN_F32) acc[t] += dot8_w_f32(f0, f1, f2, f3, static_cast<const float*>(X) + static_cast<size_t>(t) * K + k0 + 8);
            else acc[t] += dot8_w_bf16(f0, f1, f2, f3, static_cast<const uint16_t*>(X) + static_cast<size_t>(t) * K + k0 + 8);
        }
    }
    const float s = sc[row];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]) * s;
        if (lane == 0) {
            if constexpr (OUT_F32) static_cast<float*>(Y)[static_cast<size_t>(t) * N + row] = v;
            else static_cast<uint16_t*>(Y)[static_cast<size_t>(t) * N + row] = f_bf16(v);
        }
    }
}

// Fused q|k|v W8A16 FP8 GEMV (T = 8 rows a block, N = 2560 = 2048 Q + 256 K + 256 V, K = 2048): 1 launch, hoisted weight decode!
// T rows: the batched pass's blocks (one accumulator a row: a row's result does not depend on T).
template <int T>
__global__ void __launch_bounds__(64)
fp8_qkv_fused_kernel(const uint8_t* __restrict__ W, const float* __restrict__ sc, const uint16_t* __restrict__ X,
                     uint16_t* __restrict__ Q, uint16_t* __restrict__ Kout, uint16_t* __restrict__ Vout, int K,
                     const int32_t* __restrict__ d_rows = nullptr) {
    if (d_rows && static_cast<int>(blockIdx.y) * T >= *d_rows) return;   // a row group past the pass's rows
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= 2560) return;
    {   // the batched pass: row group blockIdx.y (0 alone)
        const size_t r0 = static_cast<size_t>(blockIdx.y) * T;
        X += r0 * K;
        Q += r0 * 2048;
        Kout += r0 * 256;
        Vout += r0 * 256;
    }
    const int lane = threadIdx.x & 31;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    const int n16 = K >> 4;
    for (int i = lane; i < n16; i += 32) {
        const uint4 w16 = __ldg(w_row + i);
        const int k0 = i << 4;
        float2 f0, f1, f2, f3;
        unpack8_e4m3(w16.x, w16.y, f0, f1, f2, f3);
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += dot8_w_bf16(f0, f1, f2, f3, X + static_cast<size_t>(t) * K + k0);
        unpack8_e4m3(w16.z, w16.w, f0, f1, f2, f3);
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += dot8_w_bf16(f0, f1, f2, f3, X + static_cast<size_t>(t) * K + k0 + 8);
    }
    const float s = sc[row];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const uint16_t out_v = f_bf16(warp_sum(acc[t]) * s);
        if (lane == 0) {
            if (row < 2048) Q[static_cast<size_t>(t) * 2048 + row] = out_v;
            else if (row < 2304) Kout[static_cast<size_t>(t) * 256 + (row - 2048)] = out_v;
            else Vout[static_cast<size_t>(t) * 256 + (row - 2304)] = out_v;
        }
    }
}

// Fused gate|up + SiLU*up W8A16 FP8 GEMV (T = 8 rows a block, N = 6144, K = 2048): hoisted weight decode, reads X ONCE, SiLU in regs!
template <int T>
__global__ void __launch_bounds__(64)
fp8_gate_up_silu_kernel(const uint8_t* __restrict__ Wg, const float* __restrict__ scg,
                        const uint8_t* __restrict__ Wu, const float* __restrict__ scu,
                        const uint16_t* __restrict__ X, uint16_t* __restrict__ mid, int N, int K, const int32_t* __restrict__ d_rows = nullptr) {
    if (d_rows && static_cast<int>(blockIdx.y) * T >= *d_rows) return;   // a row group past the pass's rows
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= N) return;
    {   // the batched pass: row group blockIdx.y (0 alone)
        const size_t r0 = static_cast<size_t>(blockIdx.y) * T;
        X += r0 * K;
        mid += r0 * N;
    }
    const int lane = threadIdx.x & 31;
    const uint4* wg_row = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(row) * K);
    const uint4* wu_row = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(row) * K);
    float ag[T], au[T];
#pragma unroll
    for (int t = 0; t < T; ++t) ag[t] = au[t] = 0.0f;
    const int n16 = K >> 4;
    for (int i = lane; i < n16; i += 32) {
        const uint4 wg16 = __ldg(wg_row + i);
        const uint4 wu16 = __ldg(wu_row + i);
        const int k0 = i << 4;
        auto run_half = [&](uint32_t wg_a, uint32_t wg_b, uint32_t wu_a, uint32_t wu_b, int koff) {
            float2 g0, g1, g2, g3, u0, u1, u2, u3;
            unpack8_e4m3(wg_a, wg_b, g0, g1, g2, g3);
            unpack8_e4m3(wu_a, wu_b, u0, u1, u2, u3);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint4 xb = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K + koff));
                const float x0 = bf16_f(static_cast<uint16_t>(xb.x & 0xFFFFu));
                const float x1 = bf16_f(static_cast<uint16_t>(xb.x >> 16));
                const float x2 = bf16_f(static_cast<uint16_t>(xb.y & 0xFFFFu));
                const float x3 = bf16_f(static_cast<uint16_t>(xb.y >> 16));
                const float x4 = bf16_f(static_cast<uint16_t>(xb.z & 0xFFFFu));
                const float x5 = bf16_f(static_cast<uint16_t>(xb.z >> 16));
                const float x6 = bf16_f(static_cast<uint16_t>(xb.w & 0xFFFFu));
                const float x7 = bf16_f(static_cast<uint16_t>(xb.w >> 16));
                ag[t] = fmaf(g0.x, x0, fmaf(g0.y, x1, fmaf(g1.x, x2, fmaf(g1.y, x3, ag[t]))));
                ag[t] = fmaf(g2.x, x4, fmaf(g2.y, x5, fmaf(g3.x, x6, fmaf(g3.y, x7, ag[t]))));
                au[t] = fmaf(u0.x, x0, fmaf(u0.y, x1, fmaf(u1.x, x2, fmaf(u1.y, x3, au[t]))));
                au[t] = fmaf(u2.x, x4, fmaf(u2.y, x5, fmaf(u3.x, x6, fmaf(u3.y, x7, au[t]))));
            }
        };
        run_half(wg16.x, wg16.y, wu16.x, wu16.y, k0);
        run_half(wg16.z, wg16.w, wu16.z, wu16.w, k0 + 8);
    }
    const float sg = scg[row], su = scu[row];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float g = warp_sum(ag[t]) * sg;
        const float u = warp_sum(au[t]) * su;
        if (lane == 0) {
            const float silu = g / (1.0f + __expf(-g));
            mid[static_cast<size_t>(t) * N + row] = f_bf16(silu * u);
        }
    }
}

}  // namespace

void launch_quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16, int rows, int cols, uint8_t* dst_fp8,
                                         float* dst_scale, cudaStream_t s) {
    quantize_bf16_to_fp8_rowwise_kernel<<<rows, 256, 0, s>>>(src_bf16, rows, cols, dst_fp8, dst_scale);
}

void launch_fp8_gemv_bf16_out(const uint8_t* W_fp8, const float* W_scale, const uint16_t* X_bf16, uint16_t* Y_bf16,
                              int T, int N, int K, cudaStream_t s, const int32_t* d_rows) {
    const int blocks = (N + 1) / 2;
    switch (T) {
        case 32: case 24: case 16:   // batched passes: the 8-row kernel on T / 8 row groups (the parallelism of that many drafts; the weights from L2)
            fp8_gemv_kernel<8, false, false><<<dim3(blocks, T / 8), 64, 0, s>>>(W_fp8, W_scale, X_bf16, Y_bf16, N, K, d_rows); break;
        case 8: fp8_gemv_kernel<8, false, false><<<blocks, 64, 0, s>>>(W_fp8, W_scale, X_bf16, Y_bf16, N, K); break;
        case 7: fp8_gemv_kernel<7, false, false><<<blocks, 64, 0, s>>>(W_fp8, W_scale, X_bf16, Y_bf16, N, K); break;
        default: fp8_gemv_kernel<1, false, false><<<blocks, 64, 0, s>>>(W_fp8, W_scale, X_bf16, Y_bf16, N, K); break;
    }
}

void launch_fp8_gemv_f32_out(const uint8_t* W_fp8, const float* W_scale, const uint16_t* X_bf16, float* Y_f32,
                             int T, int N, int K, cudaStream_t s, const int32_t* d_rows) {
    const int blocks = (N + 1) / 2;
#define FP8_T(N_) case N_: fp8_gemv_kernel<N_, true, false><<<blocks, 64, 0, s>>>(W_fp8, W_scale, X_bf16, Y_f32, N, K); break;
    switch (T) {
        FP8_T(1) FP8_T(2) FP8_T(3) FP8_T(4) FP8_T(5) FP8_T(6) FP8_T(7) FP8_T(8)
        case 32: case 24: case 16:   // batched passes: the 8-row kernel on T / 8 row groups
            fp8_gemv_kernel<8, true, false><<<dim3(blocks, T / 8), 64, 0, s>>>(W_fp8, W_scale, X_bf16, Y_f32, N, K, d_rows); break;
    }
#undef FP8_T
}

void launch_fp8_gemv_f32_in_out(const uint8_t* W_fp8, const float* W_scale, const float* X_f32, float* Y_f32,
                                int T, int N, int K, cudaStream_t s) {
    const int blocks = (N + 1) / 2;
#define FP8_T(N_) case N_: fp8_gemv_kernel<N_, true, true><<<blocks, 64, 0, s>>>(W_fp8, W_scale, X_f32, Y_f32, N, K); break;
    switch (T) { FP8_T(1) FP8_T(2) FP8_T(3) FP8_T(4) FP8_T(5) FP8_T(6) FP8_T(7) FP8_T(8) }
#undef FP8_T
}

void launch_fp8_qkv_fused(const uint8_t* W_qkv, const float* sc_qkv, const uint16_t* X_bf16,
                          uint16_t* Q_out, uint16_t* K_out, uint16_t* V_out, int K, cudaStream_t s) {
    fp8_qkv_fused_kernel<8><<<2560 / 2, 64, 0, s>>>(W_qkv, sc_qkv, X_bf16, Q_out, K_out, V_out, K);
}

void launch_fp8_qkv_fused_rows(const uint8_t* W_qkv, const float* sc_qkv, const uint16_t* X_bf16, uint16_t* Q_out, uint16_t* K_out,
                               uint16_t* V_out, int K, int T, cudaStream_t s, const int32_t* d_rows) {
    // T = 8 rows a row group (blockIdx.y): the parallelism of T / 8 drafts side by side, the weights read from the card once (L2 for the others)
    fp8_qkv_fused_kernel<8><<<dim3(2560 / 2, std::max(1, T / 8)), 64, 0, s>>>(W_qkv, sc_qkv, X_bf16, Q_out, K_out, V_out, K, d_rows);
}

void launch_fp8_gate_up_silu(const uint8_t* W_gate, const float* sc_gate, const uint8_t* W_up, const float* sc_up,
                             const uint16_t* X_bf16, uint16_t* mid_out, int N, int K, cudaStream_t s) {
    fp8_gate_up_silu_kernel<8><<<(N + 1) / 2, 64, 0, s>>>(W_gate, sc_gate, W_up, sc_up, X_bf16, mid_out, N, K);
}

void launch_fp8_gate_up_silu_rows(const uint8_t* W_gate, const float* sc_gate, const uint8_t* W_up, const float* sc_up,
                                  const uint16_t* X_bf16, uint16_t* mid_out, int N, int K, int T, cudaStream_t s, const int32_t* d_rows) {
    const int blocks = (N + 1) / 2;   // T = 8 rows a row group (blockIdx.y), as the q|k|v GEMV
    fp8_gate_up_silu_kernel<8><<<dim3(blocks, std::max(1, T / 8)), 64, 0, s>>>(W_gate, sc_gate, W_up, sc_up, X_bf16, mid_out, N, K, d_rows);
}

}  // namespace dfg
}  // namespace bfuzed
