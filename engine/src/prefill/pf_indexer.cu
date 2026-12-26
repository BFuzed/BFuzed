// Prefill QSA indexer scoring (Tensor-Core MMA BF16/TF32 + FP32 fallback) and
// L2-batched (<=48 rows/wave at 1M) 2-pass radix top-511 block selector, plus QSA append/pool.
// All KV/indexer accesses go strictly through KvAddrPaged / KvAddrLegacy.
#include "pf_qsa.hpp"
#include "pf_attention.hpp"
#include "pf_mma.cuh"
#include "kv/kv_dtype.cuh"
#include "kv/rope_map.hpp"
#include "per_device.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace bfuzed {
namespace pf {
namespace {
std::atomic<int> g_idx_precision{static_cast<int>(IdxPrecision::Bf16)};

__device__ __forceinline__ float idx_bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float idx_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ uint4 f32x8_to_bf16x8(const float4& a, const float4& b) {
    const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(a.x, a.y));
    const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(a.z, a.w));
    const __nv_bfloat162 p2 = __float22bfloat162_rn(make_float2(b.x, b.y));
    const __nv_bfloat162 p3 = __float22bfloat162_rn(make_float2(b.z, b.w));
    uint4 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p0);
    u.y = *reinterpret_cast<const uint32_t*>(&p1);
    u.z = *reinterpret_cast<const uint32_t*>(&p2);
    u.w = *reinterpret_cast<const uint32_t*>(&p3);
    return u;
}

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma1688_tf32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 128-wide BF16 row swizzle (16 chunks of 8 BF16 = 16 B): zero bank conflicts on stores and ldmatrix.
__device__ __forceinline__ int swz128(int row, int chunk) {
    return row * 128 + ((chunk ^ (row & 7)) << 3);
}

// 32-bit element swizzle for TF32 rows (stride = 64 or 128): zero bank conflicts on float4 stores and MMA loads.
__device__ __forceinline__ int swz_u32(int row, int col, int stride) {
    return row * stride + (((col >> 2) ^ (row & 7)) << 2) + (col & 3);
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. QSA norm + RoPE + KV append + parallel indexer key pooling + indexer Q norm/RoPE
// ---------------------------------------------------------------------------------------------------------------------
template <int KV, class Addr>
__global__ void __launch_bounds__(256) pf_qsa_append_kernel(Addr ad, int kv_layer,
                                                            const float* __restrict__ q_full,
                                                            const float* __restrict__ k_in,
                                                            const float* __restrict__ v_in,
                                                            const uint16_t* __restrict__ q_norm,
                                                            const uint16_t* __restrict__ k_norm,
                                                            const float* __restrict__ cos_tab,
                                                            const float* __restrict__ sin_tab,
                                                            const RopeMap* __restrict__ rope,
                                                            float* __restrict__ q_rot_out,
                                                            int start_pos, float eps) {
    __shared__ float s_buf[256];
    __shared__ float s_red[8];

    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = start_pos + t;
    const int d = threadIdx.x;
    const bool is_q = (b < 16);
    const int h = is_q ? b : (b - 16);

    const float x = is_q ? q_full[static_cast<size_t>(t) * 8192 + h * 512 + d]
                         : k_in[static_cast<size_t>(t) * 512 + h * 256 + d];
    float sq = idx_warp_sum(x * x);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 8) ? s_red[d] : 0.0f;
        tot = idx_warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    const float gamma = 1.0f + idx_bf16_to_f32(is_q ? q_norm[d] : k_norm[d]);
    {
        float nv = x * s_red[0] * gamma;
        if constexpr (KV == KV_PAIR) { if (!is_q) nv = kv_pair_normed_k(ad.v.dtype, nv); }
        else if constexpr (KV >= KV_FP8) { if (!is_q) nv = kv_round_bf16(nv); }
        s_buf[d] = nv;
    }
    __syncthreads();

    float out_v = s_buf[d];
    if (d < 64) {
        float rc, rs;
        rope_cs(cos_tab, sin_tab, rope, pos, d & 31, rc, rs);
        if (d < 32) out_v = s_buf[d] * rc - s_buf[d + 32] * rs;
        else out_v = s_buf[d - 32] * rs + s_buf[d] * rc;
    }

    if (is_q) {
        q_rot_out[static_cast<size_t>(t) * 4096 + h * 256 + d] = out_v;
    } else if constexpr (KV == KV_PAIR) {
        kv_store_pair(ad, kv_layer, pos, h, d, out_v, v_in[static_cast<size_t>(t) * 512 + h * 256 + d]);
    } else {
        kv_store_elem<KV>(reinterpret_cast<uint16_t*>(ad.k_row(kv_layer, pos, h)), 0, d, out_v);
        kv_store_elem<KV>(reinterpret_cast<uint16_t*>(ad.v_row(kv_layer, pos, h)), 0, d,
                          v_in[static_cast<size_t>(t) * 512 + h * 256 + d]);
    }
}

template <class Addr>
__global__ void __launch_bounds__(128) pf_idx_pool_par_kernel(Addr ad, int kv_layer,
                                                              const float* __restrict__ idx_qk,
                                                              const uint16_t* __restrict__ idx_k_norm,
                                                              const float* __restrict__ cos_tab,
                                                              const float* __restrict__ sin_tab,
                                                              const RopeMap* __restrict__ rope,
                                                              const float* __restrict__ idx_k_tail,
                                                              int start_pos, int T, float eps) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    const int d = threadIdx.x;
    const int b = (start_pos >> 2) + blockIdx.x;
    const int p0 = 4 * b;
    if (p0 + 3 > start_pos + T - 1) return;
    float kk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = p0 + j;
        kk[j] = (p >= start_pos) ? idx_qk[static_cast<size_t>(p - start_pos) * 640 + 512 + d]
                                 : idx_k_tail[(p & 3) * 128 + d];
    }
    const float mean_k = 0.25f * (kk[0] + kk[1] + kk[2] + kk[3]);
    float sq = idx_warp_sum(mean_k * mean_k);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? s_red[d] : 0.0f;
        tot = idx_warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_buf[d] = mean_k * s_red[0] * (1.0f + idx_bf16_to_f32(idx_k_norm[d]));
    __syncthreads();
    float out_v = s_buf[d];
    if (d < 64) {
        float rc, rs;
        rope_cs(cos_tab, sin_tab, rope, p0, d & 31, rc, rs);
        if (d < 32) out_v = s_buf[d] * rc - s_buf[d + 32] * rs;
        else out_v = s_buf[d - 32] * rs + s_buf[d] * rc;
    }
    ad.idx_block(kv_layer, b)[d] = out_v;
}

__global__ void __launch_bounds__(128) pf_idx_tail_update_kernel(const float* __restrict__ idx_qk,
                                                                 float* __restrict__ idx_k_tail,
                                                                 int start_pos, int T) {
    const int d = threadIdx.x;
    const int n = T < 4 ? T : 4;
    for (int j = 0; j < n; ++j) {
        const int t = T - n + j;
        idx_k_tail[((start_pos + t) & 3) * 128 + d] = idx_qk[static_cast<size_t>(t) * 640 + 512 + d];
    }
}

__global__ void __launch_bounds__(128) pf_idx_qnorm_kernel(const float* __restrict__ idx_qk,
                                                           const uint16_t* __restrict__ idx_q_norm,
                                                           const float* __restrict__ cos_tab,
                                                           const float* __restrict__ sin_tab,
                                                           const RopeMap* __restrict__ rope,
                                                           float* __restrict__ idx_q_rot_out,
                                                           int start_pos, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = start_pos + t;
    if (pos + 1 <= 2048) return;

    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    const int d = threadIdx.x;
    const float qv = idx_qk[static_cast<size_t>(t) * 640 + h * 128 + d];
    float sq = idx_warp_sum(qv * qv);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? s_red[d] : 0.0f;
        tot = idx_warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_buf[d] = qv * s_red[0] * (1.0f + idx_bf16_to_f32(idx_q_norm[d]));
    __syncthreads();

    float out_v = s_buf[d];
    if (d < 64) {
        float rc, rs;
        rope_cs(cos_tab, sin_tab, rope, pos, d & 31, rc, rs);
        if (d < 32) out_v = s_buf[d] * rc - s_buf[d + 32] * rs;
        else out_v = s_buf[d - 32] * rs + s_buf[d] * rc;
    }
    idx_q_rot_out[static_cast<size_t>(t) * 512 + h * 128 + d] = out_v;
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Tensor-Core MMA Indexer Score Kernels (BF16 m16n8k16, TF32 m16n8k8, FP32 fallback)
//    Tile: BM = 48 tokens x BN = 64 blocks, 6 warps (192 threads = 3x2 warps, each warp 16x32).
//    K_tile [64][128] is loaded ONCE into SMEM and reused across all 4 Q heads (outer loop h = 0..3).
// ---------------------------------------------------------------------------------------------------------------------
template <class Addr>
__global__ void __launch_bounds__(192) pf_idx_score_bf16_kernel(Addr ad, int kv_layer,
                                                                const float* __restrict__ idx_q_rot,
                                                                float* __restrict__ scores,
                                                                int stride, int pos0, int rows, int nb_total) {
    const int b0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 48;
    const int tlast = (t0 + 47 < rows) ? (t0 + 47) : (rows - 1);
    if (b0 >= ((pos0 + tlast) >> 2)) return;

    __shared__ __align__(16) uint16_t s_k[64 * 128];   // 16 KiB
    __shared__ __align__(16) uint16_t s_q[48 * 128];   // 12 KiB
    __shared__ const float* s_kptr[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..2
    const int wn = warp & 1;    // 0..1

    if (tid < 64) {
        s_kptr[tid] = (b0 + tid < nb_total) ? ad.idx_block(kv_layer, b0 + tid) : nullptr;
    }
    __syncthreads();

    // Load K_tile [64][128] FP32 -> BF16 into SMEM once (shared by all 4 Q heads).
    for (int i = tid; i < 64 * 16; i += 192) {
        const int b = i >> 4;
        const int ch = i & 15;
        const float* kp = s_kptr[b];
        uint4 v = make_uint4(0, 0, 0, 0);
        if (kp) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(kp + ch * 8));
            const float4 c = __ldg(reinterpret_cast<const float4*>(kp + ch * 8 + 4));
            v = f32x8_to_bf16x8(a, c);
        }
        *reinterpret_cast<uint4*>(s_k + swz128(b, ch)) = v;
    }

    float total[4][4];
#pragma unroll
    for (int nf = 0; nf < 4; ++nf)
#pragma unroll
        for (int j = 0; j < 4; ++j) total[nf][j] = 0.0f;

    const int arow = wm * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int brow0 = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int brow1 = brow0 + 16;

    for (int h = 0; h < 4; ++h) {
        __syncthreads();
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int i = tid + iter * 192;   // 4 * 192 = 768 = 48 * 16 exact
            const int t = i >> 4;
            const int ch = i & 15;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t0 + t < rows) {
                const float* qp = idx_q_rot + static_cast<size_t>(t0 + t) * 512 + h * 128 + ch * 8;
                const float4 a = __ldg(reinterpret_cast<const float4*>(qp));
                const float4 c = __ldg(reinterpret_cast<const float4*>(qp + 4));
                v = f32x8_to_bf16x8(a, c);
            }
            *reinterpret_cast<uint4*>(s_q + swz128(t, ch)) = v;
        }
        __syncthreads();

        float sc[4][4];
#pragma unroll
        for (int nf = 0; nf < 4; ++nf)
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[nf][j] = 0.0f;

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t qa[4], kb0[4], kb1[4];
            ldsm_x4(smem_addr(s_q + swz128(arow, ks * 2 + (lane >> 4))), qa);
            ldsm_x4(smem_addr(s_k + swz128(brow0, ks * 2 + ((lane >> 3) & 1))), kb0);
            ldsm_x4(smem_addr(s_k + swz128(brow1, ks * 2 + ((lane >> 3) & 1))), kb1);
            mma16816<true>(sc[0], qa, kb0[0], kb0[1]);
            mma16816<true>(sc[1], qa, kb0[2], kb0[3]);
            mma16816<true>(sc[2], qa, kb1[0], kb1[1]);
            mma16816<true>(sc[3], qa, kb1[2], kb1[3]);
        }
#pragma unroll
        for (int nf = 0; nf < 4; ++nf)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (sc[nf][j] > 0.0f) total[nf][j] += sc[nf][j];
    }

    const int r0 = t0 + wm * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_base = b0 + wn * 32 + (lane & 3) * 2;
    if (r0 < rows) {
        const int nbt = (pos0 + r0) >> 2;
        float* dst = scores + static_cast<size_t>(r0) * stride;
#pragma unroll
        for (int nf = 0; nf < 4; ++nf) {
            const int b = c_base + nf * 8;
            if (b + 1 < nbt) {
                *reinterpret_cast<float2*>(dst + b) = make_float2(total[nf][0], total[nf][1]);
            } else if (b < nbt) {
                dst[b] = total[nf][0];
            }
        }
    }
    if (r1 < rows) {
        const int nbt = (pos0 + r1) >> 2;
        float* dst = scores + static_cast<size_t>(r1) * stride;
#pragma unroll
        for (int nf = 0; nf < 4; ++nf) {
            const int b = c_base + nf * 8;
            if (b + 1 < nbt) {
                *reinterpret_cast<float2*>(dst + b) = make_float2(total[nf][2], total[nf][3]);
            } else if (b < nbt) {
                dst[b] = total[nf][2];
            }
        }
    }
}

template <class Addr>
__global__ void __launch_bounds__(192) pf_idx_score_tf32_kernel(Addr ad, int kv_layer,
                                                                const float* __restrict__ idx_q_rot,
                                                                float* __restrict__ scores,
                                                                int stride, int pos0, int rows, int nb_total) {
    const int b0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 48;
    const int tlast = (t0 + 47 < rows) ? (t0 + 47) : (rows - 1);
    if (b0 >= ((pos0 + tlast) >> 2)) return;

    __shared__ __align__(16) uint32_t s_k[64 * 128];   // 32 KiB
    __shared__ __align__(16) uint32_t s_q[48 * 64];    // 12 KiB (half of K=128)
    __shared__ const float* s_kptr[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    if (tid < 64) {
        s_kptr[tid] = (b0 + tid < nb_total) ? ad.idx_block(kv_layer, b0 + tid) : nullptr;
    }
    __syncthreads();

    for (int i = tid; i < 64 * 32; i += 192) {
        const int b = i >> 5;
        const int ch = i & 31;
        const float* kp = s_kptr[b];
        uint4 v = make_uint4(0, 0, 0, 0);
        if (kp) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(kp + ch * 4));
            v = make_uint4(f32_to_tf32(a.x), f32_to_tf32(a.y), f32_to_tf32(a.z), f32_to_tf32(a.w));
        }
        *reinterpret_cast<uint4*>(s_k + swz_u32(b, ch * 4, 128)) = v;
    }

    float total[4][4];
#pragma unroll
    for (int nf = 0; nf < 4; ++nf)
#pragma unroll
        for (int j = 0; j < 4; ++j) total[nf][j] = 0.0f;

    for (int h = 0; h < 4; ++h) {
        float sc[4][4];
#pragma unroll
        for (int nf = 0; nf < 4; ++nf)
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[nf][j] = 0.0f;

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int i = tid + iter * 192;   // 4 * 192 = 768 = 48 * 16 exact
                const int t = i >> 4;
                const int ch = i & 15;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (t0 + t < rows) {
                    const float* qp = idx_q_rot + static_cast<size_t>(t0 + t) * 512 + h * 128 + kh * 64 + ch * 4;
                    const float4 a = __ldg(reinterpret_cast<const float4*>(qp));
                    v = make_uint4(f32_to_tf32(a.x), f32_to_tf32(a.y), f32_to_tf32(a.z), f32_to_tf32(a.w));
                }
                *reinterpret_cast<uint4*>(s_q + swz_u32(t, ch * 4, 64)) = v;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                qa[0] = s_q[swz_u32(wm * 16 + grp, ks * 8 + t4, 64)];
                qa[1] = s_q[swz_u32(wm * 16 + grp + 8, ks * 8 + t4, 64)];
                qa[2] = s_q[swz_u32(wm * 16 + grp, ks * 8 + t4 + 4, 64)];
                qa[3] = s_q[swz_u32(wm * 16 + grp + 8, ks * 8 + t4 + 4, 64)];
#pragma unroll
                for (int nf = 0; nf < 4; ++nf) {
                    const int br = wn * 32 + nf * 8 + grp;
                    const uint32_t b0v = s_k[swz_u32(br, kh * 64 + ks * 8 + t4, 128)];
                    const uint32_t b1v = s_k[swz_u32(br, kh * 64 + ks * 8 + t4 + 4, 128)];
                    mma1688_tf32(sc[nf], qa, b0v, b1v);
                }
            }
        }
#pragma unroll
        for (int nf = 0; nf < 4; ++nf)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (sc[nf][j] > 0.0f) total[nf][j] += sc[nf][j];
    }

    const int r0 = t0 + wm * 16 + grp;
    const int r1 = r0 + 8;
    const int c_base = b0 + wn * 32 + t4 * 2;
    if (r0 < rows) {
        const int nbt = (pos0 + r0) >> 2;
        float* dst = scores + static_cast<size_t>(r0) * stride;
#pragma unroll
        for (int nf = 0; nf < 4; ++nf) {
            const int b = c_base + nf * 8;
            if (b + 1 < nbt) {
                *reinterpret_cast<float2*>(dst + b) = make_float2(total[nf][0], total[nf][1]);
            } else if (b < nbt) {
                dst[b] = total[nf][0];
            }
        }
    }
    if (r1 < rows) {
        const int nbt = (pos0 + r1) >> 2;
        float* dst = scores + static_cast<size_t>(r1) * stride;
#pragma unroll
        for (int nf = 0; nf < 4; ++nf) {
            const int b = c_base + nf * 8;
            if (b + 1 < nbt) {
                *reinterpret_cast<float2*>(dst + b) = make_float2(total[nf][2], total[nf][3]);
            } else if (b < nbt) {
                dst[b] = total[nf][2];
            }
        }
    }
}

// Exact FP32 score kernel, tile 64x64.
template <class Addr>
__global__ void __launch_bounds__(256) pf_idx_score_fp32_kernel(Addr ad, int kv_layer,
                                                                const float* __restrict__ idx_q_rot,
                                                                float* __restrict__ scores,
                                                                int stride, int pos0, int rows, int nb_total) {
    __shared__ float Qs[4][64][33];
    __shared__ float Ks[64][33];
    const int b0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const int tlast = (t0 + 63 < rows ? t0 + 63 : rows - 1);
    if (b0 >= ((pos0 + tlast) >> 2)) return;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    float acc[4][4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n) acc[h][m][n] = 0.0f;
    for (int kt = 0; kt < 4; ++kt) {
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            const int idx = tid + n * 256;
            const int h = idx >> 11, rem = idx & 2047;
            const int t = rem >> 5, d = rem & 31;
            Qs[h][t][d] = (t0 + t < rows) ? idx_q_rot[static_cast<size_t>(t0 + t) * 512 + h * 128 + kt * 32 + d] : 0.0f;
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int idx = tid + n * 256;
            const int b = idx >> 5, d = idx & 31;
            Ks[b][d] = (b0 + b < nb_total) ? ad.idx_block(kv_layer, b0 + b)[kt * 32 + d] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            float kv[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) kv[n] = Ks[tx * 4 + n][d];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float qv[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) qv[m] = Qs[h][ty * 4 + m][d];
#pragma unroll
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int n = 0; n < 4; ++n) acc[h][m][n] = fmaf(qv[m], kv[n], acc[h][m][n]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int t = t0 + ty * 4 + m;
        if (t >= rows) continue;
        const int nbt = (pos0 + t) >> 2;
        float4 o;
        float* op = &o.x;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) if (acc[h][m][n] > 0.0f) total += acc[h][m][n];
            op[n] = total;
        }
        const int b = b0 + tx * 4;
        float* dst = scores + static_cast<size_t>(t) * stride + b;
        if (b + 3 < nbt) *reinterpret_cast<float4*>(dst) = o;
        else {
#pragma unroll
            for (int n = 0; n < 4; ++n) if (b + n < nbt) dst[n] = op[n];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. L2-Batched 2-Pass Radix Exact Top-511 Selector (zero local spills, exact (score desc, block asc) tie-breaking)
// ---------------------------------------------------------------------------------------------------------------------
constexpr int kSelThreads = 512;
constexpr int kSelWarps = kSelThreads / 32;
constexpr uint32_t kCandCap = 4096u;

__device__ __forceinline__ uint32_t sel_excl_scan(uint32_t v, uint32_t* s_warp, uint32_t* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    uint32_t inc = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp[warp] = inc;
    __syncthreads();
    uint32_t base = 0u, tot = 0u;
#pragma unroll
    for (int w = 0; w < kSelWarps; ++w) {
        const uint32_t x = s_warp[w];
        if (w < warp) base += x;
        tot += x;
    }
    *total = tot;
    __syncthreads();
    return base + inc - v;
}

__device__ __forceinline__ void sel_find_desc_bin(const uint32_t* s_hist, int NB, uint32_t need,
                                                  uint32_t* s_warp, int& out_bin, uint32_t& out_rem,
                                                  uint32_t* s_out_bin, uint32_t* s_out_rem) {
    const int tid = threadIdx.x;
    const int span = (NB >= kSelThreads) ? (NB / kSelThreads) : 1;
    const bool active = (tid * span) < NB;
    uint32_t loc = 0u;
    if (active) {
        for (int j = 0; j < span; ++j) loc += s_hist[NB - 1 - tid * span - j];
    }
    uint32_t total = 0u;
    const uint32_t excl = sel_excl_scan(loc, s_warp, &total);
    if (active && excl < need && excl + loc >= need) {
        uint32_t run = excl;
        int chosen = 0;
        for (int j = 0; j < span; ++j) {
            const int bin = NB - 1 - tid * span - j;
            const uint32_t c = s_hist[bin];
            if (run + c >= need) { chosen = bin; break; }
            run += c;
        }
        *s_out_bin = static_cast<uint32_t>(chosen);
        *s_out_rem = need - run;
    }
    __syncthreads();
    out_bin = static_cast<int>(*s_out_bin);
    out_rem = *s_out_rem;
}

// Grid: rows, Block: 512. Reads `scores` in 2 global passes (L2-hot!) for all typical rows, exact fallback if bin > 4096.
__global__ void __launch_bounds__(kSelThreads) pf_idx_select_top511_2pass_kernel(
    int32_t* __restrict__ sel_blocks, int pos0, const float* __restrict__ scores_base, int stride) {
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    if (pos + 1 <= 2048) return;
    const int n_blocks = pos >> 2;
    int32_t* out_sel = sel_blocks + static_cast<size_t>(t) * 512;
    const int tid = threadIdx.x;

    if (n_blocks <= 511) {
        for (int b = tid; b < n_blocks; b += kSelThreads) out_sel[b] = b;
        for (int b = n_blocks + tid; b < 511; b += kSelThreads) out_sel[b] = -1;
        if (tid == 0) out_sel[511] = n_blocks;
        return;
    }

    __shared__ uint32_t s_hist[2048];         // 8 KiB
    __shared__ uint32_t s_cand_key[kCandCap]; // 16 KiB
    __shared__ int32_t s_cand_blk[kCandCap];  // 16 KiB
    __shared__ int32_t s_sel[512];            // 2 KiB
    __shared__ uint32_t s_warp[kSelWarps];
    __shared__ uint32_t s_bin_tmp;
    __shared__ uint32_t s_rem_tmp;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_any_subnorm;

    const float* scores = scores_base + static_cast<size_t>(t) * stride;
    const int n4 = n_blocks >> 2;
    const float4* scores4 = reinterpret_cast<const float4*>(scores);

    // ---- Pass 1: 11-bit MSB histogram (bits 30..20 = full exponent + top 3 mantissa bits) ----
    for (int i = tid; i < 2048; i += kSelThreads) s_hist[i] = 0u;
    if (tid == 0) { s_gt_cnt = 0u; s_cand_cnt = 0u; s_any_subnorm = 0u; }
    __syncthreads();

    uint32_t loc_subnorm = 0u;
    for (int i = tid; i < n4; i += kSelThreads) {
        const float4 v = scores4[i];
        const uint32_t k0 = __float_as_uint(v.x);
        const uint32_t k1 = __float_as_uint(v.y);
        const uint32_t k2 = __float_as_uint(v.z);
        const uint32_t k3 = __float_as_uint(v.w);
        const uint32_t b0 = (k0 >> 20) & 2047u;
        const uint32_t b1 = (k1 >> 20) & 2047u;
        const uint32_t b2 = (k2 >> 20) & 2047u;
        const uint32_t b3 = (k3 >> 20) & 2047u;
        atomicAdd(&s_hist[b0], 1u);
        atomicAdd(&s_hist[b1], 1u);
        atomicAdd(&s_hist[b2], 1u);
        atomicAdd(&s_hist[b3], 1u);
        loc_subnorm |= ((b0 == 0u && k0 != 0u) | (b1 == 0u && k1 != 0u) | (b2 == 0u && k2 != 0u) | (b3 == 0u && k3 != 0u));
    }
    const int tail_b = (n4 << 2) + tid;
    if (tail_b < n_blocks) {
        const uint32_t k = __float_as_uint(scores[tail_b]);
        const uint32_t b = (k >> 20) & 2047u;
        atomicAdd(&s_hist[b], 1u);
        if (b == 0u && k != 0u) loc_subnorm = 1u;
    }
    if (loc_subnorm) s_any_subnorm = 1u;
    __syncthreads();

    int thr_hi_i = 0;
    uint32_t eq_need_hi = 511u;
    sel_find_desc_bin(s_hist, 2048, 511u, s_warp, thr_hi_i, eq_need_hi, &s_bin_tmp, &s_rem_tmp);
    const uint32_t thr_hi = static_cast<uint32_t>(thr_hi_i);
    const uint32_t cnt_eq_hi = s_hist[thr_hi];

    // ---- Fast Path A: All-zero tie at bin 0 (still only 2 global passes!) ----
    if (thr_hi == 0u && s_any_subnorm == 0u) {
        const int chunk = (n_blocks + kSelThreads - 1) / kSelThreads;
        const int b_beg = tid * chunk;
        const int b_end = (b_beg + chunk < n_blocks) ? (b_beg + chunk) : n_blocks;
        uint32_t my_gt = 0u, my_eq = 0u;
        for (int b = b_beg; b < b_end; ++b) {
            const uint32_t k = __float_as_uint(scores[b]);
            my_gt += (k > 0u);
            my_eq += (k == 0u);
        }
        uint32_t tot = 0u;
        const uint32_t eq_off = sel_excl_scan(my_eq, s_warp, &tot);
        const uint32_t take = (eq_off >= eq_need_hi) ? 0u : ((eq_need_hi - eq_off < my_eq) ? (eq_need_hi - eq_off) : my_eq);
        uint32_t out = sel_excl_scan(my_gt + take, s_warp, &tot);
        uint32_t left = take;
        for (int b = b_beg; b < b_end; ++b) {
            const uint32_t k = __float_as_uint(scores[b]);
            if (k > 0u) {
                out_sel[out++] = b;
            } else if (left > 0u) {
                out_sel[out++] = b;
                --left;
            }
        }
        if (tid == 0) out_sel[511] = n_blocks;
        return;
    }

    // ---- Fast Path B: Common case (cnt_eq_hi <= 4096) — 2nd global pass + SMEM refinement ----
    if (cnt_eq_hi <= kCandCap) {
        for (int i = tid; i < n4; i += kSelThreads) {
            const float4 v = scores4[i];
            const uint32_t ks[4] = {__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)};
            const int bbase = i << 2;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t hi = (ks[c] >> 20) & 2047u;
                if (hi > thr_hi) {
                    const uint32_t idx = atomicAdd(&s_gt_cnt, 1u);
                    if (idx < 511u) s_sel[idx] = bbase + c;
                } else if (hi == thr_hi) {
                    const uint32_t idx = atomicAdd(&s_cand_cnt, 1u);
                    if (idx < kCandCap) {
                        s_cand_key[idx] = ks[c];
                        s_cand_blk[idx] = bbase + c;
                    }
                }
            }
        }
        if (tail_b < n_blocks) {
            const uint32_t k = __float_as_uint(scores[tail_b]);
            const uint32_t hi = (k >> 20) & 2047u;
            if (hi > thr_hi) {
                const uint32_t idx = atomicAdd(&s_gt_cnt, 1u);
                if (idx < 511u) s_sel[idx] = tail_b;
            } else if (hi == thr_hi) {
                const uint32_t idx = atomicAdd(&s_cand_cnt, 1u);
                if (idx < kCandCap) {
                    s_cand_key[idx] = k;
                    s_cand_blk[idx] = tail_b;
                }
            }
        }
        __syncthreads();

        const uint32_t cand_n = s_cand_cnt;
        uint32_t prefix = thr_hi;
        uint32_t need = eq_need_hi;

        // SMEM radix pass 2a (bits 19..10) and pass 2b (bits 9..0) — zero global traffic.
        for (int p = 0; p < 2; ++p) {
            for (int i = tid; i < 1024; i += kSelThreads) s_hist[i] = 0u;
            __syncthreads();
            const int sh = (p == 0) ? 10 : 0;
            const int hi_sh = sh + 10;
            for (uint32_t i = tid; i < cand_n; i += kSelThreads) {
                const uint32_t k = s_cand_key[i];
                if (p == 0 || (k >> hi_sh) == prefix) atomicAdd(&s_hist[(k >> sh) & 1023u], 1u);
            }
            __syncthreads();
            int chosen = 0;
            uint32_t rem = need;
            sel_find_desc_bin(s_hist, 1024, need, s_warp, chosen, rem, &s_bin_tmp, &s_rem_tmp);
            prefix = (prefix << 10) | static_cast<uint32_t>(chosen);
            need = rem;
        }
        const uint32_t thr = prefix;
        const uint32_t eq_need = need;

        // Collect strictly greater candidates into s_sel, count tied candidates per thread.
        uint32_t my_eq = 0u;
        uint8_t eq_mask = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t i = static_cast<uint32_t>(tid + j * kSelThreads);
            if (i < cand_n) {
                const uint32_t k = s_cand_key[i];
                if (k > thr) {
                    const uint32_t idx = atomicAdd(&s_gt_cnt, 1u);
                    if (idx < 511u) s_sel[idx] = s_cand_blk[i];
                } else if (k == thr) {
                    eq_mask |= static_cast<uint8_t>(1u << j);
                    ++my_eq;
                }
            }
        }
        uint32_t tot_eq = 0u;
        const uint32_t eq_off = sel_excl_scan(my_eq, s_warp, &tot_eq);
        const uint32_t gt_final = s_gt_cnt;

        if (tot_eq <= eq_need) {
            uint32_t dst = gt_final + eq_off;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (eq_mask & (1u << j)) {
                    const uint32_t i = static_cast<uint32_t>(tid + j * kSelThreads);
                    if (dst < 511u) s_sel[dst++] = s_cand_blk[i];
                }
            }
            __syncthreads();
        } else {
            // Exact ascending block-id tie break among tied candidates: compact into s_cand_key and bitonic sort.
            uint32_t pos_w = eq_off;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (eq_mask & (1u << j)) {
                    const uint32_t i = static_cast<uint32_t>(tid + j * kSelThreads);
                    s_cand_key[pos_w++] = static_cast<uint32_t>(s_cand_blk[i]);
                }
            }
            uint32_t P = 1u;
            while (P < tot_eq) P <<= 1;
            for (uint32_t i = tot_eq + tid; i < P; i += kSelThreads) s_cand_key[i] = 0x7FFFFFFFu;
            __syncthreads();
            for (uint32_t k = 2u; k <= P; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    for (uint32_t i = tid; i < P; i += kSelThreads) {
                        const uint32_t ixj = i ^ j;
                        if (ixj > i) {
                            const bool up = ((i & k) == 0u);
                            const uint32_t vi = s_cand_key[i];
                            const uint32_t vj = s_cand_key[ixj];
                            if ((vi > vj) == up) {
                                s_cand_key[i] = vj;
                                s_cand_key[ixj] = vi;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            for (uint32_t i = tid; i < eq_need; i += kSelThreads) {
                if (gt_final + i < 511u) s_sel[gt_final + i] = static_cast<int32_t>(s_cand_key[i]);
            }
            __syncthreads();
        }

        if (tid == 0) s_sel[511] = 0x7FFFFFFF;
        __syncthreads();

        // Bitonic sort s_sel[0..511] ascending by block id (512 threads = 1 element/thread).
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool up = ((tid & k) == 0);
                    const int32_t vi = s_sel[tid];
                    const int32_t vj = s_sel[ixj];
                    if ((vi > vj) == up) {
                        s_sel[tid] = vj;
                        s_sel[ixj] = vi;
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) s_sel[511] = n_blocks;
        __syncthreads();
        out_sel[tid] = s_sel[tid];
        return;
    }

    // ---- Rare Fallback C: >4096 non-zero blocks landed in thr_hi — exact 2 extra radix passes + ordered collect ----
    uint32_t prefix = thr_hi;
    uint32_t need = eq_need_hi;
    for (int p = 0; p < 2; ++p) {
        for (int i = tid; i < 1024; i += kSelThreads) s_hist[i] = 0u;
        __syncthreads();
        const int sh = (p == 0) ? 10 : 0;
        const int hi_sh = sh + 10;
        for (int b = tid; b < n_blocks; b += kSelThreads) {
            const uint32_t k = __float_as_uint(scores[b]);
            if ((k >> hi_sh) == prefix) atomicAdd(&s_hist[(k >> sh) & 1023u], 1u);
        }
        __syncthreads();
        int chosen = 0;
        uint32_t rem = need;
        sel_find_desc_bin(s_hist, 1024, need, s_warp, chosen, rem, &s_bin_tmp, &s_rem_tmp);
        prefix = (prefix << 10) | static_cast<uint32_t>(chosen);
        need = rem;
    }
    const uint32_t thr = prefix;
    const uint32_t eq_need = need;
    const int chunk = (n_blocks + kSelThreads - 1) / kSelThreads;
    const int b_beg = tid * chunk;
    const int b_end = (b_beg + chunk < n_blocks) ? (b_beg + chunk) : n_blocks;
    uint32_t my_gt = 0u, my_eq = 0u;
    for (int b = b_beg; b < b_end; ++b) {
        const uint32_t k = __float_as_uint(scores[b]);
        my_gt += (k > thr);
        my_eq += (k == thr);
    }
    uint32_t tot = 0u;
    const uint32_t eq_off = sel_excl_scan(my_eq, s_warp, &tot);
    const uint32_t take = (eq_off >= eq_need) ? 0u : ((eq_need - eq_off < my_eq) ? (eq_need - eq_off) : my_eq);
    uint32_t out = sel_excl_scan(my_gt + take, s_warp, &tot);
    uint32_t left = take;
    for (int b = b_beg; b < b_end; ++b) {
        const uint32_t k = __float_as_uint(scores[b]);
        if (k > thr) {
            out_sel[out++] = b;
        } else if (k == thr && left > 0u) {
            out_sel[out++] = b;
            --left;
        }
    }
    if (tid == 0) out_sel[511] = n_blocks;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host Launch Helpers
// ---------------------------------------------------------------------------------------------------------------------
size_t cached_l2_wave_bytes() {
    static PerDevice<size_t> bytes;
    return bytes.get([](int dev) -> size_t {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0) {
            // Keep score wave inside half of L2, capped at 48 MiB (<=48 rows/wave at 1M!).
            return std::min<size_t>(48ull << 20, static_cast<size_t>(l2) / 2);
        }
        return 48ull << 20;
    });
}

template <class Addr>
void launch_append_pool_impl(const Addr& ad, int layer, const QsaChunk& c, float eps, cudaStream_t stream) {
    const dim3 ga(18, static_cast<unsigned>(c.T));
#define L3_PF_APPEND(KVT) pf_qsa_append_kernel<KVT, Addr><<<ga, 256, 0, stream>>>( \
        ad, layer, c.q_full, c.k_in, c.v_in, c.q_norm, c.k_norm, c.cos_tab, c.sin_tab, c.rope, c.q_rot, c.start_pos, eps)
    if (kv_is_pair(ad.v.dtype))
        pf_qsa_append_kernel<KV_PAIR, KvAddrPair><<<ga, 256, 0, stream>>>(KvAddrPair{ad.v}, layer, c.q_full, c.k_in, c.v_in, c.q_norm, c.k_norm, c.cos_tab, c.sin_tab, c.rope, c.q_rot, c.start_pos, eps);
    else switch (ad.v.dtype) {
        case KV_BF16: L3_PF_APPEND(KV_BF16); break;
        case KV_FP16: L3_PF_APPEND(KV_FP16); break;
        case KV_FP8:  L3_PF_APPEND(KV_FP8);  break;
        default:      L3_PF_APPEND(KV_NVFP4); break;
    }
#undef L3_PF_APPEND

    const int nblk = ((c.start_pos + c.T - 1) >> 2) - (c.start_pos >> 2) + 1;
    pf_idx_pool_par_kernel<Addr><<<nblk, 128, 0, stream>>>(
        ad, layer, c.idx_qk, c.idx_k_norm, c.cos_tab, c.sin_tab, c.rope, c.idx_tail, c.start_pos, c.T, eps);
    pf_idx_tail_update_kernel<<<1, 128, 0, stream>>>(c.idx_qk, c.idx_tail, c.start_pos, c.T);

    if (c.start_pos + c.T > 2048 && c.sel != nullptr) {
        const dim3 gq(4, static_cast<unsigned>(c.T));
        pf_idx_qnorm_kernel<<<gq, 128, 0, stream>>>(
            c.idx_qk, c.idx_q_norm, c.cos_tab, c.sin_tab, c.rope, c.idx_q_rot, c.start_pos, eps);
    }
}

template <class Addr>
void launch_score_select_impl(const Addr& ad, int layer,
                              const float* idx_q_rot, int32_t* sel_blocks,
                              float* scores_ws, size_t scores_floats,
                              int start_pos, int T, cudaStream_t stream,
                              IdxPrecision prec) {
    if (start_pos + T <= 2048 || sel_blocks == nullptr) return;
    const int t_first = (start_pos >= 2048) ? 0 : (2048 - start_pos);
    const int nb_total = (start_pos + T) >> 2;
    const int stride = (nb_total + 3) & ~3;

    // L2-batched wave sizing: keep scores_ws working set <= min(48 MiB, L2/2) -> <=48 rows/wave at 1M!
    const int ws_rows = static_cast<int>(scores_floats / static_cast<size_t>(stride));
    const int l2_rows = static_cast<int>(cached_l2_wave_bytes() / (static_cast<size_t>(stride) * sizeof(float)));
    const int bm = (prec == IdxPrecision::Fp32) ? 64 : 48;
    int rows_per = std::min(ws_rows, std::max(bm, l2_rows));
    if (rows_per >= bm) rows_per = (rows_per / bm) * bm;
    if (rows_per < 1) rows_per = 1;

    for (int t0 = t_first; t0 < T; t0 += rows_per) {
        const int rows = (T - t0 < rows_per) ? (T - t0) : rows_per;
        const int nb_last = (start_pos + t0 + rows - 1) >> 2;
        if (nb_last > 511) {
            if (prec == IdxPrecision::Bf16) {
                const dim3 gs(static_cast<unsigned>((nb_last + 63) / 64), static_cast<unsigned>((rows + 47) / 48));
                pf_idx_score_bf16_kernel<Addr><<<gs, 192, 0, stream>>>(
                    ad, layer, idx_q_rot + static_cast<size_t>(t0) * 512, scores_ws, stride, start_pos + t0, rows, nb_total);
            } else if (prec == IdxPrecision::Tf32) {
                const dim3 gs(static_cast<unsigned>((nb_last + 63) / 64), static_cast<unsigned>((rows + 47) / 48));
                pf_idx_score_tf32_kernel<Addr><<<gs, 192, 0, stream>>>(
                    ad, layer, idx_q_rot + static_cast<size_t>(t0) * 512, scores_ws, stride, start_pos + t0, rows, nb_total);
            } else {
                const dim3 gs(static_cast<unsigned>((nb_last + 63) / 64), static_cast<unsigned>((rows + 63) / 64));
                pf_idx_score_fp32_kernel<Addr><<<gs, 256, 0, stream>>>(
                    ad, layer, idx_q_rot + static_cast<size_t>(t0) * 512, scores_ws, stride, start_pos + t0, rows, nb_total);
            }
        }
        pf_idx_select_top511_2pass_kernel<<<static_cast<unsigned>(rows), kSelThreads, 0, stream>>>(
            sel_blocks + static_cast<size_t>(t0) * 512, start_pos + t0, scores_ws, stride);
    }
}

}  // namespace

IdxPrecision pf_indexer_precision() {
    return static_cast<IdxPrecision>(g_idx_precision.load(std::memory_order_relaxed));
}

void pf_qsa_append_pool(const KvView& kv, bool paged, int layer, const QsaChunk& c, float eps, cudaStream_t stream) {
    if (paged) {
        KvAddrPaged ad;
        ad.v = kv;
        launch_append_pool_impl(ad, layer, c, eps, stream);
    } else {
        KvAddrLegacy ad;
        ad.v = kv;
        launch_append_pool_impl(ad, layer, c, eps, stream);
    }
}

void pf_indexer_score_select(const KvView& kv, bool paged, int layer,
                             const float* idx_q_rot, int32_t* sel_blocks,
                             float* scores_ws, size_t scores_floats,
                             int start_pos, int T, cudaStream_t stream,
                             IdxPrecision prec) {
    if (paged) {
        KvAddrPaged ad;
        ad.v = kv;
        launch_score_select_impl(ad, layer, idx_q_rot, sel_blocks, scores_ws, scores_floats, start_pos, T, stream, prec);
    } else {
        KvAddrLegacy ad;
        ad.v = kv;
        launch_score_select_impl(ad, layer, idx_q_rot, sel_blocks, scores_ws, scores_floats, start_pos, T, stream, prec);
    }
}

void launch_qsa_prefill_tc(const KvView& kv, bool paged, int layer, const QsaChunk& c, float eps, cudaStream_t stream) {
    pf_qsa_append_pool(kv, paged, layer, c, eps, stream);
    const int32_t* sel_ptr = nullptr;
    if (c.start_pos + c.T > 2048 && c.sel != nullptr) {
        pf_indexer_score_select(kv, paged, layer, c.idx_q_rot, c.sel, c.scores, c.scores_floats,
                                c.start_pos, c.T, stream, pf_indexer_precision());
        sel_ptr = c.sel;
    }
    AttnArgs aa;
    if (attn_union_words(c.start_pos, c.T) > c.scores_floats) {
        std::fprintf(stderr, "[prefill] attention union scratch too small (%zu < %zu words)\n",
                     c.scores_floats, attn_union_words(c.start_pos, c.T));
        std::abort();
    }
    aa.union_ws = reinterpret_cast<uint32_t*>(c.scores);
    aa.q_rot = c.q_rot;
    aa.q_full = c.q_full;
    aa.sel = sel_ptr;
    aa.out_bf16 = c.out_bf16;
    aa.k_words = c.k_words;
    aa.v_words = c.v_words;
    aa.words_tokens = c.words_tokens;
    aa.start_pos = c.start_pos;
    aa.T = c.T;
    launch_attention(kv, paged, layer, aa, stream);
}

}  // namespace pf
}  // namespace bfuzed
