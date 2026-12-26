// Kernels of the prefill layer loop. See pf_blocks.hpp.
#include "pf_blocks.hpp"
#include "pf_mma.cuh"

namespace bfuzed {
namespace pf {
namespace {
__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t to_bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// ---------------- residual write + RMS norm: one block per token, thread owns d = tid*8 .. +7 of all 4 streams ----------------
template <int KIND, bool NORM>
__global__ void __launch_bounds__(256) hc_write_norm_kernel(float* __restrict__ R, PendingWrite p,
                                                            const uint16_t* __restrict__ w_norm, float* __restrict__ inv_rms,
                                                            uint16_t* __restrict__ xn_bf16, float eps) {
    __shared__ float s_red[8][4];
    __shared__ float s_inv[4];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    float bo[8];
    float gain[4];
    if constexpr (KIND != PendingWrite::None) {
#pragma unroll
        for (int c = 0; c < 4; ++c) gain[c] = 2.0f * sigm(p.inject[static_cast<size_t>(t) * 4 + c] * 0.25f);
    }
    if constexpr (KIND == PendingWrite::Block) {
        const float4* b = reinterpret_cast<const float4*>(p.block_out + static_cast<size_t>(t) * 2048 + d0);
        const float4 x = b[0], y = b[1];
        bo[0] = x.x; bo[1] = x.y; bo[2] = x.z; bo[3] = x.w; bo[4] = y.x; bo[5] = y.y; bo[6] = y.z; bo[7] = y.w;
    } else if constexpr (KIND == PendingWrite::Moe) {
#pragma unroll
        for (int i = 0; i < 8; ++i) bo[i] = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int row = p.slot_of[static_cast<size_t>(t) * 8 + k];
            const float w = p.top_w[static_cast<size_t>(t) * 8 + k];
            const float4* q = reinterpret_cast<const float4*>(p.parts + static_cast<size_t>(row) * 2048 + d0);
            const float4 x = q[0], y = q[1];
            bo[0] = fmaf(w, x.x, bo[0]); bo[1] = fmaf(w, x.y, bo[1]); bo[2] = fmaf(w, x.z, bo[2]); bo[3] = fmaf(w, x.w, bo[3]);
            bo[4] = fmaf(w, y.x, bo[4]); bo[5] = fmaf(w, y.y, bo[5]); bo[6] = fmaf(w, y.z, bo[6]); bo[7] = fmaf(w, y.w, bo[7]);
        }
        const float sg = sigm(p.sh_router[t]);
        const float4* q = reinterpret_cast<const float4*>(p.sh_out + static_cast<size_t>(t) * 2048 + d0);
        const float4 x = q[0], y = q[1];
        bo[0] += x.x * sg; bo[1] += x.y * sg; bo[2] += x.z * sg; bo[3] += x.w * sg;
        bo[4] += y.x * sg; bo[5] += y.y * sg; bo[6] += y.z * sg; bo[7] += y.w * sg;
    }
    float v[4][8];
    float* rt = R + static_cast<size_t>(t) * 8192;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float4* r = reinterpret_cast<float4*>(rt + c * 2048 + d0);
        float4 x = r[0], y = r[1];
        if constexpr (KIND != PendingWrite::None) {
            const float g = gain[c];
            x.x += bo[0] * g; x.y += bo[1] * g; x.z += bo[2] * g; x.w += bo[3] * g;
            y.x += bo[4] * g; y.y += bo[5] * g; y.z += bo[6] * g; y.w += bo[7] * g;
            r[0] = x;
            r[1] = y;
        }
        v[c][0] = x.x; v[c][1] = x.y; v[c][2] = x.z; v[c][3] = x.w;
        v[c][4] = y.x; v[c][5] = y.y; v[c][6] = y.z; v[c][7] = y.w;
    }
    if constexpr (NORM) {
        const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sq = fmaf(v[c][i], v[c][i], sq);
            sq = wsum(sq);
            if (lane == 0) s_red[warp][c] = sq;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[w][tid];
            const float iv = rsqrtf(tot / 2048.0f + eps);
            s_inv[tid] = iv;
            inv_rms[static_cast<size_t>(t) * 4 + tid] = iv;
        }
        __syncthreads();
        uint16_t* xn = xn_bf16 + static_cast<size_t>(t) * 8192;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float iv = s_inv[c];
            const uint4 wu = *reinterpret_cast<const uint4*>(w_norm + c * 2048 + d0);
            const uint32_t ww[4] = {wu.x, wu.y, wu.z, wu.w};
            uint4 out;
            uint32_t* o = &out.x;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = v[c][2 * i] * iv * (1.0f + bf(static_cast<uint16_t>(ww[i] & 0xFFFFu)));
                const float b = v[c][2 * i + 1] * iv * (1.0f + bf(static_cast<uint16_t>(ww[i] >> 16)));
                o[i] = pack16(to_bf(a), to_bf(b));
            }
            *reinterpret_cast<uint4*>(xn + c * 2048 + d0) = out;
        }
    }
}

__global__ void __launch_bounds__(256) hc_lo_kernel(const float* __restrict__ out, int stride, uint16_t* __restrict__ lo,
                                                    float* __restrict__ inject) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float v = out[static_cast<size_t>(t) * stride + i] * 0.25f;
    lo[static_cast<size_t>(t) * 256 + i] = to_bf(v / (1.0f + __expf(-v)));
    if (inject && i < 4) inject[static_cast<size_t>(t) * 4 + i] = out[static_cast<size_t>(t) * stride + 256 + i];
}

// ---------------- up GEMM + gated stream mean ----------------
// A = lo_bf16 [rows][256], B = W_up [8192][256]. One CTA: 128 token rows x (32 output columns x 4 streams) x K = 256.
// 8 warps = 2 along M (64 rows each) x 4 along N; warp wn owns output columns n0 + wn*8 .. +7, n-fragment f = stream f.
constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kK = 256, kThreads = 256;
__device__ __forceinline__ int swz32(int row, int chunk) { return row * 32 + ((chunk ^ ((row >> 1) & 3)) << 3); }

__global__ void __launch_bounds__(kThreads) hc_up_gate_kernel(const uint16_t* __restrict__ lo, const uint16_t* __restrict__ w_up,
                                                              const float* __restrict__ R, const float* __restrict__ inv_rms,
                                                              const uint16_t* __restrict__ w_norm,
                                                              uint16_t* __restrict__ mixed_bf16, float* __restrict__ mixed_f32,
                                                              int T) {
    __shared__ __align__(128) uint16_t sA[kStages][kBM * kBK];
    __shared__ __align__(128) uint16_t sB[kStages][kBN * kBK];
    constexpr int WM = kBM / 2, MF = WM / 16;
    const int n0 = blockIdx.x * 32;
    const int row0 = blockIdx.y * kBM;
    const int rows = (T - row0 < kBM) ? (T - row0) : kBM;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;

    auto load_stage = [&](int stage, int kt) {
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < (kBM * 4) / kThreads; ++i) {
            const int c = tid + i * kThreads;
            const int r = c >> 2, ch = c & 3;
            const bool ok = r < rows;
            cp_async16(smem_addr(&sA[stage][swz32(r, ch)]), lo + static_cast<size_t>(row0 + (ok ? r : 0)) * kK + k0 + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < (kBN * 4) / kThreads; ++i) {
            const int c = tid + i * kThreads;
            const int r = c >> 2, ch = c & 3;
            // smem row r = wn*32 + f*8 + q  <->  weight row f*2048 + n0 + wn*8 + q
            const int wrow = ((r >> 3) & 3) * 2048 + n0 + (r >> 5) * 8 + (r & 7);
            cp_async16(smem_addr(&sB[stage][swz32(r, ch)]), w_up + static_cast<size_t>(wrow) * kK + k0 + ch * 8, true);
        }
    };

    float acc[MF][4][4];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    constexpr int KT = kK / kBK;
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) { load_stage(s, s); cp_async_commit(); }
    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<kStages - 2>();
        __syncthreads();
        const int nk = kt + kStages - 1;
        if (nk < KT) load_stage(nk % kStages, nk);
        cp_async_commit();
        const uint16_t* a_s = sA[kt % kStages];
        const uint16_t* b_s = sB[kt % kStages];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t bfr[4][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = wn * 32 + j * 16 + (lane & 7) + (lane >> 4) * 8;
                uint32_t r[4];
                ldsm_x4(smem_addr(b_s + swz32(row, kk * 2 + ((lane >> 3) & 1))), r);
                bfr[2 * j][0] = r[0]; bfr[2 * j][1] = r[1]; bfr[2 * j + 1][0] = r[2]; bfr[2 * j + 1][1] = r[3];
            }
#pragma unroll
            for (int i = 0; i < MF; ++i) {
                const int row = wm * WM + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                uint32_t a[4];
                ldsm_x4(smem_addr(a_s + swz32(row, kk * 2 + (lane >> 4))), a);
#pragma unroll
                for (int j = 0; j < 4; ++j) mma16816<true>(acc[i][j], a, bfr[j][0], bfr[j][1]);
            }
        }
    }
    cp_async_wait<0>();

    const int g = lane >> 2, t4 = lane & 3;
    const int d = n0 + wn * 8 + t4 * 2;   // two output columns d, d+1
    float wv0[4], wv1[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        wv0[f] = 1.0f + bf(w_norm[f * 2048 + d]);
        wv1[f] = 1.0f + bf(w_norm[f * 2048 + d + 1]);
    }
#pragma unroll
    for (int i = 0; i < MF; ++i) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int r = wm * WM + i * 16 + g + hh * 8;
            if (r >= rows) continue;
            const size_t t = static_cast<size_t>(row0 + r);
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const float2 rv = *reinterpret_cast<const float2*>(R + t * 8192 + f * 2048 + d);
                const float iv = inv_rms[t * 4 + f];
                m0 += (rv.x * iv * wv0[f]) * sigm(acc[i][f][hh * 2]);
                m1 += (rv.y * iv * wv1[f]) * sigm(acc[i][f][hh * 2 + 1]);
            }
            m0 *= 0.25f;
            m1 *= 0.25f;
            *reinterpret_cast<uint32_t*>(mixed_bf16 + t * 2048 + d) = pack16(to_bf(m0), to_bf(m1));
            if (mixed_f32) *reinterpret_cast<float2*>(mixed_f32 + t * 2048 + d) = make_float2(m0, m1);
        }
    }
}

// ---------------- GDN input: conv + SiLU + L2 norm, one warp per (token, 128-wide block) ----------------
__global__ void __launch_bounds__(256) gdn_prep_kernel(const float* __restrict__ proj, int stride,
                                                       const float* __restrict__ st, const uint16_t* __restrict__ kw,
                                                       float* __restrict__ act, float eps) {
    const int t = blockIdx.y;
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = b * 128 + lane + 32 * i;
        float h[3];   // x[t-3], x[t-2], x[t-1]
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int tt = t - 3 + j;
            h[j] = tt >= 0 ? proj[static_cast<size_t>(tt) * stride + c] : st[(3 + tt) * 8192 + c];
        }
        const float x = proj[static_cast<size_t>(t) * stride + c];
        const uint16_t* w = kw + static_cast<size_t>(c) * 4;
        const float y = h[0] * bf(w[0]) + h[1] * bf(w[1]) + h[2] * bf(w[2]) + x * bf(w[3]);
        v[i] = y / (1.0f + __expf(-y));
    }
    if (b < 32) {   // q and k heads are L2 normalized; q also carries 1/sqrt(128)
        const float sq = wsum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
        const float s = rsqrtf(sq + eps) * (b < 16 ? 0.0883883476f : 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= s;
    }
    float* o = act + static_cast<size_t>(t) * 8192 + b * 128 + lane;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[32 * i] = v[i];
}

__global__ void gdn_conv_state_kernel(const float* __restrict__ proj, int stride, float* __restrict__ st, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float nv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int tt = T - 3 + j;
        nv[j] = tt >= 0 ? proj[static_cast<size_t>(tt) * stride + c] : st[(3 + tt) * 8192 + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) st[j * 8192 + c] = nv[j];
}

__global__ void gdn_gate_beta_stride_kernel(const float* __restrict__ proj, int stride, int a_off,
                                            const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
                                            float* __restrict__ gate, float* __restrict__ beta, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int t = idx / 32, h = idx % 32;
    const float x = proj[static_cast<size_t>(t) * stride + a_off + h] + bf(dt_bias[h]);
    const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
    gate[idx] = -__expf(bf(A_log[h])) * sp;
    beta[idx] = sigm(proj[static_cast<size_t>(t) * stride + a_off + 32 + h]);
}

__global__ void __launch_bounds__(128) gdn_out_stride_kernel(const float* __restrict__ o, const float* __restrict__ proj,
                                                             int stride, int z_off, const uint16_t* __restrict__ ssm_norm,
                                                             uint16_t* __restrict__ y, float eps) {
    __shared__ float s_red[4];
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const size_t idx = static_cast<size_t>(t) * 4096 + h * 128 + j;
    const float ov = o[idx];
    const float sq = wsum(ov * ov);
    if ((j & 31) == 0) s_red[j >> 5] = sq;
    __syncthreads();
    if (j < 32) {
        const float tot = wsum((j < 4) ? s_red[j] : 0.0f);
        if (j == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    const float z = proj[static_cast<size_t>(t) * stride + z_off + h * 128 + j];
    y[idx] = to_bf((ov * s_red[0]) * bf(ssm_norm[j]) * sigm(z));
}

}  // namespace

void launch_hc_write_norm(float* R, const PendingWrite& p, const uint16_t* w_norm, float* inv_rms, uint16_t* xn_bf16, int T,
                          float eps, cudaStream_t s) {
    const bool norm = w_norm != nullptr;
    if (p.kind == PendingWrite::None && !norm) return;
#define PF_HC_CASE(K)                                                                                         \
    if (norm) hc_write_norm_kernel<K, true><<<T, 256, 0, s>>>(R, p, w_norm, inv_rms, xn_bf16, eps);            \
    else hc_write_norm_kernel<K, false><<<T, 256, 0, s>>>(R, p, w_norm, inv_rms, xn_bf16, eps);
    switch (p.kind) {
        case PendingWrite::None: PF_HC_CASE(PendingWrite::None) break;
        case PendingWrite::Block: PF_HC_CASE(PendingWrite::Block) break;
        default: PF_HC_CASE(PendingWrite::Moe) break;
    }
#undef PF_HC_CASE
}

void launch_hc_lo(const float* out, int stride, uint16_t* lo_bf16, float* inject, int T, cudaStream_t s) {
    hc_lo_kernel<<<T, 256, 0, s>>>(out, stride, lo_bf16, inject);
}

void launch_hc_up_gate(const uint16_t* lo_bf16, const uint16_t* w_up, const float* R, const float* inv_rms,
                       const uint16_t* w_norm, uint16_t* mixed_bf16, float* mixed_f32, int T, cudaStream_t s) {
    const dim3 grid(2048 / 32, static_cast<unsigned>((T + kBM - 1) / kBM));
    hc_up_gate_kernel<<<grid, kThreads, 0, s>>>(lo_bf16, w_up, R, inv_rms, w_norm, mixed_bf16, mixed_f32, T);
}

void launch_gdn_prep(const float* proj, int stride, const float* conv_state, const uint16_t* conv_w, float* qkv_act, int T,
                     float eps, cudaStream_t s) {
    gdn_prep_kernel<<<dim3(8, static_cast<unsigned>(T)), 256, 0, s>>>(proj, stride, conv_state, conv_w, qkv_act, eps);
}

void launch_gdn_conv_state(const float* proj, int stride, float* conv_state, int T, cudaStream_t s) {
    gdn_conv_state_kernel<<<8192 / 256, 256, 0, s>>>(proj, stride, conv_state, T);
}

void launch_gdn_gate_beta(const float* proj, int stride, int a_off, const uint16_t* A_log, const uint16_t* dt_bias,
                          float* gate, float* beta, int T, cudaStream_t s) {
    gdn_gate_beta_stride_kernel<<<(T * 32 + 255) / 256, 256, 0, s>>>(proj, stride, a_off, A_log, dt_bias, gate, beta, T * 32);
}

void launch_gdn_out(const float* o, const float* proj, int stride, int z_off, const uint16_t* ssm_norm, uint16_t* y_bf16, int T,
                    float eps, cudaStream_t s) {
    gdn_out_stride_kernel<<<dim3(32, static_cast<unsigned>(T)), 128, 0, s>>>(o, proj, stride, z_off, ssm_norm, y_bf16, eps);
}

}  // namespace pf
}  // namespace bfuzed
