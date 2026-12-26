// Segmented GDN window op: the rows of a window belong to several sequences (kv/kv_batch.hpp tables); each segment reads and updates its OWN
// slot's recurrent state and conv history. The kernel is gdn_win_kernel of gdn_window.cu with the state pointers taken from the slot table,
// the row buffers offset by the segment's first row and the in-place arrival counters kept per segment: every expression and FMA of
// a row is unchanged, so a row's result is bit for bit the solo launch on that slot.
// Phase 1 instantiates T = 1, INPLACE = true (one row per segment, the state advances inside the launch, like the T = 1 solo graph).
#include "window/gdn_batch.hpp"
#include "window/gdn_window.hpp"
#include "window/mma_window.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace bfuzed {
namespace {
constexpr int kS = 128;                // GDN state size
constexpr int kRowStride = 32 * 128;   // state[row][head][col]: floats between rows
constexpr int kC = 8192;               // conv channels
constexpr uint32_t kFull = 0xFFFFFFFFu;

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFull, v, off);
    return v;
}
// The four warp partials of a 128-thread block, in the order of the reference decode's second butterfly.
__device__ __forceinline__ float sum_warps4(const float (&r)[4]) { return (r[0] + r[2]) + (r[1] + r[3]); }
// The four 32-row groups of the state dot, in the reference decode's recurrence order.
__device__ __forceinline__ float sum_groups4(const float (&p)[4][32], int lane) {
    return (p[0][lane] + p[1][lane]) + (p[2][lane] + p[3][lane]);
}

// ---------------- recurrence step, shared by the window and the commit ----------------
// One thread: rows [32 g, 32 g + 32) of one state column.
__device__ __forceinline__ float gdn_state_dot(const float (&st)[32], const float* k_group) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) s = fmaf(st[i], k_group[i], s);
    return s;
}
__device__ __forceinline__ float gdn_delta(float sum, float dec, float v, float beta) { return fmaf(-dec, sum, v) * beta; }
__device__ __forceinline__ float gdn_new_state(float k, float delta, float s, float dec) { return fmaf(k, delta, s * dec); }

// ================================================================ gate / beta of T rows
// 64 blocks of 128 threads: block = (a | b, value head). The weight row is loaded once for all T rows.
template <int T>
__global__ void __launch_bounds__(128)
gdn_win_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w_a, const uint16_t* __restrict__ w_b,
                  const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ gate_out,
                  float* __restrict__ beta_out) {
    __shared__ float s_red[T][4];
    const int b = blockIdx.x;
    const bool is_beta = (b >= kGdnHv);
    const int h = is_beta ? (b - kGdnHv) : b;
    const uint4* w_row = reinterpret_cast<const uint4*>((is_beta ? w_b : w_a) + static_cast<size_t>(h) * kHidden);

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int i = threadIdx.x; i < (kHidden >> 3); i += 128) {
        const uint4 wv = w_row[i];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kHidden);
            const float4 xa = x4[2 * i];
            const float4 xb = x4[2 * i + 1];
            float a = acc[t];
            a = fmaf(__uint_as_float(wv.x << 16), xa.x, a);
            a = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), xa.y, a);
            a = fmaf(__uint_as_float(wv.y << 16), xa.z, a);
            a = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), xa.w, a);
            a = fmaf(__uint_as_float(wv.z << 16), xb.x, a);
            a = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), xb.y, a);
            a = fmaf(__uint_as_float(wv.w << 16), xb.z, a);
            a = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(acc[t]);
        if ((threadIdx.x & 31) == 0) s_red[t][threadIdx.x >> 5] = s;
    }
    __syncthreads();
    const int t = threadIdx.x;
    if (t < T) {
        const float tot = sum_warps4(s_red[t]);
        if (is_beta) {
            beta_out[t * kGdnHv + h] = sigmoid_f(tot);
        } else {
            const float v = tot + bf16f(dt_bias[h]);
            const float sp = (v > 20.0f) ? v : log1pf(__expf(v));
            gate_out[t * kGdnHv + h] = -__expf(bf16f(A_log[h])) * sp;
        }
    }
}

// ================================================================ conv + SiLU + q/k norm + recurrence over T rows
// The T conv outputs of channel c: row t sees the last four of [history(3) | x_0 .. x_t]. `seq` keeps that sequence.
template <int T>
__device__ __forceinline__ void gdn_conv_rows(const float* __restrict__ hist, const float* __restrict__ qkv,
                                              const uint16_t* __restrict__ kW, int c, float (&seq)[T + 3], float (&out)[T]) {
#pragma unroll
    for (int j = 0; j < 3; ++j) seq[j] = hist[j * kC + c];
#pragma unroll
    for (int t = 0; t < T; ++t) seq[t + 3] = qkv[static_cast<size_t>(t) * kC + c];
    const uint16_t* w = kW + static_cast<size_t>(c) * 4;
    const float w0 = bf16f(w[0]), w1 = bf16f(w[1]), w2 = bf16f(w[2]), w3 = bf16f(w[3]);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = silu_f(fmaf(seq[t + 3], w3, fmaf(seq[t + 2], w2, fmaf(seq[t], w0, seq[t + 1] * w1))));
        asm volatile("" : "+f"(v));   // the rounded value, as the reference decode passes it on
        out[t] = v;
    }
}

// 128 blocks of 128 threads: block = (value head, 32 state columns), thread = (32-row group, column).
// INPLACE == false: the committed state and conv history are only read; replay inputs go to h_out / x_out / gate_out /
// beta_out. INPLACE == true: state and conv history are updated to their value after all T rows.
template <int T, bool INPLACE>
__global__ void __launch_bounds__(128)
gdn_seg_kernel(const GdnBatchSlot* __restrict__ gslots, const QsaBatchTab* __restrict__ tab, int layer, const float* __restrict__ qkv,
               const uint16_t* __restrict__ kW, const float* __restrict__ gate, const float* __restrict__ beta,
               float* __restrict__ o_out, float* __restrict__ h_out, float* __restrict__ x_out,
               float* __restrict__ gate_out, float* __restrict__ beta_out, uint32_t* __restrict__ arrive, float eps) {
    __shared__ float s_q[T][kS];
    __shared__ float s_k[T][kS];
    __shared__ float s_rq[T][4];
    __shared__ float s_rk[T][4];
    __shared__ float s_nq[T];
    __shared__ float s_nk[T];
    __shared__ float s_pk[2][4][32];
    __shared__ float s_po[2][4][32];
    __shared__ int s_last;

    // this block's segment: its slot's state and its rows of the window buffers
    const int sg = blockIdx.y;
    const int slot = tab->seg_slot[sg];
    const int row0 = tab->seg_row0[sg];
    float* __restrict__ state_base = gslots[slot].rec[layer];
    float* __restrict__ conv_state = gslots[slot].conv[layer];
    qkv += static_cast<size_t>(row0) * kC;
    gate += row0 * kGdnHv;
    beta += row0 * kGdnHv;
    o_out += static_cast<size_t>(row0) * kGdnValDim;
    if constexpr (!INPLACE) {
        h_out += static_cast<size_t>(row0) * kC;
        x_out += static_cast<size_t>(row0) * kC;
        gate_out += row0 * kGdnHv;
        beta_out += row0 * kGdnHv;
    }
    arrive += sg * kGdnHk;

    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const int j = tile * 32 + lane;
    const int hk = h >> 1;
    const int cq = hk * kS + threadIdx.x;
    const int ck = 2048 + hk * kS + threadIdx.x;
    const int cv = 4096 + h * kS + j;
    float* st_col = state_base + h * kS + j + g * 32 * kRowStride;

    float st[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = st_col[i * kRowStride];

    float seq_q[T + 3], seq_k[T + 3], seq_v[T + 3];
    float vq[T], vk[T], vv[T];
    gdn_conv_rows<T>(conv_state, qkv, kW, cq, seq_q, vq);
    gdn_conv_rows<T>(conv_state, qkv, kW, ck, seq_k, vk);
    gdn_conv_rows<T>(conv_state, qkv, kW, cv, seq_v, vv);
    float dec[T], bet[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        dec[t] = __expf(gate[t * kGdnHv + h]);
        bet[t] = beta[t * kGdnHv + h];
    }
    if constexpr (INPLACE) __threadfence();   // the history reads above precede this block's arrival below

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sq = warp_sum(vq[t] * vq[t]);
        const float sk = warp_sum(vk[t] * vk[t]);
        if (lane == 0) { s_rq[t][g] = sq; s_rk[t][g] = sk; }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        const int t = threadIdx.x;
        s_nq[t] = rsqrtf(sum_warps4(s_rq[t]) + eps) * 0.0883883476f;   // 1 / sqrt(128)
        s_nk[t] = rsqrtf(sum_warps4(s_rk[t]) + eps);
    }
    if constexpr (INPLACE) {
        // The q/k history of a key head is read by 8 blocks (2 value heads x 4 column tiles): the last one to arrive
        // rewrites it. The counter grows by exactly 8 per launch, so it needs no reset.
        if (threadIdx.x == 0) s_last = (atomicAdd(&arrive[hk], 1u) & 7u) == 7u;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        s_q[t][threadIdx.x] = vq[t] * s_nq[t];
        s_k[t][threadIdx.x] = vk[t] * s_nk[t];
    }
    if constexpr (INPLACE) {
        if (s_last) {
            __threadfence();
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                conv_state[i * kC + cq] = seq_q[T + i];
                conv_state[i * kC + ck] = seq_k[T + i];
            }
        }
        if (g == 0) {   // this block alone reads its v channels
#pragma unroll
            for (int i = 0; i < 3; ++i) conv_state[i * kC + cv] = seq_v[T + i];
        }
    }
    __syncthreads();

    if constexpr (!INPLACE) {
        if ((blockIdx.x & 7) == 0) {   // value head 2 hk, tile 0: the one writer of this key head's q / k rows
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float* hr = h_out + static_cast<size_t>(t) * kC;
                float* xr = x_out + static_cast<size_t>(t) * kC;
                hr[cq] = s_q[t][threadIdx.x];
                hr[ck] = s_k[t][threadIdx.x];
                xr[cq] = seq_q[t + 3];
                xr[ck] = seq_k[t + 3];
            }
        }
        if (g == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                h_out[static_cast<size_t>(t) * kC + cv] = vv[t];
                x_out[static_cast<size_t>(t) * kC + cv] = seq_v[t + 3];
            }
        }
        if (tile == 0 && threadIdx.x < T) {
            gate_out[threadIdx.x * kGdnHv + h] = gate[threadIdx.x * kGdnHv + h];
            beta_out[threadIdx.x * kGdnHv + h] = beta[threadIdx.x * kGdnHv + h];
        }
    }

    // Rows in order on the register state. The partial dots are double-buffered, so one barrier per row serves both
    // row t's output and row t + 1's state dot.
    s_pk[0][g][lane] = gdn_state_dot(st, &s_k[0][g * 32]);
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float delta = gdn_delta(sum_groups4(s_pk[t & 1], lane), dec[t], vv[t], bet[t]);
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float val = gdn_new_state(s_k[t][g * 32 + i], delta, st[i], dec[t]);
            st[i] = val;
            o = fmaf(val, s_q[t][g * 32 + i], o);
        }
        s_po[t & 1][g][lane] = o;
        if (t + 1 < T) s_pk[(t + 1) & 1][g][lane] = gdn_state_dot(st, &s_k[(t + 1) % T][g * 32]);
        __syncthreads();
        if (g == 0) o_out[static_cast<size_t>(t) * kGdnValDim + h * kS + j] = sum_groups4(s_po[t & 1], lane);
    }
    if constexpr (INPLACE) {
#pragma unroll
        for (int i = 0; i < 32; ++i) st_col[i * kRowStride] = st[i];
    }
}

// ================================================================ drafted segments: several rows per segment
// A segment of n rows (1..kGdnSegMaxT) is the window of n rows of its slot's sequence. The body below is gdn_win_kernel<n, false> of gdn_window.cu
// (the solo window of n rows: it reads the committed state and history and writes the replay inputs) with the state / history of the segment's slot
// and the row buffers offset by the segment's first row. One launch serves every segment; each block runs the body of ITS segment's exact row
// count (a device-side switch), so every expression, FMA and reduction order of a row is the one of the solo window of that size.
template <int T>
__device__ __forceinline__ void gdn_seg_win_body(const float* __restrict__ state_base, const float* __restrict__ conv_state, const float* __restrict__ qkv,
                                                 const uint16_t* __restrict__ kW, const float* __restrict__ gate, const float* __restrict__ beta,
                                                 float* __restrict__ o_out, float* __restrict__ h_out, float* __restrict__ x_out,
                                                 float* __restrict__ gate_out, float* __restrict__ beta_out, float eps, float (*s_q)[kS],
                                                 float (*s_k)[kS], float (*s_rq)[4], float (*s_rk)[4], float* s_nq, float* s_nk,
                                                 float (*s_pk)[4][32], float (*s_po)[4][32]) {
    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const int j = tile * 32 + lane;
    const int hk = h >> 1;
    const int cq = hk * kS + threadIdx.x;
    const int ck = 2048 + hk * kS + threadIdx.x;
    const int cv = 4096 + h * kS + j;
    const float* st_col = state_base + h * kS + j + g * 32 * kRowStride;

    float st[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = st_col[i * kRowStride];

    float seq_q[T + 3], seq_k[T + 3], seq_v[T + 3];
    float vq[T], vk[T], vv[T];
    gdn_conv_rows<T>(conv_state, qkv, kW, cq, seq_q, vq);
    gdn_conv_rows<T>(conv_state, qkv, kW, ck, seq_k, vk);
    gdn_conv_rows<T>(conv_state, qkv, kW, cv, seq_v, vv);
    float dec[T], bet[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        dec[t] = __expf(gate[t * kGdnHv + h]);
        bet[t] = beta[t * kGdnHv + h];
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sq = warp_sum(vq[t] * vq[t]);
        const float sk = warp_sum(vk[t] * vk[t]);
        if (lane == 0) { s_rq[t][g] = sq; s_rk[t][g] = sk; }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        const int t = threadIdx.x;
        s_nq[t] = rsqrtf(sum_warps4(s_rq[t]) + eps) * 0.0883883476f;   // 1 / sqrt(128)
        s_nk[t] = rsqrtf(sum_warps4(s_rk[t]) + eps);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        s_q[t][threadIdx.x] = vq[t] * s_nq[t];
        s_k[t][threadIdx.x] = vk[t] * s_nk[t];
    }
    __syncthreads();

    if ((blockIdx.x & 7) == 0) {   // value head 2 hk, tile 0: the one writer of this key head's q / k rows
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float* hr = h_out + static_cast<size_t>(t) * kC;
            float* xr = x_out + static_cast<size_t>(t) * kC;
            hr[cq] = s_q[t][threadIdx.x];
            hr[ck] = s_k[t][threadIdx.x];
            xr[cq] = seq_q[t + 3];
            xr[ck] = seq_k[t + 3];
        }
    }
    if (g == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            h_out[static_cast<size_t>(t) * kC + cv] = vv[t];
            x_out[static_cast<size_t>(t) * kC + cv] = seq_v[t + 3];
        }
    }
    if (tile == 0 && threadIdx.x < T) {
        gate_out[threadIdx.x * kGdnHv + h] = gate[threadIdx.x * kGdnHv + h];
        beta_out[threadIdx.x * kGdnHv + h] = beta[threadIdx.x * kGdnHv + h];
    }

    // Rows in order on the register state. The partial dots are double-buffered, so one barrier per row serves both
    // row t's output and row t + 1's state dot.
    s_pk[0][g][lane] = gdn_state_dot(st, &s_k[0][g * 32]);
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float delta = gdn_delta(sum_groups4(s_pk[t & 1], lane), dec[t], vv[t], bet[t]);
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float val = gdn_new_state(s_k[t][g * 32 + i], delta, st[i], dec[t]);
            st[i] = val;
            o = fmaf(val, s_q[t][g * 32 + i], o);
        }
        s_po[t & 1][g][lane] = o;
        if (t + 1 < T) s_pk[(t + 1) & 1][g][lane] = gdn_state_dot(st, &s_k[(t + 1) % T][g * 32]);
        __syncthreads();
        if (g == 0) o_out[static_cast<size_t>(t) * kGdnValDim + h * kS + j] = sum_groups4(s_po[t & 1], lane);
    }
}

// Grid (128, launch segments): blockIdx.y = segment; segments >= the table's count are idle (one graph per row count serves any split).
__global__ void __launch_bounds__(128)
gdn_seg_win_kernel(const GdnBatchSlot* __restrict__ gslots, const QsaBatchTab* __restrict__ tab, int layer, const float* __restrict__ qkv,
                   const uint16_t* __restrict__ kW, const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ o_out,
                   float* __restrict__ h_out, float* __restrict__ x_out, float* __restrict__ gate_out, float* __restrict__ beta_out, float eps) {
    __shared__ float s_q[kGdnSegMaxT][kS];
    __shared__ float s_k[kGdnSegMaxT][kS];
    __shared__ float s_rq[kGdnSegMaxT][4];
    __shared__ float s_rk[kGdnSegMaxT][4];
    __shared__ float s_nq[kGdnSegMaxT];
    __shared__ float s_nk[kGdnSegMaxT];
    __shared__ float s_pk[2][4][32];
    __shared__ float s_po[2][4][32];
    const int sg = blockIdx.y;
    if (sg >= tab->n_seg) return;
    const int slot = tab->seg_slot[sg];
    const int row0 = tab->seg_row0[sg];
    const int n = tab->seg_n[sg];
    const float* state_base = gslots[slot].rec[layer];
    const float* conv_state = gslots[slot].conv[layer];
    qkv += static_cast<size_t>(row0) * kC;
    gate += row0 * kGdnHv;
    beta += row0 * kGdnHv;
    o_out += static_cast<size_t>(row0) * kGdnValDim;
    h_out += static_cast<size_t>(row0) * kC;
    x_out += static_cast<size_t>(row0) * kC;
    gate_out += row0 * kGdnHv;
    beta_out += row0 * kGdnHv;
#define GDN_SEG_WIN(N) gdn_seg_win_body<N>(state_base, conv_state, qkv, kW, gate, beta, o_out, h_out, x_out, gate_out, beta_out, eps, s_q, s_k, s_rq, s_rk, s_nq, s_nk, s_pk, s_po)
    switch (n) {
        case 1: GDN_SEG_WIN(1); break;
        case 2: GDN_SEG_WIN(2); break;
        case 3: GDN_SEG_WIN(3); break;
        case 4: GDN_SEG_WIN(4); break;
        case 5: GDN_SEG_WIN(5); break;
        case 6: GDN_SEG_WIN(6); break;
        case 7: GDN_SEG_WIN(7); break;
        case 8: GDN_SEG_WIN(8); break;
        default: break;
    }
#undef GDN_SEG_WIN
}

// The commit of a segment of `rows` rows: gdn_commit_kernel<rows> of gdn_window.cu (the deferred commit of a solo window of that size), rows < n of the
// replay inputs into the slot's state and conv history. hl / xl / gl / bl point at the segment's first replay row of this layer.
template <int T>
__device__ __forceinline__ void gdn_seg_commit_body(float* __restrict__ rec_l, float* __restrict__ conv_l, const float* __restrict__ hl,
                                                    const float* __restrict__ xl, const float* __restrict__ gl, const float* __restrict__ bl, int n,
                                                    int item, float (*s_k)[kS], float (*s_pk)[4][32]) {
    const int h = item >> 2;
    const int tile = item & 3;
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const int j = tile * 32 + lane;
    const int hk = h >> 1;
    float* st_col = rec_l + h * kS + j + g * 32 * kRowStride;

    float st[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = st_col[i * kRowStride];

    float v[T], dec[T], bet[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= n) break;
        const float* ht = hl + static_cast<size_t>(t) * kC;
        s_k[t][threadIdx.x] = ht[2048 + hk * kS + threadIdx.x];
        v[t] = ht[4096 + h * kS + j];
        dec[t] = __expf(gl[t * kGdnHv + h]);
        bet[t] = bl[t * kGdnHv + h];
    }

    // conv history <- the last three of [history(3) | x_0 .. x_{n-1}]: 64 channels per block, one thread each
    if (threadIdx.x < 64) {
        const int c = item * 64 + threadIdx.x;
        float nh[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int src = n + i;
            nh[i] = src < 3 ? conv_l[src * kC + c] : xl[static_cast<size_t>(src - 3) * kC + c];
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) conv_l[i * kC + c] = nh[i];
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= n) break;
        s_pk[t & 1][g][lane] = gdn_state_dot(st, &s_k[t][g * 32]);
        __syncthreads();
        const float delta = gdn_delta(sum_groups4(s_pk[t & 1], lane), dec[t], v[t], bet[t]);
#pragma unroll
        for (int i = 0; i < 32; ++i) st[i] = gdn_new_state(s_k[t][g * 32 + i], delta, st[i], dec[t]);
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) st_col[i * kRowStride] = st[i];
}

// Grid (30 * 128, launch segments): block = (layer, value head, 32 state columns) + 64 conv channels of that layer, blockIdx.y = segment.
// h / x / gate / beta: layer 0's replay rows (GdnWindowScratch[0]), layer l's are l * (layer_rows rows) further (GdnWindowScratch::rows); d_n_keep [8]
// = rows kept per segment.
__global__ void __launch_bounds__(128)
gdn_seg_commit_kernel(const GdnBatchSlot* __restrict__ gslots, const QsaBatchTab* __restrict__ tab, const float* __restrict__ h_in,
                      const float* __restrict__ x_in, const float* __restrict__ gate, const float* __restrict__ beta,
                      const int32_t* __restrict__ d_n_keep, int layer_rows) {
    __shared__ float s_k[kGdnSegMaxT][kS];
    __shared__ float s_pk[2][4][32];
    const int sg = blockIdx.y;
    if (sg >= tab->n_seg) return;
    const int rows = tab->seg_n[sg];
    const int n = min(d_n_keep[sg], rows);
    if (n <= 0) return;
    const int layer = blockIdx.x >> 7;
    const int item = blockIdx.x & 127;
    const int slot = tab->seg_slot[sg];
    const int row0 = tab->seg_row0[sg];
    float* rec_l = gslots[slot].rec[layer];
    float* conv_l = gslots[slot].conv[layer];
    const size_t rowc = static_cast<size_t>(layer) * layer_rows + row0;
    const float* hl = h_in + rowc * kC;
    const float* xl = x_in + rowc * kC;
    const float* gl = gate + rowc * kGdnHv;
    const float* bl = beta + rowc * kGdnHv;
#define GDN_SEG_COMMIT(N) gdn_seg_commit_body<N>(rec_l, conv_l, hl, xl, gl, bl, n, item, s_k, s_pk)
    switch (rows) {
        case 1: GDN_SEG_COMMIT(1); break;
        case 2: GDN_SEG_COMMIT(2); break;
        case 3: GDN_SEG_COMMIT(3); break;
        case 4: GDN_SEG_COMMIT(4); break;
        case 5: GDN_SEG_COMMIT(5); break;
        case 6: GDN_SEG_COMMIT(6); break;
        case 7: GDN_SEG_COMMIT(7); break;
        case 8: GDN_SEG_COMMIT(8); break;
        default: break;
    }
#undef GDN_SEG_COMMIT
}

}  // namespace

bool gdn_batch_scratch_create(GdnBatchScratch& s) {
    s = GdnBatchScratch{};
    const size_t n = static_cast<size_t>(kGdnLayers) * kBatchMaxSeg * kGdnHk;
    if (cudaMalloc(&s.arrive, n * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMemset(s.arrive, 0, n * sizeof(uint32_t)) != cudaSuccess) { gdn_batch_scratch_destroy(s); return false; }
    return true;
}

void gdn_batch_scratch_destroy(GdnBatchScratch& s) {
    cudaFree(s.arrive);
    s = GdnBatchScratch{};
}

void win_gdn_seg(const GdnBatchSlot* d_slots, const QsaBatchTab* d_tab, int n_seg, int gdn_layer, const float* qkv, const WeightMatrix& conv1d,
                 const float* gate, const float* beta, float* o, GdnBatchScratch* sc, float eps, cudaStream_t s) {
    const uint16_t* kw = conv1d.raw_bf16();
    if (!kw) {
        std::fprintf(stderr, "win_gdn_seg: conv1d must be a raw BF16 matrix\n");
        std::abort();
    }
    gdn_seg_kernel<1, true><<<dim3(128, n_seg), 128, 0, s>>>(d_slots, d_tab, gdn_layer, qkv, kw, gate, beta, o, nullptr, nullptr, nullptr, nullptr,
                                                           sc->arrive + static_cast<size_t>(gdn_layer) * kBatchMaxSeg * kGdnHk, eps);
}

void win_gdn_seg_window(const GdnBatchSlot* d_slots, const QsaBatchTab* d_tab, int n_seg_launch, int gdn_layer, const float* qkv, const WeightMatrix& conv1d,
                        const float* gate, const float* beta, float* o, GdnWindowScratch* scratch, float eps, cudaStream_t s) {
    const uint16_t* kw = conv1d.raw_bf16();
    if (!kw) {
        std::fprintf(stderr, "win_gdn_seg_window: conv1d must be a raw BF16 matrix\n");
        std::abort();
    }
    const GdnWindowScratch& w = *scratch;
    gdn_seg_win_kernel<<<dim3(128, n_seg_launch), 128, 0, s>>>(d_slots, d_tab, gdn_layer, qkv, kw, gate, beta, o, w.h, w.x, w.gate, w.beta, eps);
}

void gdn_commit_seg(const GdnBatchSlot* d_slots, const QsaBatchTab* d_tab, int n_seg_launch, const GdnWindowScratch* scratch, const int32_t* d_n_keep,
                    cudaStream_t s) {
    const GdnWindowScratch& w = scratch[0];
    gdn_seg_commit_kernel<<<dim3(kGdnLayers * 128, n_seg_launch), 128, 0, s>>>(d_slots, d_tab, w.h, w.x, w.gate, w.beta, d_n_keep, w.rows);
}

}  // namespace bfuzed
