// The GDN ops of a decode window (T = 1..8 rows, one launch each) and the deferred commit.
// A window never writes the committed state; it stores the replay inputs, and the deferred commit replays the accepted rows.
//
// Bit-identity with the reference decode kernels (gdn_ab_gate_beta_fused, gdn_conv_rec / gdn_conv_shift, d16_gdn_outproj and its raw
// twin) holds by writing every contractable expression as the explicit fmaf that the reference kernels' SASS contains:
//   conv      fmaf(x, w3, fmaf(h2, w2, fmaf(h0, w0, h1 * w1)))
//   delta     fmaf(-dec, sum, v) * beta
//   state     fmaf(k, delta, s * dec)
//   out-norm  inv = rsqrtf(fmaf(sq, 1/128, eps)), sq per float4 = fmaf(w,w, fmaf(z,z, fmaf(x,x, y*y)))
// The window and the commit share the same step functions, so a replayed state equals a sequentially stepped one.
#include "window/gdn_window.hpp"
#include "window/mma_window.hpp"

#include "weights/dense16.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
// The four warp partials of a 128-thread block, in the order of the reference kernel's second butterfly.
__device__ __forceinline__ float sum_warps4(const float (&r)[4]) { return (r[0] + r[2]) + (r[1] + r[3]); }
// The four 32-row groups of the state dot, in the reference recurrence order.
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
        asm volatile("" : "+f"(v));   // the rounded value, as the reference kernel passes it on
        out[t] = v;
    }
}

// 128 blocks of 128 threads: block = (value head, 32 state columns), thread = (32-row group, column).
// INPLACE == false: the committed state and conv history are only read; replay inputs go to h_out / x_out / gate_out /
// beta_out. INPLACE == true: state and conv history are updated to their value after all T rows.
template <int T, bool INPLACE>
__global__ void __launch_bounds__(128)
gdn_win_kernel(float* __restrict__ state, float* __restrict__ conv_state, const float* __restrict__ qkv,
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

    const int h = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const int j = tile * 32 + lane;
    const int hk = h >> 1;
    const int cq = hk * kS + threadIdx.x;
    const int ck = 2048 + hk * kS + threadIdx.x;
    const int cv = 4096 + h * kS + j;
    float* st_col = state + h * kS + j + g * 32 * kRowStride;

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

// ================================================================ commit: rows < n_keep of all 30 layers
// 30 * 128 blocks of 128 threads: block = (layer, value head, 32 state columns) + 64 conv channels of that layer.
// h / x / gate / beta point at layer 0's replay rows; layer l's are l * (layer_rows rows) further (GdnWindowScratch::rows).
template <int T>
__global__ void __launch_bounds__(128)
gdn_commit_kernel(float* __restrict__ rec, float* __restrict__ conv, const float* __restrict__ h_in,
                  const float* __restrict__ x_in, const float* __restrict__ gate, const float* __restrict__ beta,
                  const int32_t* __restrict__ d_n_keep, int layer_rows) {
    __shared__ float s_k[T][kS];
    __shared__ float s_pk[2][4][32];
    const int n = *d_n_keep;
    if (n <= 0) return;

    const int layer = blockIdx.x >> 7;
    const int item = blockIdx.x & 127;
    const int h = item >> 2;
    const int tile = item & 3;
    const int lane = threadIdx.x & 31;
    const int g = threadIdx.x >> 5;
    const int j = tile * 32 + lane;
    const int hk = h >> 1;
    const float* hl = h_in + static_cast<size_t>(layer) * layer_rows * kC;
    float* st_col = rec + static_cast<size_t>(layer) * kGdnRecFloats + h * kS + j + g * 32 * kRowStride;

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
        dec[t] = __expf(gate[(static_cast<size_t>(layer) * layer_rows + t) * kGdnHv + h]);
        bet[t] = beta[(static_cast<size_t>(layer) * layer_rows + t) * kGdnHv + h];
    }

    // conv history <- the last three of [history(3) | x_0 .. x_{n-1}]: 64 channels per block, one thread each
    if (threadIdx.x < 64) {
        const int c = item * 64 + threadIdx.x;
        float* hist = conv + static_cast<size_t>(layer) * kGdnConvFloats;
        const float* xl = x_in + static_cast<size_t>(layer) * layer_rows * kC;
        float nh[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int src = n + i;
            nh[i] = src < 3 ? hist[src * kC + c] : xl[static_cast<size_t>(src - 3) * kC + c];
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) hist[i * kC + c] = nh[i];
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

// ---------------------------------------------------------------- host launchers
template <int T>
struct IC {
    static constexpr int value = T;
};
template <class F>
void with_T(int T, const char* what, F&& f) {
    switch (T) {
        case 1: f(IC<1>{}); return;
        case 2: f(IC<2>{}); return;
        case 3: f(IC<3>{}); return;
        case 4: f(IC<4>{}); return;
        case 5: f(IC<5>{}); return;
        case 6: f(IC<6>{}); return;
        case 7: f(IC<7>{}); return;
        case 8: f(IC<8>{}); return;
        default: break;
    }
    std::fprintf(stderr, "%s: T must be 1..%d (got %d)\n", what, kWinMaxT, T);
    std::abort();
}

// The small GDN parameters are stored as raw BF16 (weights/model_weights.hpp).
const uint16_t* raw_of(const WeightMatrix& w, const char* what) {
    const uint16_t* p = w.raw_bf16();
    if (!p) {
        std::fprintf(stderr, "gdn window: %s must be a raw BF16 matrix (codec %d)\n", what, static_cast<int>(w.codec()));
        std::abort();
    }
    return p;
}

}  // namespace

// ================================================================ public API (window/window_ops.hpp)
size_t gdn_ws_bytes(int rows) {
    const size_t n = static_cast<size_t>(std::max(rows, kWinMaxT));
    return kGdnLayers * (2 * n * kGdnQkvDim + 2 * n * kGdnHv) * sizeof(float) + kGdnLayers * static_cast<size_t>(kGdnHk) * sizeof(uint32_t);
}

bool gdn_ws_alloc(GdnWindowScratch* ws, std::string& err, int rows) {
    rows = std::max(rows, kWinMaxT);
    const size_t kRows = static_cast<size_t>(rows) * kGdnQkvDim;
    const size_t kGb = static_cast<size_t>(rows) * kGdnHv;
    constexpr size_t kArr = kGdnHk;
    const size_t bytes = gdn_ws_bytes(rows);
    uint8_t* base = nullptr;
    cudaError_t ce = cudaMalloc(&base, bytes);
    if (ce == cudaSuccess) ce = cudaMemset(base, 0, bytes);
    if (ce != cudaSuccess) {
        err = std::string("gdn window scratch: ") + cudaGetErrorString(ce);
        if (base) cudaFree(base);
        return false;
    }
    float* h = reinterpret_cast<float*>(base);
    float* x = h + kGdnLayers * kRows;
    float* gate = x + kGdnLayers * kRows;
    float* beta = gate + kGdnLayers * kGb;
    uint32_t* arrive = reinterpret_cast<uint32_t*>(beta + kGdnLayers * kGb);
    for (int l = 0; l < kGdnLayers; ++l) {
        ws[l].h = h + l * kRows;
        ws[l].x = x + l * kRows;
        ws[l].gate = gate + l * kGb;
        ws[l].beta = beta + l * kGb;
        ws[l].arrive = arrive + l * kArr;
        ws[l].rows = rows;
    }
    return true;
}

void gdn_ws_free(GdnWindowScratch* ws) {
    if (ws[0].h) cudaFree(ws[0].h);
    for (int l = 0; l < kGdnLayers; ++l) ws[l] = GdnWindowScratch{};
}

void win_gdn_ab_gate_beta(const float* mixed, const GdnWM& w, float* gate, float* beta, int T, cudaStream_t s) {
    const uint16_t* wa = raw_of(w.in_proj_a, "in_proj_a");
    const uint16_t* wb = raw_of(w.in_proj_b, "in_proj_b");
    const uint16_t* al = raw_of(w.A_log, "A_log");
    const uint16_t* dt = raw_of(w.dt_bias, "dt_bias");
    // a window of more than 8 rows in tiles of 8 rows: each row's dots are its own
    for (int t0 = 0; t0 < T; t0 += kWinMaxT)
        with_T(std::min(kWinMaxT, T - t0), "win_gdn_ab_gate_beta", [&](auto t) {
            gdn_win_ab_kernel<decltype(t)::value><<<2 * kGdnHv, 128, 0, s>>>(mixed + static_cast<size_t>(t0) * kHidden, wa, wb, al, dt,
                                                                              gate + static_cast<size_t>(t0) * kGdnHv, beta + static_cast<size_t>(t0) * kGdnHv);
        });
}

void win_gdn(float* rec_state, float* conv_state, const float* qkv, const WeightMatrix& conv1d, const float* gate,
             const float* beta, float* o, GdnWindowScratch* scratch, int T, bool inplace, float eps, cudaStream_t s) {
    const GdnWindowScratch& w = *scratch;
    const uint16_t* kw = raw_of(conv1d, "conv1d");
    with_T(T, "win_gdn", [&](auto t) {
        constexpr int N = decltype(t)::value;
        if (inplace)
            gdn_win_kernel<N, true><<<128, 128, 0, s>>>(rec_state, conv_state, qkv, kw, gate, beta, o, w.h, w.x, w.gate,
                                                        w.beta, w.arrive, eps);
        else
            gdn_win_kernel<N, false><<<128, 128, 0, s>>>(rec_state, conv_state, qkv, kw, gate, beta, o, w.h, w.x, w.gate,
                                                         w.beta, w.arrive, eps);
    });
}

void gdn_commit_all(float* rec_states, float* conv_states, const GdnWindowScratch* scratch, const int32_t* d_n_keep, int T,
                    cudaStream_t s) {
    const GdnWindowScratch& w = scratch[0];
    with_T(T, "gdn_commit_all", [&](auto t) {
        gdn_commit_kernel<decltype(t)::value><<<kGdnLayers * 128, 128, 0, s>>>(rec_states, conv_states, w.h, w.x, w.gate,
                                                                               w.beta, d_n_keep, w.rows);
    });
}

void win_gdn_outproj(const WeightMatrix& out_proj, const float* o, const float* z, const WeightMatrix& norm_w, float* y,
                     int T, float eps, cudaStream_t s) {
    const uint16_t* norm = raw_of(norm_w, "out_norm");
    if (out_proj.rows() != kHidden || out_proj.cols() != kGdnValDim ||
        (out_proj.codec() != Codec::Dense16 && out_proj.codec() != Codec::RawOrderBf16 && out_proj.codec() != Codec::BFuzedQ)) {
        std::fprintf(stderr, "win_gdn_outproj: need a [2048, 4096] Dense16, RawOrderBf16 or BFuzedQ matrix (codec %d)\n",
                     static_cast<int>(out_proj.codec()));
        std::abort();
    }
    // MMA beats SIMT across T=1..8 (1.00x..1.31x Dense16, 1.13x..1.75x RawOrder). A wider window in tiles of 8 rows (the weights from L2 after the first).
    for (int t0 = 0; t0 < T; t0 += kWinMaxT)
        winmma::launch_gdn_outproj(out_proj, o + static_cast<size_t>(t0) * kGdnValDim, z + static_cast<size_t>(t0) * kGdnValDim, norm,
                                   y + static_cast<size_t>(t0) * kHidden, std::min(kWinMaxT, T - t0), eps, false, s);
}

}  // namespace bfuzed
