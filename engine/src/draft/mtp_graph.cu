// MTP drafter graph. See mtp_graph.hpp.
// The draft step is the single-row MTP forward (T = 1) op for op, with three changes that keep the bits:
// the embedding row is gathered on the device, the router + expert dispatch is the expert planner (no CPU doorbell), and
// the four fc_hidden products are one win_gemv launch.
#include "mtp_graph.hpp"

#include "../cache/pool_state.hpp"
#include "kv/kv_dtype.cuh"
#include "per_device.hpp"
#include "../window/window_ops.hpp"
#include "mtp_rows.cuh"

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace bfuzed {
namespace {
// split-K workspace of the decode QSA attention: [16 heads][kQsaSplits = 64][kQsaWsStride = 260] (window/qsa_window.cu; same size as the engine's qsa_split_ws).
constexpr size_t kSplitWsFloats = 16ull * 64ull * 260ull;

struct DraftState {
    float cum;
    int32_t n;          // usable drafts
    int32_t steps;      // executed steps
    uint32_t cycle;
};

__device__ __forceinline__ float mtp_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ float mtp_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// dst[2048] = embed[*d_tok]
__global__ void __launch_bounds__(256) mtp_embed_kernel(const uint16_t* __restrict__ embed, const int32_t* __restrict__ d_tok,
                                                        uint16_t* __restrict__ dst) {
    const uint4* src = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(d_tok[0]) * kHidden);
    reinterpret_cast<uint4*>(dst)[threadIdx.x] = src[threadIdx.x];
}

// ---------------- fused small ops of the draft step (bit-equal to the op sequences they replace) ----------------
// 8 consecutive bf16 weights (one uint4) against 8 consecutive activations: the fmaf chain of the reference decode bf16_gemv kernels
// (window/gemv_window.cu chain8; the CHAIN order: lane l owns the 8-element chunks l, l + 32, ..., one chain over them)
__device__ __forceinline__ float mtp_chain8(const uint4 wv, const float4 xa, const float4 xb, float acc) {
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

// mtp_pre_fc_norms_kernel + win_gemv(fc_embedding) + win_gemv(fc_hidden, 4 streams) + mtp_fuse_add_kernel in ONE launch:
//   R[c][i] = fc_emb(norm_e(emb))[i] + fc_hid(norm_h(prev_R)[c])[i]
// Every block recomputes both RMS norms (same per-thread order and the same two-level reduction as mtp_pre_fc_norms_kernel,
// so the same bits), stages the normalized vectors in shared memory and computes 8 output rows (warp per row, the chain order
// of the win_gemv launches). The norms were a 16 us latency-bound launch (strided loads one after another).
constexpr int kFcRowsPerBlock = 8;
__global__ void __launch_bounds__(256) mtp_fc_fused_kernel(const uint16_t* __restrict__ emb, const float* __restrict__ prev_R,
                                                           const uint16_t* __restrict__ w_norm_emb,
                                                           const uint16_t* __restrict__ w_norm_hid,
                                                           const uint16_t* __restrict__ w_fc_emb,
                                                           const uint16_t* __restrict__ w_fc_hid, float* __restrict__ out_R, float eps) {
    __shared__ __align__(16) float s_e[kHidden];
    __shared__ __align__(16) float s_h[kHcDim];
    __shared__ float s_red[2][8];
    const int tid = threadIdx.x;
    // loads first (all independent), then the two sums in the original order
    float ev[kHidden / 256], hv[kHcDim / 256];
#pragma unroll
    for (int j = 0; j < kHidden / 256; ++j) ev[j] = mtp_bf16(emb[tid + 256 * j]);
#pragma unroll
    for (int j = 0; j < kHcDim / 256; ++j) hv[j] = prev_R[tid + 256 * j];
    float sq_e = 0.0f, sq_h = 0.0f;
#pragma unroll
    for (int j = 0; j < kHidden / 256; ++j) sq_e += ev[j] * ev[j];
#pragma unroll
    for (int j = 0; j < kHcDim / 256; ++j) sq_h += hv[j] * hv[j];
    sq_e = mtp_warp_sum(sq_e);
    sq_h = mtp_warp_sum(sq_h);
    if ((tid & 31) == 0) { s_red[0][tid >> 5] = sq_e; s_red[1][tid >> 5] = sq_h; }
    __syncthreads();
    float inv_e, inv_h;
    {
        float te = (tid & 31) < 8 ? s_red[0][tid & 31] : 0.0f;
        float th = (tid & 31) < 8 ? s_red[1][tid & 31] : 0.0f;
        te = mtp_warp_sum(te);
        th = mtp_warp_sum(th);
        inv_e = rsqrtf(te / static_cast<float>(kHidden) + eps);
        inv_h = rsqrtf(th / static_cast<float>(kHcDim) + eps);
    }
#pragma unroll
    for (int j = 0; j < kHidden / 256; ++j) s_e[tid + 256 * j] = ev[j] * inv_e * (1.0f + mtp_bf16(w_norm_emb[tid + 256 * j]));
#pragma unroll
    for (int j = 0; j < kHcDim / 256; ++j) s_h[tid + 256 * j] = hv[j] * inv_h * (1.0f + mtp_bf16(w_norm_hid[tid + 256 * j]));
    __syncthreads();

    const int lane = tid & 31;
    const int row = blockIdx.x * kFcRowsPerBlock + (tid >> 5);
    const uint4* we = reinterpret_cast<const uint4*>(w_fc_emb) + static_cast<size_t>(row) * (kHidden / 8);
    const uint4* wh = reinterpret_cast<const uint4*>(w_fc_hid) + static_cast<size_t>(row) * (kHidden / 8);
    uint4 wve[8], wvh[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { wve[j] = we[lane + 32 * j]; wvh[j] = wh[lane + 32 * j]; }
    float ae = 0.0f, ah[kHcStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ci = lane + 32 * j;
        ae = mtp_chain8(wve[j], *reinterpret_cast<const float4*>(&s_e[8 * ci]), *reinterpret_cast<const float4*>(&s_e[8 * ci + 4]), ae);
#pragma unroll
        for (int c = 0; c < kHcStreams; ++c)
            ah[c] = mtp_chain8(wvh[j], *reinterpret_cast<const float4*>(&s_h[c * kHidden + 8 * ci]),
                               *reinterpret_cast<const float4*>(&s_h[c * kHidden + 8 * ci + 4]), ah[c]);
    }
    const float fe = mtp_warp_sum(ae);
#pragma unroll
    for (int c = 0; c < kHcStreams; ++c) {
        const float fh = mtp_warp_sum(ah[c]);
        if (lane == 0) out_R[c * kHidden + row] = fe + fh;
    }
}

// k_proj, v_proj and idx_qk_proj (RawBf16, 512 + 512 + 640 rows, the same input x) in one launch: warp per row, chain order.
__global__ void __launch_bounds__(256) mtp_kvi_gemv_kernel(const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv_,
                                                           const uint16_t* __restrict__ wi, const float* __restrict__ x,
                                                           float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yi) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);   // 0 .. 1663
    const uint16_t* w;
    float* y;
    if (row < 512) { w = wk; y = yk; }
    else if (row < 1024) { w = wv_; y = yv; row -= 512; }
    else { w = wi; y = yi; row -= 1024; }
    const uint4* wr = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(row) * (kHidden / 8);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint4 wvv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) wvv[j] = wr[lane + 32 * j];
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ci = lane + 32 * j;
        acc = mtp_chain8(wvv[j], x4[2 * ci], x4[2 * ci + 1], acc);
    }
    acc = mtp_warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ---- draft-head arg-max + top-1 probability + step end (+ the next step's embedding gather) in ONE launch ----
// argmax_rows_kernel<true> (the reference kernel) for one row, verbatim: same per-thread scan, same merge order, same __expf, so the
// token, the sub-index and the probability bits are the same. Its last block then does what mtp_step_end_kernel did, and gathers the
// embedding row of the token it just chose into `emb_dst` for the next step (straight-line graph only; nullptr on the last step).
constexpr int kAmBlocks = 64;
struct MtpArgmaxScratch {
    float val[kAmBlocks];
    int32_t idx[kAmBlocks];
    float sum[kAmBlocks];
    unsigned int cnt;
};

__device__ __forceinline__ void mtp_am_merge(float& v, int32_t& i, float& s, float ov, int32_t oi, float os) {
    const float m = fmaxf(v, ov);
    s = s * __expf(v - m) + os * __expf(ov - m);
    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
}

__global__ void __launch_bounds__(256) mtp_head_argmax_step_kernel(const float* __restrict__ logits, int n, const int32_t* __restrict__ id_map,
                                                                   int32_t* __restrict__ out_ids, int32_t* __restrict__ out_sub,
                                                                   float* __restrict__ out_prob, int step, int k,
                                                                   DraftState* __restrict__ st, MtpDraftOut* __restrict__ ring,
                                                                   const uint16_t* __restrict__ embed, uint16_t* __restrict__ emb_dst,
                                                                   MtpArgmaxScratch* __restrict__ am) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_s[8];
    __shared__ unsigned int s_last;
    __shared__ int32_t s_tok;
    const int G = gridDim.x;
    const float4* p4 = reinterpret_cast<const float4*>(logits);
    const int n4 = n >> 2;

    float v = -FLT_MAX;
    int32_t bi = 0x7FFFFFFF;
    float s = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += G * blockDim.x) {
        const float4 x = p4[i];
        const float xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = xs[c];
            if (val > v) {
                s = s * __expf(v - val) + 1.0f;
                v = val;
                bi = 4 * i + c;
            } else {
                s += __expf(val - v);
            }
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
        mtp_am_merge(v, bi, s, ov, oi, os);
    }
    if (lane == 0) { s_v[warp] = v; s_i[warp] = bi; s_s[warp] = s; }
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        bi = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
        s = (lane < 8) ? s_s[lane] : 0.0f;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
            mtp_am_merge(v, bi, s, ov, oi, os);
        }
        if (lane == 0) {
            am->val[blockIdx.x] = v;
            am->idx[blockIdx.x] = bi;
            am->sum[blockIdx.x] = s;
            __threadfence();
            const unsigned int ticket = atomicAdd(&am->cnt, 1u);
            s_last = (ticket == static_cast<unsigned int>(G - 1)) ? 1u : 0u;
        }
    }
    __syncthreads();
    if (s_last == 0u) return;

    // last block: merge the G partials (G <= 128 <= blockDim.x)
    __threadfence();
    if (threadIdx.x < 128) {
        const int t = threadIdx.x;
        v = (t < G) ? __ldcg(&am->val[t]) : -FLT_MAX;
        bi = (t < G) ? __ldcg(&am->idx[t]) : 0x7FFFFFFF;
        s = (t < G) ? __ldcg(&am->sum[t]) : 0.0f;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
            mtp_am_merge(v, bi, s, ov, oi, os);
        }
        if (lane == 0) { s_v[warp] = v; s_i[warp] = bi; s_s[warp] = s; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        v = s_v[0]; bi = s_i[0]; s = s_s[0];
        for (int w = 1; w < 4; ++w) mtp_am_merge(v, bi, s, s_v[w], s_i[w], s_s[w]);
        const int32_t tok = id_map ? id_map[bi] : bi;
        const float p = 1.0f / s;
        out_ids[0] = tok;
        out_sub[0] = bi;
        out_prob[0] = p;
        am->cnt = 0u;
        s_tok = tok;
    }
    __syncthreads();
    // the next step's embedding row: issued now, stored after the host ring is updated (its latency hides behind the fence)
    uint4 row = make_uint4(0, 0, 0, 0);
    if (emb_dst) row = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(s_tok) * kHidden)[threadIdx.x];
    if (threadIdx.x == 0) {   // step end: publish this step to the host ring
        MtpDraftOut* out = ring + st->cycle % kMtpOutRing;
        const float p = out_prob[0];
        const float cum = (step == 0) ? p : st->cum * p;
        st->cum = cum;
        if (step == 0) st->n = 1;
        else st->n = step + 1;
        st->steps = step + 1;
        out->tokens[step] = out_ids[0];
        out->conf[step] = p;
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&out->ready) = ((st->cycle + 1u) << 4) | static_cast<uint32_t>(step + 1);
    }
    if (emb_dst) reinterpret_cast<uint4*>(emb_dst)[threadIdx.x] = row;
}

// ---------------- draft head + shared expert helpers ----------------
// Persistent-warp LM-head GEMV over the reduced draft vocabulary: logits[row] = W[row, 2048] . x (the CHAIN order of win_gemv: lane l owns the 8-element
// chunks l, l + 32, ..., one fmaf chain, xor-butterfly), W streamed through L1 without allocating.
__device__ __forceinline__ uint4 mtp_ldg_stream(const uint4* p) {
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__launch_bounds__(256, 2)
__global__ void mtp_head_gemv_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gw = blockIdx.x * 8 + warp;
    const int nw = gridDim.x * 8;

    float4 xr[16];
    const float4* x4 = reinterpret_cast<const float4*>(x);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        xr[2 * k] = x4[2 * (lane + 32 * k)];
        xr[2 * k + 1] = x4[2 * (lane + 32 * k) + 1];
    }
    for (int row = gw; row < rows; row += nw) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 2048);
        uint4 wv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) wv[k] = mtp_ldg_stream(wr + lane + 32 * k);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = mtp_chain8(wv[k], xr[2 * k], xr[2 * k + 1], acc);
        acc = mtp_warp_sum(acc);
        if (lane == 0) y[row] = acc;
    }
}

int mtp_head_grid() {
    static PerDevice<int> grid;
    return grid.get([](int dev) {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        const int g = (sms > 0 ? sms : 170) * 2;
        return g > 1024 ? 1024 : g;
    });
}

// mid[r] = silu(gate[r] . x) * (up[r] . x) for the shared expert (raw BF16 [512, 2048] each), one launch. Grid 128 blocks x 4 warps.
__global__ void mtp_shared_gate_up_silu_kernel(const uint16_t* __restrict__ w_gate, const uint16_t* __restrict__ w_up,
                                               const float* __restrict__ x, float* __restrict__ mid_out, int inter_dim, int hidden_dim) {
    __shared__ float4 s_x[512];  // 2048 floats = 8 KiB
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < (hidden_dim >> 2); i += blockDim.x) s_x[i] = x4[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= inter_dim) return;

    const uint4* wg = reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(row) * hidden_dim);
    const uint4* wu = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(row) * hidden_dim);
    const int n_vec8 = hidden_dim >> 3;

    float ag = 0.0f, au = 0.0f;
    for (int i = lane; i < n_vec8; i += 32) {
        const uint4 vg = wg[i];
        const uint4 vu = wu[i];
        const float4 xa = s_x[2 * i];
        const float4 xb = s_x[2 * i + 1];
        ag = mtp_chain8(vg, xa, xb, ag);
        au = mtp_chain8(vu, xa, xb, au);
    }
    ag = mtp_warp_sum(ag);
    au = mtp_warp_sum(au);
    if (lane == 0) mid_out[row] = (ag / (1.0f + __expf(-ag))) * au;
}

__global__ void mtp_publish_kernel(int k, DraftState* __restrict__ st, const int32_t* __restrict__ tok, MtpDraftOut* __restrict__ ring) {
    MtpDraftOut* out = ring + st->cycle % kMtpOutRing;
    const uint32_t cycle = st->cycle + 1u;
    st->cycle = cycle;
    out->n = st->n;
    out->steps = st->steps;
    for (int s = 0; s < k; ++s) out->tokens[s] = tok[s];
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(&out->seq) = cycle;
}

// ---------------- commit (catch-up of rows first .. T-1; j = row - first) ----------------
// row 0: the cycle's anchor and the carried residual; row r >= 1: draft token r-1 and the target residual of row r-1
__global__ void __launch_bounds__(256) mtp_commit_embed_kernel(const uint16_t* __restrict__ embed, const int32_t* __restrict__ anchor,
                                                               const int32_t* __restrict__ draft, int first,
                                                               uint16_t* __restrict__ dst) {
    const int j = blockIdx.x, r = first + j;
    const int tok = (r == 0) ? anchor[0] : draft[r - 1];
    const uint4* src = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(tok) * kHidden);
    reinterpret_cast<uint4*>(dst + static_cast<size_t>(j) * kHidden)[threadIdx.x] = src[threadIdx.x];
}

// mtp_pre_fc_norms (the reference kernel), one (embedding, hidden) block pair per row
__global__ void __launch_bounds__(256) mtp_commit_norms_kernel(const uint16_t* __restrict__ emb, const float* __restrict__ last_R,
                                                               const float* __restrict__ residual, int first,
                                                               const uint16_t* __restrict__ w_emb, const uint16_t* __restrict__ w_hid,
                                                               float* __restrict__ out_emb, float* __restrict__ out_hid, float eps) {
    __shared__ float s_sum[8];
    const bool do_hid = (blockIdx.x == 1);
    const int j = blockIdx.y, r = first + j;
    const int dim = do_hid ? kHcDim : kHidden;
    const float* prev_R = (r == 0) ? last_R : residual + static_cast<size_t>(r - 1) * kHcDim;
    const uint16_t* e = emb + static_cast<size_t>(j) * kHidden;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = do_hid ? prev_R[d] : mtp_bf16(e[d]);
        sq += v * v;
    }
    sq = mtp_warp_sum(sq);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
        tot = mtp_warp_sum(tot);
        if (threadIdx.x == 0) s_sum[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    if (do_hid) {
        float* o = out_hid + static_cast<size_t>(j) * kHcDim;
        for (int d = threadIdx.x; d < kHcDim; d += blockDim.x) o[d] = prev_R[d] * inv * (1.0f + mtp_bf16(w_hid[d]));
    } else {
        float* o = out_emb + static_cast<size_t>(j) * kHidden;
        for (int d = threadIdx.x; d < kHidden; d += blockDim.x) o[d] = mtp_bf16(e[d]) * inv * (1.0f + mtp_bf16(w_emb[d]));
    }
}

// the K / V half of qsa_norm_rope_append_devpos_kernel: block (head, row)
template <int KV, class Addr>
__global__ void __launch_bounds__(256) mtp_commit_kv_kernel(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                                            const uint16_t* __restrict__ k_norm, const float* __restrict__ cos_tab,
                                                            const float* __restrict__ sin_tab, const RopeMap* __restrict__ rope, Addr addr,
                                                            const int32_t* __restrict__ d_pos, int first, float eps) {
    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    const int h = blockIdx.x, j = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = d_pos[0] + first + j;

    const float x = k_in[static_cast<size_t>(j) * 512 + h * 256 + d];
    float sq = mtp_warp_sum(x * x);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 8) ? s_red[d] : 0.0f;
        tot = mtp_warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    const float gamma = 1.0f + mtp_bf16(k_norm[d]);
    {
        float nv = x * inv_rms * gamma;
        if constexpr (KV == KV_PAIR) nv = kv_pair_normed_k(addr.v.dtype, nv);
        else if constexpr (KV >= KV_FP8) nv = kv_round_bf16(nv);
        s_buf[d] = nv;
    }
    __syncthreads();
    float out_val = s_buf[d];
    if (d < 64) {
        float rc, rs;
        rope_cs(cos_tab, sin_tab, rope, pos, d & 31, rc, rs);
        if (d < 32) out_val = s_buf[d] * rc - s_buf[d + 32] * rs;
        else out_val = s_buf[d - 32] * rs + s_buf[d] * rc;
    }
    if constexpr (KV == KV_PAIR) kv_store_pair(addr, kMtpKvLayer, pos, h, d, out_val, v_in[static_cast<size_t>(j) * 512 + h * 256 + d]);
    else {
        kv_store_elem<KV>(reinterpret_cast<uint16_t*>(addr.k_row(kMtpKvLayer, pos, h)), 0, d, out_val);
        kv_store_elem<KV>(reinterpret_cast<uint16_t*>(addr.v_row(kMtpKvLayer, pos, h)), 0, d, v_in[static_cast<size_t>(j) * 512 + h * 256 + d]);
    }
}

// Indexer state for the kept rows (qsa_idx_append_and_qnorm_devpos_kernel, K block, rows in order), then the carried
// residual, anchor and positions. `restore`: this cycle drafted, so the tail snapshot taken after step 0 comes back first.
template <class Addr>
__global__ void __launch_bounds__(128) mtp_commit_state_kernel(const float* __restrict__ idx_qk, const uint16_t* __restrict__ idx_k_norm,
                                                               const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
                                                               const RopeMap* __restrict__ rope, float* __restrict__ tail, const float* __restrict__ snap,
                                                               Addr addr, const float* __restrict__ residual,
                                                               float* __restrict__ last_R, const int32_t* __restrict__ d_n_keep,
                                                               const int32_t* __restrict__ d_next_anchor, int32_t* __restrict__ anchor,
                                                               int32_t* __restrict__ d_pos, int first, int T, int restore, float eps) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    __shared__ int s_nk, s_pos;
    const int d = threadIdx.x;
    if (d == 0) {
        const int n = d_n_keep[0];
        s_nk = n < 1 ? 1 : (n > T ? T : n);
        s_pos = d_pos[0];
    }
    if (restore) {
#pragma unroll
        for (int s = 0; s < 4; ++s) tail[s * 128 + d] = snap[s * 128 + d];
    }
    __syncthreads();
    const int nk = s_nk, pos0 = s_pos;
    for (int r = first; r < nk; ++r) {
        const int pos = pos0 + r;
        const int slot = pos & 3;
        const float kv = idx_qk[static_cast<size_t>(r - first) * 640 + 512 + d];
        tail[slot * 128 + d] = kv;
        if (slot != 3) continue;
        const float mean_k = 0.25f * (tail[0 * 128 + d] + tail[1 * 128 + d] + tail[2 * 128 + d] + kv);
        float sq = mtp_warp_sum(mean_k * mean_k);
        __syncthreads();
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float tot = (d < 4) ? s_red[d] : 0.0f;
            tot = mtp_warp_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        s_buf[d] = mean_k * s_red[0] * (1.0f + mtp_bf16(idx_k_norm[d]));
        __syncthreads();
        const int blk_pos = pos & ~3;
        float out_v = s_buf[d];
        if (d < 64) {
            float rc, rs;
            rope_cs(cos_tab, sin_tab, rope, blk_pos, d & 31, rc, rs);
            if (d < 32) out_v = s_buf[d] * rc - s_buf[d + 32] * rs;
            else out_v = s_buf[d - 32] * rs + s_buf[d] * rc;
        }
        addr.idx_block(kMtpKvLayer, pos >> 2)[d] = out_v;
    }
    const float* src = residual + static_cast<size_t>(nk - 1) * kHcDim;
    for (int i = d; i < kHcDim; i += 128) last_R[i] = src[i];
    if (d == 0) anchor[0] = d_next_anchor[0];
    if (d < 8) d_pos[d] = pos0 + nk + d;
}

__global__ void mtp_set_pos_kernel(int pos, int32_t* d_pos) {
    for (int s = 0; s < 8; ++s) d_pos[s] = pos + s;
}

__global__ void mtp_reset_kernel(int32_t anchor_tok, int pos, int32_t* anchor, int32_t* d_pos) {
    anchor[0] = anchor_tok;
    for (int s = 0; s < 8; ++s) d_pos[s] = pos + s;
}

}  // namespace

MtpDrafter::~MtpDrafter() { release(); }

void MtpDrafter::release() {
    for (int k = 0; k <= kMtpMaxK; ++k) {
        if (exec_[k]) cudaGraphExecDestroy(exec_[k]);
        if (graph_[k]) cudaGraphDestroy(graph_[k]);
        exec_[k] = nullptr;
        graph_[k] = nullptr;
    }
    if (qsa_ws_ok_) { qsa_window_scratch_destroy(qsa_ws_); qsa_ws_ok_ = false; }
    for (void* p : {static_cast<void*>(d_tail_), static_cast<void*>(d_snap_tail_), static_cast<void*>(d_last_R_), static_cast<void*>(d_anchor_), static_cast<void*>(d_pos_),
                    d_state_, d_am_scratch_, static_cast<void*>(d_tokens_), static_cast<void*>(d_sub_), static_cast<void*>(d_conf_), static_cast<void*>(ws_),
                    static_cast<void*>(d_emb_), static_cast<void*>(d_sel_blocks_), static_cast<void*>(cws_), static_cast<void*>(c_emb_),
                    static_cast<void*>(d_pf_tok_), static_cast<void*>(d_count_)}) {
        if (p) cudaFree(p);
    }
    d_tail_ = d_snap_tail_ = d_last_R_ = d_conf_ = ws_ = cws_ = nullptr;
    d_anchor_ = d_pos_ = d_tokens_ = d_sub_ = d_sel_blocks_ = nullptr;
    d_state_ = d_am_scratch_ = nullptr;
    d_emb_ = c_emb_ = nullptr;
    d_pf_tok_ = d_count_ = nullptr;
    if (h_out_) cudaFreeHost(h_out_);
    h_out_ = d_out_ = nullptr;
    if (side_) cudaStreamDestroy(side_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    side_ = nullptr;
    ev_fork_ = ev_join_ = nullptr;
    if (groups_.groups) free_expert_groups(groups_);
    if (persist_bytes_) {   // give the L2 set-aside back
        cudaCtxResetPersistingL2Cache();
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        persist_bytes_ = 0;
    }
    max_k_ = 0;
}

// Access-policy window over the LAST `bytes` of the draft head (0 clears it). Kernels launched on `st` while it is set read that
// range with the persisting property (hit ratio 1: the range never exceeds the set-aside).
void MtpDrafter::set_persist_window(cudaStream_t st, size_t bytes) const {
    cudaStreamAttrValue a{};
    const size_t head_bytes = static_cast<size_t>(cfg_.n_head) * kHidden * 2;
    a.accessPolicyWindow.base_ptr = reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(cfg_.d_head)) + (head_bytes - bytes);
    a.accessPolicyWindow.num_bytes = bytes;
    a.accessPolicyWindow.hitRatio = 1.0f;
    a.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &a);
}

bool MtpDrafter::init(const MtpConfig& cfg, std::string& err) {
    release();
    cfg_ = cfg;
    persist_bytes_ = 0;
    if (cfg_.l2_persist_bytes > 0) {
        int dev = 0, maxp = 0, maxw = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maxp, cudaDevAttrMaxPersistingL2CacheSize, dev);
        cudaDeviceGetAttribute(&maxw, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        size_t want = cfg_.l2_persist_bytes;
        if (want > static_cast<size_t>(maxp)) want = static_cast<size_t>(maxp);
        if (want > static_cast<size_t>(maxw)) want = static_cast<size_t>(maxw);
        const size_t head_bytes = static_cast<size_t>(cfg.n_head) * kHidden * 2;
        if (want > head_bytes) want = head_bytes;
        if (want > 0 && cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want) == cudaSuccess) persist_bytes_ = want;
        else cudaGetLastError();
    }
    const MtpWM* w = cfg.weights;
    if (!w || !w->loaded) { err = "MtpDrafter: MTP weights not loaded"; return false; }
    const LayerWM& l = w->layer;
    for (const WeightMatrix* m : {&w->pre_fc_norm_emb, &w->pre_fc_norm_hid, &w->fc_embedding, &w->fc_hidden, &w->final_hc.norm,
                                  &w->final_hc.down, &w->final_hc.up, &l.attn_hc.norm, &l.attn_hc.down, &l.attn_hc.up, &l.attn_hc.inject,
                                  &l.mlp_hc.norm, &l.mlp_hc.down, &l.mlp_hc.up, &l.mlp_hc.inject, &l.qsa.q_proj, &l.qsa.k_proj,
                                  &l.qsa.v_proj, &l.qsa.o_proj, &l.qsa.q_norm, &l.qsa.k_norm, &l.qsa.idx_qk_proj, &l.qsa.idx_q_norm,
                                  &l.qsa.idx_k_norm, &l.router_gate, &l.sh_gate, &l.sh_up, &l.sh_down, &l.sh_router}) {
        if (!m->valid() || m->codec() != Codec::RawBf16) { err = "MtpDrafter: every MTP tensor must be a valid raw BF16 matrix"; return false; }
    }
    if (!cfg.d_rope_cos || !cfg.d_rope_sin || !cfg.d_embed || !cfg.d_head || !cfg.d_head_ids || cfg.n_head <= 0 || cfg.max_seq <= 0 ||
        !cfg.d_residual || !cfg.d_next_anchor) { err = "MtpDrafter: incomplete config"; return false; }
    const bool kv_ok = cfg.kv.is_tiered()
                           ? (cfg.kv.n_layers >= kKvLayersWithMtp && cfg.kv.idx_slot_base != nullptr && cfg.kv.max_pg64 > 0)
                           : (cfg.kv.page_base && cfg.kv.tpp >= 4 && cfg.kv.layer_bytes > 0 &&
                              cfg.kv.page_bytes >= static_cast<uint64_t>(kKvLayersWithMtp) * cfg.kv.layer_bytes);
    if (!kv_ok) {
        err = "MtpDrafter: needs the paged/tiered KV view created with kKvLayersWithMtp layers (kv/paged_kv.hpp)";
        return false;
    }
    if (!pool_supported(cfg.cache) || !cfg.cache.pool_state) { err = "MtpDrafter: needs the device-mode exclusive + freq expert cache"; return false; }
    if (!alloc_expert_groups(groups_, err)) return false;
    groups_.codec = static_cast<uint8_t>(w->expert_codec);   // the file's routed-expert codec (the MTP layer's experts)
    if (!wm_expert_kernels_ready(w->expert_codec)) {
        err = std::string("MtpDrafter: the routed-expert codec ") + expert_codec_name(w->expert_codec) +
              " of this model file has no window kernels in this build yet (not available yet)";
        return false;
    }
    max_blocks_ = cfg.max_seq / kQsaIdxBlock + 2;

    device_bytes_ = 0;
    auto dev = [&](auto*& p, size_t bytes) { device_bytes_ += bytes; return cudaMalloc(reinterpret_cast<void**>(&p), bytes) == cudaSuccess; };
    // workspace: one float arena, carved with 16-float alignment
    const size_t sizes[] = {kHcDim, kHidden, 16, kHidden, kHcDim, 8192, 512, 512, 640, 16 * 256, 4 * 128,
                            static_cast<size_t>(max_blocks_), kSplitWsFloats, 4096, kHidden, 256, 512, kHidden, 16, 8 * kHidden,
                            static_cast<size_t>(cfg.n_head), kHcDim};
    float** slots[] = {&d_R_, &d_mixed_, &d_inject_, &d_fc_e_, &d_fc_h_, &d_qkv_, &d_k_, &d_v_, &d_idx_qk_, &d_qrot_,
                       &d_idx_qrot_, &d_idx_scores_, &d_split_ws_, &d_attn_y_, &d_block_out_, &d_router_, &d_sh_mid_, &d_sh_out_,
                       &d_sh_router_, &d_parts_, &d_logits_, &d_R2_};
    const size_t csizes[] = {kHidden, kHcDim, kHcDim, 512, 512, 640};
    float** cslots[] = {&c_mixed_, &c_xn_, &c_R_, &c_k_, &c_v_, &c_idx_};
    size_t total = 0, ctotal = 0;
    for (size_t n : sizes) total += (n + 63) & ~size_t(63);
    for (size_t n : csizes) ctotal += (kPoolMaxT * n + 63) & ~size_t(63);
    const bool ok = dev(d_tail_, 4 * 128 * 4) && dev(d_snap_tail_, 4 * 128 * 4) && dev(d_last_R_, kHcDim * 4) && dev(d_anchor_, 4) &&
                    dev(d_pos_, 8 * 4) && dev(d_state_, sizeof(DraftState)) && dev(d_am_scratch_, sizeof(MtpArgmaxScratch)) &&
                    dev(d_tokens_, 8 * 4) && dev(d_sub_, 8 * 4) &&
                    dev(d_conf_, 8 * 4) && dev(ws_, total * 4) && dev(d_emb_, kHidden * 2) && dev(d_sel_blocks_, kQsaIdxTopBlocks * 4) &&
                    dev(cws_, ctotal * 4) && dev(c_emb_, kPoolMaxT * kHidden * 2) && dev(d_pf_tok_, static_cast<size_t>(cfg.max_seq) * 4) &&
                    dev(d_count_, 9 * 4);
    if (!ok || !qsa_window_scratch_create_mtp(qsa_ws_, cfg.max_seq, cfg.d_rope_cos, cfg.d_rope_sin, d_tail_) ||
        cudaHostAlloc(&h_out_, sizeof(MtpDraftOut) * kMtpOutRing, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_out_, h_out_, 0) != cudaSuccess) {
        err = "MtpDrafter: allocation failed";
        cudaGetLastError();
        return false;
    }
    qsa_ws_.rope_map = cfg.d_rope_map;
    qsa_ws_ok_ = true;
    if (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "MtpDrafter: stream / event creation failed";
        cudaGetLastError();
        return false;
    }
    float* p = ws_;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) { *slots[i] = p; p += (sizes[i] + 63) & ~size_t(63); }
    p = cws_;
    for (size_t i = 0; i < sizeof(csizes) / sizeof(csizes[0]); ++i) { *cslots[i] = p; p += (kPoolMaxT * csizes[i] + 63) & ~size_t(63); }
    std::memset(h_out_, 0, sizeof(MtpDraftOut) * kMtpOutRing);
    drafts_ = 0;
    cudaMemset(d_state_, 0, sizeof(DraftState));
    cudaMemset(d_am_scratch_, 0, sizeof(MtpArgmaxScratch));
    cudaMemset(ws_, 0, total * 4);
    cudaMemset(d_tokens_, 0, 8 * 4);
    cudaMemset(d_conf_, 0, 8 * 4);
    const int32_t counts[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    cudaMemcpy(d_count_, counts, sizeof(counts), cudaMemcpyHostToDevice);
    reset(0, 0, nullptr);
    cudaStreamSynchronize(nullptr);
    return true;
}

void MtpDrafter::reset(int32_t anchor, int pos, cudaStream_t s) {
    if (pos == 0) {
        cudaMemsetAsync(d_last_R_, 0, kHcDim * 4, s);
        cudaMemsetAsync(d_tail_, 0, 4 * 128 * 4, s);
        cudaMemsetAsync(d_snap_tail_, 0, 4 * 128 * 4, s);
    }
    mtp_reset_kernel<<<1, 1, 0, s>>>(anchor, pos, d_anchor_, d_pos_);
    drafted_ = false;
}

// One draft step. Independent branches run on side_ between fork() and join(): fc_embedding | fc_hidden,
// q_proj | k, v, indexer, and shared expert | router -> plan -> routed experts.
void MtpDrafter::record_step(int s, int k, cudaStream_t st) {
    const MtpWM& w = *cfg_.weights;
    const LayerWM& l = w.layer;
    const float eps = kRmsEps;
    const int32_t* d_pos = d_pos_ + s;
    auto fork = [&] {
        cudaEventRecord(ev_fork_, st);
        cudaStreamWaitEvent(side_, ev_fork_, 0);
    };
    auto join = [&] {
        cudaEventRecord(ev_join_, side_);
        cudaStreamWaitEvent(st, ev_join_, 0);
    };

    // The step's residual: the even steps' in d_R_, the odd steps' in d_R2_. The fused fc kernel reads the whole hidden input in every block
    // (its norms) and writes 8 rows a block: reading and writing one buffer let a fast block's rows reach a slower block's input (steps >= 1).
    float* const R = (s & 1) ? d_R2_ : d_R_;
    const float* const R_in = s == 0 ? d_last_R_ : ((s & 1) ? d_R_ : d_R2_);
    // steps >= 1: the argmax kernel of the previous step already gathered this step's embedding
    if (s == 0) mtp_embed_kernel<<<1, 256, 0, st>>>(cfg_.d_embed, s == 0 ? d_anchor_ : d_tokens_ + (s - 1), d_emb_);
    mtp_fc_fused_kernel<<<kHidden / kFcRowsPerBlock, 256, 0, st>>>(d_emb_, R_in, w.pre_fc_norm_emb.raw_bf16(),
                                                                  w.pre_fc_norm_hid.raw_bf16(), w.fc_embedding.raw_bf16(),
                                                                  w.fc_hidden.raw_bf16(), R, eps);
    mark("embed + pre-fc + fc + fuse");

    win_hc_read(R, l.attn_hc, WeightMatrix(), d_mixed_, d_inject_, 1, eps, st);
    mark("hc_read attn");
    fork();
    mtp_kvi_gemv_kernel<<<(512 + 512 + 640) / 8, 256, 0, side_>>>(l.qsa.k_proj.raw_bf16(), l.qsa.v_proj.raw_bf16(), l.qsa.idx_qk_proj.raw_bf16(),
                                                                   d_mixed_, d_k_, d_v_, d_idx_qk_);
    win_qsa_mtp_index(l.qsa, cfg_.kv, kMtpKvLayer, d_idx_qk_, d_tail_, &qsa_ws_, d_pos, eps, side_);
    // after step 0 the indexer tail holds exactly the committed rows + the anchor: the commit starts from here
    if (s == 0) cudaMemcpyAsync(d_snap_tail_, d_tail_, 4 * 128 * 4, cudaMemcpyDeviceToDevice, side_);
    win_gemv(l.qsa.q_proj, d_mixed_, kHidden, d_qkv_, 8192, 1, st);
    join();
    win_qsa_mtp_attend(l.qsa, cfg_.kv, kMtpKvLayer, d_qkv_, d_k_, d_v_, &qsa_ws_, d_pos, d_attn_y_, eps, st);
    mark("q/k/v/idx proj + indexer + append + attend");
    win_gemv(l.qsa.o_proj, d_attn_y_, 4096, d_block_out_, kHidden, 1, st);
    win_hc_write_read(R, d_block_out_, l.mlp_hc, WeightMatrix(), d_mixed_, d_inject_, 1, eps, st);
    mark("o_proj + hc_write_read");

    fork();
    mtp_shared_gate_up_silu_kernel<<<(kMoeInter + 3) / 4, 128, 0, side_>>>(l.sh_gate.raw_bf16(), l.sh_up.raw_bf16(), d_mixed_, d_sh_mid_, kMoeInter, kHidden);
    win_gemv(l.sh_down, d_sh_mid_, kMoeInter, d_sh_out_, kHidden, 1, side_);
    win_gemv(l.sh_router, d_mixed_, kHidden, d_sh_router_, 1, 1, side_);
    win_gemv(l.router_gate, d_mixed_, kHidden, d_router_, kNumExperts, 1, st);
    const int parity = s & 1;
    pool_.plan_window(cfg_.cache, kPoolDraftLayer, 1, d_router_, PlanConfig{}, groups_, st);
    mark("router + plan");
    win_experts(groups_, 0, d_mixed_, d_parts_, 1, st);
    pool_.launch_fill(cfg_.cache, groups_, parity, st);
    win_experts(groups_, 1, d_mixed_, d_parts_, 1, st);
    pool_.launch_writeback(cfg_.cache, parity, st);
    join();
    mark("experts + fill (+ shared)");
    win_combine(d_parts_, groups_.top_w, d_sh_out_, d_sh_router_, d_inject_, R, 1, st);
    mark("combine");

    win_hc_read(R, w.final_hc, WeightMatrix(), d_mixed_, nullptr, 1, eps, st);
    mark("final hc");
    // persistent-warp head kernel: the per-row FMA chain and warp reduction of win_gemv
    if (persist_bytes_) set_persist_window(st, persist_bytes_);
    mtp_head_gemv_kernel<<<mtp_head_grid(), 256, 0, st>>>(cfg_.d_head, d_mixed_, d_logits_, cfg_.n_head);
    if (persist_bytes_) set_persist_window(st, 0);
    mtp_head_argmax_step_kernel<<<kAmBlocks, 256, 0, st>>>(d_logits_, cfg_.n_head, cfg_.d_head_ids, d_tokens_ + s, d_sub_ + s, d_conf_ + s, s, k,
                                                           static_cast<DraftState*>(d_state_), d_out_, cfg_.d_embed,
                                                           s + 1 < k ? d_emb_ : nullptr, static_cast<MtpArgmaxScratch*>(d_am_scratch_));
    mark("draft head + argmax + step end");
}

namespace {
size_t count_nodes(cudaGraph_t g) {
    size_t n = 0;
    cudaGraphGetNodes(g, nullptr, &n);
    return n;
}
}  // namespace

bool MtpDrafter::capture_draft(int max_k, cudaStream_t s) {
    if (max_k < 1 || max_k > kMtpMaxK) { err_ = "capture_draft: max_k out of range"; return false; }
    auto fail = [&](const char* what, cudaError_t e) {
        err_ = std::string("capture_draft: ") + what + ": " + cudaGetErrorString(e);
        cudaGraph_t g = nullptr;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) cudaStreamEndCapture(s, &g);
        cudaGetLastError();
        return false;
    };
#define MTP_TRY(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) return fail(#x, e_); } while (0)
    MTP_TRY(cudaStreamSynchronize(s));
    for (int k = 1; k <= max_k; ++k) {
        if (exec_[k]) continue;
        cudaGraph_t top = nullptr;
        MTP_TRY(cudaGraphCreate(&top, 0));
        graph_[k] = top;
        // Every step always runs (the controller sizes the window), so the k steps are one straight-line capture. An IF node costs ~70 us of
        // conditional-launch latency per step (nsys, real engine), more than a whole step's small kernels.
        auto capture = [&](cudaGraph_t g, auto&& record) -> cudaError_t {
            cudaError_t e = cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
            if (e != cudaSuccess) return e;
            record();
            const cudaError_t le = cudaGetLastError();
            cudaGraph_t out = nullptr;
            const cudaError_t ee = cudaStreamEndCapture(s, &out);
            return le != cudaSuccess ? le : ee;
        };
        MTP_TRY(capture(top, [&] {
            for (int j = 0; j < k; ++j) record_step(j, k, s);
            mtp_publish_kernel<<<1, 1, 0, s>>>(k, static_cast<DraftState*>(d_state_), d_tokens_, d_out_);
            pool_.launch_prepick_incremental(cfg_.cache, groups_, s);
        }));
        nodes_[k] = count_nodes(top);
        MTP_TRY(cudaGraphInstantiate(&exec_[k], top, 0));
    }
#undef MTP_TRY
    max_k_ = max_k > max_k_ ? max_k : max_k_;
    return true;
}

void MtpDrafter::launch_draft(int k, cudaStream_t s) {
    if (k < 1 || k > max_k_ || !exec_[k]) { err_ = "launch_draft: no graph for this k"; return; }
    const cudaError_t e = cudaGraphLaunch(exec_[k], s);
    if (e != cudaSuccess) { err_ = std::string("launch_draft: ") + cudaGetErrorString(e); return; }
    drafted_ = true;
    ++drafts_;
}

void MtpDrafter::record_rows(const Rows& rows, int T, bool drafted, cudaStream_t s) {
    const MtpWM& w = *cfg_.weights;
    const LayerWM& l = w.layer;
    const float eps = kRmsEps;
    const int first = drafted ? 1 : 0;       // row 0 of a drafted cycle was written exactly by draft step 0
    const int m = T - first;
    const int32_t* d_pos = d_pos_;
    if (m > 0) {
        mtp_commit_embed_kernel<<<m, 256, 0, s>>>(cfg_.d_embed, rows.tok0, rows.rest, first, c_emb_);
        mtp_commit_norms_kernel<<<dim3(2, m), 256, 0, s>>>(c_emb_, d_last_R_, rows.residual, first, w.pre_fc_norm_emb.raw_bf16(),
                                                           w.pre_fc_norm_hid.raw_bf16(), c_mixed_, c_xn_, eps);
        // the draft step's arithmetic (draft/mtp_rows.cuh: its fused SIMT chains, the weights once for every row), so a row committed here has the
        // values the draft step gives the same row
        mtp_fc_rows_kernel<<<kHidden / 8, 256, 0, s>>>(c_mixed_, c_xn_, w.fc_embedding.raw_bf16(), w.fc_hidden.raw_bf16(), c_R_, m);
        win_hc_read(c_R_, l.attn_hc, WeightMatrix(), c_mixed_, nullptr, m, eps, s);
        mtp_kvi_rows_kernel<<<(512 + 512 + 640) / 8, 256, 0, s>>>(l.qsa.k_proj.raw_bf16(), l.qsa.v_proj.raw_bf16(), l.qsa.idx_qk_proj.raw_bf16(), c_mixed_,
                                                                 c_k_, c_v_, c_idx_, m);
#define MTP_KV(DT, ADDR) case DT: mtp_commit_kv_kernel<DT, ADDR><<<dim3(2, m), 256, 0, s>>>(c_k_, c_v_, l.qsa.k_norm.raw_bf16(), \
            cfg_.d_rope_cos, cfg_.d_rope_sin, cfg_.d_rope_map, ADDR{cfg_.kv}, d_pos, first, eps); break;
        switch (kv_is_pair(cfg_.kv.dtype) ? static_cast<int>(KV_PAIR) : cfg_.kv.dtype) {
            MTP_KV(KV_BF16, KvAddrPaged) MTP_KV(KV_FP16, KvAddrPaged) MTP_KV(KV_FP8, KvAddrPaged) MTP_KV(KV_NVFP4, KvAddrPaged) MTP_KV(KV_PAIR, KvAddrPair)
        }
#undef MTP_KV
    }
    mtp_commit_state_kernel<KvAddrPaged><<<1, 128, 0, s>>>(c_idx_, l.qsa.idx_k_norm.raw_bf16(), cfg_.d_rope_cos, cfg_.d_rope_sin, cfg_.d_rope_map, d_tail_,
                                              d_snap_tail_, KvAddrPaged{cfg_.kv}, rows.residual, d_last_R_, rows.n_keep, rows.next_anchor,
                                              d_anchor_, d_pos_, first, T, drafted ? 1 : 0, eps);
}

void MtpDrafter::record_commit(const int32_t* d_n_keep, int T, bool drafted, cudaStream_t s) {
    record_rows({d_anchor_, d_tokens_, d_n_keep, cfg_.d_next_anchor, cfg_.d_residual}, T, drafted, s);
}

void MtpDrafter::launch_commit(const int32_t* d_n_keep, int T, cudaStream_t s) {
    record_commit(d_n_keep, T, drafted_, s);
    drafted_ = false;
}

bool MtpDrafter::prefill(const float* d_R, const int32_t* tokens, int n, int start_pos, cudaStream_t s) {
    if (n < 0 || start_pos < 0 || start_pos + n > cfg_.max_seq) { err_ = "prefill: positions out of range"; return false; }
    if (n == 0) return true;
    if (start_pos == 0) reset(tokens[0], 0, s);
    else mtp_set_pos_kernel<<<1, 1, 0, s>>>(start_pos, d_pos_);
    // pageable source: staged before the call returns
    if (cudaMemcpyAsync(d_pf_tok_, tokens, static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        err_ = "prefill: token upload failed";
        return false;
    }
    for (int j = 0; j < n; j += kPoolMaxT) {
        const int m = n - j < kPoolMaxT ? n - j : kPoolMaxT;
        // the anchor written by the state kernel is irrelevant here: reset() sets it before the first draft
        record_rows({d_pf_tok_ + j, d_pf_tok_ + j + 1, d_count_ + m, d_pf_tok_ + j, d_R + static_cast<size_t>(j) * kHcDim}, m, false, s);
        if (!err_.empty()) return false;
    }
    drafted_ = false;
    return true;
}

}  // namespace bfuzed
