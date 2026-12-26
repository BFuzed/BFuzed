// The MTP drafter of the requests of a batch. See mtp_batch.hpp.
// The kernels are the ones of draft/mtp_graph.cu (and of its commit) with one change, as window/qsa_batch.cu is to window/qsa_window.cu: whatever
// the single-sequence kernel takes from kernel arguments about ITS sequence (its context buffers, its position, its KV tables, which rows are its
// own) is read from the tables for the row's slot. Every expression, FMA order and reduction tree per row is unchanged, so a row's result is the
// slot's solo result bit for bit: the draft pass keeps the solo step's own kernels' arithmetic (its fused SIMT fc and k / v / indexer chains, with
// the weights loaded once for every row), the commit pass the solo commit's (the same row kernels, draft/mtp_rows.cuh). The row ops (win_gemv, win_hc_*, the experts, win_combine)
// take the rows of every slot in one launch (I1 of window/window_ops.hpp: each row bitwise the row alone).
#include "draft/mtp_batch.hpp"

#include "draft/mtp_graph.hpp"
#include "draft/mtp_rows.cuh"
#include "cache/pool_state.hpp"
#include "kv/kv_batch.hpp"
#include "kv/kv_dtype.cuh"
#include "window/qsa_batch.hpp"
#include "window/window_ops.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace bfuzed {
namespace {
constexpr int kRows = kWinMaxT;   // rows of a draft pass: one a drafting slot (8 slots)
constexpr int kAmBlocks = 64;     // the arg-max partials of a row (mtp_graph.cu)
constexpr int kHeadThreads = 512;

// A slot's context and drafts (device pointers; fixed for the engine's life).
struct MtpSlotDev {
    float* tail;                   // [4][128]
    float* snap;                   // [4][128]
    float* last_R;                 // [8192]
    int32_t* anchor;               // [1]
    int32_t* pos;                  // [8]
    uint32_t* pend;                // [1] a draft ran since the slot's last commit (its tail snapshot holds the committed tail + the anchor's key)
    int32_t* tok;                  // [8] the round's drafts
    int32_t* sub;                  // [8] their rows of the draft head
    float* conf;                   // [8] their top-1 probabilities
    const int32_t* next_anchor;    // the slot's accept record (the window engine's): the anchor after a commit
};

// What a pass graph reads (device; the host writes it before the graph's launch, stream-ordered).
struct MtpPassList {
    int32_t n;                     // rows (= the graph's)
    int32_t step;                  // the draft step of every row
    int32_t slot[kRows];
    int32_t more[kRows];           // 1: the row's chain takes another step after this one (its next embedding is gathered)
};

struct ArgmaxScratch {             // mtp_graph.cu MtpArgmaxScratch, one a row
    float val[kAmBlocks];
    int32_t idx[kAmBlocks];
    float sum[kAmBlocks];
    unsigned int cnt;
};

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float chain8(const uint4 wv, const float4 xa, const float4 xb, float acc) {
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
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void am_merge(float& v, int32_t& i, float& s, float ov, int32_t oi, float os) {
    const float m = fmaxf(v, ov);
    s = s * __expf(v - m) + os * __expf(ov - m);
    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
}

// ---------------- draft pass ----------------
// The pass's segment table (one row a slot) from its list and the slots' positions.
__global__ void mtp_pass_begin_kernel(const MtpPassList* __restrict__ L, const MtpSlotDev* __restrict__ ctx, QsaBatchTab* __restrict__ tab) {
    const int n = L->n, s = L->step;
    if (threadIdx.x == 0) {
        tab->n_rows = n;
        tab->n_seg = n;
    }
    const int i = threadIdx.x;
    if (i < n) {
        const int k = L->slot[i];
        tab->row_seg[i] = i;
        tab->seg_slot[i] = k;
        tab->seg_row0[i] = i;
        tab->seg_n[i] = 1;
        tab->seg_pos0[i] = ctx[k].pos[s];
    }
}

// Step 0: the anchor's embedding row (mtp_embed_kernel); later steps' rows were gathered by the previous step's arg-max.
__global__ void __launch_bounds__(256) mtp_pass_embed_kernel(const MtpPassList* __restrict__ L, const MtpSlotDev* __restrict__ ctx,
                                                             const uint16_t* __restrict__ embed, uint16_t* __restrict__ emb) {
    if (L->step != 0) return;
    const int i = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(ctx[L->slot[i]].anchor[0]) * kHidden);
    reinterpret_cast<uint4*>(emb + static_cast<size_t>(i) * kHidden)[threadIdx.x] = src[threadIdx.x];
}

// mtp_pre_fc_norms of row i (the commit's mtp_commit_norms_kernel = the solo step's fused kernel's norms): the embedding and the hidden input
// (step 0: the slot's carried residual, later: the row's residual of the step before).
__global__ void __launch_bounds__(256) mtp_pass_norms_kernel(const MtpPassList* __restrict__ L, const MtpSlotDev* __restrict__ ctx,
                                                             const uint16_t* __restrict__ emb, const float* __restrict__ R,
                                                             const uint16_t* __restrict__ w_emb, const uint16_t* __restrict__ w_hid,
                                                             float* __restrict__ out_emb, float* __restrict__ out_hid, float eps) {
    __shared__ float s_sum[8];
    const bool do_hid = (blockIdx.x == 1);
    const int i = blockIdx.y;
    const int dim = do_hid ? kHcDim : kHidden;
    const float* prev_R = L->step == 0 ? ctx[L->slot[i]].last_R : R + static_cast<size_t>(i) * kHcDim;
    const uint16_t* e = emb + static_cast<size_t>(i) * kHidden;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = do_hid ? prev_R[d] : bf16f(e[d]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) s_sum[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    if (do_hid) {
        float* o = out_hid + static_cast<size_t>(i) * kHcDim;
        for (int d = threadIdx.x; d < kHcDim; d += blockDim.x) o[d] = prev_R[d] * inv * (1.0f + bf16f(w_hid[d]));
    } else {
        float* o = out_emb + static_cast<size_t>(i) * kHidden;
        for (int d = threadIdx.x; d < kHidden; d += blockDim.x) o[d] = bf16f(e[d]) * inv * (1.0f + bf16f(w_emb[d]));
    }
}

// mtp_shared_gate_up_silu_kernel, row blockIdx.y
__global__ void mtp_shared_gate_up_silu_rows_kernel(const uint16_t* __restrict__ w_gate, const uint16_t* __restrict__ w_up, const float* __restrict__ x_rows,
                                                    float* __restrict__ mid_rows, int inter_dim, int hidden_dim) {
    __shared__ float4 s_x[512];
    const float* x = x_rows + static_cast<size_t>(blockIdx.y) * hidden_dim;
    float* mid_out = mid_rows + static_cast<size_t>(blockIdx.y) * inter_dim;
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
        ag = chain8(vg, xa, xb, ag);
        au = chain8(vu, xa, xb, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) mid_out[row] = (ag / (1.0f + __expf(-ag))) * au;
}

// The draft head over every row (mtp_head_gemv_kernel: the same per-row FMA chain and warp reduction), each weight row read once for all rows.
__global__ void __launch_bounds__(kHeadThreads, 1) mtp_head_rows_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                                                        int rows_w, int n) {
    extern __shared__ __align__(16) float s_x[];   // [n][2048]
    for (int i = threadIdx.x; i < n * (kHidden / 4); i += blockDim.x) reinterpret_cast<float4*>(s_x)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int gw = blockIdx.x * warps + warp;
    const int nw = gridDim.x * warps;
    for (int row = gw; row < rows_w; row += nw) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 2048);
        uint4 wv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) wv[k] = ldg_stream(wr + lane + 32 * k);
        for (int t = 0; t < n; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * kHidden);
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc = chain8(wv[k], x4[2 * (lane + 32 * k)], x4[2 * (lane + 32 * k) + 1], acc);
            acc = warp_sum(acc);
            if (lane == 0) y[static_cast<size_t>(t) * rows_w + row] = acc;
        }
    }
}

// mtp_head_argmax_step_kernel of row blockIdx.y: the token, its head row and its probability into the slot's drafts, then the next step's
// embedding row when the row's chain goes on.
__global__ void __launch_bounds__(256) mtp_argmax_rows_kernel(const float* __restrict__ logits_rows, int n, const int32_t* __restrict__ id_map,
                                                              const MtpPassList* __restrict__ L, const MtpSlotDev* __restrict__ ctx,
                                                              const uint16_t* __restrict__ embed, uint16_t* __restrict__ emb_rows,
                                                              ArgmaxScratch* __restrict__ am_rows) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_s[8];
    __shared__ unsigned int s_last;
    __shared__ int32_t s_tok;
    const int r = blockIdx.y;
    const float* logits = logits_rows + static_cast<size_t>(r) * n;
    ArgmaxScratch* am = am_rows + r;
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
        am_merge(v, bi, s, ov, oi, os);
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
            am_merge(v, bi, s, ov, oi, os);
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
            am_merge(v, bi, s, ov, oi, os);
        }
        if (lane == 0) { s_v[warp] = v; s_i[warp] = bi; s_s[warp] = s; }
    }
    __syncthreads();
    const int step = L->step;
    const MtpSlotDev& c = ctx[L->slot[r]];
    if (threadIdx.x == 0) {
        v = s_v[0]; bi = s_i[0]; s = s_s[0];
        for (int w = 1; w < 4; ++w) am_merge(v, bi, s, s_v[w], s_i[w], s_s[w]);
        const int32_t tok = id_map ? id_map[bi] : bi;
        c.tok[step] = tok;
        c.sub[step] = bi;
        c.conf[step] = 1.0f / s;
        am->cnt = 0u;
        s_tok = tok;
    }
    __syncthreads();
    if (L->more[r]) {
        const uint4 row = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(s_tok) * kHidden)[threadIdx.x];
        reinterpret_cast<uint4*>(emb_rows + static_cast<size_t>(r) * kHidden)[threadIdx.x] = row;
    }
}

// ---------------- commit (a batch window's rows, or a secondary slot's prompt rows) ----------------
// Row r of the pass: the window's token of the row (a segment's anchor, then its drafts).
__global__ void __launch_bounds__(256) mtp_commit_embed_rows_kernel(const uint16_t* __restrict__ embed, const int32_t* __restrict__ tokens,
                                                                    uint16_t* __restrict__ dst) {
    const int r = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(embed + static_cast<size_t>(tokens[r]) * kHidden);
    reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * kHidden)[threadIdx.x] = src[threadIdx.x];
}

// mtp_commit_norms_kernel of row r: its hidden input is the residual of the row before in its segment, or its slot's carried residual for the first.
__global__ void __launch_bounds__(256) mtp_commit_norms_rows_kernel(const QsaBatchTab* __restrict__ tab, const MtpSlotDev* __restrict__ ctx,
                                                                    const uint16_t* __restrict__ emb, const float* __restrict__ R,
                                                                    const uint16_t* __restrict__ w_emb, const uint16_t* __restrict__ w_hid,
                                                                    float* __restrict__ out_emb, float* __restrict__ out_hid, float eps) {
    __shared__ float s_sum[8];
    const bool do_hid = (blockIdx.x == 1);
    const int r = blockIdx.y;
    const int sg = tab->row_seg[r];
    const int j = r - tab->seg_row0[sg];
    const int dim = do_hid ? kHcDim : kHidden;
    const float* prev_R = (j == 0) ? ctx[tab->seg_slot[sg]].last_R : R + static_cast<size_t>(r - 1) * kHcDim;
    const uint16_t* e = emb + static_cast<size_t>(r) * kHidden;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = do_hid ? prev_R[d] : bf16f(e[d]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) s_sum[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    if (do_hid) {
        float* o = out_hid + static_cast<size_t>(r) * kHcDim;
        for (int d = threadIdx.x; d < kHcDim; d += blockDim.x) o[d] = prev_R[d] * inv * (1.0f + bf16f(w_hid[d]));
    } else {
        float* o = out_emb + static_cast<size_t>(r) * kHidden;
        for (int d = threadIdx.x; d < kHidden; d += blockDim.x) o[d] = bf16f(e[d]) * inv * (1.0f + bf16f(w_emb[d]));
    }
}

// mtp_commit_kv_kernel of row r: block (head, row), the row's position and its slot's KV tables. A segment's first row whose slot drafted for this
// window keeps the K / V its draft step wrote (the same inputs: the anchor and the carried residual), as the solo commit does (first = 1).
template <int KV>
__global__ void __launch_bounds__(256) mtp_commit_kv_rows_kernel(QsaBatchCtx qc, const MtpSlotDev* __restrict__ ctx, const float* __restrict__ k_in,
                                                                 const float* __restrict__ v_in, const uint16_t* __restrict__ k_norm,
                                                                 const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, float eps) {
    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    const int h = blockIdx.x, r = blockIdx.y;
    const int d = threadIdx.x;
    const QsaBatchTab* tab = qc.tab;
    const int sg = tab->row_seg[r];
    const int slot = tab->seg_slot[sg];
    if (r == tab->seg_row0[sg] && *ctx[slot].pend != 0u) return;
    const int pos = tab->seg_pos0[sg] + (r - tab->seg_row0[sg]);
    const KvView kvv = qsa_batch_view(qc, slot);
    const std::conditional_t<KV == KV_PAIR, KvAddrPair, KvAddrPaged> addr{kvv};
    const RopeMap* rope = qc.slots[slot].rope;

    const float x = k_in[static_cast<size_t>(r) * 512 + h * 256 + d];
    float sq = warp_sum(x * x);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 8) ? s_red[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    const float gamma = 1.0f + bf16f(k_norm[d]);
    {
        float nv = x * inv_rms * gamma;
        if constexpr (KV == KV_PAIR) nv = kv_pair_normed_k(kvv.dtype, nv);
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
    if constexpr (KV == KV_PAIR) kv_store_pair(addr, kMtpKvLayer, pos, h, d, out_val, v_in[static_cast<size_t>(r) * 512 + h * 256 + d]);
    else {
        kv_store_elem<KV>(reinterpret_cast<uint16_t*>(addr.k_row(kMtpKvLayer, pos, h)), 0, d, out_val);
        kv_store_elem<KV>(reinterpret_cast<uint16_t*>(addr.v_row(kMtpKvLayer, pos, h)), 0, d, v_in[static_cast<size_t>(r) * 512 + h * 256 + d]);
    }
}

// mtp_commit_state_kernel of segment blockIdx.x: a slot that drafted for this window starts from its tail snapshot (the committed tail and the
// anchor's key: the draft step wrote row 0) and appends the kept rows after it, as the solo commit does (restore, first = 1); else the kept rows
// from row 0. Then the carried residual, anchor and positions of its slot.
__global__ void __launch_bounds__(128) mtp_commit_state_rows_kernel(QsaBatchCtx qc, const MtpSlotDev* __restrict__ ctx, const float* __restrict__ idx_qk,
                                                                    const uint16_t* __restrict__ idx_k_norm, const float* __restrict__ cos_tab,
                                                                    const float* __restrict__ sin_tab, const float* __restrict__ residual,
                                                                    const int32_t* __restrict__ keep, float eps) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    __shared__ int s_restore;
    const int sg = blockIdx.x;
    const int d = threadIdx.x;
    const QsaBatchTab* tab = qc.tab;
    if (sg >= tab->n_seg) return;
    const int slot = tab->seg_slot[sg];
    const int row0 = tab->seg_row0[sg];
    const int T = tab->seg_n[sg];
    const int pos0 = tab->seg_pos0[sg];
    const MtpSlotDev& c = ctx[slot];
    const KvView kvv = qsa_batch_view(qc, slot);
    const KvAddrPaged addr{kvv};
    const RopeMap* rope = qc.slots[slot].rope;
    float* tail = c.tail;
    if (d == 0) s_restore = *c.pend != 0u ? 1 : 0;
    __syncthreads();
    if (s_restore) {
#pragma unroll
        for (int j = 0; j < 4; ++j) tail[j * 128 + d] = c.snap[j * 128 + d];
    }
    const int nk0 = keep[sg];
    const int nk = nk0 < 1 ? 1 : (nk0 > T ? T : nk0);
    for (int r = s_restore ? 1 : 0; r < nk; ++r) {
        const int pos = pos0 + r;
        const int slot4 = pos & 3;
        const float kv = idx_qk[static_cast<size_t>(row0 + r) * 640 + 512 + d];
        tail[slot4 * 128 + d] = kv;
        if (slot4 != 3) continue;
        const float mean_k = 0.25f * (tail[0 * 128 + d] + tail[1 * 128 + d] + tail[2 * 128 + d] + kv);
        float sq = warp_sum(mean_k * mean_k);
        __syncthreads();
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float tot = (d < 4) ? s_red[d] : 0.0f;
            tot = warp_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        s_buf[d] = mean_k * s_red[0] * (1.0f + bf16f(idx_k_norm[d]));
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
    const float* src = residual + static_cast<size_t>(row0 + nk - 1) * kHcDim;
    for (int i = d; i < kHcDim; i += 128) c.last_R[i] = src[i];
    if (d == 0) {
        c.anchor[0] = c.next_anchor[0];
        *c.pend = 0u;
    }
    if (d < 8) c.pos[d] = pos0 + nk + d;
}

// A draft whose window never ran: the tail as before it (the snapshot of its first step).
__global__ void __launch_bounds__(128) mtp_settle_kernel(const MtpSlotDev* __restrict__ ctx, int4 slots_lo, int4 slots_hi, int n) {
    __shared__ int s_restore;
    const int i = blockIdx.x;
    if (i >= n) return;
    const int list[8] = {slots_lo.x, slots_lo.y, slots_lo.z, slots_lo.w, slots_hi.x, slots_hi.y, slots_hi.z, slots_hi.w};
    const MtpSlotDev& c = ctx[list[i]];
    if (threadIdx.x == 0) s_restore = *c.pend != 0u ? 1 : 0;
    __syncthreads();
    if (!s_restore) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) c.tail[j * 128 + threadIdx.x] = c.snap[j * 128 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) *c.pend = 0u;
}

// MtpDrafter::reset: the slot's anchor at `pos` (a new context at 0: the carried residual and the tail start at zero)
__global__ void __launch_bounds__(128) mtp_begin_kernel(const MtpSlotDev* __restrict__ ctx, int slot, int32_t anchor, int pos) {
    const MtpSlotDev& c = ctx[slot];
    const int d = threadIdx.x;
    if (pos == 0) {
        for (int i = d; i < kHcDim; i += 128) c.last_R[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c.tail[j * 128 + d] = 0.0f;
            c.snap[j * 128 + d] = 0.0f;
        }
    }
    if (d == 0) {
        c.anchor[0] = anchor;
        *c.pend = 0u;
    }
    if (d < 8) c.pos[d] = pos + d;
}

int sm_count() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms > 0 ? sms : 170;
}

}  // namespace

struct MtpBatch::Impl {
    MtpDrafter* solo = nullptr;
    MtpConfig cfg{};
    WindowEngine::BatchDrafterTables tabs{};
    int slots = 0;
    int commit_rows = 0;                 // the widest batch window (the commit's rows)
    int sms = 0;
    ExpertPool pool;
    ExpertGroups groups{};
    // contexts (slots 1..7: here; slot 0: the solo drafter's) and drafts
    MtpSlotDev h_ctx[kBatchMaxSlots] = {};
    MtpSlotDev* d_ctx = nullptr;
    void* ctx_mem = nullptr;             // the contexts of slots 1..7 and every slot's drafts and pending word
    QsaMtpTails tails{};
    // the pass
    MtpPassList* d_list = nullptr;
    QsaBatchTab* d_tab = nullptr;
    ArgmaxScratch* d_am = nullptr;
    uint16_t* emb = nullptr;
    float* ws = nullptr;
    float *R = nullptr, *c_e = nullptr, *c_xn = nullptr, *mixed = nullptr, *inject = nullptr, *k = nullptr, *v = nullptr,
          *idx_qk = nullptr, *qkv = nullptr, *attn_y = nullptr, *block_out = nullptr, *router = nullptr, *sh_mid = nullptr, *sh_out = nullptr,
          *sh_router = nullptr, *parts = nullptr, *logits = nullptr;
    cudaStream_t side = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cudaGraphExec_t graph[kRows] = {};   // [rows - 1]
    // the commit
    uint16_t* c_emb = nullptr;
    float* cws = nullptr;
    float *c_mixed = nullptr, *c_xn2 = nullptr, *c_R = nullptr, *c_k = nullptr, *c_v = nullptr, *c_idx = nullptr;
    // a secondary slot's prompt rows
    int32_t* d_pf_tok = nullptr;
    int pf_cap = 0;
    QsaBatchTab* d_pf_tab = nullptr;
    int32_t* d_counts = nullptr;         // [kBatchMaxRows + 1] = 0, 1, ..
    size_t bytes = 0;
    // pass timing (one round in 16)
    cudaEvent_t t_a = nullptr, t_b = nullptr;
    bool t_pending = false;
    int t_rows = 0;
    uint64_t t_calls = 0;
    double t_sum[kRows + 1] = {};
    uint64_t t_n[kRows + 1] = {};

    QsaBatchCtx pass_ctx(int n) const { return QsaBatchCtx{tabs.geom, tabs.slots, d_tab, n, n}; }
    void record_pass(int n, cudaStream_t s);
    void record_commit(const QsaBatchTab* tab, const int32_t* tokens, const float* Rw, const int32_t* keep, int rows, int n_seg, cudaStream_t s);
    void launch(const MtpPassList& L, cudaStream_t s) {
        cudaMemcpyAsync(d_list, &L, sizeof(L), cudaMemcpyHostToDevice, s);   // pageable: staged before the call returns, read by the graph in stream order
        cudaGraphLaunch(graph[L.n - 1], s);
    }
};

void MtpBatch::Impl::record_pass(int n, cudaStream_t st) {
    const MtpWM& w = *cfg.weights;
    const LayerWM& l = w.layer;
    const float eps = kRmsEps;
    const QsaBatchCtx qc = pass_ctx(n);
    auto fork = [&] {
        cudaEventRecord(ev_fork, st);
        cudaStreamWaitEvent(side, ev_fork, 0);
    };
    auto join = [&] {
        cudaEventRecord(ev_join, side);
        cudaStreamWaitEvent(st, ev_join, 0);
    };
    mtp_pass_begin_kernel<<<1, 32, 0, st>>>(d_list, d_ctx, d_tab);
    mtp_pass_embed_kernel<<<n, 256, 0, st>>>(d_list, d_ctx, cfg.d_embed, emb);
    // the solo step's own arithmetic for the fc and the k / v / indexer projections (its fused SIMT kernels, not win_gemv's tensor cores)
    mtp_pass_norms_kernel<<<dim3(2, n), 256, 0, st>>>(d_list, d_ctx, emb, R, w.pre_fc_norm_emb.raw_bf16(), w.pre_fc_norm_hid.raw_bf16(), c_e, c_xn, eps);
    mtp_fc_rows_kernel<<<kHidden / 8, 256, 0, st>>>(c_e, c_xn, w.fc_embedding.raw_bf16(), w.fc_hidden.raw_bf16(), R, n);
    win_hc_read(R, l.attn_hc, WeightMatrix(), mixed, inject, n, eps, st);
    fork();
    mtp_kvi_rows_kernel<<<(512 + 512 + 640) / 8, 256, 0, side>>>(l.qsa.k_proj.raw_bf16(), l.qsa.v_proj.raw_bf16(), l.qsa.idx_qk_proj.raw_bf16(), mixed, k, v,
                                                                 idx_qk, n);
    win_qsa_mtp_index_seg(l.qsa, kMtpKvLayer, idx_qk, qc, tabs.qsa, tails, &d_list->step, eps, side);
    win_gemv(l.qsa.q_proj, mixed, kHidden, qkv, 8192, n, st);
    join();
    win_qsa_attend_seg(l.qsa, kMtpKvLayer, qkv, k, v, qc, tabs.qsa, attn_y, eps, st);
    win_gemv(l.qsa.o_proj, attn_y, 4096, block_out, kHidden, n, st);
    win_hc_write_read(R, block_out, l.mlp_hc, WeightMatrix(), mixed, inject, n, eps, st);
    fork();
    mtp_shared_gate_up_silu_rows_kernel<<<dim3((kMoeInter + 3) / 4, n), 128, 0, side>>>(l.sh_gate.raw_bf16(), l.sh_up.raw_bf16(), mixed, sh_mid, kMoeInter, kHidden);
    win_gemv(l.sh_down, sh_mid, kMoeInter, sh_out, kHidden, n, side);
    win_gemv(l.sh_router, mixed, kHidden, sh_router, 1, n, side);
    win_gemv(l.router_gate, mixed, kHidden, router, kNumExperts, n, st);
    pool.plan_window(cfg.cache, kPoolDraftLayer, n, router, PlanConfig{}, groups, st);
    win_experts(groups, 0, mixed, parts, n, st);
    pool.launch_fill(cfg.cache, groups, 0, st);
    win_experts(groups, 1, mixed, parts, n, st);
    pool.launch_writeback(cfg.cache, 0, st);
    join();
    win_combine(parts, groups.top_w, sh_out, sh_router, inject, R, n, st);
    win_hc_read(R, w.final_hc, WeightMatrix(), mixed, nullptr, n, eps, st);
    mtp_head_rows_kernel<<<sms, kHeadThreads, static_cast<size_t>(n) * kHidden * sizeof(float), st>>>(cfg.d_head, mixed, logits, cfg.n_head, n);
    mtp_argmax_rows_kernel<<<dim3(kAmBlocks, n), 256, 0, st>>>(logits, cfg.n_head, cfg.d_head_ids, d_list, d_ctx, cfg.d_embed, emb, d_am);
    pool.launch_prepick_incremental(cfg.cache, groups, st);
}

void MtpBatch::Impl::record_commit(const QsaBatchTab* tab, const int32_t* tokens, const float* Rw, const int32_t* keep, int rows, int n_seg, cudaStream_t s) {
    const MtpWM& w = *cfg.weights;
    const LayerWM& l = w.layer;
    const float eps = kRmsEps;
    const QsaBatchCtx qc{tabs.geom, tabs.slots, tab, rows, n_seg};
    mtp_commit_embed_rows_kernel<<<rows, 256, 0, s>>>(cfg.d_embed, tokens, c_emb);
    mtp_commit_norms_rows_kernel<<<dim3(2, rows), 256, 0, s>>>(tab, d_ctx, c_emb, Rw, w.pre_fc_norm_emb.raw_bf16(), w.pre_fc_norm_hid.raw_bf16(), c_mixed,
                                                               c_xn2, eps);
    mtp_fc_rows_kernel<<<kHidden / 8, 256, 0, s>>>(c_mixed, c_xn2, w.fc_embedding.raw_bf16(), w.fc_hidden.raw_bf16(), c_R, rows);
    win_hc_read(c_R, l.attn_hc, WeightMatrix(), c_mixed, nullptr, rows, eps, s);
    mtp_kvi_rows_kernel<<<(512 + 512 + 640) / 8, 256, 0, s>>>(l.qsa.k_proj.raw_bf16(), l.qsa.v_proj.raw_bf16(), l.qsa.idx_qk_proj.raw_bf16(), c_mixed, c_k, c_v,
                                                           c_idx, rows);
#define MTPB_KV(DT) case DT: mtp_commit_kv_rows_kernel<DT><<<dim3(2, rows), 256, 0, s>>>(qc, d_ctx, c_k, c_v, l.qsa.k_norm.raw_bf16(), cfg.d_rope_cos, cfg.d_rope_sin, eps); break;
    switch (kv_is_pair(tabs.geom.dtype) ? static_cast<int>(KV_PAIR) : tabs.geom.dtype) { MTPB_KV(KV_BF16) MTPB_KV(KV_FP16) MTPB_KV(KV_FP8) MTPB_KV(KV_NVFP4) MTPB_KV(KV_PAIR) }
#undef MTPB_KV
    mtp_commit_state_rows_kernel<<<n_seg, 128, 0, s>>>(qc, d_ctx, c_idx, l.qsa.idx_k_norm.raw_bf16(), cfg.d_rope_cos, cfg.d_rope_sin, Rw, keep, eps);
}

MtpBatch::MtpBatch() : impl_(std::make_unique<Impl>()) {}

MtpBatch::~MtpBatch() {
    Impl& m = *impl_;
    for (cudaGraphExec_t& g : m.graph)
        if (g) cudaGraphExecDestroy(g);
    if (m.groups.groups) free_expert_groups(m.groups);
    for (void* p : {m.ctx_mem, static_cast<void*>(m.d_ctx), static_cast<void*>(m.d_list), static_cast<void*>(m.d_tab), static_cast<void*>(m.d_am),
                    static_cast<void*>(m.emb), static_cast<void*>(m.ws), static_cast<void*>(m.c_emb), static_cast<void*>(m.cws),
                    static_cast<void*>(m.d_pf_tok), static_cast<void*>(m.d_pf_tab), static_cast<void*>(m.d_counts)})
        if (p) cudaFree(p);
    if (m.side) cudaStreamDestroy(m.side);
    if (m.ev_fork) cudaEventDestroy(m.ev_fork);
    if (m.ev_join) cudaEventDestroy(m.ev_join);
    if (m.t_a) cudaEventDestroy(m.t_a);
    if (m.t_b) cudaEventDestroy(m.t_b);
}

bool MtpBatch::init(MtpDrafter& solo, WindowEngine& we, int slots, std::string& err) {
    Impl& m = *impl_;
    m.solo = &solo;
    m.cfg = solo.config();
    m.tabs = we.batch_drafter_tables();
    m.slots = std::clamp(slots, 1, kBatchMaxSlots);
    m.commit_rows = std::max(kWinMaxT, we.batch_rows());
    m.sms = sm_count();
    if (!m.tabs.slots || !m.tabs.qsa || !m.tabs.geom.is_tiered()) { err = "MTP batch: the window engine has no batch tables"; return false; }
    if (m.tabs.geom.n_layers < kKvLayersWithMtp) { err = "MTP batch: the KV pages hold no drafter layer"; return false; }
    if (m.tabs.qsa->rows < kRows) { err = "MTP batch: the segmented QSA scratch is too small"; return false; }
    if (!m.cfg.weights || !m.cfg.d_head || !m.cfg.d_embed) { err = "MTP batch: the solo drafter is not initialised"; return false; }
    auto fail = [&](const char* what) {
        err = std::string("MTP batch: ") + what;
        cudaGetLastError();
        return false;
    };
    auto dev = [&](auto*& p, size_t bytes) {
        m.bytes += bytes;
        return cudaMalloc(reinterpret_cast<void**>(&p), bytes) == cudaSuccess && cudaMemset(p, 0, bytes) == cudaSuccess;
    };
    if (!alloc_expert_groups(m.groups, err)) return false;
    m.groups.codec = static_cast<uint8_t>(m.cfg.weights->expert_codec);
    // contexts: slots 1..7 (tail, snapshot, carried residual, anchor, positions), and every slot's pending word and drafts
    constexpr size_t kCtxFloats = 4 * 128 + 4 * 128 + kHcDim;
    constexpr size_t kSlotBytes = kCtxFloats * 4 + 16 * 4 + 8 * 4 * 3 + 64;
    uint8_t* cm = nullptr;
    if (!dev(cm, kSlotBytes * kBatchMaxSlots)) return fail("context allocation failed");
    m.ctx_mem = cm;
    const MtpDrafter::Context sc = solo.context();
    for (int k = 0; k < kBatchMaxSlots; ++k) {
        uint8_t* b = cm + kSlotBytes * static_cast<size_t>(k);
        float* f = reinterpret_cast<float*>(b);
        int32_t* iw = reinterpret_cast<int32_t*>(b + kCtxFloats * 4);   // [0] anchor, [1..8] pos, [9] pend
        int32_t* dr = reinterpret_cast<int32_t*>(b + kCtxFloats * 4 + 16 * 4);
        MtpSlotDev c{};
        if (k == 0) {
            c.tail = sc.tail;
            c.snap = sc.snap;
            c.last_R = sc.last_R;
            c.anchor = sc.anchor;
            c.pos = sc.pos;
        } else {
            c.tail = f;
            c.snap = f + 512;
            c.last_R = f + 1024;
            c.anchor = iw;
            c.pos = iw + 1;
        }
        c.pend = reinterpret_cast<uint32_t*>(iw + 9);
        c.tok = dr;
        c.sub = dr + 8;
        c.conf = reinterpret_cast<float*>(dr + 16);
        c.next_anchor = we.batch_slot_refs(k).next_anchor;
        if (!c.next_anchor) return fail("the slots' accept records are missing");
        m.h_ctx[k] = c;
        m.tails.tail[k] = c.tail;
        m.tails.snap[k] = c.snap;
        m.tails.pend[k] = c.pend;
    }
    if (!dev(m.d_ctx, sizeof(m.h_ctx))) return fail("context table allocation failed");
    cudaMemcpy(m.d_ctx, m.h_ctx, sizeof(m.h_ctx), cudaMemcpyHostToDevice);
    // the pass: list, table, arg-max scratch, rows' embeddings and workspace
    const size_t nh = static_cast<size_t>(m.cfg.n_head);
    const size_t sizes[] = {kHcDim, kHidden, kHcDim, kHidden, 8, 512, 512, 640, 8192, 4096, kHidden, kNumExperts, kMoeInter, kHidden, 1, 8 * kHidden, nh};
    float** slot_of[] = {&m.R, &m.c_e, &m.c_xn, &m.mixed, &m.inject, &m.k, &m.v, &m.idx_qk, &m.qkv, &m.attn_y, &m.block_out, &m.router,
                         &m.sh_mid, &m.sh_out, &m.sh_router, &m.parts, &m.logits};
    size_t total = 0;
    for (size_t n : sizes) total += (kRows * n + 63) & ~size_t(63);
    if (!dev(m.d_list, sizeof(MtpPassList)) || !dev(m.d_tab, sizeof(QsaBatchTab)) || !dev(m.d_am, sizeof(ArgmaxScratch) * kRows) ||
        !dev(m.emb, sizeof(uint16_t) * kRows * kHidden) || !dev(m.ws, total * sizeof(float)))
        return fail("pass workspace allocation failed");
    float* p = m.ws;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        *slot_of[i] = p;
        p += (kRows * sizes[i] + 63) & ~size_t(63);
    }
    // the commit's workspace: the widest batch window's rows
    const size_t cr = static_cast<size_t>(m.commit_rows);
    const size_t csizes[] = {kHidden, kHcDim, kHcDim, 512, 512, 640};
    float** cslot_of[] = {&m.c_mixed, &m.c_xn2, &m.c_R, &m.c_k, &m.c_v, &m.c_idx};
    size_t ctotal = 0;
    for (size_t n : csizes) ctotal += (cr * n + 63) & ~size_t(63);
    if (!dev(m.c_emb, sizeof(uint16_t) * cr * kHidden) || !dev(m.cws, ctotal * sizeof(float))) return fail("commit workspace allocation failed");
    p = m.cws;
    for (size_t i = 0; i < sizeof(csizes) / sizeof(csizes[0]); ++i) {
        *cslot_of[i] = p;
        p += (cr * csizes[i] + 63) & ~size_t(63);
    }
    m.pf_cap = m.cfg.max_seq + 8;
    if (!dev(m.d_pf_tok, sizeof(int32_t) * static_cast<size_t>(m.pf_cap)) || !dev(m.d_pf_tab, sizeof(QsaBatchTab)) ||
        !dev(m.d_counts, sizeof(int32_t) * (kBatchMaxRows + 1)))
        return fail("prompt buffers allocation failed");
    {
        int32_t counts[kBatchMaxRows + 1];
        for (int i = 0; i <= kBatchMaxRows; ++i) counts[i] = i;
        cudaMemcpy(m.d_counts, counts, sizeof(counts), cudaMemcpyHostToDevice);
    }
    if (cudaStreamCreateWithFlags(&m.side, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&m.ev_fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.ev_join, cudaEventDisableTiming) != cudaSuccess)
        return fail("stream / event creation failed");
    if (cudaEventCreate(&m.t_a) != cudaSuccess || cudaEventCreate(&m.t_b) != cudaSuccess) {   // (no timing without them)
        cudaGetLastError();
        m.t_a = m.t_b = nullptr;
    }
    if (cudaFuncSetAttribute(mtp_head_rows_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kRows * kHidden * static_cast<int>(sizeof(float))) != cudaSuccess)
        return fail("draft head kernel attribute");
    // one graph per pass of n rows (the list and the slots' tables make it serve any slots and any step)
    const cudaStream_t s = we.stream();
    if (cudaStreamSynchronize(s) != cudaSuccess) return fail("stream");
    const auto t0 = std::chrono::steady_clock::now();
    for (int n = 1; n <= std::min(m.slots, kRows); ++n) {
        cudaGraph_t graph = nullptr;
        cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (e == cudaSuccess) {
            m.record_pass(n, s);
            const cudaError_t le = cudaGetLastError();
            e = cudaStreamEndCapture(s, &graph);
            if (le != cudaSuccess) e = le;
        }
        if (e == cudaSuccess) e = cudaGraphInstantiate(&m.graph[n - 1], graph, 0);
        if (graph) cudaGraphDestroy(graph);
        if (e != cudaSuccess) {
            err = std::string("MTP batch: pass graph of ") + std::to_string(n) + " rows: " + cudaGetErrorString(e);
            cudaGetLastError();
            return false;
        }
        cudaGraphUpload(m.graph[n - 1], s);
    }
    const cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) { err = std::string("MTP batch: ") + cudaGetErrorString(ce); return false; }
    console::detail("  [batch] every request of a batch drafts with MTP: one pass a draft step for up to %d requests (%d graphs, %.0f ms), one commit pass a "
                 "batch window (up to %d rows); %.1f MiB of contexts and workspace\n",
                 std::min(m.slots, kRows), std::min(m.slots, kRows), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                 m.commit_rows, static_cast<double>(m.bytes) / 1048576.0);
    return true;
}

const int32_t* MtpBatch::d_tokens(int slot) const { return slot >= 0 && slot < kBatchMaxSlots ? impl_->h_ctx[slot].tok : nullptr; }
const float* MtpBatch::d_conf(int slot) const { return slot >= 0 && slot < kBatchMaxSlots ? impl_->h_ctx[slot].conf : nullptr; }

void MtpBatch::draft(const int* slots, const int* k, int n, cudaStream_t s) {
    Impl& m = *impl_;
    n = std::clamp(n, 0, kRows);
    if (n == 0) return;
    int order[kRows];
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order, order + n, [&](int a, int b) { return k[a] > k[b]; });   // the longer chains first: a row keeps its index along the chain
    const int kmax = std::clamp(k[order[0]], 1, kMtpMaxK);
    if (m.t_pending && cudaEventQuery(m.t_b) == cudaSuccess) {   // the last timed round's passes
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, m.t_a, m.t_b) == cudaSuccess) {
            m.t_sum[m.t_rows] += ms;
            ++m.t_n[m.t_rows];
        }
        m.t_pending = false;
    }
    cudaGetLastError();
    const bool timed = m.t_a && !m.t_pending && (m.t_calls++ % 16) == 0;
    if (timed) cudaEventRecord(m.t_a, s);
    for (int step = 0; step < kmax; ++step) {
        MtpPassList L{};
        L.step = step;
        for (int i = 0; i < n; ++i) {
            const int ki = std::clamp(k[order[i]], 1, kMtpMaxK);
            if (ki <= step) break;
            L.slot[L.n] = slots[order[i]];
            L.more[L.n] = ki > step + 1 ? 1 : 0;
            ++L.n;
        }
        if (L.n == 0) break;
        m.launch(L, s);
    }
    if (timed) {
        cudaEventRecord(m.t_b, s);
        m.t_pending = true;
        m.t_rows = n;
    }
}

void MtpBatch::batch_commit(const BatchWindowView& v, cudaStream_t s) {
    Impl& m = *impl_;
    if (v.rows < 1 || v.rows > m.commit_rows || v.n_seg < 1) return;
    m.record_commit(v.tab, v.tokens, v.R, v.keep, v.rows, v.n_seg, s);
}

bool MtpBatch::prefill(int slot, const float* d_R, const int32_t* tokens, int n, int start_pos, cudaStream_t s, std::string& err) {
    Impl& m = *impl_;
    if (slot < 1 || slot >= kBatchMaxSlots) { err = "MTP batch prefill: bad slot"; return false; }
    if (n <= 0) return true;
    if (start_pos < 0 || start_pos + n > m.cfg.max_seq || n > m.pf_cap) { err = "MTP batch prefill: positions out of range"; return false; }
    if (start_pos == 0) begin(slot, tokens[0], 0, s);
    else cudaMemsetAsync(m.h_ctx[slot].pend, 0, sizeof(uint32_t), s);   // (a draft of an earlier turn left behind is no row of this prompt)
    // pageable sources: staged before the calls return (the table is rewritten per piece, each copy after the pieces before it on the stream)
    if (cudaMemcpyAsync(m.d_pf_tok, tokens, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        err = "MTP batch prefill: token upload failed";
        return false;
    }
    for (int j = 0; j < n; j += m.commit_rows) {
        const int rows = std::min(m.commit_rows, n - j);
        QsaBatchTab t{};
        t.n_rows = rows;
        t.n_seg = 1;
        t.seg_slot[0] = slot;
        t.seg_row0[0] = 0;
        t.seg_n[0] = rows;
        t.seg_pos0[0] = start_pos + j;
        cudaMemcpyAsync(m.d_pf_tab, &t, sizeof(t), cudaMemcpyHostToDevice, s);
        m.record_commit(m.d_pf_tab, m.d_pf_tok + j, d_R + static_cast<size_t>(j) * kHcDim, m.d_counts + rows, rows, 1, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("MTP batch prefill: ") + cudaGetErrorString(e); return false; }
    return true;
}

void MtpBatch::begin(int slot, int32_t anchor, int pos, cudaStream_t s) {
    if (slot < 0 || slot >= kBatchMaxSlots) return;
    if (slot == 0) {   // the solo drafter's own reset (its context is slot 0's), and slot 0's pending word
        impl_->solo->reset(anchor, pos, s);
        cudaMemsetAsync(impl_->h_ctx[0].pend, 0, sizeof(uint32_t), s);
        return;
    }
    mtp_begin_kernel<<<1, 128, 0, s>>>(impl_->d_ctx, slot, anchor, pos);
}

void MtpBatch::settle(const int* slots, int n, cudaStream_t s) {
    n = std::clamp(n, 0, kBatchMaxSlots);
    if (n == 0) return;
    int l[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < n; ++i) l[i] = std::clamp(slots[i], 0, kBatchMaxSlots - 1);
    mtp_settle_kernel<<<n, 128, 0, s>>>(impl_->d_ctx, make_int4(l[0], l[1], l[2], l[3]), make_int4(l[4], l[5], l[6], l[7]), n);
}

void MtpBatch::move_to_primary(int slot, cudaStream_t s) {
    Impl& m = *impl_;
    if (slot < 1 || slot >= kBatchMaxSlots) return;
    settle(&slot, 1, s);
    const MtpSlotDev& a = m.h_ctx[slot];
    const MtpSlotDev& b = m.h_ctx[0];
    cudaMemcpyAsync(b.tail, a.tail, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(b.snap, a.snap, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(b.last_R, a.last_R, kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(b.anchor, a.anchor, sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(b.pos, a.pos, 8 * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    cudaMemsetAsync(b.pend, 0, sizeof(uint32_t), s);
}

size_t MtpBatch::vram_bytes() const { return impl_->bytes; }

double MtpBatch::pass_ms(int rows, uint64_t* samples) const {
    const Impl& m = *impl_;
    const int k = std::clamp(rows, 0, kRows);
    if (samples) *samples = m.t_n[k];
    return m.t_n[k] ? m.t_sum[k] / static_cast<double>(m.t_n[k]) : 0.0;
}

}  // namespace bfuzed
