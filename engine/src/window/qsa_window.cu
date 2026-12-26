// QSA full attention for T = 1..8 rows. Five launches for any T, one commit launch for all 10 layers:
//   prep   : per row: q/k RMSNorm + RoPE, KV append at pos0 + t; indexer Q heads; window view of the indexer keys / pooled blocks
//   score  : every pooled block is read once and scored against the queries of all rows that can see it
//   select : exact top-511 per row
//   attend : split-K flash decode, one block per (kv head, split, row); the rows share the KV reads through L2
//   reduce : merge splits + output gate, per row
// Row t reproduces the reference decode kernels (kernels_dense.cu: qsa_*_devpos) at position pos0 + t bit for bit.
#include "window/qsa_window.hpp"
#include "kv/kv_dtype.cuh"
#include "runtime/window_engine_kernels.hpp"   // g_wen_dead_from

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <type_traits>

namespace bfuzed {
namespace {
namespace wqsa {
constexpr int kSplits = 64;
constexpr int kTokPerSplit = 32;       // 64 * 32 = 2048 token slots
constexpr int kWsStride = 260;         // floats per (row, head, split) partial: 256 acc + m + l + 2 pad
constexpr int kSelThreads = 512;
constexpr int kSelWarps = kSelThreads / 32;
constexpr int kBudget = 2048;          // sequences up to this length attend densely

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

struct PrepArgs {
    const float* q_full;     // [T][8192]
    const float* k_in;       // [T][512]
    const float* v_in;       // [T][512]
    const float* idx_qk;     // [T][640]
    const uint16_t* q_norm;
    const uint16_t* k_norm;
    const uint16_t* idx_q_norm;
    const uint16_t* idx_k_norm;
    const float* cos_tab;
    const float* sin_tab;
    const RopeMap* rope;
    const float* idx_tail;   // this layer's committed tail [4][128]
    float* win_key;          // this layer's [8][128]
    float* win_pool;         // this layer's [2][128]
    int32_t* win_pos0;       // this layer's [1]
    float* q_rot;            // [T][16][256]
    float* idx_q_rot;        // [T][4][128]
    const int32_t* d_pos0;
    int layer;
    float eps;
};

// Blocks 0..15 = Q heads, 16..17 = K heads (+ KV append), 18..21 = indexer Q heads, 22 = indexer key of the row.
// Grid (n, T) runs blocks [first, first + n): the attend half takes blocks 0..17 (Q / K heads), the index half blocks 18..22.
constexpr int kPrepKvBlocks = 18;
constexpr int kPrepIdxBlocks = 5;

template <int KV, class Addr>
__global__ void __launch_bounds__(256) prep_kernel(PrepArgs a, Addr addr, int first) {
    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    const int b = first + blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int pos0 = a.d_pos0[0];
    const int pos = pos0 + t;
    const RopeMap* rope = a.rope;

    if (b < 18) {
        const bool is_q = (b < 16);
        const int h = is_q ? b : (b - 16);

        const float x = is_q ? a.q_full[static_cast<size_t>(t) * 8192 + h * 512 + d] : a.k_in[t * 512 + h * 256 + d];
        float sq = warp_sum(x * x);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float tot = (d < 8) ? s_red[d] : 0.0f;
            tot = warp_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + a.eps);
        }
        __syncthreads();

        const float inv_rms = s_red[0];
        const float gamma = 1.0f + bf16f(is_q ? a.q_norm[d] : a.k_norm[d]);
        {
            float nv = x * inv_rms * gamma;
            if constexpr (KV == KV_PAIR) { if (!is_q) nv = kv_pair_normed_k(addr.v.dtype, nv); }
            else if constexpr (KV >= KV_FP8) { if (!is_q) nv = kv_round_bf16(nv); }   // vLLM: normed K is rounded to BF16 before RoPE
            s_buf[d] = nv;
        }
        __syncthreads();

        float out_val = s_buf[d];
        if (d < 64) {
            float rc, rs;
            rope_cs(a.cos_tab, a.sin_tab, rope, pos, d & 31, rc, rs);
            if (d < 32) out_val = s_buf[d] * rc - s_buf[d + 32] * rs;
            else out_val = s_buf[d - 32] * rs + s_buf[d] * rc;
        }

        if (is_q) {
            a.q_rot[static_cast<size_t>(t) * 4096 + h * 256 + d] = out_val;
        } else if constexpr (KV == KV_PAIR) {
            kv_store_pair(addr, a.layer, pos, h, d, out_val, a.v_in[t * 512 + h * 256 + d]);
        } else {
            uint16_t* kp = reinterpret_cast<uint16_t*>(addr.k_row(a.layer, pos, h));
            uint16_t* vp = reinterpret_cast<uint16_t*>(addr.v_row(a.layer, pos, h));
            kv_store_elem<KV>(kp, 0, d, out_val);
            kv_store_elem<KV>(vp, 0, d, a.v_in[t * 512 + h * 256 + d]);
        }
        return;
    }
    if (d >= 128) return;   // the indexer blocks work with 128 threads

    if (b == 22) {
        const float kv = a.idx_qk[t * 640 + 512 + d];
        a.win_key[t * 128 + d] = kv;
        if (t == 0 && d == 0) a.win_pos0[0] = pos0;
        if ((pos & 3) != 3) return;

        // Row t completes a 4-token block: keys before the window come from the committed tail, the others from the window.
        float key[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int p = pos - 3 + i;
            key[i] = (p >= pos0) ? a.idx_qk[(p - pos0) * 640 + 512 + d] : a.idx_tail[(p & 3) * 128 + d];
        }
        const float mean_k = 0.25f * (key[0] + key[1] + key[2] + kv);
        float sq = warp_sum(mean_k * mean_k);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float tot = (d < 4) ? s_red[d] : 0.0f;
            tot = warp_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + a.eps);
        }
        __syncthreads();
        s_buf[d] = mean_k * s_red[0] * (1.0f + bf16f(a.idx_k_norm[d]));
        __syncthreads();

        const int blk_pos = pos & ~3;
        float out_v = s_buf[d];
        if (d < 64) {
            float rc, rs;
            rope_cs(a.cos_tab, a.sin_tab, rope, blk_pos, d & 31, rc, rs);
            if (d < 32) out_v = s_buf[d] * rc - s_buf[d + 32] * rs;
            else out_v = s_buf[d - 32] * rs + s_buf[d] * rc;
        }
        a.win_pool[((pos >> 2) - (pos0 >> 2)) * 128 + d] = out_v;
        return;
    }

    // indexer Q head (only needed when the row's sequence is longer than the budget)
    if (pos + 1 <= kBudget) return;
    const int h = b - 18;
    const float qv = a.idx_qk[t * 640 + h * 128 + d];
    float sq = warp_sum(qv * qv);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? s_red[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + a.eps);
    }
    __syncthreads();
    s_buf[d] = qv * s_red[0] * (1.0f + bf16f(a.idx_q_norm[d]));
    __syncthreads();

    float out_v = s_buf[d];
    if (d < 64) {
        float rc, rs;
        rope_cs(a.cos_tab, a.sin_tab, rope, pos, d & 31, rc, rs);
        if (d < 32) out_v = s_buf[d] * rc - s_buf[d + 32] * rs;
        else out_v = s_buf[d - 32] * rs + s_buf[d] * rc;
    }
    a.idx_q_rot[t * 512 + h * 128 + d] = out_v;
}

// ------------------------------------------------------------------------------------------------ indexer (score + select)
// Pipeline per layer:  score_kernel (persistent grid, every pooled block read once, T rows scored, 11-bit histogram of the scores)
//                   -> select_kernel (64 slices x T rows: find the histogram bin that holds the 511th largest score, compact the
//                      blocks above / inside that bin in id order, the LAST slice to finish merges them into the exact top-511).
// Result: bit for bit the reference selector's (score desc, block asc), output ascending by block id, slot 511 = the row's tail block.
constexpr int kHistBins = 2048;                 // key >> 20; scores are >= 0 so the sign bit is 0
constexpr int kHistShift = 20;
constexpr uint32_t kLowMask = (1u << kHistShift) - 1u;
constexpr int kSelSlices = 64;
constexpr int kCandCap = 4096;                  // candidates (the blocks inside the cutoff bin) staged in shared memory
constexpr int kKeep = 511;
constexpr int kSmallBlocks = 9216;             // rows with up to this many scored blocks use the single-block selector

// Butterfly sum of P independent values across the 32 lanes, as P / 2^k reduce-scatter steps: the lane tree is the one of
// warp_sum (xor 16, 8, 4, 2, 1; every sum is a + b of the same two operands), only fewer shuffles. Returns this lane's value:
// index i = lane >> (5 - log2 P), duplicated over the low lane bits.
template <int P>
__device__ __forceinline__ float reduce_scatter(float (&v)[P], int lane) {
    static_assert(P == 4 || P == 8 || P == 16 || P == 32, "P");
    float cur[P];
#pragma unroll
    for (int i = 0; i < P; ++i) cur[i] = v[i];
    int n = P;
    int off = 16;
#pragma unroll
    for (int step = 0; step < 5; ++step, off >>= 1) {
        if (step < (P == 32 ? 5 : P == 16 ? 4 : P == 8 ? 3 : 2)) {
            const bool hi = (lane & off) != 0;
            const int half = n >> 1;
            float nxt[P];
#pragma unroll
            for (int i = 0; i < P / 2; ++i) {
                if (i < half) {
                    const float keep = hi ? cur[i + half] : cur[i];
                    const float send = hi ? cur[i] : cur[i + half];
                    nxt[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, off);
                }
            }
#pragma unroll
            for (int i = 0; i < P / 2; ++i) cur[i] = nxt[i];
            n = half;
        } else {
            cur[0] += __shfl_xor_sync(0xFFFFFFFFu, cur[0], off);
        }
    }
    return cur[0];
}

// kHist = false (short-context modes): no histogram, no dynamic shared memory; the multi-slice selector is not launched.
// Persistent grid. Block b scores pooled blocks [b * per, (b + 1) * per); warp w takes every 8th one. Row t sees block blk when
// blk < (pos0 + t) >> 2 and its sequence is longer than the budget. Per row the arithmetic is the reference score kernel's: per head
// dot -> warp tree -> ReLU, summed in head order.
template <int T, class Addr, bool kHist>
__global__ void __launch_bounds__(256, (T >= 5 ? 1 : 2)) score_kernel(Addr addr, int layer, const float* __restrict__ idx_q_rot,
                                                    const float* __restrict__ win_pool, float* __restrict__ scores,
                                                    uint32_t* __restrict__ hist, const int32_t* __restrict__ d_pos0, int max_blocks,
                                                    const int32_t* __restrict__ d_dead_from) {
    extern __shared__ uint32_t s_hist[];   // [T][kHistBins]
    constexpr int P = (4 * T <= 4) ? 4 : (4 * T <= 8) ? 8 : (4 * T <= 16) ? 16 : 32;
    constexpr int kM = (P == 4) ? 2 : (P == 8) ? 3 : (P == 16) ? 4 : 5;
    const int pos0 = d_pos0[0];
    if (pos0 + T <= kBudget) return;
    // Rows [live, T) were dropped by the planner (dead_from, only ever lowered inside a window, stable during a layer's
    // index chain). Their queries are stale or garbage: they are neither scored into the histogram nor selected (see select_kernel).
    const int live = (d_dead_from != nullptr) ? min(T, max(1, d_dead_from[0])) : T;
    const int n_blocks = (pos0 + T - 1) >> 2;
    const int per = ((n_blocks + gridDim.x - 1) / gridDim.x + 7) & ~7;
    const int start = blockIdx.x * per;
    if (start >= n_blocks) return;
    const int end = min(start + per, n_blocks);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (kHist)
        for (int i = tid; i < T * kHistBins; i += 256) s_hist[i] = 0u;
    float4 q[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < 4; ++h) q[t][h] = reinterpret_cast<const float4*>(idx_q_rot + t * 512 + h * 128)[lane];
    __syncthreads();

    const int b0 = pos0 >> 2;       // first block that is not committed
    const int lo_bits = 5 - kM;
    const int my_i = lane >> lo_bits;
    const int my_t = my_i >> 2, my_h = my_i & 3;
    const bool rep = (lane & ((1 << lo_bits) - 1)) == 0 && my_h == 0 && my_t < live;
    const int pos_row = pos0 + (my_t < T ? my_t : 0);
    for (int blk = start + warp; blk < end; blk += 8) {
        const float* kb = (blk < b0) ? addr.idx_block(layer, blk) : win_pool + (blk - b0) * 128;
        const float4 kv = reinterpret_cast<const float4*>(kb)[lane];
        float part[P];
#pragma unroll
        for (int i = 0; i < P; ++i) part[i] = 0.0f;
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int h = 0; h < 4; ++h) part[t * 4 + h] = q[t][h].x * kv.x + q[t][h].y * kv.y + q[t][h].z * kv.z + q[t][h].w * kv.w;
        const float dotv = reduce_scatter<P>(part, lane);
        const float r = dotv > 0.0f ? dotv : 0.0f;
        const float r1 = __shfl_sync(0xFFFFFFFFu, r, (lane & ~(3 << lo_bits)) | (1 << lo_bits));
        const float r2 = __shfl_sync(0xFFFFFFFFu, r, (lane & ~(3 << lo_bits)) | (2 << lo_bits));
        const float r3 = __shfl_sync(0xFFFFFFFFu, r, (lane & ~(3 << lo_bits)) | (3 << lo_bits));
        if (rep && pos_row + 1 > kBudget && blk < (pos_row >> 2)) {
            const float total = ((r + r1) + r2) + r3;
            scores[static_cast<size_t>(my_t) * max_blocks + blk] = total;
            if constexpr (kHist)
                if ((pos_row >> 2) > kSmallBlocks) atomicAdd(&s_hist[my_t * kHistBins + (__float_as_uint(total) >> kHistShift)], 1u);
        }
    }
    if constexpr (kHist) {
        __syncthreads();
        for (int i = tid; i < T * kHistBins; i += 256) {
            const uint32_t c = s_hist[i];
            if (c) atomicAdd(&hist[i], c);
        }
    }
}

// Block-wide exclusive prefix sum of one uint32 per thread (512 threads); returns the exclusive prefix, total in *total.
__device__ __forceinline__ uint32_t block_excl_scan(uint32_t v, uint32_t* s_warp, uint32_t* total) {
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

struct SelArgs {
    const float* scores;      // [T][max_blocks]
    uint32_t* hist;           // [8][kHistBins], zero between calls
    int32_t* cand_ids;        // [8][kSelSlices][slice_cap]
    int32_t* above_ids;       // [8][kSelSlices][512]
    int32_t* counts;          // [8][kSelSlices] packed (above << 16 | candidates)
    uint32_t* tickets;        // [8], zero between calls
    int32_t* sel_all;         // [8][512]
    const int32_t* d_pos0;
    int max_blocks;
    int slice_cap;
    const int32_t* d_dead_from;   // optional (window T > 1): rows >= *d_dead_from were dropped by the planner and are not selected
};

// Exact top-511 of one row by a single block (n_blocks <= kSmallBlocks): the reference selector, 3-pass radix on the float bits
// (11+11+10 bits), then an in-order compaction of the winners (output ascending by block id).
__device__ __forceinline__ void select_small(const float* __restrict__ scores, int32_t* __restrict__ sel_blocks, int n_blocks, uint32_t* s_hist,
                                          uint32_t* s_warp, uint32_t* s_misc) {
    uint32_t& s_prefix = s_misc[0];
    uint32_t& s_need = s_misc[1];
    const int tid = threadIdx.x;
    if (tid == 0) { s_prefix = 0u; s_need = 511u; }
    __syncthreads();
    constexpr int kShift[3] = {21, 10, 0};
    constexpr int kWidth[3] = {11, 11, 10};
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        for (int i = tid; i < 2048; i += kSelThreads) s_hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const int sh = kShift[pass];
        const int hi_sh = sh + kWidth[pass];
        const uint32_t dmask = (1u << kWidth[pass]) - 1u;
        for (int b = tid; b < n_blocks; b += kSelThreads) {
            const uint32_t key = __float_as_uint(scores[b]);
            if (pass == 0 || (key >> hi_sh) == prefix) atomicAdd(&s_hist[(key >> sh) & dmask], 1u);
        }
        __syncthreads();
        constexpr int NB_[3] = {2048, 2048, 1024};
        const int NB = NB_[pass];
        const int span = (NB >= kSelThreads) ? (NB / kSelThreads) : 1;
        const bool active = (tid * span) < NB;
        uint32_t loc = 0u;
        if (active) {
#pragma unroll 4
            for (int j = 0; j < span; ++j) loc += s_hist[NB - 1 - tid * span - j];
        }
        uint32_t total;
        const uint32_t need = s_need;
        const uint32_t excl = block_excl_scan(loc, s_warp, &total);
        if (active && excl < need && excl + loc >= need) {
            uint32_t run = excl;
            int chosen = 0;
            for (int j = 0; j < span; ++j) {
                const int bin = NB - 1 - tid * span - j;
                const uint32_t c = s_hist[bin];
                if (run + c >= need) { chosen = bin; break; }
                run += c;
            }
            s_prefix = (prefix << kWidth[pass]) | static_cast<uint32_t>(chosen);
            s_need = need - run;
        }
        __syncthreads();
    }
    const uint32_t thr = s_prefix;
    const uint32_t eq_need = s_need;
    const int chunk = (n_blocks + kSelThreads - 1) / kSelThreads;
    const int b_beg = tid * chunk;
    const int b_end = (b_beg + chunk < n_blocks) ? (b_beg + chunk) : n_blocks;
    uint32_t my_gt = 0u, my_eq = 0u;
    for (int b = b_beg; b < b_end; ++b) {
        const uint32_t key = __float_as_uint(scores[b]);
        my_gt += (key > thr);
        my_eq += (key == thr);
    }
    uint32_t total;
    const uint32_t eq_off = block_excl_scan(my_eq, s_warp, &total);
    const uint32_t take = (eq_off >= eq_need) ? 0u : ((eq_need - eq_off < my_eq) ? (eq_need - eq_off) : my_eq);
    uint32_t out = block_excl_scan(my_gt + take, s_warp, &total);
    uint32_t left = take;
    for (int b = b_beg; b < b_end; ++b) {
        const uint32_t key = __float_as_uint(scores[b]);
        if (key > thr) {
            sel_blocks[out++] = b;
        } else if (key == thr && left > 0u) {
            sel_blocks[out++] = b;
            --left;
        }
    }
}

__device__ __forceinline__ int lower_bound_smem(const int32_t* a, int n, int v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// Items of one thread inside the candidate set, ascending by block id: a slice of the dense shared-memory array, or one global slice.
struct DenseItems {
    const uint32_t* key;
    const int32_t* id;
    int beg, n;
    __device__ __forceinline__ uint32_t k(int i) const { return key[beg + i]; }
    __device__ __forceinline__ int32_t b(int i) const { return id[beg + i]; }
};
struct SliceItems {
    const int2* list;
    int n;
    __device__ __forceinline__ int32_t b(int i) const { return __ldcg(&list[i].x); }
    __device__ __forceinline__ uint32_t k(int i) const { return static_cast<uint32_t>(__ldcg(&list[i].y)); }
};

// largest r in [0, kSelSlices) with base[r] <= d  (the slice that holds dense position d)
__device__ __forceinline__ int slice_of(const int32_t* base, int d) {
    int lo = 0;
#pragma unroll
    for (int step = kSelSlices / 2; step >= 1; step >>= 1)
        if (base[lo + step] <= d) lo += step;
    return lo;
}

// bin of a 1024-bin histogram holding the `need`-th largest element (bins from the top), 512 threads x 2 bins. The caller syncs after.
__device__ __forceinline__ void block_find_bin1024(const uint32_t* h, uint32_t need, uint32_t* s_warp, uint32_t* out_bin, uint32_t* out_above) {
    const int tid = threadIdx.x;
    const uint32_t c0 = h[1023 - 2 * tid], c1 = h[1022 - 2 * tid];
    const uint32_t loc = c0 + c1;
    uint32_t total;
    const uint32_t excl = block_excl_scan(loc, s_warp, &total);
    if (excl < need && excl + loc >= need) {
        if (excl + c0 >= need) { *out_bin = static_cast<uint32_t>(1023 - 2 * tid); *out_above = excl; }
        else { *out_bin = static_cast<uint32_t>(1022 - 2 * tid); *out_above = excl + c0; }
    }
}

// Ordered selection given the threshold: all with key > thr, then the first eq_need with key == thr, ascending by id -> s_sel.
template <class Items>
__device__ __forceinline__ void select_ordered(const Items& it, uint32_t thr, uint32_t eq_need, uint32_t* s_warp, int32_t* s_sel) {
    uint32_t my_gt = 0, my_eq = 0;
    for (int i = 0; i < it.n; ++i) {
        const uint32_t k = it.k(i);
        my_gt += (k > thr);
        my_eq += (k == thr);
    }
    uint32_t total;
    const uint32_t pre = block_excl_scan((my_gt << 22) | my_eq, s_warp, &total);   // gt <= 510 (9 bits), eq < 2^22
    const uint32_t gt_off = pre >> 22, eq_off = pre & 0x3FFFFFu;
    const uint32_t take = (eq_off >= eq_need) ? 0u : ((eq_need - eq_off < my_eq) ? (eq_need - eq_off) : my_eq);
    uint32_t out = gt_off + (eq_off < eq_need ? eq_off : eq_need);
    uint32_t left = take;
    for (int i = 0; i < it.n; ++i) {
        const uint32_t k = it.k(i);
        if (k > thr) {
            s_sel[out++] = it.b(i);
        } else if (k == thr && left > 0u) {
            s_sel[out++] = it.b(i);
            --left;
        }
    }
}

// count of candidates with (low bits) >= x over the whole block (slow path); double-buffered shared words, one barrier per call
template <class Items>
__device__ __forceinline__ uint32_t block_count_ge(const Items& it, uint32_t x, uint32_t (*s_red)[kSelWarps], int& parity) {
    uint32_t c = 0;
    for (int i = 0; i < it.n; ++i) c += (it.k(i) >= x);
    c = __reduce_add_sync(0xFFFFFFFFu, c);
    if ((threadIdx.x & 31) == 0) s_red[parity][threadIdx.x >> 5] = c;
    __syncthreads();
    uint32_t tot = 0;
#pragma unroll
    for (int w = 0; w < kSelWarps; ++w) tot += s_red[parity][w];
    parity ^= 1;
    return tot;
}

// Grid (kSelSlices, T), 512 threads. Rows with n_blocks <= kSmallBlocks: slice 0 runs the single-block selector. Larger rows: slice j
// finds the bin of the 511th largest score from the histogram, compacts the ids of the blocks above it and inside it (ascending),
// takes a ticket; the last slice of the row finishes the selection.
__global__ void __launch_bounds__(kSelThreads) select_kernel(SelArgs a) {
    __shared__ uint32_t s_warp[kSelWarps];
    __shared__ uint32_t s_red[2][kSelWarps];
    __shared__ int s_b1, s_above;
    __shared__ uint32_t s_last;
    __shared__ __align__(16) uint32_t s_ckey[kCandCap];
    __shared__ int32_t s_cid[kCandCap];
    __shared__ int32_t s_aid[512];
    __shared__ int32_t s_sel[512];
    __shared__ uint32_t s_ha[1024], s_hb[1024];
    __shared__ int32_t s_ca[kSelSlices], s_cc[kSelSlices], s_ba[kSelSlices], s_bc[kSelSlices];
    __shared__ uint32_t s_misc[8];

    const int j = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int pos = a.d_pos0[0] + t;
    if (pos + 1 <= kBudget) return;
    if (a.d_dead_from != nullptr && t >= max(1, a.d_dead_from[0])) {
        // dead row: nothing to select (its scores are garbage; on a degenerate row the exact selection takes the 4-8 ms slow path below).
        // Leave the row's histogram and ticket clean whatever the score kernel did.
        if (tid < kHistBins / kSelSlices) a.hist[t * kHistBins + j * (kHistBins / kSelSlices) + tid] = 0u;
        if (j == 0 && tid == 0) a.tickets[t] = 0u;
        return;
    }
    const int n_t = pos >> 2;
    const float* scores = a.scores + static_cast<size_t>(t) * a.max_blocks;
    if (n_t <= kSmallBlocks) {
        if (j == 0) {
            select_small(scores, a.sel_all + t * 512, n_t, s_ckey, s_warp, s_misc);
            if (tid == 0) a.sel_all[t * 512 + 511] = pos >> 2;
        }
        return;
    }
    uint32_t* hist = a.hist + t * kHistBins;

    // this slice's scores do not depend on the histogram: issue their loads first
    const int slice = (n_t + kSelSlices - 1) / kSelSlices;
    const int start = min(j * slice, n_t);
    const int end = min(start + slice, n_t);
    const int ch = (end - start + kSelThreads - 1) / kSelThreads;
    const int b_beg = min(start + tid * ch, end);
    const int b_end = min(b_beg + ch, end);
    constexpr int kPre = 8;
    uint32_t pre_key[kPre];
#pragma unroll
    for (int i = 0; i < kPre; ++i) pre_key[i] = (b_beg + i < b_end) ? __float_as_uint(scores[b_beg + i]) : 0u;
    {   // the bin that holds the 511th largest score; blocks in higher bins: s_above (<= 510)
        uint32_t hv[4], loc = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) { hv[k] = __ldcg(hist + (kHistBins - 1 - tid * 4 - k)); loc += hv[k]; }
        uint32_t total;
        const uint32_t excl = block_excl_scan(loc, s_warp, &total);
        if (excl < static_cast<uint32_t>(kKeep) && excl + loc >= static_cast<uint32_t>(kKeep)) {
            uint32_t run = excl;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (run + hv[k] >= static_cast<uint32_t>(kKeep)) { s_b1 = kHistBins - 1 - tid * 4 - k; s_above = static_cast<int>(run); break; }
                run += hv[k];
            }
        }
        __syncthreads();
    }
    const uint32_t b1 = static_cast<uint32_t>(s_b1);
    uint32_t my_a = 0, my_c = 0;
    for (int i = 0; b_beg + i < b_end; ++i) {
        const uint32_t key = (i < kPre) ? pre_key[i] : __float_as_uint(scores[b_beg + i]);
        const uint32_t bin = key >> kHistShift;
        my_a += (bin > b1);
        my_c += (bin == b1);
    }
    uint32_t tot;
    const uint32_t pre = block_excl_scan((my_a << 22) | my_c, s_warp, &tot);   // above <= 510 (9 bits), candidates < 2^22
    uint32_t ia = pre >> 22, ic = pre & 0x3FFFFFu;
    int32_t* above = a.above_ids + (static_cast<size_t>(t) * kSelSlices + j) * 512;
    int2* cand = reinterpret_cast<int2*>(a.cand_ids) + (static_cast<size_t>(t) * kSelSlices + j) * a.slice_cap;
    for (int i = 0; b_beg + i < b_end; ++i) {
        const uint32_t key = (i < kPre) ? pre_key[i] : __float_as_uint(scores[b_beg + i]);
        const uint32_t bin = key >> kHistShift;
        if (bin > b1) above[ia++] = b_beg + i;
        else if (bin == b1) cand[ic++] = make_int2(b_beg + i, static_cast<int>(key & kLowMask));
    }
    if (tid == 0) a.counts[t * kSelSlices + j] = static_cast<int32_t>(tot);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = (atomicAdd(&a.tickets[t], 1u) == kSelSlices - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // ---- the last slice of the row: gather the lists and finish
    uint32_t cp = 0;
    if (tid < kSelSlices) cp = static_cast<uint32_t>(__ldcg(a.counts + t * kSelSlices + tid));
    uint32_t tp;
    const uint32_t ep = block_excl_scan(cp, s_warp, &tp);    // above in the high bits, candidates in the low 22 bits
    if (tid < kSelSlices) { s_ba[tid] = static_cast<int32_t>(ep >> 22); s_bc[tid] = static_cast<int32_t>(ep & 0x3FFFFFu); s_cc[tid] = static_cast<int32_t>(cp & 0x3FFFFFu); }
    for (int i = tid; i < 1024; i += kSelThreads) { s_ha[i] = 0u; s_hb[i] = 0u; }
    __syncthreads();
    const int n_above = static_cast<int>(tp >> 22);
    const int n_cand = static_cast<int>(tp & 0x3FFFFFu);
    const int need = kKeep - n_above;
    if (tid < n_above) {   // the ids above the cutoff bin, ascending (n_above <= 510)
        const int r = slice_of(s_ba, tid);
        s_aid[tid] = __ldcg(a.above_ids + (static_cast<size_t>(t) * kSelSlices + r) * 512 + (tid - s_ba[r]));
    }
    if (n_cand <= kCandCap) {
        const int2* cl = reinterpret_cast<const int2*>(a.cand_ids) + static_cast<size_t>(t) * kSelSlices * a.slice_cap;
        int2 v[kCandCap / kSelThreads];
#pragma unroll
        for (int k = 0; k < kCandCap / kSelThreads; ++k) {
            const int d = tid + k * kSelThreads;
            if (d < n_cand) {
                const int r = slice_of(s_bc, d);
                v[k] = __ldcg(cl + static_cast<size_t>(r) * a.slice_cap + (d - s_bc[r]));
            }
        }
#pragma unroll
        for (int k = 0; k < kCandCap / kSelThreads; ++k) {
            const int d = tid + k * kSelThreads;
            if (d < n_cand) { s_cid[d] = v[k].x; s_ckey[d] = static_cast<uint32_t>(v[k].y); }
        }
        __syncthreads();
        // threshold (20 bits) in two radix passes of 10 bits on the dense candidate array
        for (int i = tid; i < n_cand; i += kSelThreads) atomicAdd(&s_ha[s_ckey[i] >> 10], 1u);
        __syncthreads();
        block_find_bin1024(s_ha, static_cast<uint32_t>(need), s_warp, &s_misc[0], &s_misc[1]);
        __syncthreads();
        const uint32_t bin_a = s_misc[0], above_a = s_misc[1];
        for (int i = tid; i < n_cand; i += kSelThreads)
            if ((s_ckey[i] >> 10) == bin_a) atomicAdd(&s_hb[s_ckey[i] & 1023u], 1u);
        __syncthreads();
        block_find_bin1024(s_hb, static_cast<uint32_t>(need) - above_a, s_warp, &s_misc[2], &s_misc[3]);
        __syncthreads();
        const uint32_t thr = (bin_a << 10) | s_misc[2];
        const uint32_t eq_need = static_cast<uint32_t>(need) - above_a - s_misc[3];
        const int per = (n_cand + kSelThreads - 1) / kSelThreads;
        const int beg = min(tid * per, n_cand);
        DenseItems it{s_ckey, s_cid, beg, min(beg + per, n_cand) - beg};
        select_ordered(it, thr, eq_need, s_warp, s_sel);
    } else {
        // pathological (the cutoff bin holds more than kCandCap blocks): thread r < kSelSlices walks slice r in global memory
        SliceItems it{reinterpret_cast<const int2*>(a.cand_ids) + (static_cast<size_t>(t) * kSelSlices + (tid < kSelSlices ? tid : 0)) * a.slice_cap,
                      tid < kSelSlices ? s_cc[tid] : 0};
        int parity = 0;
        uint32_t thr = 0;
#pragma unroll 1
        for (int bit = kHistShift - 1; bit >= 0; --bit) {
            const uint32_t cand_t = thr | (1u << bit);
            if (block_count_ge(it, cand_t, s_red, parity) >= static_cast<uint32_t>(need)) thr = cand_t;
        }
        const uint32_t n_gt = block_count_ge(it, thr + 1u, s_red, parity);
        select_ordered(it, thr, static_cast<uint32_t>(need) - n_gt, s_warp, s_sel);
    }
    __syncthreads();
    // merge the two ascending lists (ids are distinct): rank = own index + number of smaller ids in the other list
    int32_t* sel = a.sel_all + t * 512;
    for (int i = tid; i < need; i += kSelThreads) sel[i + lower_bound_smem(s_aid, n_above, s_sel[i])] = s_sel[i];
    for (int i = tid; i < n_above; i += kSelThreads) sel[i + lower_bound_smem(s_sel, need, s_aid[i])] = s_aid[i];
    if (tid == 0) sel[511] = pos >> 2;
    // leave the histogram and the ticket clean for the next call
    for (int i = tid; i < kHistBins; i += kSelThreads) hist[i] = 0u;
    if (tid == 0) a.tickets[t] = 0u;
}

// Split-K pass 1. Grid (2 kv heads, 64 splits, T): block z does split y of kv head x for row z, i.e. the reference split kernel with
// the row's own position, selection and query. Split s of a row = its token slots 32 s .. 32 s + 31 (dense: the positions
// themselves; sparse: sel[(32 s + i) >> 2] * 4 + (i & 3)). Warp w = q head g * 8 + w, in-register online softmax.
// KV reads are shared between the rows through L2 (the attended set of a layer is a few MB). Reusing one block's staged KV for
// several rows in turn is slower: the pass is bound by the per-row arithmetic, which cannot be shared.
// Short-context selector: grid (T), one 512-thread block per row, ~8 KB shared memory. Same device function as slice 0 of select_kernel,
// so the selection is the same bit for bit. Correct for ANY row length (it just does not scale past ~36K tokens: that is what the
// multi-slice select_kernel is for), so a wrongly chosen mode costs time, never correctness.
__global__ void __launch_bounds__(kSelThreads) select_small_kernel(SelArgs a) {
    __shared__ uint32_t s_warp[kSelWarps];
    __shared__ __align__(16) uint32_t s_hist[2048];
    __shared__ uint32_t s_misc[8];
    const int t = blockIdx.x;
    const int pos = a.d_pos0[0] + t;
    if (pos + 1 <= kBudget) return;
    const int n_t = pos >> 2;
    select_small(a.scores + static_cast<size_t>(t) * a.max_blocks, a.sel_all + t * 512, n_t, s_hist, s_warp, s_misc);
    if (threadIdx.x == 0) a.sel_all[t * 512 + 511] = pos >> 2;
}

template <int KV, class Addr>
__global__ void __launch_bounds__(256) attend_kernel(Addr addr, int layer, const float* __restrict__ q_rot,
                                                     const int32_t* __restrict__ sel_blocks, float* __restrict__ split_ws,
                                                     const int32_t* __restrict__ d_pos0) {
    constexpr bool BF = kv_smem_is_bf16(KV);
    __shared__ __align__(16) uint16_t s_k[kTokPerSplit * 256];
    __shared__ __align__(16) uint16_t s_v[kTokPerSplit * 256];
    __shared__ int s_tok[kTokPerSplit];

    const int g = blockIdx.x;       // kv head
    const int s = blockIdx.y;       // split
    const int row = blockIdx.z;
    const int seq_len = d_pos0[0] + row + 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = g * 8 + warp;
    const bool sparse = seq_len > kBudget;

    if (tid < kTokPerSplit) {
        const int i = s * kTokPerSplit + tid;
        int t = -1;
        if (sparse) {
            const int blk = sel_blocks[row * 512 + (i >> 2)];
            if (blk >= 0) { t = blk * 4 + (i & 3); if (t >= seq_len) t = -1; }
        } else {
            t = (i < seq_len) ? i : -1;
        }
        s_tok[tid] = t;
    }
    __syncthreads();
    int any = 0;
    if (tid < kTokPerSplit) any = (s_tok[tid] >= 0);
    float* dst = split_ws + static_cast<size_t>((row * 16 + h) * kSplits + s) * kWsStride;
    if (!__syncthreads_or(any)) {
        if (lane == 0) { dst[256] = -FLT_MAX; dst[257] = 0.0f; }
        return;
    }

    // Cooperative staging: 32 tokens x 512 B (K) + 512 B (V); 1024 uint4 each.
    uint4 kr[4], vr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = tid + r * 256;
        const int tk = idx >> 5, c = idx & 31;
        const int t = s_tok[tk];
        kr[r] = make_uint4(0, 0, 0, 0);
        vr[r] = make_uint4(0, 0, 0, 0);
        if (t >= 0) {
            kr[r] = kv_load8<KV>(reinterpret_cast<const uint16_t*>(addr.k_row(layer, t, g)), 0, c);
            vr[r] = kv_load8<KV>(reinterpret_cast<const uint16_t*>(addr.v_row(layer, t, g)), 0, c);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = tid + r * 256;
        const int tk = idx >> 5, c = idx & 31;
        *reinterpret_cast<uint4*>(s_k + tk * 256 + c * 8) = kr[r];
        *reinterpret_cast<uint4*>(s_v + tk * 256 + c * 8) = vr[r];
    }
    __syncthreads();

    float q[8];
    {
        const float* qr = q_rot + static_cast<size_t>(row) * 4096 + h * 256 + lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(qr);
        const float4 b = *reinterpret_cast<const float4*>(qr + 4);
        q[0] = a.x * 0.0625f; q[1] = a.y * 0.0625f; q[2] = a.z * 0.0625f; q[3] = a.w * 0.0625f;
        q[4] = b.x * 0.0625f; q[5] = b.y * 0.0625f; q[6] = b.z * 0.0625f; q[7] = b.w * 0.0625f;
    }
    float m = -FLT_MAX, l = 0.0f;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

#pragma unroll 2
    for (int c = 0; c < kTokPerSplit / 4; ++c) {
        float sc[4];
        bool ok[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tk = c * 4 + j;
            ok[j] = (s_tok[tk] >= 0);
            float kf[8];
            kv_unpack8<BF>(*reinterpret_cast<const uint4*>(s_k + tk * 256 + lane * 8), kf);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q[i], kf[i], d);
            sc[j] = d;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = warp_sum(sc[j]);
        float cm = -FLT_MAX;
        bool any_ok = false;
#pragma unroll
        for (int j = 0; j < 4; ++j) { if (ok[j]) { cm = fmaxf(cm, sc[j]); any_ok = true; } }
        if (!any_ok) continue;                      // warp-uniform
        const float nm = fmaxf(m, cm);
        const float scale = (l > 0.0f) ? __expf(m - nm) : 0.0f;
        float p[4];
        float psum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { p[j] = ok[j] ? __expf(sc[j] - nm) : 0.0f; psum += p[j]; }
        l = l * scale + psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= scale;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tk = c * 4 + j;
            float vf[8];
            kv_unpack8<BF>(*reinterpret_cast<const uint4*>(s_v + tk * 256 + lane * 8), vf);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(p[j], vf[i], acc[i]);
        }
        m = nm;
    }

    float4* d4 = reinterpret_cast<float4*>(dst + lane * 8);
    d4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    d4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) { dst[256] = m; dst[257] = l; }
}

// Tiered VRAM-only split-K pass 1: reads 100% from VRAM via sel_ptr[T][512] resolved by qsa_resolve_stage.
// Single code path across dense/sparse, hot-VRAM/staged-RAM, BF16/FP16/FP8/NVFP4; 0-ULP bitwise identical to attend_kernel.
// attend_tiered_kernel<KV_PAIR, int> takes one argument more, the tag of the pair: this kernel sees the blocks and no KvView. Three blocks of it have to fit a processor at a time, as of the others do (at most
// 80 registers): the compiler would take a few more, and a window of eight rows would wait for them.
template <int KV, class... Tag>
__global__ void __launch_bounds__(256, (KV == KV_PAIR ? 3 : 0)) attend_tiered_kernel(const float* __restrict__ q_rot,
                                                            const int32_t* __restrict__ sel_blocks,
                                                            const uint8_t* const* __restrict__ sel_ptr,
                                                            float* __restrict__ split_ws,
                                                            const int32_t* __restrict__ d_pos0, Tag... tag) {
    constexpr bool BF = kv_smem_is_bf16(KV);
    __shared__ __align__(16) uint16_t s_k[kTokPerSplit * 256];
    __shared__ __align__(16) uint16_t s_v[kTokPerSplit * 256];
    __shared__ const uint8_t* s_bp[kTokPerSplit / 4];
    __shared__ uint8_t s_ok[kTokPerSplit];

    const int g = blockIdx.x;       // kv head
    const int s = blockIdx.y;       // split (0..63)
    const int row = blockIdx.z;
    const int seq_len = d_pos0[0] + row + 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = g * 8 + warp;
    const bool sparse = seq_len > kBudget;

    if (tid < kTokPerSplit / 4) {
        s_bp[tid] = sel_ptr[row * 512 + s * (kTokPerSplit / 4) + tid];
    }
    __syncthreads();
    if (tid < kTokPerSplit) {
        const int i = s * kTokPerSplit + tid;
        const uint8_t* bp = s_bp[tid >> 2];
        uint8_t ok = 0;
        if (bp != nullptr) {
            if (sparse) {
                const int blk = sel_blocks[row * 512 + (i >> 2)];
                if (blk >= 0 && blk * 4 + (i & 3) < seq_len) ok = 1;
            } else {
                if (i < seq_len) ok = 1;
            }
        }
        s_ok[tid] = ok;
    }
    __syncthreads();
    int any = 0;
    if (tid < kTokPerSplit) any = (s_ok[tid] != 0);
    float* dst = split_ws + static_cast<size_t>((row * 16 + h) * kSplits + s) * kWsStride;
    if (!__syncthreads_or(any)) {
        if (lane == 0) { dst[256] = -FLT_MAX; dst[257] = 0.0f; }
        return;
    }

    // Cooperative staging: 32 tokens x 512 B (K) + 512 B (V); 1024 uint4 each.
    uint4 kr[4], vr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = tid + r * 256;
        const int tk = idx >> 5, c = idx & 31;
        kr[r] = make_uint4(0, 0, 0, 0);
        vr[r] = make_uint4(0, 0, 0, 0);
        if constexpr (KV != KV_PAIR) {
            if (s_ok[tk]) {
                const uint8_t* bp = s_bp[tk >> 2];
                const int sub = tk & 3;
                kr[r] = kv_load8<KV>(reinterpret_cast<const uint16_t*>(kv_block_k_row(bp, KV, sub, g)), 0, c);
                vr[r] = kv_load8<KV>(reinterpret_cast<const uint16_t*>(kv_block_v_row(bp, KV, sub, g)), 0, c);
            }
        }
    }
    if constexpr (KV == KV_PAIR) kv_pair_stage(tag..., s_bp, s_ok, g, tid, kr, vr);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = tid + r * 256;
        const int tk = idx >> 5, c = idx & 31;
        *reinterpret_cast<uint4*>(s_k + tk * 256 + c * 8) = kr[r];
        *reinterpret_cast<uint4*>(s_v + tk * 256 + c * 8) = vr[r];
    }
    __syncthreads();

    float q[8];
    {
        const float* qr = q_rot + static_cast<size_t>(row) * 4096 + h * 256 + lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(qr);
        const float4 b = *reinterpret_cast<const float4*>(qr + 4);
        q[0] = a.x * 0.0625f; q[1] = a.y * 0.0625f; q[2] = a.z * 0.0625f; q[3] = a.w * 0.0625f;
        q[4] = b.x * 0.0625f; q[5] = b.y * 0.0625f; q[6] = b.z * 0.0625f; q[7] = b.w * 0.0625f;
    }
    float m = -FLT_MAX, l = 0.0f;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

#pragma unroll 2
    for (int c = 0; c < kTokPerSplit / 4; ++c) {
        float sc[4];
        bool ok[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tk = c * 4 + j;
            ok[j] = (s_ok[tk] != 0);
            float kf[8];
            kv_unpack8<BF>(*reinterpret_cast<const uint4*>(s_k + tk * 256 + lane * 8), kf);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q[i], kf[i], d);
            sc[j] = d;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = warp_sum(sc[j]);
        float cm = -FLT_MAX;
        bool any_ok = false;
#pragma unroll
        for (int j = 0; j < 4; ++j) { if (ok[j]) { cm = fmaxf(cm, sc[j]); any_ok = true; } }
        if (!any_ok) continue;
        const float nm = fmaxf(m, cm);
        const float scale = (l > 0.0f) ? __expf(m - nm) : 0.0f;
        float p[4];
        float psum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { p[j] = ok[j] ? __expf(sc[j] - nm) : 0.0f; psum += p[j]; }
        l = l * scale + psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= scale;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tk = c * 4 + j;
            float vf[8];
            kv_unpack8<BF>(*reinterpret_cast<const uint4*>(s_v + tk * 256 + lane * 8), vf);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(p[j], vf[i], acc[i]);
        }
        m = nm;
    }

    float4* d4 = reinterpret_cast<float4*>(dst + lane * 8);
    d4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    d4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) { dst[256] = m; dst[257] = l; }
}

// MTP T=1 in-place indexer prep: updates idx_tail[(pos & 3)], writes pooled block to addr.idx_block(layer, pos>>2) when (pos&3)==3,
// and computes rotated indexer Q heads when pos + 1 > kBudget. Bit-exact to qsa_idx_append_and_qnorm_devpos_kernel.
template <class Addr>
__global__ void __launch_bounds__(128) mtp_idx_prep_kernel(Addr addr, int layer, const float* __restrict__ idx_qk,
                                                           const uint16_t* __restrict__ idx_q_norm,
                                                           const uint16_t* __restrict__ idx_k_norm,
                                                           const float* __restrict__ cos_tab,
                                                           const float* __restrict__ sin_tab,
                                                           const RopeMap* __restrict__ rope,
                                                           float* __restrict__ idx_tail,
                                                           float* __restrict__ idx_q_rot,
                                                           const int32_t* __restrict__ d_pos, float eps) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    const int b = blockIdx.x;   // 0..3 = Q heads, 4 = K tail/pool
    const int d = threadIdx.x;
    const int pos = d_pos[0];

    if (b == 4) {
        const float kv = idx_qk[512 + d];
        idx_tail[(pos & 3) * 128 + d] = kv;
        if ((pos & 3) != 3) return;
        const float mean_k = 0.25f * (idx_tail[0 * 128 + d] + idx_tail[1 * 128 + d] + idx_tail[2 * 128 + d] + kv);
        float sq = warp_sum(mean_k * mean_k);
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
        addr.idx_block(layer, pos >> 2)[d] = out_v;
        return;
    }

    if (pos + 1 <= kBudget) return;
    const float qv = idx_qk[b * 128 + d];
    float sq = warp_sum(qv * qv);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d < 32) {
        float tot = (d < 4) ? s_red[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_buf[d] = qv * s_red[0] * (1.0f + bf16f(idx_q_norm[d]));
    __syncthreads();
    float out_v = s_buf[d];
    if (d < 64) {
        float rc, rs;
        rope_cs(cos_tab, sin_tab, rope, pos, d & 31, rc, rs);
        if (d < 32) out_v = s_buf[d] * rc - s_buf[d + 32] * rs;
        else out_v = s_buf[d - 32] * rs + s_buf[d] * rc;
    }
    idx_q_rot[b * 128 + d] = out_v;
}

// Split-K pass 2: merge the 64 partials + output sigmoid gate. Grid (16 heads, T).
// TURNED: the cache holds the values turned (kv/kv_form.hpp), so their sum is too: back before the gate.
template <bool TURNED>
__global__ void __launch_bounds__(256) reduce_gate_kernel(const float* __restrict__ split_ws, const float* __restrict__ q_full,
                                                          float* __restrict__ attn_out) {
    __shared__ float s_w[kSplits];
    __shared__ float s_m[kSplits];
    __shared__ float s_l[kSplits];
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int d = threadIdx.x;
    const float* base = split_ws + static_cast<size_t>((row * 16 + h) * kSplits) * kWsStride;

    if (d < kSplits) {
        s_m[d] = base[static_cast<size_t>(d) * kWsStride + 256];
        s_l[d] = base[static_cast<size_t>(d) * kWsStride + 257];
    }
    float a[kSplits];
#pragma unroll
    for (int s = 0; s < kSplits; ++s) a[s] = base[static_cast<size_t>(s) * kWsStride + d];
    __syncthreads();
    float g_max = -FLT_MAX;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) if (s_l[s] > 0.0f) g_max = fmaxf(g_max, s_m[s]);
    if (d < kSplits) s_w[d] = (s_l[d] > 0.0f) ? __expf(s_m[d] - g_max) : 0.0f;
    __syncthreads();
    float g_l = 0.0f, g_acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) {
            g_l += s_l[s] * w;
            g_acc = fmaf(a[s], w, g_acc);
        }
    }
    float attn_val = g_acc / g_l;
    if constexpr (TURNED) attn_val = __fmul_rn(kv_turn(d, attn_val), kKvTurnBack);
    const float gate_val = q_full[static_cast<size_t>(row) * 8192 + h * 512 + 256 + d];
    attn_out[static_cast<size_t>(row) * 4096 + h * 256 + d] = attn_val * sigmoid_f(gate_val);
}

// Apply rows < n_keep of the window to the committed indexer tail and pooled blocks. Grid: 10 layers, 128 threads.
template <class Addr>
__global__ void __launch_bounds__(128) commit_kernel(Addr addr, const float* __restrict__ win_key, const float* __restrict__ win_pool,
                                                     const int32_t* __restrict__ win_pos0, float* __restrict__ idx_tail,
                                                     const int32_t* __restrict__ d_n_keep, int T) {
    const int layer = blockIdx.x;
    const int d = threadIdx.x;
    const int pos0 = win_pos0[layer];
    const int n = min(d_n_keep[0], T);

    // tail slot (p & 3) holds the key of the latest committed position p
    for (int t = max(0, n - 4); t < n; ++t)
        idx_tail[layer * 512 + ((pos0 + t) & 3) * 128 + d] = win_key[(layer * 8 + t) * 128 + d];
    const int b0 = pos0 >> 2;
    for (int j = 0; j < 2; ++j) {
        const int t_done = (b0 + j) * 4 + 3 - pos0;   // window row that completes block b0 + j
        if (t_done < n) addr.idx_block(layer, b0 + j)[d] = win_pool[(layer * 2 + j) * 128 + d];
    }
}

// ------------------------------------------------------------------------------------------------ host
enum : int { kPartIndex = 1, kPartAttend = 2 };

struct Call {
    const QsaWM* w;
    int layer;
    const float *qkv, *k, *v, *idx_qk;
    QsaWindowScratch* sc;
    const int32_t* d_pos0;
    float* attn_y;
    int T;
    float eps;
};

template <int T, class Addr, bool kHist>
void launch_score(QsaWindowScratch* sc, const Addr& addr, int layer, const float* win_pool, const int32_t* d_pos0, cudaStream_t s,
                  const int32_t* d_dead_from = nullptr) {
    const size_t smem = kHist ? static_cast<size_t>(T) * kHistBins * sizeof(uint32_t) : 0;
    static int grid = 0;
    if (grid == 0) {
        if (smem) cudaFuncSetAttribute(score_kernel<T, Addr, kHist>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        int occ = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, score_kernel<T, Addr, kHist>, 256, smem);
        grid = std::max(1, occ) * sc->sm_count;
    }
    const int g = std::min(grid, (sc->max_blocks + 7) / 8);
    score_kernel<T, Addr, kHist><<<g, 256, smem, s>>>(addr, layer, sc->idx_q_rot, win_pool, sc->idx_scores, sc->sel_hist, d_pos0, sc->max_blocks, d_dead_from);
}

// The kernel that writes the rows of a pair takes KvAddrPair; the index half knows no form, the indexer's keys lie apart in the tiered layout.
template <int KV, class Addr>
using RowAddr = std::conditional_t<KV == KV_PAIR, KvAddrPair, Addr>;

template <int KV, class Addr>
void run(const Call& c, int parts, Addr addr, cudaStream_t s) {
    const QsaWM& w = *c.w;
    QsaWindowScratch* sc = c.sc;
    const int layer = c.layer, T = c.T;
    PrepArgs a{};
    a.q_full = c.qkv;
    a.k_in = c.k;
    a.v_in = c.v;
    a.idx_qk = c.idx_qk;
    a.q_norm = w.q_norm.raw_bf16();
    a.k_norm = w.k_norm.raw_bf16();
    a.idx_q_norm = w.idx_q_norm.raw_bf16();
    a.idx_k_norm = w.idx_k_norm.raw_bf16();
    a.cos_tab = sc->rope_cos;
    a.sin_tab = sc->rope_sin;
    a.rope = sc->rope_map;
    a.idx_tail = sc->idx_tail + layer * 512;
    a.win_key = sc->win_key + layer * 8 * 128;
    a.win_pool = sc->win_pool + layer * 2 * 128;
    a.win_pos0 = sc->win_pos0 + layer;
    a.q_rot = sc->q_rot;
    a.idx_q_rot = sc->idx_q_rot;
    a.d_pos0 = c.d_pos0;
    a.layer = layer;
    a.eps = c.eps;
    if (!a.q_norm || !a.k_norm || !a.idx_q_norm || !a.idx_k_norm) {
        std::fprintf(stderr, "win_qsa: the norm vectors must be raw BF16\n");
        std::abort();
    }

    const int first = (parts & kPartAttend) ? 0 : kPrepKvBlocks;
    const int blocks = ((parts & kPartAttend) ? kPrepKvBlocks : 0) + ((parts & kPartIndex) ? kPrepIdxBlocks : 0);
    prep_kernel<KV, RowAddr<KV, Addr>><<<dim3(blocks, T), 256, 0, s>>>(a, RowAddr<KV, Addr>{addr.v}, first);
    // kQsaIndexDense: every row of the window has <= kBudget tokens, the attention is dense and reads no selection: nothing to launch.
    if ((parts & kPartIndex) && sc->mode != kQsaIndexDense) {
        const bool lng = sc->mode == kQsaIndexLong;
        const int32_t* dead_from = T > 1 ? bfuzed::g_wen_dead_from : nullptr;   // dead rows are not scored / selected
        switch (T) {
#define SCORE_CASE(K) case K: if (lng) launch_score<K, Addr, true>(sc, addr, layer, a.win_pool, c.d_pos0, s, dead_from);                                 else launch_score<K, Addr, false>(sc, addr, layer, a.win_pool, c.d_pos0, s, dead_from); break;
            SCORE_CASE(1) SCORE_CASE(2) SCORE_CASE(3) SCORE_CASE(4) SCORE_CASE(5) SCORE_CASE(6) SCORE_CASE(7) SCORE_CASE(8)
#undef SCORE_CASE
        }
        SelArgs sa{sc->idx_scores, sc->sel_hist, sc->sel_cand, sc->sel_above, sc->sel_counts, sc->sel_tickets, sc->sel_blocks, c.d_pos0,
                   sc->max_blocks, sc->slice_cap, dead_from};
        if (lng) select_kernel<<<dim3(kSelSlices, T), kSelThreads, 0, s>>>(sa);
        else select_small_kernel<<<T, kSelThreads, 0, s>>>(sa);
    }
    // resolve selected blocks -> 100% VRAM pointers at the end of the index half (it runs on a side stream, overlapping the q projection).
    if ((parts & kPartIndex) && addr.v.is_tiered()) {
        launch_qsa_resolve_stage(addr.v, layer, sc->sel_blocks, sc->sel_ptr, sc->stage_plan, c.d_pos0, T,
                                 sc->mode == kQsaIndexDense, s, T > 1 ? bfuzed::g_wen_dead_from : nullptr);   // dead rows
    }
    if (parts & kPartAttend) {
        if constexpr (KV == KV_PAIR) {
            attend_tiered_kernel<KV, int><<<dim3(2, kSplits, T), 256, 0, s>>>(sc->q_rot, sc->sel_blocks, sc->sel_ptr, sc->split_ws, c.d_pos0, addr.v.dtype);
        } else if (addr.v.is_tiered()) {
            attend_tiered_kernel<KV><<<dim3(2, kSplits, T), 256, 0, s>>>(sc->q_rot, sc->sel_blocks, sc->sel_ptr, sc->split_ws, c.d_pos0);
        } else {
            attend_kernel<KV, Addr><<<dim3(2, kSplits, T), 256, 0, s>>>(addr, layer, sc->q_rot, sc->sel_blocks, sc->split_ws, c.d_pos0);
        }
        if (kv_turned(kv_pair_of(addr.v.dtype).v)) reduce_gate_kernel<true><<<dim3(16, T), 256, 0, s>>>(sc->split_ws, c.qkv, c.attn_y);
        else reduce_gate_kernel<false><<<dim3(16, T), 256, 0, s>>>(sc->split_ws, c.qkv, c.attn_y);
    }
}

template <class Addr>
void run_dtype(const Call& c, int parts, const KvView& kv, cudaStream_t s) {
    const Addr addr{kv};
    switch (kv.dtype) {
        case KV_BF16: run<KV_BF16>(c, parts, addr, s); break;
        case KV_FP16: run<KV_FP16>(c, parts, addr, s); break;
        case KV_FP8: run<KV_FP8>(c, parts, addr, s); break;
        case KV_NVFP4: run<KV_NVFP4>(c, parts, addr, s); break;
        default:
            std::fprintf(stderr, "win_qsa: unknown KV dtype %d\n", kv.dtype);
            std::abort();
    }
}

// A pair of forms lives in the tiered layout, the engine's only one; the other two hold the caches of one form
void check_pair_layout(const KvView& kv) {
    if (kv.is_tiered()) return;
    std::fprintf(stderr, "win_qsa: KV dtype %d (keys and values in forms of their own) needs the tiered layout\n", kv.dtype);
    std::abort();
}

void dispatch(const Call& c, int parts, const KvView& kv, cudaStream_t s) {
    if (c.T < 1 || c.T > kWinMaxT) {
        std::fprintf(stderr, "win_qsa: T must be 1..8 (got %d)\n", c.T);
        std::abort();
    }
    if (kv_is_pair(kv.dtype)) {
        check_pair_layout(kv);
        run<KV_PAIR>(c, parts, KvAddrPaged{kv}, s);
    } else if (kv.page_base) run_dtype<KvAddrPaged>(c, parts, kv, s);
    else run_dtype<KvAddrLegacy>(c, parts, kv, s);
}

}  // namespace wqsa
}  // namespace

bool qsa_window_scratch_create_rows(QsaWindowScratch& s, int max_seq, int max_T, bool with_win_commit,
                                    const float* rope_cos, const float* rope_sin, float* idx_tail) {
    s = QsaWindowScratch{};
    s.rope_cos = rope_cos;
    s.rope_sin = rope_sin;
    s.idx_tail = idx_tail;
    s.max_blocks = (max_seq + 3) / 4;
    s.slice_cap = (s.max_blocks + wqsa::kSelSlices - 1) / wqsa::kSelSlices;
    auto alloc = [](auto*& p, size_t n) { return cudaMalloc(&p, n * sizeof(*p)) == cudaSuccess; };
    bool ok = true;
    if (with_win_commit) {
        ok = ok && alloc(s.win_key, 10ull * kWinMaxT * 128) && alloc(s.win_pool, 10ull * 2 * 128) && alloc(s.win_pos0, 10);
    }
    ok = ok &&
         alloc(s.q_rot, static_cast<size_t>(max_T) * 16 * 256) &&
         alloc(s.idx_q_rot, static_cast<size_t>(max_T) * 4 * 128) &&
         alloc(s.idx_scores, static_cast<size_t>(max_T) * s.max_blocks) &&
         alloc(s.sel_blocks, static_cast<size_t>(max_T) * 512) &&
         alloc(s.split_ws, static_cast<size_t>(max_T) * 16 * wqsa::kSplits * wqsa::kWsStride) &&
         alloc(s.sel_hist, static_cast<size_t>(max_T) * wqsa::kHistBins) &&
         alloc(s.sel_tickets, static_cast<size_t>(max_T)) &&
         alloc(s.sel_cand, 2ull * static_cast<size_t>(max_T) * wqsa::kSelSlices * s.slice_cap) &&
         alloc(s.sel_above, static_cast<size_t>(max_T) * wqsa::kSelSlices * 512) &&
         alloc(s.sel_counts, static_cast<size_t>(max_T) * wqsa::kSelSlices) &&
         alloc(s.sel_ptr, static_cast<size_t>(max_T) * 512) &&
         alloc(s.stage_plan, 1);
    if (!ok) {
        qsa_window_scratch_destroy(s);
        return false;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&s.sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (cudaMemset(s.sel_hist, 0, static_cast<size_t>(max_T) * wqsa::kHistBins * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(s.sel_tickets, 0, static_cast<size_t>(max_T) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(s.sel_ptr, 0, static_cast<size_t>(max_T) * 512 * sizeof(uint8_t*)) != cudaSuccess ||
        cudaMemset(s.stage_plan, 0, sizeof(QsaStagePlan)) != cudaSuccess) {
        qsa_window_scratch_destroy(s);
        return false;
    }
    if (with_win_commit) {
        // qsa_commit_all covers all 10 layers: a layer without a window yet must hold a valid (zero) view
        if (cudaMemset(s.win_key, 0, 10ull * kWinMaxT * 128 * sizeof(float)) != cudaSuccess ||
            cudaMemset(s.win_pool, 0, 10ull * 2 * 128 * sizeof(float)) != cudaSuccess ||
            cudaMemset(s.win_pos0, 0, 10 * sizeof(int32_t)) != cudaSuccess) {
            qsa_window_scratch_destroy(s);
            return false;
        }
    }
    return true;
}

bool qsa_window_scratch_create(QsaWindowScratch& s, int max_seq, const float* rope_cos, const float* rope_sin, float* idx_tail, int rows) {
    return qsa_window_scratch_create_rows(s, max_seq, std::max(rows, kWinMaxT), true, rope_cos, rope_sin, idx_tail);
}

size_t qsa_window_scratch_row_bytes(int max_seq) {
    const size_t max_blocks = static_cast<size_t>((max_seq + 3) / 4);
    const size_t slice_cap = (max_blocks + wqsa::kSelSlices - 1) / wqsa::kSelSlices;
    return sizeof(float) * (16 * 256 + 4 * 128 + max_blocks + static_cast<size_t>(16) * wqsa::kSplits * wqsa::kWsStride) +
           sizeof(int32_t) * (512 + 2 * wqsa::kSelSlices * slice_cap + wqsa::kSelSlices * 512) +
           sizeof(uint32_t) * (wqsa::kHistBins + 1 + wqsa::kSelSlices) + sizeof(uint8_t*) * 512;
}

bool qsa_window_scratch_create_mtp(QsaWindowScratch& s, int max_seq, const float* rope_cos, const float* rope_sin, float* idx_tail) {
    return qsa_window_scratch_create_rows(s, max_seq, 1, false, rope_cos, rope_sin, idx_tail);
}

void qsa_window_scratch_destroy(QsaWindowScratch& s) {
    cudaFree(s.win_key);
    cudaFree(s.win_pool);
    cudaFree(s.win_pos0);
    cudaFree(s.q_rot);
    cudaFree(s.idx_q_rot);
    cudaFree(s.idx_scores);
    cudaFree(s.sel_blocks);
    cudaFree(s.split_ws);
    cudaFree(s.sel_hist);
    cudaFree(s.sel_tickets);
    cudaFree(s.sel_cand);
    cudaFree(s.sel_above);
    cudaFree(s.sel_counts);
    cudaFree(s.sel_ptr);
    cudaFree(s.stage_plan);
    s = QsaWindowScratch{};
}

void win_qsa_index(const QsaWM& w, int qsa_layer, const float* idx_qk, const KvView& kv, QsaWindowScratch* scratch,
                   const int32_t* d_pos0, int T, float eps, cudaStream_t s) {
    const wqsa::Call c{&w, qsa_layer, nullptr, nullptr, nullptr, idx_qk, scratch, d_pos0, nullptr, T, eps};
    wqsa::dispatch(c, wqsa::kPartIndex, kv, s);
}

void win_qsa_attend(const QsaWM& w, int qsa_layer, const float* qkv, const float* k, const float* v, const KvView& kv,
                    QsaWindowScratch* scratch, const int32_t* d_pos0, float* attn_y, int T, float eps, cudaStream_t s) {
    const wqsa::Call c{&w, qsa_layer, qkv, k, v, nullptr, scratch, d_pos0, attn_y, T, eps};
    wqsa::dispatch(c, wqsa::kPartAttend, kv, s);
}

namespace {
template <class Addr>
void mtp_index_impl(const QsaWM& w, const Addr& addr, int kv_layer, const float* idx_qk, float* idx_tail,
                    QsaWindowScratch* sc, const int32_t* d_pos, float eps, cudaStream_t s) {
    wqsa::mtp_idx_prep_kernel<Addr><<<5, 128, 0, s>>>(
        addr, kv_layer, idx_qk, w.idx_q_norm.raw_bf16(), w.idx_k_norm.raw_bf16(),
        sc->rope_cos, sc->rope_sin, sc->rope_map, idx_tail, sc->idx_q_rot, d_pos, eps);
    wqsa::launch_score<1, Addr, true>(sc, addr, kv_layer, nullptr, d_pos, s);
    wqsa::SelArgs sa{sc->idx_scores, sc->sel_hist, sc->sel_cand, sc->sel_above, sc->sel_counts, sc->sel_tickets,
                     sc->sel_blocks, d_pos, sc->max_blocks, sc->slice_cap, nullptr};
    wqsa::select_kernel<<<dim3(wqsa::kSelSlices, 1), wqsa::kSelThreads, 0, s>>>(sa);
    if (addr.v.is_tiered()) {
        launch_qsa_resolve_stage(addr.v, kv_layer, sc->sel_blocks, sc->sel_ptr, sc->stage_plan, d_pos, 1, false, s);
    }
}

template <int KV, class Addr>
void mtp_attend_impl(const QsaWM& w, const Addr& addr, int kv_layer, const float* qkv, const float* k, const float* v,
                     QsaWindowScratch* sc, const int32_t* d_pos, float* attn_y, float eps, cudaStream_t s) {
    wqsa::PrepArgs a{};
    a.q_full = qkv;
    a.k_in = k;
    a.v_in = v;
    a.q_norm = w.q_norm.raw_bf16();
    a.k_norm = w.k_norm.raw_bf16();
    a.cos_tab = sc->rope_cos;
    a.sin_tab = sc->rope_sin;
    a.rope = sc->rope_map;
    a.q_rot = sc->q_rot;
    a.d_pos0 = d_pos;
    a.layer = kv_layer;
    a.eps = eps;
    wqsa::prep_kernel<KV, wqsa::RowAddr<KV, Addr>><<<dim3(wqsa::kPrepKvBlocks, 1), 256, 0, s>>>(a, wqsa::RowAddr<KV, Addr>{addr.v}, 0);
    if constexpr (KV == KV_PAIR) {
        wqsa::attend_tiered_kernel<KV, int><<<dim3(2, wqsa::kSplits, 1), 256, 0, s>>>(sc->q_rot, sc->sel_blocks, sc->sel_ptr, sc->split_ws, d_pos, addr.v.dtype);
    } else if (addr.v.is_tiered()) {
        wqsa::attend_tiered_kernel<KV><<<dim3(2, wqsa::kSplits, 1), 256, 0, s>>>(
            sc->q_rot, sc->sel_blocks, sc->sel_ptr, sc->split_ws, d_pos);
    } else {
        wqsa::attend_kernel<KV, Addr><<<dim3(2, wqsa::kSplits, 1), 256, 0, s>>>(
            addr, kv_layer, sc->q_rot, sc->sel_blocks, sc->split_ws, d_pos);
    }
    if (kv_turned(kv_pair_of(addr.v.dtype).v)) wqsa::reduce_gate_kernel<true><<<dim3(16, 1), 256, 0, s>>>(sc->split_ws, qkv, attn_y);
    else wqsa::reduce_gate_kernel<false><<<dim3(16, 1), 256, 0, s>>>(sc->split_ws, qkv, attn_y);
}
}  // namespace

void win_qsa_mtp_index(const QsaWM& w, const KvView& kv, int kv_layer, const float* idx_qk, float* idx_tail,
                       QsaWindowScratch* scratch, const int32_t* d_pos, float eps, cudaStream_t s) {
    if (kv.page_base) mtp_index_impl(w, KvAddrPaged{kv}, kv_layer, idx_qk, idx_tail, scratch, d_pos, eps, s);
    else mtp_index_impl(w, KvAddrLegacy{kv}, kv_layer, idx_qk, idx_tail, scratch, d_pos, eps, s);
}

void win_qsa_mtp_attend(const QsaWM& w, const KvView& kv, int kv_layer, const float* qkv, const float* k, const float* v,
                        QsaWindowScratch* scratch, const int32_t* d_pos, float* attn_y, float eps, cudaStream_t s) {
    auto run_addr = [&](auto addr) {
        switch (kv.dtype) {
            case KV_BF16: mtp_attend_impl<KV_BF16>(w, addr, kv_layer, qkv, k, v, scratch, d_pos, attn_y, eps, s); break;
            case KV_FP16: mtp_attend_impl<KV_FP16>(w, addr, kv_layer, qkv, k, v, scratch, d_pos, attn_y, eps, s); break;
            case KV_FP8: mtp_attend_impl<KV_FP8>(w, addr, kv_layer, qkv, k, v, scratch, d_pos, attn_y, eps, s); break;
            default: mtp_attend_impl<KV_NVFP4>(w, addr, kv_layer, qkv, k, v, scratch, d_pos, attn_y, eps, s); break;
        }
    };
    if (kv_is_pair(kv.dtype)) {
        wqsa::check_pair_layout(kv);
        mtp_attend_impl<KV_PAIR>(w, KvAddrPaged{kv}, kv_layer, qkv, k, v, scratch, d_pos, attn_y, eps, s);
    } else if (kv.page_base) run_addr(KvAddrPaged{kv});
    else run_addr(KvAddrLegacy{kv});
}

void qsa_commit_all(const KvView& kv, const QsaWindowScratch* scratch, const int32_t* d_n_keep, int T, cudaStream_t s) {
    if (kv.page_base)
        wqsa::commit_kernel<KvAddrPaged><<<kQsaLayers, 128, 0, s>>>(KvAddrPaged{kv}, scratch->win_key, scratch->win_pool, scratch->win_pos0, scratch->idx_tail, d_n_keep, T);
    else
        wqsa::commit_kernel<KvAddrLegacy><<<kQsaLayers, 128, 0, s>>>(KvAddrLegacy{kv}, scratch->win_key, scratch->win_pool, scratch->win_pos0, scratch->idx_tail, d_n_keep, T);
}

}  // namespace bfuzed
