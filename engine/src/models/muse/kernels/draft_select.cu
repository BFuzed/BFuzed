// The choice of the drafts (draft_kernels.hpp): the 16 best tokens of each row behind the anchor, then DFlash2's candidate selector: the score of token b after token a is b's logit plus
// <pred(a) * h, succ(b)>, and the path takes the best token after the one before it, from the anchor on. The scores of every pair a path could meet are computed together, so the walk
// itself is a chain of lookups. The tree over the same scores (draft_tree.hpp) grows by the likeliest open place.
#include "models/muse/kernels/draft_kernels.hpp"

#include "dense/launch.cuh"
#include "sampler.hpp"

#include <cfloat>

namespace bfuzed::muse {
namespace {
using dense::pdl_next;
using dense::pdl_wait;

constexpr int kChunks = 64;                                   // of a row of the vocabulary, a warp each
__host__ __device__ constexpr int succ_rows(int drafts) { return drafts * kTopK; }     // codebook rows of a block's drafts: the candidates of every row as the token after ..
__host__ __device__ constexpr int pred_rows(int drafts) { return 1 + (drafts - 1) * kTopK; }                     // .. and, but for the last row, as the token before; row 0: the anchor

struct Work {                                                 // the scratch, one a block; a shorter one uses the first rows of every array
    float chunk_v[kDrafts][kChunks * kTopK];
    int32_t chunk_i[kDrafts][kChunks * kTopK];
    float top_v[kDrafts][kTopK];
    int32_t top_i[kDrafts][kTopK];
    uint16_t succ[succ_rows(kDrafts)][kSelectorRank], pred[pred_rows(kDrafts)][kSelectorRank];
    int32_t best[kDrafts][kTopK];                             // the best candidate after candidate a of the row before (row 0: after the anchor, a = 0) ..
    float conf[kDrafts][kTopK];                               // .. and its share of the 16
    float edge[kDrafts][kTopK][kTopK];                        // the logarithm of the chance of candidate c after candidate a, as the tree sees it
};

constexpr float kNever = -1e30f;                              // the logarithm of no chance at all

__device__ __forceinline__ float bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

struct Who { int32_t of[kPassBlocks]; };
__global__ void who_kernel(const Who who, int32_t* of) { of[threadIdx.x] = who.of[threadIdx.x]; }

// The 16 largest of a chunk by one warp: every lane keeps the 16 largest of its own values sorted, then the warp takes the largest head 16 times. Equal values: the lower lane.
__global__ void __launch_bounds__(32) top_chunk_kernel(const float* __restrict__ logits, Work* __restrict__ work, int drafts) {
    pdl_wait();
    pdl_next();
    const int row = blockIdx.x, e = row % drafts, chunk = blockIdx.y, lane = threadIdx.x;
    Work* const w = work + row / drafts;
    const int begin = static_cast<int>(static_cast<int64_t>(kVocab) * chunk / kChunks), end = static_cast<int>(static_cast<int64_t>(kVocab) * (chunk + 1) / kChunks);
    const float* const from = logits + static_cast<size_t>(row) * kHeadRows;
    float v[kTopK];
    int32_t id[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) v[k] = -FLT_MAX, id[k] = 0;
    for (int i = begin + lane; i < end; i += 32) {
        float cv = from[i];
        if (!(cv > v[kTopK - 1])) continue;
        int32_t ci = i;
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
            if (cv > v[k]) {
                const float tv = v[k];
                const int32_t ti = id[k];
                v[k] = cv, id[k] = ci;
                cv = tv, ci = ti;
            }
    }
    for (int r = 0; r < kTopK; ++r) {
        float bv = v[0];
        int bl = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
            if (ov > bv || (ov == bv && ol < bl)) bv = ov, bl = ol;
        }
        if (lane != bl) continue;
        w->chunk_v[e][chunk * kTopK + r] = v[0];
        w->chunk_i[e][chunk * kTopK + r] = id[0];
#pragma unroll
        for (int k = 0; k + 1 < kTopK; ++k) v[k] = v[k + 1], id[k] = id[k + 1];
        v[kTopK - 1] = -FLT_MAX;
    }
}

__global__ void __launch_bounds__(256) top_merge_kernel(Work* __restrict__ work, int drafts) {
    __shared__ float s_v[kChunks * kTopK], head[8];
    __shared__ int32_t at[8];
    pdl_wait();
    pdl_next();
    const int e = blockIdx.x % drafts, tid = threadIdx.x;
    Work* const w = work + blockIdx.x / drafts;
    for (int i = tid; i < kChunks * kTopK; i += 256) s_v[i] = w->chunk_v[e][i];
    __syncthreads();
    for (int r = 0; r < kTopK; ++r) {
        float bv = -FLT_MAX;
        int bi = 0;
        for (int i = tid; i < kChunks * kTopK; i += 256)
            if (s_v[i] > bv) bv = s_v[i], bi = i;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if ((tid & 31) == 0) head[tid >> 5] = bv, at[tid >> 5] = bi;
        __syncthreads();
        if (tid == 0) {
            int b = 0;
            for (int i = 1; i < 8; ++i)
                if (head[i] > head[b]) b = i;
            w->top_v[e][r] = head[b];
            w->top_i[e][r] = w->chunk_i[e][at[b]];
            s_v[at[b]] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// A warp fetches one codebook row, all of them on their way together: the tables lie in RAM.
__global__ void codebook_kernel(const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, const DraftSeats who, Work* __restrict__ work) {
    pdl_wait();
    pdl_next();
    Work* const w = work + blockIdx.y;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, before = row - succ_rows(who.block - 1);
    if (before >= pred_rows(who.block - 1)) return;
    const int32_t token = before < 0 ? w->top_i[0][row] : before == 0 ? *who.seat[who.of[blockIdx.y]].anchor : w->top_i[0][before - 1];
    const uint16_t* const from = (before < 0 ? succ : pred) + static_cast<size_t>(token) * kSelectorRank;
    uint16_t* const to = before < 0 ? w->succ[row] : w->pred[before];
    reinterpret_cast<uint4*>(to)[lane] = reinterpret_cast<const uint4*>(from)[lane];
}

// Block e, thread 16 a + c: the score of candidate c of row e after candidate a of the row before; then the best c after a, or for a sampled reply the one that the row's random bits draw.
__global__ void __launch_bounds__(256) pairs_kernel(const float* __restrict__ h, Work* __restrict__ work, const DraftSeats who) {
    __shared__ float s_pred[kSelectorRank][kTopK], s_succ[kSelectorRank][kTopK];
    pdl_wait();
    pdl_next();
    const int drafts = who.block - 1, e = blockIdx.x % drafts, r = threadIdx.x, a = r >> 4, c = r & 15;
    Work* const w = work + blockIdx.x / drafts;
    const float hr = h[blockIdx.x * kSelectorRank + r];
#pragma unroll
    for (int i = 0; i < kTopK; ++i) {
        s_pred[r][i] = bf16(w->pred[e == 0 ? 0 : 1 + (e - 1) * kTopK + i][r]) * hr;
        s_succ[r][i] = bf16(w->succ[e * kTopK + i][r]);
    }
    __syncthreads();
    float score = w->top_v[e][c];
#pragma unroll 8
    for (int i = 0; i < kSelectorRank; ++i) score = __fmaf_rn(s_pred[i][a], s_succ[i][c], score);
    float bv = score;
    int bc = c;
#pragma unroll
    for (int o = 8; o; o >>= 1) {                             // the lanes with the same a
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int oc = __shfl_xor_sync(0xFFFFFFFFu, bc, o);
        if (ov > bv || (ov == bv && oc < bc)) bv = ov, bc = oc;
    }
    const DraftSeat& seat = who.seat[who.of[blockIdx.x / drafts]];
    const DraftDraw* const draw = seat.draw;
    const float t = draw ? draw->temperature : 0.f;
    const auto edge = [&](float x) {                          // x: the logarithm of c's worth, up to a term that all 16 have
        if (!seat.tree) return;
        float most = x;
#pragma unroll
        for (int o = 8; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, o));
        float all = __expf(x - most);
#pragma unroll
        for (int o = 8; o; o >>= 1) all += __shfl_xor_sync(0xFFFFFFFFu, all, o);
        w->edge[e][a][c] = x - most - __logf(all);
    };
    if (t <= 0.f) {
        float all = __expf(score - bv);
#pragma unroll
        for (int o = 8; o; o >>= 1) all += __shfl_xor_sync(0xFFFFFFFFu, all, o);
        if (c == 0) w->best[e][a] = bc, w->conf[e][a] = 1.f / all;
        edge(kTreeSharp * score);
        return;
    }
    const float p = __expf(__fdiv_rn(score - bv, t));
    float all = p, before = 0.f;                              // before: the share of the likelier candidates, for top-p
#pragma unroll
    for (int o = 8; o; o >>= 1) all += __shfl_xor_sync(0xFFFFFFFFu, all, o);
#pragma unroll
    for (int o = 1; o < 16; ++o) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, p, o);
        if (other > p || (other == p && (c ^ o) < c)) before += other;
    }
    double best = f16_race(draw->bits[e], w->top_i[e][c], static_cast<double>(p));
    edge(best < 1e30 ? -kTreeSharpDraw * __logf(static_cast<float>(best)) : kNever);                                      // all of them: the model may draw what top-p would cut here
    if (before >= draw->top_p * all) best = f16_double_from_bits(0x7FF0000000000000ull);
    bc = c;
#pragma unroll
    for (int o = 8; o; o >>= 1) {
        const double ot = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const int oc = __shfl_xor_sync(0xFFFFFFFFu, bc, o);
        if (ot < best || (ot == best && oc < bc)) best = ot, bc = oc;
    }
    const float share = p / all;
    if (c == bc) w->best[e][a] = bc, w->conf[e][a] = share;
}

// One thread follows the path.
__device__ __forceinline__ void walk(const Work* __restrict__ w, const DraftSeat& seat, int drafts) {
    DraftOut* const out = seat.out;
    volatile DraftOut* const mapped = seat.mapped;
    const uint32_t seq = out->seq + 1;
    for (int e = 0, a = 0; e < kDrafts; ++e) {
        const bool any = e < drafts;
        const int c = any ? w->best[e][a] : 0;
        const int32_t token = any ? w->top_i[e][c] : 0;
        const float conf = any ? w->conf[e][a] : 0.f;
        out->token[e] = token, mapped->token[e] = token;
        out->conf[e] = conf, mapped->conf[e] = conf;
        a = c;
    }
    out->seq = seq;
    __threadfence_system();                                   // the host sees seq last
    mapped->seq = seq;
}

// One warp grows the tree. The next row is the open place with the largest chance, the product of the shares on its way: a place is never likelier than the one it continues, so the
// rows come best first and the first n of them are the best tree of n rows. Rows beyond the last place with a chance hold token 0 behind the anchor.
__device__ __forceinline__ void grow(const Work* __restrict__ w, const DraftSeat& seat, int drafts) {
    __shared__ float edge[kDrafts * kTopK * kTopK], open[kTreeRows * kTopK], chance[kTreeRows];     // open: of row r's children 16 r .. that are not in the tree yet
    __shared__ int32_t token[kTreeRows], parent[kTreeRows], depth[kTreeRows], way[kTreeRows * kTreeWay];
    const int tid = threadIdx.x, n = min(seat.tree_rows, kTreeRows);
#pragma unroll
    for (int i = tid; i < kDrafts * kTopK * kTopK / 4; i += 256) reinterpret_cast<float4*>(edge)[i] = reinterpret_cast<const float4*>(w->edge)[i];
    __syncthreads();
    if (tid > 31) return;
    if (tid == 0) token[0] = 0, parent[0] = -1, depth[0] = 0;
    if (tid < 16) open[tid] = edge[tid], way[tid] = 0;
    __syncwarp();
    for (int r = 1; r < n; ++r) {
        float bv = kNever;
        int bi = 0;
        for (int i = tid; i < r * kTopK; i += 32)
            if (open[i] > bv) bv = open[i], bi = i;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        const bool any = bv > 0.5f * kNever;
        const int from = any ? bi / kTopK : 0, a = bi % kTopK, d = depth[from] + 1;
        if (tid == 0) token[r] = any ? w->top_i[d - 1][a] : 0, parent[r] = from, depth[r] = d, open[any ? bi : 0] = kNever, chance[r] = any ? __expf(bv) : 0.f;
        if (tid < 16) {
            way[r * kTreeWay + tid] = tid == d ? r : way[from * kTreeWay + tid];
            open[r * kTopK + tid] = any && d < drafts ? bv + edge[(d * kTopK + a) * kTopK + tid] : kNever;
        }
        __syncwarp();
    }
    DraftTree* const t = seat.tree;
    if (tid < n) t->token[tid] = token[tid], t->parent[tid] = parent[tid], t->depth[tid] = depth[tid];
    for (int i = tid; i < n * kTreeWay; i += 32) t->way[0][i] = way[i];
    volatile DraftOut* const mapped = seat.mapped;
    if (tid) mapped->chance[tid - 1] = tid < n ? chance[tid] : 0.f;
    __threadfence_system();
    __syncwarp();
    if (tid == 0) mapped->tree_seq = ++seat.out->tree_seq;
}

// Block (b, 0): the path of block b, block (b, 1): its tree.
__global__ void __launch_bounds__(256) ways_kernel(const Work* __restrict__ work, const DraftSeats who) {
    pdl_wait();
    pdl_next();
    const DraftSeat seat = who.seat[who.of[blockIdx.x]];
    if (blockIdx.y) {
        if (seat.tree) grow(work + blockIdx.x, seat, who.block - 1);
    } else if (threadIdx.x == 0) {
        walk(work + blockIdx.x, seat, who.block - 1);
    }
}

}  // namespace

void draft_who(const int32_t (&who)[kPassBlocks], int32_t* of, cudaStream_t s) {
    Who w;
    for (int i = 0; i < kPassBlocks; ++i) w.of[i] = who[i];
    who_kernel<<<1, kPassBlocks, 0, s>>>(w, of);
}

size_t draft_select_bytes(int blocks) { return static_cast<size_t>(blocks) * sizeof(Work); }

void draft_select(const DraftSelect& a, int blocks, cudaStream_t s) {
    Work* const w = static_cast<Work*>(a.scratch);
    const int drafts = a.who.block - 1;                       // of a block
    dense::launch("draft candidates", top_chunk_kernel, dim3(blocks * drafts, kChunks), 32, 0, s, a.logits, w, drafts);
    dense::launch("draft candidates", top_merge_kernel, dim3(blocks * drafts), 256, 0, s, w, drafts);
    dense::launch("draft selector", codebook_kernel, dim3((succ_rows(drafts) + pred_rows(drafts) + 7) / 8, blocks), 256, 0, s, a.pred, a.succ, a.who, w);
    dense::launch("draft selector", pairs_kernel, dim3(blocks * drafts), 256, 0, s, a.h, w, a.who);
    dense::launch("draft selector", ways_kernel, dim3(blocks, a.tree ? 2 : 1), 256, 0, s, w, a.who);
}

}  // namespace bfuzed::muse
