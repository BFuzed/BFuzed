// GPU accept / sample. See accept_sample.hpp for the arithmetic contract.
//
// Sampling, top_k <= 256:  select (grid: vocab chunks x T)  ->  merge + pick (grid: T)  ->  commit (1 block)
// Sampling, top_k > 256 / off: 2-pass quarter-binade threshold filter (grid.y = T, all rows in parallel, 6 graph nodes total):
//   zero (T) -> max_key (64 x T) -> 256-bin quarter-binade exact-sum histogram (64 x T) -> plan (T) ->
//   boundary-bin gather (64 x T) -> shared-memory bitonic pick + adversarial sub-bin narrowing (T) -> commit (1).
//   Every sum is an exact integer sum (f16_exact_sum.hpp), so bucketed parallel evaluation is bit-identical to sampler.hpp.
// Greedy without penalties: commit only (reads the lm_head argmax).
// Rows are selected in parallel: row j is only used when rows < j matched their drafts, so its penalty history is the
// committed history plus draft[0..j-1], known before the launch. Row j takes the j-th next RNG draw.
#include "accept_sample.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace bfuzed {
namespace {
// Row `row` draws with the random bits of the next token but place(row): in a path its own number, in a tree of drafts its depth (device, [T]; null: a path).
struct AccPath {
    void set(const int32_t*) {}
    F16_HD int place(int row) const { return row; }
};
struct AccTree {
    const int32_t* depth;
    void set(const int32_t* d) { depth = d; }
    F16_HD int place(int row) const { return depth ? depth[row] : row; }
};
struct AccParams : std::conditional_t<(kMaxTreeRows > 0), AccTree, AccPath> {
    float inv_t, top_p, min_p, rep, pres, freq;
    const float* bias;   // device: dense per-token logit bias of the request (kVocabSize floats), null when the request has none
    int k;            // candidates (1 for temp <= 0)
    int greedy;       // temp <= 0
    int penalties;
    // thinking_temperature: the rows flagged in think_rows take the thinking phase's values instead of inv_t / greedy / k above
    const int32_t* think_rows;   // device: AcceptStateHdr::think_row, null when the request has no thinking phase
    float inv_t_think;
    int greedy_think;
    int k_think;
    int k_max;        // the larger k of the two phases: sizes the scratch and picks the small or the large-k path
    int all_greedy;   // every row is greedy: the lm_head argmax is exact
    // list-scoped samplers: the sampled rows run the chain of list_sampler.hpp over their top_k list (k <= kListMax)
    int list;
    ListChain chain;
    uint64_t seed;
    // penalty window (penalty_last_n): `seen` holds the counts inside the window; the ring has the window's committed tokens
    int pen_n;                        // window length; 0: the penalties count the whole history
    const uint32_t* ring;             // device: pen_n tokens, the token at history position q in slot q % pen_n
    const uint64_t* hist_len;         // device: AcceptStateHdr::hist_len
    // the rows drawn again under a grammar's mask take their uniform from the redraw stream (grammar_redraw_bits) instead of their mt19937_64 value
    AccRows redraw_rows;              // bit j: row j; 0: none
    uint32_t redraw_attempt;
};

// The random bits of row `row` and their uniform: its mt19937_64 value `x`, or for a row drawn again under a grammar's mask, the redraw stream's value.
__device__ __forceinline__ uint64_t acc_row_bits(const AccParams& p, const AcceptStateHdr* h, int row, uint64_t x) {
    if ((p.redraw_rows >> row) & 1u) x = grammar_redraw_bits(p.seed, h->draws + static_cast<uint64_t>(row), p.redraw_attempt);
    return x;
}
__device__ __forceinline__ double acc_row_uniform(const AccParams& p, const AcceptStateHdr* h, int row, uint64_t x) { return f16_uniform01(acc_row_bits(p, h, row, x)); }

// The parameters row `row` is sampled with.
__device__ __forceinline__ AccParams acc_row_params(AccParams p, int row) {
    if (p.think_rows != nullptr && p.think_rows[row] != 0) {
        p.inv_t = p.inv_t_think;
        p.greedy = p.greedy_think;
        p.k = p.k_think;
    }
    return p;
}

AccParams acc_params(const SamplingParams& sp) {
    AccParams p{};
    p.greedy = sp.temp <= 0.0f;
    p.inv_t = p.greedy ? 1.0f : 1.0f / sp.temp;
    p.top_p = sp.top_p;
    p.min_p = sp.min_p;
    p.rep = sp.repetition_penalty;
    p.pres = sp.presence_penalty;
    p.freq = sp.frequency_penalty;
    p.bias = nullptr;
    p.penalties = sp.has_penalties();
    p.pen_n = p.penalties ? sp.penalty_window() : 0;
    p.ring = nullptr;
    p.hist_len = nullptr;
    p.list = sp.list_scoped();
    p.chain = sp.list_chain();
    p.seed = sp.seed;
    int k_sampled = std::clamp(sp.top_k > 0 ? sp.top_k : kVocabSize, 1, kVocabSize);
    if (p.list) k_sampled = std::min(k_sampled, kListMax);
    p.k = p.greedy ? 1 : k_sampled;
    p.think_rows = nullptr;
    p.inv_t_think = p.inv_t;
    p.greedy_think = p.greedy;
    p.k_think = p.k;
    if (sp.has_think_phase()) {
        p.greedy_think = sp.think_temp <= 0.0f;
        p.inv_t_think = p.greedy_think ? 1.0f : 1.0f / sp.think_temp;
        p.k_think = p.greedy_think ? 1 : k_sampled;
    }
    p.k_max = std::max(p.k, p.k_think);
    p.all_greedy = p.greedy && p.greedy_think;
    p.redraw_rows = 0u;
    p.redraw_attempt = 0u;
    return p;
}

constexpr size_t acc_align(size_t v) { return (v + 255) & ~size_t(255); }
constexpr size_t kSeenOff = acc_align(sizeof(AcceptStateHdr));                   // uint32 per token: kAccHistPrompt | generated count
constexpr size_t kScratchOff = kSeenOff + acc_align(size_t(kVocabSize) * sizeof(uint32_t));
constexpr size_t kCandBytes = size_t(kAccMaxRows) * kAccChunks * kAccSmallK * sizeof(uint64_t);

// Large-k (top_k > 256 / off) 2-pass quarter-binade threshold filter workspace (per row).
// 253 active bins: bin 0 = prob >= 1.0, bins 1..252 = quarter-binades over [2^-63, 1.0), bin 253 = q == 0 tail (unused).
constexpr int kBinActive = 253;
constexpr int kBinSlots = 256;
constexpr int kBinBlocks = 128;
constexpr int kBinMaxGather = 2048;
constexpr int kBinSubSlots = 3;   // slot 0: bk or b_topp; slot 1: b_dlo (or b_tp when bk>=0); slot 2: b_dhi

struct alignas(256) RowBinState {
    // Zero-initialized every launch by acc_bin_zero_kernel (inv_min_ord stores ~min_ord so 0 is identity for atomicMax).
    unsigned long long max_key;
    uint32_t cnt[kBinSlots];
    unsigned long long sum_hi[kBinSlots];
    unsigned long long sum_lo[kBinSlots];
    uint32_t max_ord[kBinSlots];
    uint32_t inv_min_ord[kBinSlots];
    // Parallel sub-bin refinement histograms (used only when a boundary bin has > kBinMaxGather distinct ords).
    uint32_t sub_cnt[kBinSubSlots][kBinSlots];
    unsigned long long sub_hi[kBinSubSlots][kBinSlots];
    unsigned long long sub_lo[kBinSubSlots][kBinSlots];
    uint32_t sub_max_ord[kBinSubSlots][kBinSlots];
    uint32_t sub_inv_min[kBinSubSlots][kBinSlots];
    // Plan outputs (written by plan/plan2, read by refine/gather/resolve_cutoff)
    int32_t refine_bin[kBinSubSlots];   // >= 0 if slot s needs parallel 256-sub-bin refinement
    uint32_t refine_lo[kBinSubSlots];
    uint32_t refine_hi[kBinSubSlots];
    int32_t gather_bin[2];              // bucket id that slot s covers (-1 if unused)
    uint32_t gather_lo[2];              // exact [lo_ord, hi_ord] interval gathered into gather[s]
    uint32_t gather_hi[2];
    uint32_t gather_cnt[2];
    F16Fix gather_pref[2];              // exact prefix F16Fix BEFORE gather_hi[s] (including earlier sub-bins if refined!)
    uint32_t gather_rem_k[2];           // remaining top_k count inside [gather_lo, gather_hi] if refined for top_k
    uint32_t gather_sub_cnt[2];         // exact token count inside [gather_lo, gather_hi]
    // Draw handoff of the large-k path (written by resolve_cutoff, read by gather_draw -> pick_draw)
    int32_t draw_state;                 // 0 = already picked; 1 = parallel gather into gather[1] then sort; 2 = rare in-CTA fallback
    int32_t draw_bin;
    uint32_t draw_lo;
    uint32_t draw_hi;
    uint32_t draw_sub_cnt;
    uint32_t draw_gcnt;
    F16Fix draw_pref;
    uint64_t draw_min_key;
    double draw_target;
    int32_t bk;                         // top_k split bin (-1 if all q>0 tokens fit in top_k)
    int32_t rem_k;                      // 1..cnt[bk] tokens kept inside bk
    int32_t b_topp;                     // top_p boundary bin (-1 if top_p disabled or bk unresolved)
    int32_t b_draw_lo;                  // lower/upper bound on draw bin
    int32_t b_draw_hi;
    int32_t pad0;
    double u_draw;
    double total_sum_hi;                // upper bound on total sum (exact if bk < 0)
    F16Fix prefix_bk;
    F16Fix prefix_topp;
    F16Fix total_fix;
    uint64_t gather[2][kBinMaxGather];
};
constexpr size_t kBinStateBytes = size_t(kAccMaxRows) * acc_align(sizeof(RowBinState));
constexpr size_t kBiasBytes = acc_align(size_t(kVocabSize) * sizeof(float));   // after the scratch, only when the request has a logit bias
size_t acc_scratch_bytes(const AccParams& p) { return p.k_max <= kAccSmallK ? kCandBytes : kBinStateBytes; }
size_t acc_ring_bytes(const AccParams& p) { return acc_align(size_t(p.pen_n) * sizeof(uint32_t)); }   // after the bias, only with a penalty window
size_t acc_ring_offset(const SamplingParams& sp, const AccParams& p) { return kScratchOff + acc_scratch_bytes(p) + (sp.has_logit_bias() ? kBiasBytes : 0); }

__device__ __forceinline__ uint64_t acc_key_of(const float* __restrict__ lg, const uint32_t* __restrict__ seen, const int32_t* __restrict__ draft,
                                               int row, int t, const AccParams& p) {
    float l = lg[t];
    if (p.bias) l = logit_bias_apply(l, p.bias[t]);
    if (p.penalties) {
        uint32_t f = seen[t];
        if (p.pen_n > 0) {
            // The row's penalty window is the pen_n history positions before it: the committed window slides over the window's earlier
            // drafts, so the committed tokens that leave it are subtracted and the drafts that enter it are added.
            const long long len = static_cast<long long>(*p.hist_len);
            for (int i = 0; i < row && i < p.pen_n; ++i) {
                const long long q = len - p.pen_n + i;
                if (q >= 0 && p.ring[q % p.pen_n] == static_cast<uint32_t>(t)) --f;
            }
            for (int i = row > p.pen_n ? row - p.pen_n : 0; i < row; ++i)
                if (draft[i] == t) ++f;
        } else {
            for (int i = 0; i < row; ++i)
                if (draft[i] == t) ++f;   // the window's earlier drafts are part of the row's history (the count field never carries into the prompt bit)
        }
        l = f16_penalize(l, f, p.rep, p.pres, p.freq);
    }
    return f16_key(l, t);
}

__device__ __forceinline__ uint64_t acc_max(uint64_t a, uint64_t b) { return a > b ? a : b; }

// max over the block (8 warps). Two barriers: the shared words are reused by the next call.
__device__ __forceinline__ uint64_t acc_block_max(uint64_t v, uint64_t* s8) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = acc_max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if ((threadIdx.x & 31) == 0) s8[threadIdx.x >> 5] = v;
    __syncthreads();
    uint64_t m = s8[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = acc_max(m, s8[w]);
    __syncthreads();
    return m;
}

// top-min(k, chunk) of one vocab chunk of row blockIdx.y, written in key order to cand[row][chunk][0..k)
__global__ void __launch_bounds__(256) acc_select_kernel(const float* __restrict__ logits, const uint32_t* __restrict__ seen,
                                                          const int32_t* __restrict__ draft, AccParams p0, uint64_t* __restrict__ cand) {
    __shared__ uint64_t s8[8];
    const int row = blockIdx.y, chunk = blockIdx.x;
    const AccParams p = acc_row_params(p0, row);
    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;
    uint64_t* out = cand + (static_cast<size_t>(row) * kAccChunks + chunk) * kAccSmallK;
    constexpr int kPer = kAccChunk / 256;
    uint64_t mine[kPer];
    uint64_t best = 0;
#pragma unroll
    for (int m = 0; m < kPer; ++m) {
        const int t = chunk * kAccChunk + m * 256 + threadIdx.x;
        mine[m] = t < kVocabSize ? acc_key_of(lg, seen, draft, row, t, p) : 0ull;
        best = acc_max(best, mine[m]);
    }
    for (int r = 0; r < p.k; ++r) {
        const uint64_t m = acc_block_max(best, s8);
        if (threadIdx.x == 0) out[r] = m;
        if (m != 0 && best == m) {   // keys are unique: exactly one owner
            best = 0;
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                if (mine[i] == m) mine[i] = 0;
                best = acc_max(best, mine[i]);
            }
        }
    }
}

// k <= kAccSmallK: merge the sorted per-chunk lists (thread t = list t), then pick.
__global__ void __launch_bounds__(256) acc_pick_small_kernel(const uint64_t* __restrict__ cand, const uint64_t* __restrict__ state, AccParams p0,
                                                             int32_t* __restrict__ pick) {
    static_assert(kAccChunks <= 256, "one merge head per thread");
    __shared__ uint64_t s8[8];
    __shared__ uint64_t s_top[kAccSmallK];
    __shared__ double s_prob[kAccSmallK];
    __shared__ uint64_t s_mt[kF16MtN];
    __shared__ double s_u;
    __shared__ F16Fix s_ck[2];
    __shared__ ListWork s_lw;            // the list chain's scratch (thread 0) lives here: a per-thread stack would be reserved for every thread
    __shared__ float s_lg[kListMax];     // the card can hold
    const int row = blockIdx.x;
    const AccParams p = acc_row_params(p0, row);
    const int t = threadIdx.x;
    const uint64_t* list = cand + (static_cast<size_t>(row) * kAccChunks + (t < kAccChunks ? t : 0)) * kAccSmallK;
    int head = 0;
    uint64_t v = (t < kAccChunks) ? list[0] : 0ull;
    for (int r = 0; r < p.k; ++r) {
        const uint64_t m = acc_block_max(v, s8);
        if (t == 0) s_top[r] = m;
        if (m != 0 && v == m) { ++head; v = head < p.k ? list[head] : 0ull; }
    }
    __syncthreads();
    if (p.greedy) {
        if (t == 0) pick[row] = f16_key_id(s_top[0]);
        return;
    }
    const AcceptStateHdr* h = reinterpret_cast<const AcceptStateHdr*>(state);
    const float max_scaled = f16_fmul(f16_key_logit(s_top[0]), p.inv_t);
    if (!p.list && t < p.k) s_prob[t] = f16_prob(f16_key_logit(s_top[t]), p.inv_t, max_scaled);
    for (int j = t; j < kF16MtN; j += 256) s_mt[j] = h->mt[j];
    __syncthreads();
    if constexpr (kRaceDraw) {
        if (!p.list) {
            __shared__ uint64_t s_bits;
            __shared__ int s_keep;
            if (t == 0) {
                uint64_t mti = h->mti, x = 0;
                for (int j = 0, place = p.place(row); j <= place; ++j) x = f16_mt_next(s_mt, &mti);
                s_bits = acc_row_bits(p, h, row, x);
                F16ArrayProbs src{s_prob, s_ck};
                int keep = 0;
                f16_pick(src, p.k, p.min_p, p.top_p, 0.0, &keep);
                s_keep = keep;
            }
            __syncthreads();
            if (t < s_keep) s_prob[t] = f16_race(s_bits, f16_key_id(s_top[t]), s_prob[t]);
            __syncthreads();
            if (t == 0) {
                int first = 0;
                for (int i = 1; i < s_keep; ++i)
                    if (s_prob[i] < s_prob[first]) first = i;
                pick[row] = f16_key_id(s_top[first]);
            }
            return;
        }
    }
    if (t == 0) {
        uint64_t mti = h->mti, x = 0;
        for (int j = 0, place = p.place(row); j <= place; ++j) x = f16_mt_next(s_mt, &mti);
        s_u = acc_row_uniform(p, h, row, x);
        if (p.list) {                     // list-scoped chain: one thread, the list is at most kListMax entries
            for (int i = 0; i < p.k; ++i) s_lg[i] = f16_key_logit(s_top[i]);
            const int i = list_scoped_pick(s_lg, p.k, p.chain, p.inv_t, s_u, xtc_uniform(p.seed, h->draws + static_cast<uint64_t>(p.place(row))), s_lw);
            pick[row] = f16_key_id(s_top[i]);
            return;
        }
        F16ArrayProbs src{s_prob, s_ck};        // top_k <= kAccSmallK <= kF16Win: one window, one checkpoint
        const int i = f16_pick(src, p.k, p.min_p, p.top_p, s_u);
        pick[row] = f16_key_id(s_top[i]);
    }
}

// =====================================================================================================================
// Large-k (top_k > 256 / off): 2-pass quarter-binade threshold filter (grid.y = T, 0 CUB sort, 0-diff vs sampler.hpp)
// =====================================================================================================================

__device__ __forceinline__ int acc_bin_of(double prob) {
    const uint64_t db = f16_dbits(prob);
    if (db >> 63) return kBinActive;
    const int e = static_cast<int>((db >> 52) & 0x7FFu);
    if (e >= 1023) return (e == 2047 && (db << 12) != 0ull) ? kBinActive : 0;
    if (e < 960) return kBinActive;
    return 1 + ((1022 - e) << 2) + (3 - static_cast<int>((db >> 50) & 3u));
}

__device__ __forceinline__ F16Fix acc_fix_mul_u32(uint64_t q, uint32_t m) {
    F16Fix r;
    r.hi = static_cast<uint64_t>(m) * (q >> 32);
    r.lo = static_cast<uint64_t>(m) * (q & 0xFFFFFFFFull);
    return r;
}

__device__ __forceinline__ bool acc_survives_minp(uint64_t key, uint64_t max_key, float logit, float inv_t, float max_scaled,
                                                  const AccParams& p, double thr, double& prob_out, uint64_t& q_out) {
    const float x = f16_fsub(f16_fmul(logit, inv_t), max_scaled);
    if (key != max_key && x < -44.5f && !(p.min_p > 0.0f && p.min_p < 1e-18f)) {
        prob_out = 0.0;
        q_out = 0ull;
        return false;
    }
    const double prob = f16_exp(static_cast<double>(x));
    if (p.min_p > 0.0f && key != max_key && !(prob >= thr)) {
        prob_out = 0.0;
        q_out = 0ull;
        return false;
    }
    prob_out = prob;
    q_out = f16_fix_term(prob);
    return q_out != 0ull;
}

// Warp-coalesced shared-memory histogram update (ALL 32 lanes must enter converged; invalid lanes pass bin = -1).
__device__ __forceinline__ void acc_smem_hist_add(int bin, uint64_t q, uint32_t ord, uint32_t* s_cnt,
                                                  unsigned long long* s_hi, unsigned long long* s_lo,
                                                  uint32_t* s_max, uint32_t* s_inv) {
    const unsigned peer = __match_any_sync(0xFFFFFFFFu, bin);
    if (bin >= 0 && __popc(peer) == 1) {
        atomicAdd(&s_cnt[bin], 1u);
        atomicAdd(&s_hi[bin], static_cast<unsigned long long>(q >> 32));
        atomicAdd(&s_lo[bin], static_cast<unsigned long long>(q & 0xFFFFFFFFull));
        atomicMax(&s_max[bin], ord);
        atomicMax(&s_inv[bin], ~ord);
        bin = -1;
    }
    unsigned work = __ballot_sync(0xFFFFFFFFu, bin >= 0);
    const int lane = threadIdx.x & 31;
    while (work) {
        const int leader = __ffs(work) - 1;
        const int tb = __shfl_sync(0xFFFFFFFFu, bin, leader);
        const bool hit = (bin == tb);
        uint32_t c = hit ? 1u : 0u;
        uint64_t hi = hit ? (q >> 32) : 0ull;
        uint64_t lo = hit ? (q & 0xFFFFFFFFull) : 0ull;
        uint32_t mx = hit ? ord : 0u;
        uint32_t mn = hit ? ~ord : 0u;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
            hi += __shfl_xor_sync(0xFFFFFFFFu, hi, off);
            lo += __shfl_xor_sync(0xFFFFFFFFu, lo, off);
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            mn = max(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        }
        if (lane == leader) {
            atomicAdd(&s_cnt[tb], c);
            atomicAdd(&s_hi[tb], static_cast<unsigned long long>(hi));
            atomicAdd(&s_lo[tb], static_cast<unsigned long long>(lo));
            atomicMax(&s_max[tb], mx);
            atomicMax(&s_inv[tb], mn);
        }
        if (hit) bin = -1;
        work = __ballot_sync(0xFFFFFFFFu, bin >= 0);
    }
}

// Parallel 256-thread inclusive prefix sum over (cnt, hi, lo). Every thread gets its exact inclusive prefix.
__device__ __forceinline__ void acc_scan256(uint32_t my_cnt, uint64_t my_hi, uint64_t my_lo,
                                            uint32_t& inc_cnt, uint64_t& inc_hi, uint64_t& inc_lo,
                                            uint32_t* s_wcnt, uint64_t* s_whi, uint64_t* s_wlo) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    uint32_t c = my_cnt;
    uint64_t hi = my_hi, lo = my_lo;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t pc = __shfl_up_sync(0xFFFFFFFFu, c, off);
        const uint64_t phi = __shfl_up_sync(0xFFFFFFFFu, hi, off);
        const uint64_t plo = __shfl_up_sync(0xFFFFFFFFu, lo, off);
        if (lane >= off) { c += pc; hi += phi; lo += plo; }
    }
    if (lane == 31) { s_wcnt[wid] = c; s_whi[wid] = hi; s_wlo[wid] = lo; }
    __syncthreads();
    if (wid == 0) {
        uint32_t wc = (lane < 8) ? s_wcnt[lane] : 0u;
        uint64_t whi = (lane < 8) ? s_whi[lane] : 0ull;
        uint64_t wlo = (lane < 8) ? s_wlo[lane] : 0ull;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            const uint64_t phi = __shfl_up_sync(0xFFFFFFFFu, whi, off);
            const uint64_t plo = __shfl_up_sync(0xFFFFFFFFu, wlo, off);
            if (lane >= off) { wc += pc; whi += phi; wlo += plo; }
        }
        if (lane < 8) { s_wcnt[lane] = wc; s_whi[lane] = whi; s_wlo[lane] = wlo; }
    }
    __syncthreads();
    if (wid > 0) { c += s_wcnt[wid - 1]; hi += s_whi[wid - 1]; lo += s_wlo[wid - 1]; }
    inc_cnt = c;
    inc_hi = hi;
    inc_lo = lo;
}

// First index in [0..255] where `pred` is true, or -1 if none. Broadcasts exact same value to all 256 threads.
__device__ __forceinline__ int acc_first_true256(bool pred, uint32_t* s_wmask) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const unsigned m = __ballot_sync(0xFFFFFFFFu, pred);
    if (lane == 0) s_wmask[wid] = m;
    __syncthreads();
    int ans = -1;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wmask[w] != 0u) {
            ans = (w << 5) + (__ffs(s_wmask[w]) - 1);
            break;
        }
    }
    __syncthreads();
    return ans;
}

// Last index in [0..255] where `pred` is true, or -1 if none.
__device__ __forceinline__ int acc_last_true256(bool pred, uint32_t* s_wmask) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const unsigned m = __ballot_sync(0xFFFFFFFFu, pred);
    if (lane == 0) s_wmask[wid] = m;
    __syncthreads();
    int ans = -1;
#pragma unroll
    for (int w = 7; w >= 0; --w) {
        if (s_wmask[w] != 0u) {
            ans = (w << 5) + (31 - __clz(s_wmask[w]));
            break;
        }
    }
    __syncthreads();
    return ans;
}

// Node 0: clear only the small histogram headers of each row (not the gather arrays).
__global__ void __launch_bounds__(256) acc_bin_zero_kernel(RowBinState* __restrict__ st) {
    RowBinState& r = st[blockIdx.x];
    const int t = threadIdx.x;
    if (t == 0) {
        r.max_key = 0ull;
        for (int s = 0; s < kBinSubSlots; ++s) r.refine_bin[s] = -1;
        r.gather_bin[0] = -1; r.gather_bin[1] = -1;
        r.gather_cnt[0] = 0u; r.gather_cnt[1] = 0u;
        r.draw_state = 0;
        r.draw_gcnt = 0u;
    }
    r.cnt[t] = 0u;
    r.sum_hi[t] = 0ull;
    r.sum_lo[t] = 0ull;
    r.max_ord[t] = 0u;
    r.inv_min_ord[t] = 0u;
#pragma unroll
    for (int s = 0; s < kBinSubSlots; ++s) {
        r.sub_cnt[s][t] = 0u;
        r.sub_hi[s][t] = 0ull;
        r.sub_lo[s][t] = 0ull;
        r.sub_max_ord[s][t] = 0u;
        r.sub_inv_min[s][t] = 0u;
    }
}

// Node 1 (Pass 1): find exact max_key per row across all logits.
__global__ void __launch_bounds__(256) acc_bin_max_kernel(const float* __restrict__ logits, const uint32_t* __restrict__ seen,
                                                          const int32_t* __restrict__ draft, AccParams p0,
                                                          RowBinState* __restrict__ st) {
    __shared__ uint64_t s8[8];
    const int row = blockIdx.y;
    const AccParams p = acc_row_params(p0, row);
    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;
    uint64_t best = 0ull;
    for (int t = blockIdx.x * 256 + threadIdx.x; t < kVocabSize; t += gridDim.x * 256) {
        best = acc_max(best, acc_key_of(lg, seen, draft, row, t, p));
    }
    const uint64_t m = acc_block_max(best, s8);
    if (threadIdx.x == 0 && m != 0ull) atomicMax(&st[row].max_key, static_cast<unsigned long long>(m));
}

// Node 2 (Pass 2): 256-bin quarter-binade exact-sum histogram (warp-coalesced smem accumulation -> 1 atomic flush per CTA).
__global__ void __launch_bounds__(256) acc_bin_hist_kernel(const float* __restrict__ logits, const uint32_t* __restrict__ seen,
                                                           const int32_t* __restrict__ draft, AccParams p0,
                                                           RowBinState* __restrict__ st) {
    __shared__ uint32_t s_cnt[kBinSlots];
    __shared__ unsigned long long s_hi[kBinSlots];
    __shared__ unsigned long long s_lo[kBinSlots];
    __shared__ uint32_t s_max_ord[kBinSlots];
    __shared__ uint32_t s_inv_min[kBinSlots];
    const int row = blockIdx.y;
    const AccParams p = acc_row_params(p0, row);
    const int tid = threadIdx.x;
    s_cnt[tid] = 0u;
    s_hi[tid] = 0ull;
    s_lo[tid] = 0ull;
    s_max_ord[tid] = 0u;
    s_inv_min[tid] = 0u;
    __syncthreads();

    const uint64_t max_key = st[row].max_key;
    const float max_l = f16_key_logit(max_key);
    const float max_scaled = f16_fmul(max_l, p.inv_t);
    const double prob0 = f16_prob(max_l, p.inv_t, max_scaled);
    const double thr = p.min_p > 0.0f ? f16_dmul(static_cast<double>(p.min_p), prob0) : 0.0;

    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;
    const int stride = gridDim.x * 256;
    const int n_iters = (kVocabSize + stride - 1) / stride;
    for (int it = 0; it < n_iters; ++it) {
        const int t = it * stride + blockIdx.x * 256 + tid;
        int b = -1;
        uint64_t q = 0ull;
        uint32_t ord = 0u;
        if (t < kVocabSize) {
            const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
            const float l = f16_key_logit(key);
            double prob;
            if (acc_survives_minp(key, max_key, l, p.inv_t, max_scaled, p, thr, prob, q)) {
                const int bb = acc_bin_of(prob);
                if (bb < kBinActive) {
                    b = bb;
                    ord = static_cast<uint32_t>(key >> 32);
                }
            }
        }
        acc_smem_hist_add(b, q, ord, s_cnt, s_hi, s_lo, s_max_ord, s_inv_min);
    }
    __syncthreads();

    if (tid < kBinActive && s_cnt[tid] != 0u) {
        atomicAdd(&st[row].cnt[tid], s_cnt[tid]);
        atomicAdd(&st[row].sum_hi[tid], s_hi[tid]);
        atomicAdd(&st[row].sum_lo[tid], s_lo[tid]);
        atomicMax(&st[row].max_ord[tid], s_max_ord[tid]);
        atomicMax(&st[row].inv_min_ord[tid], s_inv_min[tid]);
    }
}

// Node 3: 1 CTA per row — 256-thread parallel prefix scan over 253 quarter-binades, draw RNG u, plan refine/gather slots.
__global__ void __launch_bounds__(256) acc_bin_plan_kernel(const uint64_t* __restrict__ state, AccParams p0,
                                                           RowBinState* __restrict__ st) {
    __shared__ uint64_t s_mt[kF16MtN];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint64_t s_whi[8];
    __shared__ uint64_t s_wlo[8];
    __shared__ uint32_t s_wmask[8];
    __shared__ uint32_t s_cnt[kBinSlots];
    __shared__ uint32_t s_exc_cnt[kBinSlots];
    __shared__ uint64_t s_exc_hi[kBinSlots];
    __shared__ uint64_t s_exc_lo[kBinSlots];
    __shared__ uint64_t s_inc_hi[kBinSlots];
    __shared__ uint64_t s_inc_lo[kBinSlots];
    __shared__ double s_inc_d[kBinSlots];
    __shared__ double s_u;

    const int row = blockIdx.x;
    const AccParams p = acc_row_params(p0, row);
    const int tid = threadIdx.x;
    const AcceptStateHdr* h = reinterpret_cast<const AcceptStateHdr*>(state);
    for (int j = tid; j < kF16MtN; j += 256) s_mt[j] = h->mt[j];

    RowBinState& r = st[row];
    const uint32_t my_cnt = (tid < kBinActive) ? r.cnt[tid] : 0u;
    const uint64_t my_hi = (tid < kBinActive) ? r.sum_hi[tid] : 0ull;
    const uint64_t my_lo = (tid < kBinActive) ? r.sum_lo[tid] : 0ull;
    s_cnt[tid] = my_cnt;

    uint32_t inc_cnt = 0u;
    uint64_t inc_hi = 0ull, inc_lo = 0ull;
    acc_scan256(my_cnt, my_hi, my_lo, inc_cnt, inc_hi, inc_lo, s_wcnt, s_whi, s_wlo);

    const uint32_t exc_cnt = inc_cnt - my_cnt;
    const uint64_t exc_hi = inc_hi - my_hi;
    const uint64_t exc_lo = inc_lo - my_lo;
    s_exc_cnt[tid] = exc_cnt;
    s_exc_hi[tid] = exc_hi;
    s_exc_lo[tid] = exc_lo;
    s_inc_hi[tid] = inc_hi;
    s_inc_lo[tid] = inc_lo;
    s_inc_d[tid] = f16_fix_to_double(F16Fix{inc_hi, inc_lo});

    if (tid == 0) {
        uint64_t mti = h->mti, x = 0;
        for (int j = 0, place = p.place(row); j <= place; ++j) x = f16_mt_next(s_mt, &mti);
        s_u = acc_row_uniform(p, h, row, x);
        r.u_draw = s_u;
        if constexpr (kRaceDraw) r.draw_target = f16_double_from_bits(acc_row_bits(p, h, row, x));   // the race needs all 64 of them
    }
    __syncthreads();

    const double u = s_u;
    const int bk = (p.k < kVocabSize)
                       ? acc_first_true256(tid < kBinActive && my_cnt > 0u && inc_cnt > static_cast<uint32_t>(p.k), s_wmask)
                       : -1;
    const int lim_idx = (bk >= 0) ? bk : (kBinActive - 1);
    const double total_sum_hi = s_inc_d[lim_idx];

    int b_topp = -1;
    double lo_keep_sum = total_sum_hi;
    double hi_keep_sum = total_sum_hi;
    int lim_b = kBinActive;
    if (bk < 0 && total_sum_hi > 0.0 && p.top_p > 0.0f && p.top_p < 1.0f) {
        const double target = f16_dmul(static_cast<double>(p.top_p), total_sum_hi);
        b_topp = acc_first_true256(tid < kBinActive && my_cnt > 0u && s_inc_d[tid] >= target, s_wmask);
        if (b_topp >= 0) {
            lo_keep_sum = f16_fix_to_double(F16Fix{s_exc_hi[b_topp], s_exc_lo[b_topp]});
            hi_keep_sum = s_inc_d[b_topp];
            lim_b = b_topp + 1;
        }
    }

    int b_dlo = -1, b_dhi = -1;
    if (bk < 0 && total_sum_hi > 0.0) {
        const double r_lo = f16_dmul(u, lo_keep_sum);
        const double r_hi = f16_dmul(u, hi_keep_sum);
        b_dlo = acc_first_true256(tid < lim_b && my_cnt > 0u && s_inc_d[tid] >= r_lo, s_wmask);
        b_dhi = acc_first_true256(tid < lim_b && my_cnt > 0u && s_inc_d[tid] >= r_hi, s_wmask);
        if (b_dlo < 0) b_dlo = 0;
        if (b_dhi < 0) b_dhi = b_dlo;
    }

    // Also predict top_p bin when bk >= 0 (using lower/upper total_fix bounds) so slot 1 can pre-gather it!
    int b_ktp = -1;
    if (bk >= 0 && p.top_p > 0.0f && p.top_p < 1.0f && total_sum_hi > 0.0) {
        const double lo_tot = f16_fix_to_double(F16Fix{s_exc_hi[bk], s_exc_lo[bk]});
        const double t_lo = f16_dmul(static_cast<double>(p.top_p), lo_tot);
        const double t_hi = f16_dmul(static_cast<double>(p.top_p), total_sum_hi);
        const int tp_lo = acc_first_true256(tid <= bk && my_cnt > 0u && s_inc_d[tid] >= t_lo, s_wmask);
        const int tp_hi = acc_first_true256(tid <= bk && my_cnt > 0u && s_inc_d[tid] >= t_hi, s_wmask);
        if (tp_lo >= 0 && tp_lo == tp_hi && tp_lo != bk) b_ktp = tp_lo;
    }

    if (tid != 0) return;

    r.bk = bk;
    r.rem_k = (bk >= 0) ? (p.k - static_cast<int>(s_exc_cnt[bk])) : 0;
    r.prefix_bk = (bk >= 0) ? F16Fix{s_exc_hi[bk], s_exc_lo[bk]} : F16Fix{};
    r.total_fix = F16Fix{s_inc_hi[lim_idx], s_inc_lo[lim_idx]};
    r.total_sum_hi = total_sum_hi;
    r.b_topp = b_topp;
    r.prefix_topp = (b_topp >= 0) ? F16Fix{s_exc_hi[b_topp], s_exc_lo[b_topp]} : F16Fix{};
    r.b_draw_lo = b_dlo;
    r.b_draw_hi = b_dhi;

    auto assign_gather_slot = [&](int slot, int b, uint32_t rk) {
        if (b < 0 || b >= kBinActive) return;
        const uint32_t c = s_cnt[b];
        if (c == 0u) return;
        const uint32_t lo = ~r.inv_min_ord[b];
        const uint32_t hi = r.max_ord[b];
        if (lo == hi) return;
        r.gather_bin[slot] = b;
        r.gather_lo[slot] = lo;
        r.gather_hi[slot] = hi;
        r.gather_pref[slot] = F16Fix{s_exc_hi[b], s_exc_lo[b]};
        r.gather_rem_k[slot] = rk;
        r.gather_sub_cnt[slot] = c;
        if (c > static_cast<uint32_t>(kBinMaxGather)) {
            r.refine_bin[slot] = b;
            r.refine_lo[slot] = lo;
            r.refine_hi[slot] = hi;
        }
    };

    auto assign_refine_only = [&](int rslot, int b) {
        if (b < 0 || b >= kBinActive) return;
        const uint32_t c = s_cnt[b];
        if (c <= static_cast<uint32_t>(kBinMaxGather)) return;
        const uint32_t lo = ~r.inv_min_ord[b];
        const uint32_t hi = r.max_ord[b];
        if (lo == hi) return;
        r.refine_bin[rslot] = b;
        r.refine_lo[rslot] = lo;
        r.refine_hi[rslot] = hi;
    };

    if (bk >= 0) {
        assign_gather_slot(0, bk, static_cast<uint32_t>(r.rem_k));
        if (b_ktp >= 0) assign_gather_slot(1, b_ktp, 0u);
    } else if (total_sum_hi > 0.0) {
        int next_g = 0;
        if (b_topp >= 0) {
            assign_gather_slot(next_g, b_topp, 0u);
            if (r.gather_bin[next_g] >= 0) ++next_g;
        }
        if (b_dlo >= 0 && b_dlo != b_topp && next_g < 2) {
            assign_gather_slot(next_g, b_dlo, 0u);
            if (r.gather_bin[next_g] >= 0) ++next_g;
        } else if (b_dlo >= 0 && b_dlo != b_topp) {
            assign_refine_only(2, b_dlo);
        }
        if (b_dhi >= 0 && b_dhi != b_topp && b_dhi != b_dlo) {
            if (next_g < 2) {
                assign_gather_slot(next_g, b_dhi, 0u);
            } else {
                assign_refine_only(2, b_dhi);
            }
        }
    }
}

// Node 3b: Parallel 256-sub-bin refinement across 128 CTAs/row ONLY for rows whose boundary bin(s) have > kBinMaxGather tokens.
// Skips ~90%+ of vocab by pure integer ord check BEFORE calling f16_exp. Warp-coalesced smem atomics.
__global__ void __launch_bounds__(256) acc_bin_refine_kernel(const float* __restrict__ logits, const uint32_t* __restrict__ seen,
                                                             const int32_t* __restrict__ draft, AccParams p0,
                                                             RowBinState* __restrict__ st) {
    const int row = blockIdx.y;
    const AccParams p = acc_row_params(p0, row);
    RowBinState& r = st[row];
    const int rb0 = r.refine_bin[0], rb1 = r.refine_bin[1], rb2 = r.refine_bin[2];
    if (rb0 < 0 && rb1 < 0 && rb2 < 0) return;

    __shared__ uint32_t s_cnt[kBinSubSlots][kBinSlots];
    __shared__ unsigned long long s_hi[kBinSubSlots][kBinSlots];
    __shared__ unsigned long long s_lo[kBinSubSlots][kBinSlots];
    __shared__ uint32_t s_max[kBinSubSlots][kBinSlots];
    __shared__ uint32_t s_inv[kBinSubSlots][kBinSlots];
    const int tid = threadIdx.x;
    if (rb0 >= 0) { s_cnt[0][tid] = 0u; s_hi[0][tid] = 0ull; s_lo[0][tid] = 0ull; s_max[0][tid] = 0u; s_inv[0][tid] = 0u; }
    if (rb1 >= 0) { s_cnt[1][tid] = 0u; s_hi[1][tid] = 0ull; s_lo[1][tid] = 0ull; s_max[1][tid] = 0u; s_inv[1][tid] = 0u; }
    if (rb2 >= 0) { s_cnt[2][tid] = 0u; s_hi[2][tid] = 0ull; s_lo[2][tid] = 0ull; s_max[2][tid] = 0u; s_inv[2][tid] = 0u; }
    __syncthreads();

    const uint32_t lo0 = r.refine_lo[0], hi0 = r.refine_hi[0], sp0 = hi0 - lo0;
    const uint32_t lo1 = r.refine_lo[1], hi1 = r.refine_hi[1], sp1 = hi1 - lo1;
    const uint32_t lo2 = r.refine_lo[2], hi2 = r.refine_hi[2], sp2 = hi2 - lo2;
    const uint64_t max_key = r.max_key;
    const float max_l = f16_key_logit(max_key);
    const float max_scaled = f16_fmul(max_l, p.inv_t);
    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;

    const int stride = gridDim.x * 256;
    const int n_iters = (kVocabSize + stride - 1) / stride;
    for (int it = 0; it < n_iters; ++it) {
        const int t = it * stride + blockIdx.x * 256 + tid;
        int sb0 = -1, sb1 = -1, sb2 = -1;
        uint64_t q = 0ull;
        uint32_t ord = 0u;
        if (t < kVocabSize) {
            const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
            ord = static_cast<uint32_t>(key >> 32);
            const bool m0 = (rb0 >= 0 && ord >= lo0 && ord <= hi0);
            const bool m1 = (rb1 >= 0 && ord >= lo1 && ord <= hi1);
            const bool m2 = (rb2 >= 0 && ord >= lo2 && ord <= hi2);
            if (m0 || m1 || m2) {
                q = f16_fix_term(f16_prob(f16_key_logit(key), p.inv_t, max_scaled));
                if (m0) sb0 = static_cast<int>((static_cast<uint64_t>(hi0 - ord) * 255ull) / sp0);
                if (m1) sb1 = static_cast<int>((static_cast<uint64_t>(hi1 - ord) * 255ull) / sp1);
                if (m2) sb2 = static_cast<int>((static_cast<uint64_t>(hi2 - ord) * 255ull) / sp2);
            }
        }
        if (rb0 >= 0 && __any_sync(0xFFFFFFFFu, sb0 >= 0)) acc_smem_hist_add(sb0, q, ord, s_cnt[0], s_hi[0], s_lo[0], s_max[0], s_inv[0]);
        if (rb1 >= 0 && __any_sync(0xFFFFFFFFu, sb1 >= 0)) acc_smem_hist_add(sb1, q, ord, s_cnt[1], s_hi[1], s_lo[1], s_max[1], s_inv[1]);
        if (rb2 >= 0 && __any_sync(0xFFFFFFFFu, sb2 >= 0)) acc_smem_hist_add(sb2, q, ord, s_cnt[2], s_hi[2], s_lo[2], s_max[2], s_inv[2]);
    }
    __syncthreads();

    if (rb0 >= 0 && s_cnt[0][tid] != 0u) {
        atomicAdd(&r.sub_cnt[0][tid], s_cnt[0][tid]);
        atomicAdd(&r.sub_hi[0][tid], s_hi[0][tid]);
        atomicAdd(&r.sub_lo[0][tid], s_lo[0][tid]);
        atomicMax(&r.sub_max_ord[0][tid], s_max[0][tid]);
        atomicMax(&r.sub_inv_min[0][tid], s_inv[0][tid]);
    }
    if (rb1 >= 0 && s_cnt[1][tid] != 0u) {
        atomicAdd(&r.sub_cnt[1][tid], s_cnt[1][tid]);
        atomicAdd(&r.sub_hi[1][tid], s_hi[1][tid]);
        atomicAdd(&r.sub_lo[1][tid], s_lo[1][tid]);
        atomicMax(&r.sub_max_ord[1][tid], s_max[1][tid]);
        atomicMax(&r.sub_inv_min[1][tid], s_inv[1][tid]);
    }
    if (rb2 >= 0 && s_cnt[2][tid] != 0u) {
        atomicAdd(&r.sub_cnt[2][tid], s_cnt[2][tid]);
        atomicAdd(&r.sub_hi[2][tid], s_hi[2][tid]);
        atomicAdd(&r.sub_lo[2][tid], s_lo[2][tid]);
        atomicMax(&r.sub_max_ord[2][tid], s_max[2][tid]);
        atomicMax(&r.sub_inv_min[2][tid], s_inv[2][tid]);
    }
}

// Node 3c: Parallel 256-thread scan to narrow gather_lo/hi from 256 sub-bins (instant no-op when refine_bin < 0).
__global__ void __launch_bounds__(256) acc_bin_plan2_kernel(AccParams p0, RowBinState* __restrict__ st) {
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint64_t s_whi[8];
    __shared__ uint64_t s_wlo[8];
    __shared__ uint32_t s_wmask[8];
    __shared__ uint32_t s_exc_cnt[kBinSlots];
    __shared__ uint64_t s_exc_hi[kBinSlots];
    __shared__ uint64_t s_exc_lo[kBinSlots];

    RowBinState& r = st[blockIdx.x];
    const AccParams p = acc_row_params(p0, blockIdx.x);
    const int tid = threadIdx.x;
    for (int s = 0; s < 2; ++s) {
        const int rb = r.refine_bin[s];
        if (rb < 0) continue;
        const bool is_bk = (r.bk >= 0 && rb == r.bk && s == 0);
        const bool is_tp = (!is_bk && r.b_topp >= 0 && rb == r.b_topp);
        // If top_p is enabled (or bk >= 0 for slot 1), draw/top_p target depends on resolving slot 0 first:
        // leave sub[s] intact for resolve_cutoff to narrow in O(1) parallel scan, and skip pre-gathering slot s here.
        if ((!is_bk && !is_tp && (p.top_p > 0.0f && p.top_p < 1.0f)) || (!is_bk && r.bk >= 0)) {
            if (tid == 0) r.gather_bin[s] = -1;
            continue;
        }
        const uint32_t my_cnt = r.sub_cnt[s][tid];
        const uint64_t my_hi = r.sub_hi[s][tid];
        const uint64_t my_lo = r.sub_lo[s][tid];
        uint32_t inc_cnt = 0u;
        uint64_t inc_hi = 0ull, inc_lo = 0ull;
        acc_scan256(my_cnt, my_hi, my_lo, inc_cnt, inc_hi, inc_lo, s_wcnt, s_whi, s_wlo);

        const F16Fix base = r.gather_pref[s];
        const uint64_t tot_hi = base.hi + inc_hi;
        const uint64_t tot_lo = base.lo + inc_lo;
        s_exc_cnt[tid] = inc_cnt - my_cnt;
        s_exc_hi[tid] = base.hi + (inc_hi - my_hi);
        s_exc_lo[tid] = base.lo + (inc_lo - my_lo);
        __syncthreads();

        int chosen = -1;
        if (is_bk) {
            const uint32_t rk = r.gather_rem_k[s];
            chosen = acc_first_true256(my_cnt > 0u && inc_cnt >= rk, s_wmask);
        } else {
            const double target = is_tp ? f16_dmul(static_cast<double>(p.top_p), r.total_sum_hi)
                                        : f16_dmul(r.u_draw, r.total_sum_hi);
            const double inc_d = f16_fix_to_double(F16Fix{tot_hi, tot_lo});
            chosen = acc_first_true256(my_cnt > 0u && inc_d >= target, s_wmask);
        }
        if (chosen < 0) chosen = acc_last_true256(my_cnt > 0u, s_wmask);
        if (chosen < 0) chosen = 255;

        if (tid == 0) {
            const uint32_t c_ch = r.sub_cnt[s][chosen];
            const uint32_t lo_ch = ~r.sub_inv_min[s][chosen];
            const uint32_t hi_ch = r.sub_max_ord[s][chosen];
            r.gather_lo[s] = lo_ch;
            r.gather_hi[s] = hi_ch;
            r.gather_pref[s] = F16Fix{s_exc_hi[chosen], s_exc_lo[chosen]};
            if (is_bk) r.gather_rem_k[s] -= s_exc_cnt[chosen];
            r.gather_sub_cnt[s] = c_ch;
            if (c_ch > static_cast<uint32_t>(kBinMaxGather) || lo_ch == hi_ch) r.gather_bin[s] = -1;
        }
        __syncthreads();
    }
}

// Node 4: 1 parallel scan gathering ONLY the tiny boundary interval(s) using pure integer ord bounds (ZERO f16_exp calls!).
__global__ void __launch_bounds__(256) acc_bin_gather_kernel(const float* __restrict__ logits, const uint32_t* __restrict__ seen,
                                                             const int32_t* __restrict__ draft, AccParams p0,
                                                             RowBinState* __restrict__ st) {
    const int row = blockIdx.y;
    const AccParams p = acc_row_params(p0, row);
    RowBinState& r = st[row];
    const int g0 = r.gather_bin[0], g1 = r.gather_bin[1];
    if (g0 < 0 && g1 < 0) return;

    const uint32_t lo0 = r.gather_lo[0], hi0 = r.gather_hi[0];
    const uint32_t lo1 = r.gather_lo[1], hi1 = r.gather_hi[1];
    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;

    for (int t = blockIdx.x * 256 + threadIdx.x; t < kVocabSize; t += gridDim.x * 256) {
        const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
        const uint32_t ord = static_cast<uint32_t>(key >> 32);
        if (g0 >= 0 && ord >= lo0 && ord <= hi0) {
            const uint32_t pos = atomicAdd(&r.gather_cnt[0], 1u);
            if (pos < static_cast<uint32_t>(kBinMaxGather)) r.gather[0][pos] = key;
        } else if (g1 >= 0 && ord >= lo1 && ord <= hi1) {
            const uint32_t pos = atomicAdd(&r.gather_cnt[1], 1u);
            if (pos < static_cast<uint32_t>(kBinMaxGather)) r.gather[1][pos] = key;
        }
    }
}

// Shared-memory descending bitonic sort of n <= kBinMaxGather (2048) uint64_t keys (256 threads).
__device__ __noinline__ void acc_smem_sort_desc(uint64_t* s_keys, int n) {
    if (n <= 1) return;
    int pow2 = 1;
    while (pow2 < n) pow2 <<= 1;
    for (int i = n + static_cast<int>(threadIdx.x); i < pow2; i += 256) s_keys[i] = 0ull;
    __syncthreads();
    for (int k = 2; k <= pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = static_cast<int>(threadIdx.x); i < pow2; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t a = s_keys[i], b = s_keys[ixj];
                    const bool asc = (i & k) != 0;   // descending overall: (i & k) == 0 wants a >= b
                    if (asc ? (a > b) : (a < b)) {
                        s_keys[i] = b;
                        s_keys[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Pure-tie exact ID lookup: find the `target_rank`-th (0-based) smallest token id `t` with ord == target_ord (surviving min_p).
__device__ __noinline__ int32_t acc_find_tie_id(const float* __restrict__ lg, const uint32_t* __restrict__ seen,
                                                const int32_t* __restrict__ draft, int row, const AccParams& p,
                                                uint64_t max_key, float max_scaled, double thr, uint32_t target_ord,
                                                uint32_t target_rank, uint32_t* s_wcnt, int32_t* s_ans) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    uint32_t seen_cnt = 0u;
    if (tid == 0) *s_ans = f16_key_id(max_key);
    __syncthreads();
    for (int base = 0; base < kVocabSize; base += 256) {
        const int t = base + tid;
        bool match = false;
        if (t < kVocabSize) {
            const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
            if (static_cast<uint32_t>(key >> 32) == target_ord) {
                double prob;
                uint64_t q;
                match = acc_survives_minp(key, max_key, f16_key_logit(key), p.inv_t, max_scaled, p, thr, prob, q);
            }
        }
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0) s_wcnt[wid] = static_cast<uint32_t>(__popc(mask));
        __syncthreads();
        uint32_t w_off = 0u, blk_tot = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) w_off += s_wcnt[w];
            blk_tot += s_wcnt[w];
        }
        if (seen_cnt + blk_tot > target_rank) {
            const uint32_t my_rank = seen_cnt + w_off + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (match && my_rank == target_rank) *s_ans = t;
            __syncthreads();
            return *s_ans;
        }
        seen_cnt += blk_tot;
        __syncthreads();
    }
    return *s_ans;
}

// Helper: narrow a precomputed sub-bin histogram `r.sub_*[sub_s]` in parallel (256 threads) for target_d or rem_k.
__device__ __forceinline__ void acc_narrow_sub_parallel(const RowBinState& r, int sub_s, int mode, uint32_t cur_rem,
                                                        F16Fix cur_pref, double target_d, uint32_t* s_wcnt,
                                                        uint64_t* s_whi, uint64_t* s_wlo, uint32_t* s_wmask,
                                                        uint32_t* s_exc_cnt, uint64_t* s_exc_hi, uint64_t* s_exc_lo,
                                                        uint32_t& out_lo, uint32_t& out_hi, uint32_t& out_cnt,
                                                        uint32_t& out_rem, F16Fix& out_pref) {
    const int tid = threadIdx.x;
    const uint32_t my_cnt = r.sub_cnt[sub_s][tid];
    const uint64_t my_hi = r.sub_hi[sub_s][tid];
    const uint64_t my_lo = r.sub_lo[sub_s][tid];
    uint32_t inc_cnt = 0u;
    uint64_t inc_hi = 0ull, inc_lo = 0ull;
    acc_scan256(my_cnt, my_hi, my_lo, inc_cnt, inc_hi, inc_lo, s_wcnt, s_whi, s_wlo);
    s_exc_cnt[tid] = inc_cnt - my_cnt;
    s_exc_hi[tid] = cur_pref.hi + (inc_hi - my_hi);
    s_exc_lo[tid] = cur_pref.lo + (inc_lo - my_lo);
    __syncthreads();

    int chosen = -1;
    if (mode == 0) {
        chosen = acc_first_true256(my_cnt > 0u && inc_cnt >= cur_rem, s_wmask);
    } else {
        const double inc_d = f16_fix_to_double(F16Fix{cur_pref.hi + inc_hi, cur_pref.lo + inc_lo});
        chosen = acc_first_true256(my_cnt > 0u && inc_d >= target_d, s_wmask);
    }
    if (chosen < 0) chosen = acc_last_true256(my_cnt > 0u, s_wmask);
    if (chosen < 0) chosen = 255;

    out_lo = ~r.sub_inv_min[sub_s][chosen];
    out_hi = r.sub_max_ord[sub_s][chosen];
    out_cnt = r.sub_cnt[sub_s][chosen];
    out_rem = (mode == 0) ? (cur_rem - s_exc_cnt[chosen]) : cur_rem;
    out_pref = F16Fix{s_exc_hi[chosen], s_exc_lo[chosen]};
}

// Parallel 256-thread exact-sum scan over descending-sorted s_keys[0..n_keys) (processes 256 keys per chunk so all
// f16_exp and f16_fix_to_double calls execute across 256 threads instead of serially in tid == 0!).
__device__ __noinline__ void acc_scan_sorted_keys(const uint64_t* s_keys, int n_keys, int mode, uint32_t cur_rem,
                                                  F16Fix cur_pref, double target_d, uint64_t min_key_allowed,
                                                  uint64_t max_key, float inv_t, float max_scaled,
                                                  uint32_t* s_wcnt, uint64_t* s_whi, uint64_t* s_wlo, uint32_t* s_wmask,
                                                  uint64_t* s_out_u64, F16Fix& out_fix, uint64_t& out_key) {
    const int tid = threadIdx.x;
    F16Fix base_fix = cur_pref;
    uint64_t chosen_key = n_keys > 0 ? s_keys[0] : max_key;
    const int lim = (mode == 0) ? (static_cast<int>(cur_rem) < n_keys ? static_cast<int>(cur_rem) : n_keys) : n_keys;
    for (int chunk = 0; chunk < lim; chunk += 256) {
        const int idx = chunk + tid;
        const bool valid = (idx < lim) && (s_keys[idx] >= min_key_allowed);
        const uint64_t q = valid ? f16_fix_term(f16_prob(f16_key_logit(s_keys[idx]), inv_t, max_scaled)) : 0ull;
        uint32_t inc_c = 0u;
        uint64_t inc_h = 0ull, inc_l = 0ull;
        acc_scan256(valid ? 1u : 0u, q >> 32, q & 0xFFFFFFFFull, inc_c, inc_h, inc_l, s_wcnt, s_whi, s_wlo);
        const uint64_t tot_h = base_fix.hi + inc_h;
        const uint64_t tot_l = base_fix.lo + inc_l;
        if (mode != 0) {
            const double inc_d = valid ? f16_fix_to_double(F16Fix{tot_h, tot_l}) : -1.0;
            const int hit = acc_first_true256(valid && inc_d >= target_d, s_wmask);
            if (hit >= 0) {
                if (tid == hit) {
                    s_out_u64[0] = tot_h;
                    s_out_u64[1] = tot_l;
                    s_out_u64[2] = s_keys[chunk + hit];
                }
                __syncthreads();
                out_fix = F16Fix{s_out_u64[0], s_out_u64[1]};
                out_key = s_out_u64[2];
                return;
            }
        }
        const int last_v = acc_last_true256(valid, s_wmask);
        if (last_v >= 0) {
            if (tid == last_v) {
                s_out_u64[0] = tot_h;
                s_out_u64[1] = tot_l;
                s_out_u64[2] = s_keys[chunk + last_v];
            }
            __syncthreads();
            base_fix = F16Fix{s_out_u64[0], s_out_u64[1]};
            chosen_key = s_out_u64[2];
        }
        if (last_v < 255) break;
    }
    out_fix = base_fix;
    out_key = chosen_key;
}

// Rare fallback: 1-CTA in-place narrowing + gather + sort (only hit if a bucket was NOT pre-gathered or still > 2048 distinct ords).
__device__ __noinline__ void acc_cta_resolve_fallback(const float* __restrict__ lg, const uint32_t* __restrict__ seen,
                                                      const int32_t* __restrict__ draft, int row, const AccParams& p,
                                                      uint64_t max_key, float max_scaled, double thr, int mode,
                                                      uint32_t cur_lo, uint32_t cur_hi, uint32_t cur_cnt, uint32_t cur_rem,
                                                      F16Fix cur_pref, double target_d, uint64_t min_key_allowed,
                                                      uint64_t* s_keys, uint32_t* s_cnt, unsigned long long* s_hi,
                                                      unsigned long long* s_lo, uint32_t* s_max_ord, uint32_t* s_inv_min,
                                                      uint32_t* s_wcnt, uint64_t* s_whi, uint64_t* s_wlo, uint32_t* s_wmask,
                                                      uint32_t* s_gcnt, uint64_t* s_out_u64, int32_t* s_ans,
                                                      F16Fix& out_fix, uint64_t& out_key, int32_t& out_id) {
    const int tid = threadIdx.x;
    while (cur_cnt > static_cast<uint32_t>(kBinMaxGather) && cur_lo < cur_hi) {
        s_cnt[tid] = 0u;
        s_hi[tid] = 0ull;
        s_lo[tid] = 0ull;
        s_max_ord[tid] = 0u;
        s_inv_min[tid] = 0u;
        __syncthreads();
        const uint32_t span = cur_hi - cur_lo;
        const int n_iters = (kVocabSize + 255) / 256;
        for (int it = 0; it < n_iters; ++it) {
            const int t = it * 256 + tid;
            int sb = -1;
            uint64_t q = 0ull;
            uint32_t ord = 0u;
            if (t < kVocabSize) {
                const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
                if (key >= min_key_allowed) {
                    ord = static_cast<uint32_t>(key >> 32);
                    if (ord >= cur_lo && ord <= cur_hi) {
                        q = f16_fix_term(f16_prob(f16_key_logit(key), p.inv_t, max_scaled));
                        sb = static_cast<int>((static_cast<uint64_t>(cur_hi - ord) * 255ull) / span);
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, sb >= 0)) acc_smem_hist_add(sb, q, ord, s_cnt, s_hi, s_lo, s_max_ord, s_inv_min);
        }
        __syncthreads();

        const uint32_t my_c = s_cnt[tid];
        const uint64_t my_h = s_hi[tid];
        const uint64_t my_l = s_lo[tid];
        uint32_t inc_c = 0u;
        uint64_t inc_h = 0ull, inc_l = 0ull;
        acc_scan256(my_c, my_h, my_l, inc_c, inc_h, inc_l, s_wcnt, s_whi, s_wlo);
        int chosen = -1;
        if (mode == 0) {
            chosen = acc_first_true256(my_c > 0u && inc_c >= cur_rem, s_wmask);
        } else {
            const double inc_d = f16_fix_to_double(F16Fix{cur_pref.hi + inc_h, cur_pref.lo + inc_l});
            chosen = acc_first_true256(my_c > 0u && inc_d >= target_d, s_wmask);
        }
        if (chosen < 0) chosen = acc_last_true256(my_c > 0u, s_wmask);
        if (chosen < 0) chosen = 255;

        if (tid == chosen) {
            s_out_u64[0] = cur_pref.hi + (inc_h - my_h);
            s_out_u64[1] = cur_pref.lo + (inc_l - my_l);
            s_out_u64[2] = (mode == 0) ? static_cast<uint64_t>(cur_rem - (inc_c - my_c)) : static_cast<uint64_t>(cur_rem);
        }
        __syncthreads();
        cur_lo = ~s_inv_min[chosen];
        cur_hi = s_max_ord[chosen];
        cur_cnt = s_cnt[chosen];
        cur_pref.hi = s_out_u64[0];
        cur_pref.lo = s_out_u64[1];
        cur_rem = static_cast<uint32_t>(s_out_u64[2]);
    }

    if (cur_lo == cur_hi) {
        const float l_tie = f16_unorder32(cur_lo);
        const uint64_t q_tie = f16_fix_term(f16_prob(l_tie, p.inv_t, max_scaled));
        uint32_t m_keep = cur_rem;
        if (mode != 0) {
            uint32_t lo = 1u, hi = cur_cnt > 0u ? cur_cnt : 1u;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                const F16Fix cand = f16_fix_plus(cur_pref, acc_fix_mul_u32(q_tie, mid));
                if (f16_fix_to_double(cand) >= target_d) hi = mid; else lo = mid + 1u;
            }
            m_keep = lo;
        }
        out_fix = f16_fix_plus(cur_pref, acc_fix_mul_u32(q_tie, m_keep));
        const int32_t win_id = acc_find_tie_id(lg, seen, draft, row, p, max_key, max_scaled, thr,
                                               cur_lo, m_keep > 0u ? (m_keep - 1u) : 0u, s_wcnt, s_ans);
        out_id = win_id;
        out_key = (static_cast<uint64_t>(cur_lo) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(win_id));
        return;
    }

    if (tid == 0) *s_gcnt = 0u;
    __syncthreads();
    for (int t = tid; t < kVocabSize; t += 256) {
        const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
        if (key < min_key_allowed) continue;
        const uint32_t ord = static_cast<uint32_t>(key >> 32);
        if (ord < cur_lo || ord > cur_hi) continue;
        const uint32_t pos = atomicAdd(s_gcnt, 1u);
        if (pos < static_cast<uint32_t>(kBinMaxGather)) s_keys[pos] = key;
    }
    __syncthreads();
    const int n_keys = static_cast<int>(*s_gcnt < static_cast<uint32_t>(kBinMaxGather) ? *s_gcnt : static_cast<uint32_t>(kBinMaxGather));

    acc_smem_sort_desc(s_keys, n_keys);
    acc_scan_sorted_keys(s_keys, n_keys, mode, cur_rem, cur_pref, target_d, min_key_allowed, max_key, p.inv_t,
                         max_scaled, s_wcnt, s_whi, s_wlo, s_wmask, s_out_u64, out_fix, out_key);
    out_id = f16_key_id(out_key);
}

// Node 5a: 1 CTA per row — resolve top_k & top_p cutoffs (fast path from gather[0..1]), then either finish draw immediately
// OR hand off exact [draw_lo, draw_hi] (from parallel sub-bin scan) to Node 5b (128-CTA parallel gather_draw)!
__global__ void __launch_bounds__(256) acc_bin_resolve_cutoff_kernel(const float* __restrict__ logits,
                                                                     const uint32_t* __restrict__ seen,
                                                                     const int32_t* __restrict__ draft, AccParams p0,
                                                                     RowBinState* __restrict__ st,
                                                                     int32_t* __restrict__ pick) {
    __shared__ uint64_t s_keys[kBinMaxGather];
    __shared__ uint32_t s_cnt[kBinSlots];
    __shared__ unsigned long long s_hi[kBinSlots];
    __shared__ unsigned long long s_lo[kBinSlots];
    __shared__ uint32_t s_max_ord[kBinSlots];
    __shared__ uint32_t s_inv_min[kBinSlots];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint64_t s_whi[8];
    __shared__ uint64_t s_wlo[8];
    __shared__ uint32_t s_wmask[8];
    __shared__ uint32_t s_gcnt;
    __shared__ uint64_t s_out_u64[4];
    __shared__ int32_t s_ans;

    const int row = blockIdx.x;
    const AccParams p = acc_row_params(p0, row);
    const int tid = threadIdx.x;
    RowBinState& r = st[row];
    const uint64_t max_key = r.max_key;
    const float max_l = f16_key_logit(max_key);
    const float max_scaled = f16_fmul(max_l, p.inv_t);
    const double prob0 = f16_prob(max_l, p.inv_t, max_scaled);
    const double thr = p.min_p > 0.0f ? f16_dmul(static_cast<double>(p.min_p), prob0) : 0.0;
    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;

    if (r.total_sum_hi <= 0.0) {
        if (tid == 0) { pick[row] = f16_key_id(max_key); r.draw_state = 0; }
        return;
    }

    auto resolve_pre_or_fallback = [&](int b, int mode, uint32_t rem_k, F16Fix prefix_fix, double target_d,
                                       uint64_t min_key_allowed, F16Fix& out_fix, uint64_t& out_key, int32_t& out_id) {
        int pre_slot = -1;
        if (min_key_allowed == 0ull) {
            for (int s = 0; s < 2; ++s) {
                if (r.gather_bin[s] == b && r.gather_cnt[s] <= static_cast<uint32_t>(kBinMaxGather)) {
                    const bool refined = (r.refine_bin[s] == b);
                    const bool ok = !refined ||
                                    (mode == 0 && r.bk == b && s == 0) ||
                                    (mode == 1 && r.bk < 0 && r.b_topp == b) ||
                                    (mode == 2 && r.bk < 0 && !(p.top_p > 0.0f && p.top_p < 1.0f));
                    if (ok) { pre_slot = s; break; }
                }
            }
        }
        if (pre_slot >= 0) {
            const uint32_t cur_cnt = r.gather_cnt[pre_slot];
            const uint32_t cur_rem = r.gather_rem_k[pre_slot];
            const F16Fix cur_pref = r.gather_pref[pre_slot];
            for (int i = tid; i < static_cast<int>(cur_cnt); i += 256) s_keys[i] = r.gather[pre_slot][i];
            __syncthreads();
            acc_smem_sort_desc(s_keys, static_cast<int>(cur_cnt));
            acc_scan_sorted_keys(s_keys, static_cast<int>(cur_cnt), mode, cur_rem, cur_pref, target_d, min_key_allowed,
                                 max_key, p.inv_t, max_scaled, s_wcnt, s_whi, s_wlo, s_wmask, s_out_u64, out_fix, out_key);
            out_id = f16_key_id(out_key);
            return;
        }
        uint32_t cur_lo = ~r.inv_min_ord[b], cur_hi = r.max_ord[b], cur_cnt = r.cnt[b], cur_rem = rem_k;
        F16Fix cur_pref = prefix_fix;
        if (cur_cnt > static_cast<uint32_t>(kBinMaxGather) && cur_lo < cur_hi && min_key_allowed == 0ull) {
            int sub_s = -1;
            for (int s = 0; s < kBinSubSlots; ++s) if (r.refine_bin[s] == b) { sub_s = s; break; }
            if (sub_s >= 0) {
                acc_narrow_sub_parallel(r, sub_s, mode, cur_rem, cur_pref, target_d, s_wcnt, s_whi, s_wlo, s_wmask,
                                        s_cnt, reinterpret_cast<uint64_t*>(s_hi), reinterpret_cast<uint64_t*>(s_lo),
                                        cur_lo, cur_hi, cur_cnt, cur_rem, cur_pref);
            }
        }
        acc_cta_resolve_fallback(lg, seen, draft, row, p, max_key, max_scaled, thr, mode, cur_lo, cur_hi, cur_cnt, cur_rem,
                                 cur_pref, target_d, min_key_allowed, s_keys, s_cnt, s_hi, s_lo, s_max_ord, s_inv_min,
                                 s_wcnt, s_whi, s_wlo, s_wmask, &s_gcnt, s_out_u64, &s_ans, out_fix, out_key, out_id);
    };

    // Helper: parallel 256-thread scan over bins [0..max_bin] (with bin `max_bin` replaced by exact `total_fix`).
    auto scan_bins_target = [&](int max_bin, F16Fix total_fix, double target_d, int& out_b, F16Fix& out_pref) {
        const uint32_t my_c = (tid <= max_bin) ? r.cnt[tid] : 0u;
        const uint64_t my_h = (tid < max_bin) ? r.sum_hi[tid] : 0ull;
        const uint64_t my_l = (tid < max_bin) ? r.sum_lo[tid] : 0ull;
        uint32_t inc_c = 0u;
        uint64_t inc_h = 0ull, inc_l = 0ull;
        acc_scan256(my_c, my_h, my_l, inc_c, inc_h, inc_l, s_wcnt, s_whi, s_wlo);
        const uint64_t exc_h = inc_h - my_h;
        const uint64_t exc_l = inc_l - my_l;
        const uint64_t eff_inc_h = (tid == max_bin) ? total_fix.hi : inc_h;
        const uint64_t eff_inc_l = (tid == max_bin) ? total_fix.lo : inc_l;
        const double inc_d = f16_fix_to_double(F16Fix{eff_inc_h, eff_inc_l});
        int b = acc_first_true256(tid <= max_bin && my_c > 0u && inc_d >= target_d, s_wmask);
        if (b < 0) b = acc_last_true256(tid <= max_bin && my_c > 0u, s_wmask);
        if (b < 0) b = 0;
        if (tid == b) { s_out_u64[0] = exc_h; s_out_u64[1] = exc_l; }
        __syncthreads();
        out_b = b;
        out_pref = F16Fix{s_out_u64[0], s_out_u64[1]};
    };

    // Step 1: exact total_fix after top_k (if top_k split bk)
    F16Fix total_fix = r.total_fix;
    uint64_t min_key_allowed = 0ull;
    int max_bin = kBinActive - 1;
    if (r.bk >= 0) {
        F16Fix k_fix{};
        uint64_t k_key = 0ull;
        int32_t k_id = 0;
        resolve_pre_or_fallback(r.bk, 0, static_cast<uint32_t>(r.rem_k), r.prefix_bk, 0.0, 0ull, k_fix, k_key, k_id);
        total_fix = k_fix;
        min_key_allowed = k_key;
        max_bin = r.bk;
    }

    double keep_sum = f16_fix_to_double(total_fix);
    if (keep_sum <= 0.0) {
        if (tid == 0) { pick[row] = f16_key_id(max_key); r.draw_state = 0; }
        return;
    }

    // Step 2: top_p truncation (exact)
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        const double target = f16_dmul(static_cast<double>(p.top_p), keep_sum);
        int b_tp = r.b_topp;
        F16Fix pref_tp = r.prefix_topp;
        if (r.bk >= 0) scan_bins_target(max_bin, total_fix, target, b_tp, pref_tp);
        if (b_tp >= 0 && b_tp <= max_bin) {
            F16Fix tp_fix{};
            uint64_t tp_key = 0ull;
            int32_t tp_id = 0;
            resolve_pre_or_fallback(b_tp, 1, 0u, pref_tp, target, (b_tp == max_bin ? min_key_allowed : 0ull), tp_fix, tp_key, tp_id);
            keep_sum = f16_fix_to_double(tp_fix);
            total_fix = tp_fix;
            min_key_allowed = tp_key;
            max_bin = b_tp;
        }
    }

    if constexpr (kRaceDraw) {   // every token down to this one runs (Node 5b), the best of each block in a slot of its own
        r.gather[0][tid] = 0x7FF0000000000000ull;
        r.gather[1][tid] = 0ull;
        if (tid == 0) r.draw_min_key = min_key_allowed, r.draw_state = 3;
        return;
    }

    // Step 3: final draw r_draw = u * keep_sum -> find exact b_draw in parallel!
    const double r_draw = f16_dmul(r.u_draw, keep_sum);
    int b_draw = 0;
    F16Fix pref_draw{};
    scan_bins_target(max_bin, total_fix, r_draw, b_draw, pref_draw);
    const uint64_t d_min_key = (b_draw == max_bin) ? min_key_allowed : 0ull;

    // Fast path 1: is b_draw ALREADY gathered in gather[0] or gather[1] with matching unclipped interval?
    int pre_slot = -1;
    for (int s = 0; s < 2; ++s) {
        if (r.gather_bin[s] == b_draw && r.gather_cnt[s] <= static_cast<uint32_t>(kBinMaxGather)) {
            const bool refined = (r.refine_bin[s] == b_draw);
            if (!refined) {
                if (d_min_key == 0ull || r.gather_lo[s] >= static_cast<uint32_t>(d_min_key >> 32)) { pre_slot = s; break; }
            } else if (r.bk < 0 && !(p.top_p > 0.0f && p.top_p < 1.0f) && d_min_key == 0ull) {
                pre_slot = s; break;
            } else if (b_draw == max_bin && r.gather_lo[s] <= static_cast<uint32_t>(d_min_key >> 32) &&
                       r.gather_hi[s] >= static_cast<uint32_t>(d_min_key >> 32) &&
                       f16_fix_to_double(r.gather_pref[s]) < r_draw) {
                // Exact same refined sub-bin as the cutoff (e.g. b_draw == b_topp in the same sub-bin): gather[s] ALREADY has it!
                pre_slot = s; break;
            }
        }
    }
    if (pre_slot >= 0) {
        const uint32_t cur_cnt = r.gather_cnt[pre_slot];
        const F16Fix cur_pref = r.gather_pref[pre_slot];
        for (int i = tid; i < static_cast<int>(cur_cnt); i += 256) s_keys[i] = r.gather[pre_slot][i];
        __syncthreads();
        acc_smem_sort_desc(s_keys, static_cast<int>(cur_cnt));
        F16Fix d_fix{};
        uint64_t d_key = max_key;
        acc_scan_sorted_keys(s_keys, static_cast<int>(cur_cnt), 2, 0u, cur_pref, r_draw, d_min_key, max_key, p.inv_t,
                             max_scaled, s_wcnt, s_whi, s_wlo, s_wmask, s_out_u64, d_fix, d_key);
        if (tid == 0) {
            pick[row] = f16_key_id(d_key);
            r.draw_state = 0;
        }
        return;
    }

    // Fast path 2: narrow b_draw via precomputed sub-bin histogram (if refined), then hand off to Node 5b (128-CTA parallel gather_draw)!
    uint32_t cur_lo = ~r.inv_min_ord[b_draw];
    uint32_t cur_hi = r.max_ord[b_draw];
    uint32_t cur_cnt = r.cnt[b_draw];
    F16Fix cur_pref = pref_draw;
    if (cur_cnt > static_cast<uint32_t>(kBinMaxGather) && cur_lo < cur_hi) {
        int sub_s = -1;
        for (int s = 0; s < kBinSubSlots; ++s) if (r.refine_bin[s] == b_draw) { sub_s = s; break; }
        if (sub_s >= 0) {
            uint32_t dummy_rem = 0u;
            acc_narrow_sub_parallel(r, sub_s, 2, 0u, cur_pref, r_draw, s_wcnt, s_whi, s_wlo, s_wmask,
                                    s_cnt, reinterpret_cast<uint64_t*>(s_hi), reinterpret_cast<uint64_t*>(s_lo),
                                    cur_lo, cur_hi, cur_cnt, dummy_rem, cur_pref);
        }
    }

    if (tid == 0) {
        r.draw_bin = b_draw;
        r.draw_lo = cur_lo;
        r.draw_hi = cur_hi;
        r.draw_sub_cnt = cur_cnt;
        r.draw_pref = cur_pref;
        r.draw_min_key = d_min_key;
        r.draw_target = r_draw;
        r.draw_gcnt = 0u;
        // If pure tie (cur_lo == cur_hi) or still > kBinMaxGather, let pick_draw handle via tie lookup / fallback.
        r.draw_state = (cur_lo < cur_hi && cur_cnt <= static_cast<uint32_t>(kBinMaxGather)) ? 1 : 2;
    }
}

// Node 5b: Parallel 128-CTA/row pure-ord gather of the exact draw interval [draw_lo, draw_hi] (ZERO f16_exp calls; < 1 us no-op if done).
__global__ void __launch_bounds__(256) acc_bin_gather_draw_kernel(const float* __restrict__ logits,
                                                                  const uint32_t* __restrict__ seen,
                                                                  const int32_t* __restrict__ draft, AccParams p0,
                                                                  RowBinState* __restrict__ st) {
    const int row = blockIdx.y;
    const AccParams p = acc_row_params(p0, row);
    RowBinState& r = st[row];
    if constexpr (kRaceDraw) {
        if (r.draw_state != 3) return;
        __shared__ uint64_t s_time[8], s_key[8];
        const uint64_t max_key = r.max_key, least = r.draw_min_key, bits = f16_dbits(r.draw_target);
        const float max_l = f16_key_logit(max_key), max_scaled = f16_fmul(max_l, p.inv_t);
        const double thr = p.min_p > 0.0f ? f16_dmul(static_cast<double>(p.min_p), f16_prob(max_l, p.inv_t, max_scaled)) : 0.0;
        const float* lg = logits + static_cast<size_t>(row) * kVocabSize;
        uint64_t time = 0x7FF0000000000000ull, who = 0ull;     // positive doubles compare like their bits; at equal times the likelier token wins
        const auto take = [&](uint64_t t, uint64_t k) { if (t < time || (t == time && k > who)) time = t, who = k; };
        for (int t = blockIdx.x * 256 + threadIdx.x; t < kVocabSize; t += gridDim.x * 256) {
            const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
            double prob;
            uint64_t q;
            if (key >= least && acc_survives_minp(key, max_key, f16_key_logit(key), p.inv_t, max_scaled, p, thr, prob, q)) take(f16_dbits(f16_race(bits, t, prob)), key);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t t = __shfl_xor_sync(0xFFFFFFFFu, time, off), k = __shfl_xor_sync(0xFFFFFFFFu, who, off);
            take(t, k);
        }
        if ((threadIdx.x & 31) == 0) s_time[threadIdx.x >> 5] = time, s_key[threadIdx.x >> 5] = who;
        __syncthreads();
        if (threadIdx.x) return;
        for (int w = 1; w < 8; ++w) take(s_time[w], s_key[w]);
        r.gather[0][blockIdx.x] = time;
        r.gather[1][blockIdx.x] = who;
        return;
    }
    if (r.draw_state != 1) return;

    const uint32_t lo = r.draw_lo, hi = r.draw_hi;
    const uint64_t min_k = r.draw_min_key;
    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;

    for (int t = blockIdx.x * 256 + threadIdx.x; t < kVocabSize; t += gridDim.x * 256) {
        const uint64_t key = acc_key_of(lg, seen, draft, row, t, p);
        if (key < min_k) continue;
        const uint32_t ord = static_cast<uint32_t>(key >> 32);
        if (ord >= lo && ord <= hi) {
            const uint32_t pos = atomicAdd(&r.draw_gcnt, 1u);
            if (pos < static_cast<uint32_t>(kBinMaxGather)) r.gather[1][pos] = key;
        }
    }
}

// Node 5c: 1 CTA per row — finish final draw pick from parallel-gathered r.gather[1] (< 1 us no-op if done, ~2 us if state==1).
__global__ void __launch_bounds__(256) acc_bin_pick_draw_kernel(const float* __restrict__ logits,
                                                                const uint32_t* __restrict__ seen,
                                                                const int32_t* __restrict__ draft, AccParams p0,
                                                                const RowBinState* __restrict__ st,
                                                                int32_t* __restrict__ pick) {
    const int row = blockIdx.x;
    const AccParams p = acc_row_params(p0, row);
    const RowBinState& r = st[row];
    const int dstate = r.draw_state;
    if (dstate == 0) return;
    if constexpr (kRaceDraw) {
        if (threadIdx.x) return;
        uint64_t time = r.gather[0][0], who = r.gather[1][0];
        for (int i = 1; i < 256; ++i)
            if (r.gather[0][i] < time || (r.gather[0][i] == time && r.gather[1][i] > who)) time = r.gather[0][i], who = r.gather[1][i];
        pick[row] = f16_key_id(who);
        return;
    }

    __shared__ uint64_t s_keys[kBinMaxGather];
    __shared__ uint32_t s_cnt[kBinSlots];
    __shared__ unsigned long long s_hi[kBinSlots];
    __shared__ unsigned long long s_lo[kBinSlots];
    __shared__ uint32_t s_max_ord[kBinSlots];
    __shared__ uint32_t s_inv_min[kBinSlots];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint64_t s_whi[8];
    __shared__ uint64_t s_wlo[8];
    __shared__ uint32_t s_wmask[8];
    __shared__ uint32_t s_gcnt;
    __shared__ uint64_t s_out_u64[4];
    __shared__ int32_t s_ans;

    const int tid = threadIdx.x;
    const uint64_t max_key = r.max_key;
    const float max_l = f16_key_logit(max_key);
    const float max_scaled = f16_fmul(max_l, p.inv_t);

    if (dstate == 1 && r.draw_gcnt <= static_cast<uint32_t>(kBinMaxGather)) {
        const int n_keys = static_cast<int>(r.draw_gcnt);
        for (int i = tid; i < n_keys; i += 256) s_keys[i] = r.gather[1][i];
        __syncthreads();
        acc_smem_sort_desc(s_keys, n_keys);
        F16Fix d_fix{};
        uint64_t d_key = max_key;
        acc_scan_sorted_keys(s_keys, n_keys, 2, 0u, r.draw_pref, r.draw_target, r.draw_min_key, max_key, p.inv_t,
                             max_scaled, s_wcnt, s_whi, s_wlo, s_wmask, s_out_u64, d_fix, d_key);
        if (tid == 0) pick[row] = f16_key_id(d_key);
        return;
    }

    const double prob0 = f16_prob(max_l, p.inv_t, max_scaled);
    const double thr = p.min_p > 0.0f ? f16_dmul(static_cast<double>(p.min_p), prob0) : 0.0;
    const float* lg = logits + static_cast<size_t>(row) * kVocabSize;
    F16Fix d_fix{};
    uint64_t d_key = 0ull;
    int32_t win_id = f16_key_id(max_key);
    acc_cta_resolve_fallback(lg, seen, draft, row, p, max_key, max_scaled, thr, 2, r.draw_lo, r.draw_hi, r.draw_sub_cnt,
                             0u, r.draw_pref, r.draw_target, r.draw_min_key, s_keys, s_cnt, s_hi, s_lo, s_max_ord,
                             s_inv_min, s_wcnt, s_whi, s_wlo, s_wmask, &s_gcnt, s_out_u64, &s_ans, d_fix, d_key, win_id);
    if (tid == 0) pick[row] = win_id;
}

// The rows a window keeps: their number (>= 1) and tokens, the budget left, and whether the window ended only because the planner dropped the rows
// after it. Reads the state; writes nothing.
__device__ __forceinline__ int acc_decide(const AcceptStateHdr* h, const int32_t* __restrict__ pick, const int32_t* __restrict__ draft, int T,
                                          const int32_t* __restrict__ d_dead_from, int* tok, int* remaining_out, uint32_t* cut_at_out) {
    int n = 0, remaining = h->remaining;
    const int n_stop = h->n_stop;
    // the planner may have dropped the rows >= *d_dead_from of this window (their expert outputs were never computed): only the live rows are
    // compared / emitted. Row T_eff - 1 is live, so its token is exact; the window just ends there.
    const int T_eff = d_dead_from ? min(T, max(1, *d_dead_from)) : T;
    uint32_t cut_at = 0u;   // T_eff when the window ended at T_eff only because of the truncation (the draft of the next row matched)
    for (int j = 0; j < T_eff; ++j) {
        const int s = pick[j];
        tok[j] = s;
        n = j + 1;
        bool stop = false;
        for (int i = 0; i < n_stop; ++i) stop |= (h->stop[i] == s);
        if (stop) break;
        if (--remaining <= 0) break;
        if (j + 1 >= T_eff) {
            if (T_eff < T && s == draft[j]) cut_at = static_cast<uint32_t>(T_eff);
            break;
        }
        if (s != draft[j]) break;
    }
    *remaining_out = remaining;
    *cut_at_out = cut_at;
    return n;
}

// The end of a commit: the random stream moves past the n kept rows, then the record.
__device__ __forceinline__ void acc_publish(AcceptStateHdr* h, const int* tok, int n, int sampled, uint32_t cut_at, const unsigned long long* miss_ctr, AcceptOut* d_out, AcceptOut* mapped) {
    if (sampled) {
        for (int j = 0; j < n; ++j) f16_mt_next(h->mt, &h->mti);
        h->draws += static_cast<uint64_t>(n);
    }
    const uint32_t seq = static_cast<uint32_t>(++h->seq);
    const unsigned long long cum_misses = miss_ctr ? *miss_ctr : 0ull;   // plan-time misses so far (written by the window graph before us)
    if (d_out) {
        d_out->n_keep = n;
        for (int j = 0; j < kAccMaxT; ++j) d_out->tokens[j] = j < n ? tok[j] : -1;
        d_out->next_anchor = tok[n - 1];
        d_out->pad0 = cut_at;
        d_out->cum_misses = cum_misses;
        d_out->seq = seq;
    }
    if (mapped) {
        AcceptOut* m = mapped + ((seq - 1u) & static_cast<uint32_t>(h->ring_mask));
        m->n_keep = n;
        for (int j = 0; j < kAccMaxT; ++j) m->tokens[j] = j < n ? tok[j] : -1;
        m->next_anchor = tok[n - 1];
        m->pad0 = cut_at;
        m->cum_misses = cum_misses;          // before the fence: `seq` stays the very last store of the record
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&m->seq) = seq;
    }
}

// Sequential part: how many rows are kept, RNG / history / budget advance, output record.
__global__ void acc_commit_kernel(uint64_t* __restrict__ state, const int32_t* __restrict__ pick, const int32_t* __restrict__ draft,
                                  int T, int sampled, int penalties, int pen_n, uint32_t* __restrict__ ring, int think_close, AcceptOut* __restrict__ d_out, AcceptOut* __restrict__ mapped,
                                  const unsigned long long* __restrict__ miss_ctr, const int32_t* __restrict__ d_dead_from) {
    AcceptStateHdr* h = reinterpret_cast<AcceptStateHdr*>(state);
    uint32_t* seen = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(state) + kSeenOff);
    int tok[kAccMaxT];
    int remaining = 0;
    uint32_t cut_at = 0u;
    const int n = acc_decide(h, pick, draft, T, d_dead_from, tok, &remaining, &cut_at);
    if (penalties) {
        for (int j = 0; j < n; ++j) {
            bool stop = false;
            for (int i = 0; i < h->n_stop; ++i) stop |= (h->stop[i] == tok[j]);
            if (stop) continue;                   // the host pushes every emitted (non-stop) token to the history
            if (pen_n > 0) {                      // penalty window: the token enters it and, once it is full, the oldest one leaves
                const uint64_t q = h->hist_len++;
                uint32_t& slot = ring[q % static_cast<uint64_t>(pen_n)];
                if (q >= static_cast<uint64_t>(pen_n) && slot < static_cast<uint32_t>(kVocabSize)) --seen[slot];
                slot = static_cast<uint32_t>(tok[j]);
                ++seen[tok[j]];
            } else {
                ++seen[tok[j]];
            }
        }
    }
    h->remaining = remaining;
    if (think_close >= 0)
        for (int j = 0; j < n; ++j)
            if (tok[j] == think_close) h->think_closed = 1;   // from the next row on the reply samples at `temperature`
    acc_publish(h, tok, n, sampled, cut_at, miss_ctr, d_out, mapped);
}

// thinking_temperature: row j of the window is in the thinking phase iff the closing tag is not among the committed tokens before it, which
// includes the window's earlier rows (the drafts that the rows' picks must equal for row j to be kept): the same rule as row_temperature (sampler.hpp).
__global__ void acc_think_rows_kernel(uint64_t* __restrict__ state, const int32_t* __restrict__ draft, int T, int think_close) {
    AcceptStateHdr* h = reinterpret_cast<AcceptStateHdr*>(state);
    const int row = threadIdx.x;
    if (row >= T) return;
    bool closed = h->think_closed != 0;
    for (int i = 0; i < row; ++i) closed |= (draft[i] == think_close);
    h->think_row[row] = closed ? 0 : 1;
}

// The picks become the state's pick array and the commit's decision is published without its effects.
__global__ void acc_propose_kernel(uint64_t* __restrict__ state, const int32_t* __restrict__ src, const int32_t* __restrict__ draft, int T,
                                   const int32_t* __restrict__ d_dead_from, AcceptProposal* __restrict__ mapped, uint32_t seq) {
    AcceptStateHdr* h = reinterpret_cast<AcceptStateHdr*>(state);
    int tok[kAccMaxT];
    int remaining = 0;
    uint32_t cut_at = 0u;
    for (int j = 0; j < T; ++j) {
        const int32_t t = src[j];
        h->pick[j] = t;
    }
    const int n = acc_decide(h, h->pick, draft, T, d_dead_from, tok, &remaining, &cut_at);
    mapped->T = T;
    mapped->n_cand = n;
    for (int j = 0; j < kAccMaxT; ++j) mapped->pick[j] = j < T ? h->pick[j] : -1;
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(&mapped->seq) = seq;
}

__global__ void acc_row_mask_kernel(float* __restrict__ row, const uint8_t* __restrict__ allow) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < kVocabSize; t += gridDim.x * blockDim.x)
        if (!allow[t]) row[t] = kMaskedLogit;
}

#if defined(BFUZED_SIZES_MUSE) || defined(BFUZED_SIZES_MUSE_WIDE)
// Lane r stands for row r: it knows whether it continues the row the way has come to and holds the token drawn there.
__global__ void acc_commit_tree_kernel(uint64_t* __restrict__ state, const int32_t* __restrict__ pick, const int32_t* __restrict__ token, const int32_t* __restrict__ parent, int T, int sampled,
                                       AcceptOut* __restrict__ d_out, AcceptOut* __restrict__ mapped, int32_t* __restrict__ kept) {
    static_assert(kMaxTreeRows <= 32 && kAccMaxStop <= 32);
    constexpr int kLongest = kAccMaxT < kMaxTreeRows ? kAccMaxT : kMaxTreeRows;
    __shared__ int tok[kLongest], way[kLongest];
    AcceptStateHdr* const h = reinterpret_cast<AcceptStateHdr*>(state);
    const int lane = threadIdx.x;
    const bool row_here = lane > 0 && lane < T;
    const int32_t holds = row_here ? token[lane] : -1, behind = row_here ? parent[lane] : -1, stop = lane < h->n_stop ? h->stop[lane] : -1;
    int n = 0, remaining = h->remaining, row = 0;
    for (;;) {
        const int32_t s = pick[row];
        if (lane == 0) tok[n] = s, way[n] = row;
        ++n;
        if (__ballot_sync(0xFFFFFFFFu, stop == s) || --remaining <= 0 || n == kLongest) break;
        const uint32_t next = __ballot_sync(0xFFFFFFFFu, behind == row && holds == s);
        if (!next) break;
        row = __ffs(static_cast<int>(next)) - 1;
    }
    __syncwarp();
    if (lane) return;
    kept[0] = n;
    for (int d = 0; d < n; ++d) kept[1 + d] = way[d];
    h->remaining = remaining;
    acc_publish(h, tok, n, sampled, 0u, nullptr, d_out, mapped);
}

__global__ void acc_peek_kernel(const uint64_t* __restrict__ state, uint64_t* __restrict__ bits, int n) {
    __shared__ uint64_t s_mt[kF16MtN];
    const AcceptStateHdr* h = reinterpret_cast<const AcceptStateHdr*>(state);
    for (int j = threadIdx.x; j < kF16MtN; j += blockDim.x) s_mt[j] = h->mt[j];
    __syncthreads();
    if (threadIdx.x) return;
    uint64_t mti = h->mti;
    for (int j = 0; j < n; ++j) bits[j] = f16_mt_next(s_mt, &mti);
}
#endif

}  // namespace

#if defined(BFUZED_SIZES_MUSE) || defined(BFUZED_SIZES_MUSE_WIDE)
void launch_accept_peek(const uint64_t* state, uint64_t* bits, int n, cudaStream_t s) { acc_peek_kernel<<<1, 256, 0, s>>>(state, bits, n); }
void launch_accept_commit_tree(const int32_t* pick, const int32_t* token, const int32_t* parent, int T, const SamplingParams* sp, uint64_t* state, AcceptOut* d_out, AcceptOut* mapped_out,
                               int32_t* kept, cudaStream_t s) {
    acc_commit_tree_kernel<<<1, 32, 0, s>>>(state, pick, token, parent, T, sp->temp > 0.0f ? 1 : 0, d_out, mapped_out, kept);
}
#endif

size_t accept_state_bytes(const SamplingParams& sp) {
    const AccParams p = acc_params(sp);
    return acc_ring_offset(sp, p) + acc_ring_bytes(p);
}

void accept_state_init(uint64_t* d_state, const SamplingParams& sp, cudaStream_t s) {
    AcceptStateHdr h{};
    f16_mt_seed(h.mt, &h.mti, sp.seed);
    h.remaining = 0x7FFFFFFF;
    cudaMemcpyAsync(d_state, &h, sizeof(h), cudaMemcpyHostToDevice, s);   // pageable source: staged before return
    cudaMemsetAsync(reinterpret_cast<uint8_t*>(d_state) + kSeenOff, 0, size_t(kVocabSize) * sizeof(uint32_t), s);
    if (sp.has_logit_bias()) {
        std::vector<float> dense(kVocabSize, 0.0f);
        for (const auto& b : *sp.logit_bias)
            if (b.first >= 0 && b.first < kVocabSize) dense[b.first] = b.second;
        const AccParams p = acc_params(sp);
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_state) + kScratchOff + acc_scratch_bytes(p), dense.data(), dense.size() * sizeof(float),
                        cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);   // `dense` is a local
    }
}

void accept_state_set_history(uint64_t* d_state, const int32_t* history, size_t n, size_t prompt_len, cudaStream_t s, const SamplingParams* sp) {
    std::vector<uint32_t> seen(kVocabSize, 0);
    const int window = sp && sp->has_penalties() ? sp->penalty_window() : 0;
    if (window > 0) {
        std::vector<uint32_t> ring(static_cast<size_t>(window), 0u);
        for (size_t i = n - std::min(n, static_cast<size_t>(window)); i < n; ++i) {
            const int32_t t = history[i];
            ring[i % static_cast<size_t>(window)] = static_cast<uint32_t>(t);
            if (t >= 0 && t < kVocabSize) ++seen[t];
        }
        const uint64_t len = n;
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_state) + offsetof(AcceptStateHdr, hist_len), &len, sizeof(len), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_state) + kSeenOff, seen.data(), seen.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_state) + acc_ring_offset(*sp, acc_params(*sp)), ring.data(), ring.size() * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);   // request setup: the vectors are locals
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        const int32_t t = history[i];
        if (t < 0 || t >= kVocabSize) continue;
        if (i < prompt_len) seen[t] |= kAccHistPrompt;
        else ++seen[t];
    }
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_state) + kSeenOff, seen.data(), seen.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
    cudaStreamSynchronize(s);   // request setup: `seen` is a local
}

void accept_state_set_limits(uint64_t* d_state, const int32_t* stop_ids, int n_stop, int max_new, int ring_len, cudaStream_t s) {
    struct Lim { int32_t remaining, n_stop, stop[kAccMaxStop], ring_mask; } lim{};
    static_assert(offsetof(AcceptStateHdr, ring_mask) - offsetof(AcceptStateHdr, remaining) == offsetof(Lim, ring_mask));
    lim.remaining = max_new;
    lim.n_stop = std::min(n_stop, kAccMaxStop);
    for (int i = 0; i < lim.n_stop; ++i) lim.stop[i] = stop_ids[i];
    lim.ring_mask = std::max(1, ring_len) - 1;
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_state) + offsetof(AcceptStateHdr, remaining), &lim, sizeof(lim), cudaMemcpyHostToDevice, s);
}

const int32_t* launch_accept_select(const float* logits, const int32_t* argmax, const int32_t* draft, int T, const SamplingParams* sp, uint64_t* rng_state,
                                    cudaStream_t s, AccRows redraw_rows, uint32_t redraw_attempt, const int32_t* depth) {
    AccParams p = acc_params(*sp);
    p.set(depth);
    p.redraw_rows = redraw_rows & (static_cast<AccRows>(~AccRows{0}) >> (8 * sizeof(AccRows) - kAccMaxT));
    p.redraw_attempt = redraw_attempt;
    uint8_t* base = reinterpret_cast<uint8_t*>(rng_state);
    const uint32_t* seen = reinterpret_cast<const uint32_t*>(base + kSeenOff);
    if (sp->has_logit_bias()) p.bias = reinterpret_cast<const float*>(base + kScratchOff + acc_scratch_bytes(p));
    if (p.pen_n > 0) {
        p.ring = reinterpret_cast<const uint32_t*>(base + acc_ring_offset(*sp, p));
        p.hist_len = reinterpret_cast<const uint64_t*>(base + offsetof(AcceptStateHdr, hist_len));
    }
    int32_t* pick = reinterpret_cast<int32_t*>(base + offsetof(AcceptStateHdr, pick));
    const bool use_argmax = p.all_greedy && !p.penalties && !p.bias && argmax != nullptr;
    if (!use_argmax) {
        if (sp->has_think_phase()) {
            acc_think_rows_kernel<<<1, kAccMaxT, 0, s>>>(rng_state, draft, T, sp->think_close);
            p.think_rows = reinterpret_cast<const int32_t*>(base + offsetof(AcceptStateHdr, think_row));
        }
        if (p.k_max <= kAccSmallK) {
            uint64_t* cand = reinterpret_cast<uint64_t*>(base + kScratchOff);
            acc_select_kernel<<<dim3(kAccChunks, T), 256, 0, s>>>(logits, seen, draft, p, cand);
            acc_pick_small_kernel<<<T, 256, 0, s>>>(cand, rng_state, p, pick);
        } else {
            // 2-pass quarter-binade threshold filter + parallel sub-bin refinement & draw gather (grid.y = T, no CUB sort).
            const int nblk = (T == 1) ? 256 : ((T == 2) ? 170 : kBinBlocks);
            RowBinState* bin_st = reinterpret_cast<RowBinState*>(base + kScratchOff);
            acc_bin_zero_kernel<<<T, 256, 0, s>>>(bin_st);
            acc_bin_max_kernel<<<dim3(nblk, T), 256, 0, s>>>(logits, seen, draft, p, bin_st);
            acc_bin_hist_kernel<<<dim3(nblk, T), 256, 0, s>>>(logits, seen, draft, p, bin_st);
            acc_bin_plan_kernel<<<T, 256, 0, s>>>(rng_state, p, bin_st);
            acc_bin_refine_kernel<<<dim3(nblk, T), 256, 0, s>>>(logits, seen, draft, p, bin_st);
            acc_bin_plan2_kernel<<<T, 256, 0, s>>>(p, bin_st);
            acc_bin_gather_kernel<<<dim3(nblk, T), 256, 0, s>>>(logits, seen, draft, p, bin_st);
            acc_bin_resolve_cutoff_kernel<<<T, 256, 0, s>>>(logits, seen, draft, p, bin_st, pick);
            acc_bin_gather_draw_kernel<<<dim3(nblk, T), 256, 0, s>>>(logits, seen, draft, p, bin_st);
            acc_bin_pick_draw_kernel<<<T, 256, 0, s>>>(logits, seen, draft, p, bin_st, pick);
        }
    }
    return use_argmax ? argmax : pick;
}

void launch_accept_commit(const int32_t* src, const int32_t* draft, int T, const SamplingParams* sp, uint64_t* rng_state, AcceptOut* d_out,
                          AcceptOut* mapped_out, cudaStream_t s, const unsigned long long* d_miss_ctr, const int32_t* d_dead_from) {
    const AccParams p = acc_params(*sp);
    uint32_t* ring = p.pen_n > 0 ? reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(rng_state) + acc_ring_offset(*sp, p)) : nullptr;
    acc_commit_kernel<<<1, 1, 0, s>>>(rng_state, src, draft, T, p.all_greedy ? 0 : 1, p.penalties, p.pen_n, ring, sp->has_think_phase() ? sp->think_close : -1,
                                      d_out, mapped_out, d_miss_ctr, d_dead_from);
}

void launch_accept_sample(const float* logits, const int32_t* argmax, const int32_t* draft, int T, const SamplingParams* sp,
                          uint64_t* rng_state, AcceptOut* d_out, AcceptOut* mapped_out, cudaStream_t s,
                          const unsigned long long* d_miss_ctr, const int32_t* d_dead_from) {
    const int32_t* src = launch_accept_select(logits, argmax, draft, T, sp, rng_state, s);
    launch_accept_commit(src, draft, T, sp, rng_state, d_out, mapped_out, s, d_miss_ctr, d_dead_from);
}

void launch_accept_propose(const int32_t* src, const int32_t* draft, int T, uint64_t* state, const int32_t* d_dead_from, AcceptProposal* mapped, uint32_t seq,
                           cudaStream_t s) {
    acc_propose_kernel<<<1, 1, 0, s>>>(state, src, draft, T, d_dead_from, mapped, seq);
}

void warm_accept_sample_module() {
    cudaFuncAttributes a;
    cudaFuncGetAttributes(&a, acc_commit_kernel);
    cudaGetLastError();
}

void launch_row_mask(float* logits_row, const uint8_t* d_allow, cudaStream_t s) {
    acc_row_mask_kernel<<<128, 256, 0, s>>>(logits_row, d_allow);
}

}  // namespace bfuzed
