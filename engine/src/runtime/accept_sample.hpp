#pragma once
// GPU accept / sample (implements launch_accept_sample of spec_runner.hpp).
//
// ONE implementation of the sampling arithmetic, compiled for host and device:
//   * the order of candidates is a total order on integer keys (logit desc, token id asc): no ftz / NaN-compare effects;
//   * float steps (penalties, temperature) are single IEEE operations that the compiler may not contract or approximate
//     (__f*_rn on the device), so --use_fast_math has no effect;
//   * exp is f16_exp (f16_math.hpp, IEEE double ops only), the same bits on host and device. std::exp (UCRT) and CUDA's exp differ
//     in the last ulp on some inputs, so neither can be used on both sides;
//   * probability sums (min_p / top_p / the draw) are EXACT integer sums of floor(p * 2^63) (f16_exact_sum.hpp), rounded once to
//     a double: independent of the order of the additions, so the GPU may sum in any parallel / bucketed order;
//   * the RNG is std::mt19937_64 + MSVC uniform_real_distribution<double>: one 64-bit draw per sampled row,
//     u = (x >> 11) * 2^-53, r = u * keep_sum, or with kRaceDraw (model_sizes.hpp) a race on the 64 bits themselves (f16_race, sampler.hpp). A row that a grammar refused is drawn again with a value of the redraw stream
//     (grammar_redraw_bits, list_sampler.hpp), which does not move the mt19937_64 stream.
// Valid for every input whose intermediate float values are normal or zero (the device flushes float denormals).
//
// `uint64_t* rng_state` of launch_accept_sample points at an opaque device block of accept_state_bytes(): the RNG, the
// penalty history words (prompt flag + generated count per token), the stop / budget limits, the cycle counter, the kernel
// scratch and, when the request has a logit_bias, its dense per-token bias.
#include "spec_runner.hpp"
#include "../sampler.hpp"
#include "../list_sampler.hpp"
#include "../model_sizes.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "../f16_math.hpp"

namespace bfuzed {
// ---- candidate order: larger key = earlier (logit desc, id asc), -0 == +0 ----
F16_HD uint32_t f16_order32(float f) {
    uint32_t u = f16_bits(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
F16_HD float f16_unorder32(uint32_t k) { return f16_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k); }
F16_HD uint64_t f16_key(float logit, int32_t id) {
    return (static_cast<uint64_t>(f16_order32(logit)) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
}
F16_HD int32_t f16_key_id(uint64_t k) { return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(k)); }
F16_HD float f16_key_logit(uint64_t k) { return f16_unorder32(static_cast<uint32_t>(k >> 32)); }

// Per-token history word of the accept state: kAccHistPrompt = the token occurs in the prompt, the low 31 bits = how often it was generated.
inline constexpr uint32_t kAccHistPrompt = 0x80000000u;
inline constexpr uint32_t kAccHistCount = 0x7FFFFFFFu;

// HF repetition penalty (prompt + generated), then presence / frequency penalty (generated only, one subtraction: sampler.hpp).
F16_HD float f16_penalize(float l, uint32_t hist, float rep, float pres, float freq) {
    if (hist == 0u) return l;
    if (rep != 1.0f) l = (l > 0.0f) ? f16_fdiv(l, rep) : f16_fmul(l, rep);
    const uint32_t count = hist & kAccHistCount;
    if ((pres != 0.0f || freq != 0.0f) && count != 0u) l = f16_penalty_count(l, count, freq, pres);
    return l;
}

// unnormalised probability exp(l/T - l_max/T), as sampler.hpp (float arithmetic inside, double exp)
F16_HD double f16_prob(float logit, float inv_t, float max_scaled) {
    return f16_exp(static_cast<double>(f16_fsub(f16_fmul(logit, inv_t), max_scaled)));
}

// min_p, then top_p over the survivors, then the draw, over the candidates in key order. All sums are EXACT integer sums of the
// quantised probabilities (f16_exact_sum.hpp): independent of the order of the additions, so a parallel or bucketed device
// evaluation gives the host's bits. The checkpoints only skip whole windows of an identical prefix. `src` gives the candidate
// probabilities as three scans (host: plain loops; device: a block scans a shared-memory window in parallel):
//   prob0()                      probability of candidate 0
//   count_ge(n, thr)             number of leading candidates with p >= thr (the first candidate with !(p >= thr) ends it)
//   add(sum, lo, hi)             sum + q(p[lo]) + ... + q(p[hi-1])                         (lo..hi inside one window)
//   reach(&acc, lo, hi, target)  running sums acc + q(p[lo]) + ...; returns the first index whose running sum, rounded to a
//                                double, is >= target (acc = that running sum), else hi (acc = the total)
//   ck()                         storage of kF16Ck checkpoints
// `kept`, when given, receives the number of candidates that min_p and top_p leave, and nothing is drawn: the draw is a race then (kRaceDraw, f16_race).
inline constexpr int kF16Win = 1024;
inline constexpr int kF16Ck = kVocabSize / kF16Win + 2;
template <class Src>
F16_HD int f16_pick(Src& src, int n, float min_p, float top_p, double u, int* kept = nullptr) {
    int keep = n;
    if (min_p > 0.0f) {
        const int c = src.count_ge(n, f16_dmul(static_cast<double>(min_p), src.prob0()));
        keep = c > 0 ? c : 1;
    }
    F16Fix* ck = src.ck();                  // ck[w] = sum of candidates [0, w * kF16Win)
    F16Fix fsum{};
    for (int w = 0; w * kF16Win < keep; ++w) {
        ck[w] = fsum;
        fsum = src.add(fsum, w * kF16Win, (w + 1) * kF16Win < keep ? (w + 1) * kF16Win : keep);
    }
    double sum = f16_fix_to_double(fsum);
    // index of the first candidate (< lim) whose running sum reaches `target`, or lim; *at = the running sum there
    auto first_reaching = [&](double target, int lim, F16Fix* at) -> int {
        int w = 0;
        while ((w + 1) * kF16Win < lim && f16_fix_to_double(ck[w + 1]) < target) ++w;
        *at = ck[w];
        return src.reach(at, w * kF16Win, (w + 1) * kF16Win < lim ? (w + 1) * kF16Win : lim, target);
    };
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
        F16Fix at{};
        const int i = first_reaching(f16_dmul(static_cast<double>(top_p), sum), keep, &at);
        if (i < keep) { keep = i + 1; sum = f16_fix_to_double(at); }
    }
    if (kept) { *kept = keep; return 0; }
    const double r = f16_dmul(u, sum);      // uniform_real_distribution<double>(0, sum)
    F16Fix at{};
    const int i = first_reaching(r, keep, &at);
    return i < keep ? i : 0;
}

// the plain scans over an array of probabilities (host reference, and the single-thread device path for top_k <= 256)
struct F16ArrayProbs {
    const double* p;
    F16Fix* ckp;                 // kF16Ck checkpoints (host: a vector; device single-thread path: shared memory, k <= 256 needs 1)
    F16_HD F16Fix* ck() { return ckp; }
    F16_HD double prob0() const { return p[0]; }
    F16_HD int count_ge(int n, double thr) const { int c = 0; while (c < n && p[c] >= thr) ++c; return c; }
    F16_HD F16Fix add(F16Fix sum, int lo, int hi) const {
        for (int i = lo; i < hi; ++i) f16_fix_add(sum, f16_fix_term(p[i]));
        return sum;
    }
    F16_HD int reach(F16Fix* acc, int lo, int hi, double target) const {
        F16Fix a = *acc;
        for (int i = lo; i < hi; ++i) {
            f16_fix_add(a, f16_fix_term(p[i]));
            if (f16_fix_to_double(a) >= target) { *acc = a; return i; }
        }
        *acc = a;
        return hi;
    }
};

// ---- std::mt19937_64 on a plain array: mt[312], *mti = next index (312 = regenerate) ----
inline constexpr int kF16MtN = 312;
F16_HD void f16_mt_seed(uint64_t* mt, uint64_t* mti, uint64_t seed) {
    mt[0] = seed;
    for (int i = 1; i < kF16MtN; ++i) mt[i] = 6364136223846793005ull * (mt[i - 1] ^ (mt[i - 1] >> 62)) + static_cast<uint64_t>(i);
    *mti = kF16MtN;
}
F16_HD uint64_t f16_mt_next(uint64_t* mt, uint64_t* mti) {
    if (*mti >= static_cast<uint64_t>(kF16MtN)) {
        for (int i = 0; i < kF16MtN; ++i) {
            const uint64_t x = (mt[i] & 0xFFFFFFFF80000000ull) | (mt[(i + 1) % kF16MtN] & 0x7FFFFFFFull);
            uint64_t xa = x >> 1;
            if (x & 1ull) xa ^= 0xB5026F5AA96619E9ull;
            mt[i] = mt[(i + 156) % kF16MtN] ^ xa;
        }
        *mti = 0;
    }
    uint64_t y = mt[(*mti)++];
    y ^= (y >> 29) & 0x5555555555555555ull;
    y ^= (y << 17) & 0x71D67FFFEDA60000ull;
    y ^= (y << 37) & 0xFFF7EEE000000000ull;
    y ^= y >> 43;
    return y;
}

// ---------------------------------------------------------------------------------------------------------------------
// device state block
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kAccMaxT = kMaxWindowRows;
inline constexpr int kAccMaxRows = kMaxTreeRows > kAccMaxT ? kMaxTreeRows : kAccMaxT;   // rows that draw a token in one window; kAccMaxT of them can be kept
using AccRows = std::conditional_t<(kAccMaxT > 32), uint64_t, uint32_t>;   // a set of rows: bit j = row j
inline constexpr int kAccMaxStop = 16;
inline constexpr int kAccSmallK = 256;       // top_k <= this: per-chunk selection + merge; larger / off: full radix sort (per row)
inline constexpr int kAccChunk = 4096;
inline constexpr int kAccChunks = (kVocabSize + kAccChunk - 1) / kAccChunk;

struct AcceptStateHdr {
    uint64_t mt[kF16MtN];
    uint64_t mti;
    uint64_t seq;                    // cycles completed; AcceptOut::seq of the last cycle
    int32_t remaining;               // tokens that may still be emitted (stop tokens are not counted)
    int32_t n_stop;
    int32_t stop[kAccMaxStop];
    int32_t ring_mask;               // mapped_out is a ring of ring_mask + 1 records
    int32_t pad;
    int32_t pick[kAccMaxRows];       // scratch: sampled token of row j
    int32_t think_closed;            // thinking_temperature: a committed token was the closing tag (the reply is in its answer phase)
    int32_t think_row[kAccMaxT];     // scratch: 1 = row j is sampled at the thinking temperature (written at the start of every select)
    uint64_t draws;                  // rows sampled so far (the RNG position): the counter of the XTC stream
    uint64_t hist_len;               // penalty window: tokens pushed to the history so far (its position counter)
};

size_t accept_state_bytes(const SamplingParams& sp);
// Setup (between requests, not in the hot path). All are ordered on stream `s`.
void accept_state_init(uint64_t* d_state, const SamplingParams& sp, cudaStream_t s);
// history = prompt tokens followed by already generated tokens (as TokenSampler::sample receives it). Counts the generated ones.
// `sp` (the request's parameters the state was sized with): when its penalty_last_n sets a window, the penalties count the last
// penalty_window() tokens of the history instead (prompt + generated alike): the window's counts and the ring of its tokens are set.
void accept_state_set_history(uint64_t* d_state, const int32_t* history, size_t n, size_t prompt_len, cudaStream_t s,
                              const SamplingParams* sp = nullptr);
// stop ids (<= kAccMaxStop), generation budget, length of the mapped AcceptOut ring (power of two).
void accept_state_set_limits(uint64_t* d_state, const int32_t* stop_ids, int n_stop, int max_new, int ring_len, cudaStream_t s);

// launch_accept_sample: declared in spec_runner.hpp.
//   logits [T][kVocabSize] (may be null for plain greedy: temp <= 0, no penalties), argmax [T] (lm_head, may be null:
//   then the logits are scanned), draft [T-1]. `sp` is read on the host at launch time (graph capture bakes it in).
//   Rows 0..n_keep-1 are committed; tokens[j] is the target's token of row j, next_anchor = tokens[n_keep-1].
//   The history counts and the RNG advance exactly as TokenSampler would for the n_keep emitted tokens.

// The accept in its two steps (launch_accept_sample is both, back to back):
//   select  samples every row's token into pick[row] (or takes the lm_head argmax when that is exact) without touching the RNG, the history or
//           the budget; returns the pointer of the picks;
//   commit  decides how many rows are kept and advances the RNG, the history flags and the budget, and publishes the record.
// A guarded accept (guarded_accept.hpp) stops between them.
// `redraw_rows` (bit j = row j): rows drawn again under a grammar's mask (their logits masked in place): their uniform is the redraw stream's
// value grammar_redraw_bits(seed, draws + row, redraw_attempt) (list_sampler.hpp) instead of the row's mt19937_64 value; the others are unchanged.
// `depth` (device, [T]; only where kMaxTreeRows > 0): row j draws with the random bits of the depth[j]-th next token instead of the j-th; null: a path.
const int32_t* launch_accept_select(const float* logits, const int32_t* argmax, const int32_t* draft, int T, const SamplingParams* sp, uint64_t* state,
                                    cudaStream_t s, AccRows redraw_rows = 0u, uint32_t redraw_attempt = 0u, const int32_t* depth = nullptr);
void launch_accept_commit(const int32_t* src, const int32_t* draft, int T, const SamplingParams* sp, uint64_t* state, AcceptOut* d_out,
                          AcceptOut* mapped_out, cudaStream_t s, const unsigned long long* d_miss_ctr = nullptr, const int32_t* d_dead_from = nullptr);
// The commit of a window whose T rows check a tree of drafts (only where kMaxTreeRows > 0): row r holds token[r] behind row parent[r] < r. From row 0 the reply goes on to the row
// that holds the token drawn, and so on, kAccMaxT rows at most; kept (device) = the number of rows it went through, then those rows. No penalties and no thinking temperature.
void launch_accept_commit_tree(const int32_t* pick, const int32_t* token, const int32_t* parent, int T, const SamplingParams* sp, uint64_t* state, AcceptOut* d_out, AcceptOut* mapped_out,
                               int32_t* kept, cudaStream_t s);

// What a commit would keep, published to the host before the commit runs: the picks of the window and the number of rows it would keep.
struct AcceptProposal {
    uint32_t seq;                     // the LAST store of the record
    int32_t T;
    int32_t n_cand;                   // rows the commit would keep (>= 1)
    int32_t pad;
    int32_t pick[kAccMaxT];
};
// Copies src[0..T) into the state's pick array (so a later commit always reads the picks, whatever produced them), runs the commit's decision
// without its effects, and publishes an AcceptProposal with sequence number `seq` to `mapped` (a mapped host record).
void launch_accept_propose(const int32_t* src, const int32_t* draft, int T, uint64_t* state, const int32_t* d_dead_from, AcceptProposal* mapped, uint32_t seq,
                           cudaStream_t s);
// logits_row[t] = a large negative value for every token t with allow[t] == 0 (device mask of kVocabSize bytes). The value is finite so no
// arithmetic step meets an infinity.
void launch_row_mask(float* logits_row, const uint8_t* d_allow, cudaStream_t s);
// The random bits by which the next n rows will choose their tokens (n <= kAccMaxT; device array), without taking them from the stream: for a drafter that draws with them (kRaceDraw).
void launch_accept_peek(const uint64_t* state, uint64_t* bits, int n, cudaStream_t s);
// Makes the driver load the module of the accept / sample kernels now (lazy module loading would do it at the first decode step; on a cold
// GPU code cache the driver recompiles the module there). No kernel is launched.
void warm_accept_sample_module();
inline constexpr float kMaskedLogit = -1.0e30f;

}  // namespace bfuzed
