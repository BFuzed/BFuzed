#pragma once
// The list-scoped sampler chain, shared by the host sampler (sampler.hpp) and the GPU accept kernels (runtime/accept_sample.*).
//
//     (penalties, top_k: before)  ->  top_a -> tfs -> typical -> top_p -> min_p -> temperature stage -> xtc -> pick
//
// koboldcpp's definitions. Every filter works on the
// top_k survivors only (at most kListMax entries, sorted by descending logit), which is why the request needs top_k in 1..kListMax.
// The arithmetic is IEEE double / float basic operations plus f16_exp / f16_log / f16_pow (f16_math.hpp), run by ONE thread: the host
// and the device compute the same bits, and one row's result depends only on its list, the request's parameters and its two uniform
// draws (the pick's and XTC's), never on how the rows were batched or drafted.
#include "f16_math.hpp"

namespace bfuzed {
inline constexpr int kListMax = 64;

struct ListChain {
    float top_a;              // 0: off; keeps p >= top_a * p_max^2
    float tfs;                // tail-free z in (0, 1); 0 or 1: off
    float typical;            // locally typical mass in (0, 1); 0 or 1: off
    float top_p;              // in (0, 1); 0 or 1: off (on the temperature-free softmax, before min_p)
    float min_p;              // 0: off; keeps p >= min_p * p_max
    float xtc_probability;    // 0: off
    float xtc_threshold;      // above 0.5: off
    float dynatemp_min;       // min == max: off
    float dynatemp_max;
    float dynatemp_exponent;
    float smoothing_factor;   // 0: off
    float smoothing_curve;
};

// The scratch of one evaluation of the chain (about 2.9 KB). The device keeps it in shared memory: a kernel's stack is reserved for every
// thread the card can hold, so 3 KB of locals in the one thread that runs the chain held about 0.5 GiB of VRAM from the first decode on.
struct ListWork {
    float x[kListMax];
    double e[kListMax];
    double d[kListMax];
    double score[kListMax];
    int idx[kListMax];
    bool kept[kListMax];
    int pos[kListMax];
    double w[kListMax];
};

namespace list_detail {
F16_HD double sum_to(const double* e, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s = f16_dadd(s, e[i]);
    return s;
}

// ln(sum) - (sum e_i (x_i - xr)) / sum: the entropy of the softmax whose unnormalised weights are e_i = exp(x_i - xr).
// (The filters below compare the unnormalised weights against thresholds scaled by the sum: one division per filter, not one per entry.)
F16_HD double entropy_of(const float* x, const double* e, int n, float xr) {
    const double s = sum_to(e, n);
    double t = 0.0;
    for (int i = 0; i < n; ++i) t = f16_dadd(t, f16_dmul(e[i], static_cast<double>(f16_fsub(x[i], xr))));
    return f16_dadd(f16_log(s), -f16_ddiv(t, s));
}

}  // namespace list_detail

// The survivors of the chain over the list logit[0..n) (descending, n in 1..kListMax). inv_t = 1 / temperature of the row (the row is
// not greedy). u_xtc in [0, 1) is the row's XTC draw. Writes the survivors' list positions to pos[0..m) (in list order) and their
// unnormalised weights to w[0..m) (exp of the transformed logits relative to their maximum, so the pick's sum is sum(w)); returns m >= 1.
// `ws` is the scratch (pos and w may be ws.pos and ws.w).
F16_HD int list_scoped_survivors(const float* logit, int n, const ListChain& c, float inv_t, double u_xtc, int* pos, double* w, ListWork& ws) {
    float* x = ws.x;
    double* e = ws.e;
    int keep = n;
    const float xr = logit[0];                     // e[i] = exp(x[i] - xr) for the filters; xr is the list's maximum
    for (int i = 0; i < n; ++i) {
        x[i] = logit[i];
        pos[i] = i;
        e[i] = f16_exp(static_cast<double>(f16_fsub(x[i], xr)));
    }

    if (c.top_a > 0.0f && keep > 1) {              // top_a: p >= top_a * p_max^2
        const double s = list_detail::sum_to(e, keep);
        const double thr = f16_ddiv(f16_dmul(f16_dmul(static_cast<double>(c.top_a), e[0]), e[0]), s);   // e_i / s < top_a * (e_0 / s)^2
        for (int i = 1; i < keep; ++i)
            if (e[i] < thr) { keep = i; break; }
    }

    if (c.tfs > 0.0f && c.tfs < 1.0f && keep > 2) {   // tail-free: cut where the normalised |second derivative| mass passes z
        const double s = list_detail::sum_to(e, keep);
        double* d = ws.d;
        double dsum = 0.0;
        for (int i = 0; i + 2 < keep; ++i) {          // |second difference| of the probabilities, scaled by the sum
            d[i] = f16_dabs(f16_dadd(f16_dadd(e[i], -e[i + 1]), -f16_dadd(e[i + 1], -e[i + 2])));
            dsum = f16_dadd(dsum, d[i]);
        }
        if (f16_ddiv(dsum, s) > 1e-6) {
            const double target = f16_dmul(static_cast<double>(c.tfs), dsum);   // cum / dsum > z
            double cum = 0.0;
            for (int i = 0; i + 2 < keep; ++i) {
                cum = f16_dadd(cum, d[i]);
                if (cum > target && i >= 1) { keep = i; break; }
            }
        }
    }

    if (c.typical > 0.0f && c.typical < 1.0f && keep > 1) {   // locally typical: the entries whose surprisal is nearest the entropy
        const double s = list_detail::sum_to(e, keep);
        const double h = list_detail::entropy_of(x, e, keep, xr);
        const double base = f16_dadd(f16_log(s), -h);          // |-ln p_i - h| = |base - (x_i - xr)|
        double* score = ws.score;
        int* idx = ws.idx;
        for (int i = 0; i < keep; ++i) {
            score[i] = f16_dabs(f16_dadd(base, -static_cast<double>(f16_fsub(x[i], xr))));
            idx[i] = i;
        }
        for (int i = 1; i < keep; ++i) {                        // stable insertion sort by score, ascending
            const double sc = score[i];
            const int d = idx[i];
            int j = i - 1;
            while (j >= 0 && score[j] > sc) { score[j + 1] = score[j]; idx[j + 1] = idx[j]; --j; }
            score[j + 1] = sc;
            idx[j + 1] = d;
        }
        const double target = f16_dmul(static_cast<double>(c.typical), s);
        double cum = 0.0;
        int last = keep;
        for (int i = 0; i < keep; ++i) {
            cum = f16_dadd(cum, e[idx[i]]);
            if (cum > target) { last = i + 1; break; }
        }
        bool* kept = ws.kept;
        for (int i = 0; i < kListMax; ++i) kept[i] = false;
        for (int i = 0; i < last; ++i) kept[idx[i]] = true;
        int m = 0;                                              // the kept entries, in list order, to the front
        for (int i = 0; i < keep; ++i)
            if (kept[i]) { x[m] = x[i]; e[m] = e[i]; pos[m] = pos[i]; ++m; }
        keep = m;
    }

    if (c.top_p > 0.0f && c.top_p < 1.0f) {                    // nucleus on the temperature-free softmax
        const double s = list_detail::sum_to(e, keep);
        const double target = f16_dmul(static_cast<double>(c.top_p), s);
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum = f16_dadd(cum, e[i]);
            if (cum >= target) { keep = i + 1; break; }
        }
    }

    if (c.min_p > 0.0f) {                                      // p >= min_p * p_max (the list's first entry is its maximum)
        const double thr = f16_dmul(static_cast<double>(c.min_p), e[0]);
        int m = 0;
        while (m < keep && e[m] >= thr) ++m;
        keep = m > 0 ? m : 1;
    }

    if (keep > 1) {                                            // the temperature stage: temperature or dynamic temperature, then smoothing
        float scale = inv_t;
        if (c.dynatemp_min != c.dynatemp_max) {
            const double h = list_detail::entropy_of(x, e, keep, xr);
            const double normalized = f16_ddiv(h, f16_log(static_cast<double>(keep)));
            const double dyn = f16_dadd(static_cast<double>(c.dynatemp_min),
                                        f16_dmul(f16_dadd(static_cast<double>(c.dynatemp_max), -static_cast<double>(c.dynatemp_min)),
                                                 f16_pow(normalized, static_cast<double>(c.dynatemp_exponent))));
            const float t = static_cast<float>(dyn);
            scale = f16_fdiv(1.0f, t > 1e-6f ? t : 1e-6f);
        }
        if (scale != 1.0f)
            for (int i = 0; i < keep; ++i) x[i] = f16_fmul(x[i], scale);
        if (c.smoothing_factor > 0.0f) {
            const float h = x[0];
            const float kq = f16_fmul(f16_fsub(3.0f, c.smoothing_curve), 0.5f);
            const float sq = f16_fmul(f16_fsub(c.smoothing_curve, 1.0f), 0.5f);
            for (int i = 0; i < keep; ++i) {
                const float d = f16_fsub(x[i], h);
                const float t1 = f16_fmul(f16_fmul(f16_fmul(kq, c.smoothing_factor), d), d);
                const float t2 = f16_fmul(f16_fmul(f16_fmul(f16_fmul(sq, c.smoothing_factor), d), d), d);
                x[i] = f16_fadd(f16_fadd(f16_fsub(0.0f, t1), t2), h);
            }
        }
    }

    float mx = x[0];                                           // the weights the rest of the chain reads
    for (int i = 1; i < keep; ++i) mx = x[i] > mx ? x[i] : mx;
    for (int i = 0; i < keep; ++i) e[i] = f16_exp(static_cast<double>(f16_fsub(x[i], mx)));

    if (c.xtc_probability > 0.0f && c.xtc_threshold <= 0.5f && keep >= 2 && u_xtc <= static_cast<double>(c.xtc_probability)) {
        const double thr = f16_dmul(static_cast<double>(c.xtc_threshold), list_detail::sum_to(e, keep));   // p >= threshold
        int last = 0;                                          // XTC: drop the entries at or above it except the least likely of them
        for (int i = 0; i < keep; ++i) {
            if (e[i] >= thr) last = i; else break;
        }
        if (last > 0) {
            for (int i = 0; i + last < keep; ++i) { e[i] = e[i + last]; pos[i] = pos[i + last]; }
            keep -= last;
        }
    }

    for (int i = 0; i < keep; ++i) w[i] = e[i];
    return keep;
}

// The index among m weights of the draw u in [0, 1): the first entry whose running sum passes u * sum.
F16_HD int list_pick_weighted(const double* w, int m, double u) {
    const double r = f16_dmul(u, list_detail::sum_to(w, m));
    double cum = 0.0;
    for (int i = 0; i < m; ++i) {
        cum = f16_dadd(cum, w[i]);
        if (r < cum) return i;
    }
    return m - 1;
}

// The list position of the row's token: the survivors' weights drawn with u_pick in [0, 1).
F16_HD int list_scoped_pick(const float* logit, int n, const ListChain& c, float inv_t, double u_pick, double u_xtc, ListWork& ws) {
    const int m = list_scoped_survivors(logit, n, c, inv_t, u_xtc, ws.pos, ws.w, ws);
    return ws.pos[list_pick_weighted(ws.w, m, u_pick)];
}

// The host's forms, with the scratch on the host stack.
inline int list_scoped_survivors(const float* logit, int n, const ListChain& c, float inv_t, double u_xtc, int* pos, double* w) {
    ListWork ws;
    return list_scoped_survivors(logit, n, c, inv_t, u_xtc, pos, w, ws);
}
inline int list_scoped_pick(const float* logit, int n, const ListChain& c, float inv_t, double u_pick, double u_xtc) {
    ListWork ws;
    return list_scoped_pick(logit, n, c, inv_t, u_pick, u_xtc, ws);
}

// The XTC draw of the row that is the `index`-th sampled row of the request: a counter-based stream (splitmix64 of the seed and the
// row's absolute position), independent of the pick's mt19937_64 stream, so toggling XTC never shifts the picks.
F16_HD uint64_t f16_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
F16_HD double xtc_uniform(uint64_t seed, uint64_t index) {
    const uint64_t x = f16_splitmix64(f16_splitmix64(seed ^ 0x585443u) + index);   // tag "XTC"
    return f16_dmul(static_cast<double>(x >> 11), 1.1102230246251565404e-16);       // 2^-53
}

// The draw of a row that a grammar refused and that is drawn again under the grammar's mask (runtime/guarded_accept.hpp): the
// `index`-th sampled row of the request, its `attempt`-th masked draw. A counter-based stream like the XTC one and independent of the
// row's own mt19937_64 value: drawn with the refused pick's number, the masked draw would favour the allowed tokens that follow the
// refused one in the candidate order, and drawn with the next number of the main stream it would shift every later row. With an
// independent number the token is p(a) / (mass of the allowed tokens) for a sampler without truncation, and a plain and a drafted run
// redraw the row with the same number (the row's index is its position in the reply).
F16_HD uint64_t grammar_redraw_bits(uint64_t seed, uint64_t index, uint32_t attempt) {
    return f16_splitmix64(f16_splitmix64(f16_splitmix64(seed ^ 0x47524Du) + index) + attempt);   // tag "GRM"
}

}  // namespace bfuzed
