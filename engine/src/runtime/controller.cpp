// Window-size controller. See controller.hpp.
#include "controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bfuzed {
namespace {
constexpr float kBinEdge[kCtlBins - 1] = {0.15f, 0.30f, 0.45f, 0.60f, 0.72f, 0.84f, 0.93f};
constexpr double kBinPrior[kCtlBins] = {0.08, 0.22, 0.37, 0.52, 0.66, 0.78, 0.88, 0.96};   // calibrated-drafter prior
constexpr double kKeepCell = 0.97;        // forgetting per (position, bin) sample
constexpr double kKeepPool = 0.995;       // forgetting per pooled bin sample
constexpr double kPoolWeight = 4.0;       // pseudo-samples of the pooled estimate behind each cell
constexpr double kAgeDecay = 0.90;        // weight of a recent draft per draft of age
constexpr double kSwitchGain = 1.02;      // hysteresis
constexpr int kProbeMin = 16, kProbeMax = 96;
constexpr double kSpike = 1.7;            // a sample above this multiple of the median is an OS hiccup, not a cost
constexpr double kCostMemory = 48.0;      // cycles after which a cost sample counts 1/e
constexpr double kSlopePrior = 2.0;       // prior weight on the 2-param affine slope
constexpr double kOffsetPrior = 0.3;      // prior weight on the 2-param affine intercept (matches V4; keeps T>=3 accurately offset from T=2 probes)
constexpr double kSizeShrink = 3.0;       // shrinkage of per-size residuals onto the affine line (PAV enforces monotonicity; keeps T=7..8 graph step)
constexpr double kTrimEmaKeep = 0.97;     // forgetting of the trim() throughput EMA (~33-cycle memory)
constexpr double kTrimMargin = 0.0;       // no asymmetric bias against larger T in trim() (PAV + kSizeShrink=6 + kTrimEmaKeep=0.97 stabilize T)
constexpr double kMissFade = 0.95;        // per observed cycle that does not renew the row estimate: it fades to 0 (no lock-out of drafting)
constexpr double kGuardKeepFast = 0.85, kGuardKeepSlow = 0.96;   // guard: forgetting per drafted cycle
constexpr int kGuardMinFast = 6, kGuardMinSlow = 24;             // drafted cycles before either check may trip
constexpr double kGuardFast = 0.60, kGuardSlow = 0.91, kGuardReal = 0.80;   // guard thresholds (expected fast/slow, plus realized-tokens safety net)
constexpr double kMissKeep = 0.8;         // forgetting of per-row miss EWMA (updated every drafted cycle)
constexpr double kMissKeepPlain = 0.5;    // faster forgetting of plain miss EWMA (T=1 probes are sparse; forgets cold-start spike fast)
constexpr uint64_t kInFlightWindow = 6;   // a drafted choice older than this many choices has been observed (queue depth <= 4)
// Quick probing: a controller that settled on plain before it is calibrated rests on one or two cost samples of a cache that is still filling, so it
// drafts a probe soon instead of after the usual 16+ cycles. The first gap is the in-flight window (the verdict of a probe is in before the next is
// chosen), it grows by half per probe, and the probing ends after this many probes in a row that lost to plain.
constexpr int kQuickGapMin = static_cast<int>(kInFlightWindow);
constexpr int kQuickLostMax = 2;

// Weighted Pool-Adjacent-Violators projection onto { v[i] >= v[i-1] + min_step } (n <= kCtlMaxT).
void pav_monotone(double* vals, const double* weights, int n, double min_step) {
    struct Block { int start, end; double w, wy; };
    Block blk[kCtlMaxT];
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        const double y = vals[i] - min_step * i;
        blk[nb++] = {i, i, weights[i], weights[i] * y};
        while (nb >= 2 && (blk[nb - 2].wy / blk[nb - 2].w) > (blk[nb - 1].wy / blk[nb - 1].w)) {
            blk[nb - 2].end = blk[nb - 1].end;
            blk[nb - 2].w += blk[nb - 1].w;
            blk[nb - 2].wy += blk[nb - 1].wy;
            --nb;
        }
    }
    for (int b = 0; b < nb; ++b) {
        const double m = blk[b].wy / blk[b].w;
        for (int i = blk[b].start; i <= blk[b].end; ++i) vals[i] = m + min_step * i;
    }
}

}  // namespace

SpecController::SpecController(const ControllerConfig& cfg) : cfg_(cfg) {
    cfg_.t_max = std::clamp(cfg_.t_max, 1, kCtlMaxT);
    cfg_.fixed_t = std::clamp(cfg_.fixed_t, 0, kCtlMaxT);
    cur_ = cfg_.fixed_t > 0 ? std::min(cfg_.fixed_t, cfg_.t_max) : cfg_.t_max;
    next_probe_ = kProbeMin;
    probe_gap_ = kProbeMin;
    quick_gap_ = kQuickGapMin;
    std::fill(miss_scale_, miss_scale_ + kCtlMaxT + 1, 1.0);
}

void SpecController::new_sequence() {
    hist_n_ = 0;
    hist_head_ = 0;
    probe_gap_ = kProbeMin;
    quick_gap_ = kQuickGapMin;   // another prompt may suit the drafter better: the quick probing starts again
    quick_lost_ = 0;
    quick_idx_ = 0;
    // in plain mode only a draft can show that the new prompt is different: look early
    next_probe_ = cycle_ + (cur_ == 1 ? 2 : kProbeMin);
    observed_ = cycle_;
}

int SpecController::bin_of(float conf) {
    int c = 0;
    while (c < kCtlBins - 1 && conf >= kBinEdge[c]) ++c;
    return c;
}

double SpecController::p_acc(int j, int bin) const {
    const double pooled = (S_[bin] + 2.0 * kBinPrior[bin]) / (N_[bin] + 2.0);
    return (s_[j][bin] + kPoolWeight * pooled) / (n_[j][bin] + kPoolWeight);
}

double SpecController::p_pos(int j) const {
    double prev = 0.6;
    for (int i = 1; i <= j; ++i) {
        double s = 0, n = 0;
        for (int c = 0; c < kCtlBins; ++c) { s += s_[i][c]; n += n_[i][c]; }
        prev = (s + prev) / (n + 1.0);          // never attempted: the position before it
    }
    return prev;
}

double SpecController::expected_tokens(int T) const {
    if (T <= 1) return 1.0;
    double pp[kCtlMaxT] = {};
    for (int j = 1; j < T; ++j) pp[j] = p_pos(j);
    if (hist_n_ == 0) {
        double e = 1.0, pr = 1.0;
        for (int j = 1; j < T; ++j) { pr *= pp[j]; e += pr; }
        return e;
    }
    // average over recent drafts: the product is taken per draft, so the correlation of confidences inside a draft is kept
    double wsum = 0.0, esum = 0.0, w = 1.0;
    for (int age = 0; age < hist_n_; ++age, w *= kAgeDecay) {
        const int i = (hist_head_ - 1 - age + 2 * kCtlHistory) % kCtlHistory;
        double e = 1.0, pr = 1.0;
        for (int j = 1; j < T; ++j) {
            pr *= (j <= hist_len_[i]) ? p_acc(j, hist_[i][j - 1]) : pp[j];
            e += pr;
        }
        esum += w * e;
        wsum += w;
    }
    return esum / wsum;
}

double SpecController::expected_tokens_conf(int T, const float* conf, int n_conf) const {
    if (T <= 1) return 1.0;
    double e = 1.0, pr = 1.0;
    for (int j = 1; j < T; ++j) {
        pr *= (conf && j <= n_conf) ? p_acc(j, bin_of(conf[j - 1])) : p_pos(j);
        e += pr;
    }
    return e;
}

double SpecController::fresh_mean(int T, double& weight) const {
    const int n = std::min(m_[T], kCtlTimes);
    weight = 0.0;
    if (n == 0) return 0.0;
    double v[kCtlTimes];
    std::copy(times_[T], times_[T] + n, v);
    if (n < 4) {   // too few samples for a median: noise only adds time, so the fastest one is the cost
        // It is weighed by its own age like every other sample: a size that was measured once or twice during a bad phase must fade back to the
        // prior (base_cost_all), or a cost that went away would be remembered for ever.
        const double* fastest = std::min_element(v, v + n);
        weight = std::exp(-static_cast<double>(cycle_ - stamp_[T][fastest - v]) / kCostMemory);
        return *fastest;
    }
    std::nth_element(v, v + (n - 1) / 2, v + n);                  // lower median: noise only adds time
    const double spike = kSpike * v[(n - 1) / 2];
    double sum = 0.0, plain_sum = 0.0;
    int used = 0;
    for (int i = 0; i < n; ++i) {
        if (times_[T][i] > spike) continue;
        const double w = std::exp(-static_cast<double>(cycle_ - stamp_[T][i]) / kCostMemory);
        sum += w * times_[T][i];
        weight += w;
        plain_sum += times_[T][i];
        ++used;
    }
    return weight > 1e-6 ? sum / weight : plain_sum / used;
}

// Drafted cycles are priced RELATIVE to a plain step (samples are stored as multiples of the plain step at the time they were
// taken): what slows everything - a cold expert cache, clocks, a long context - moves with the plain step and is not charged to
// a window size. The multiple = prior curve (draft + plain step + rows) + a measured correction: a common offset and slope over
// the sizes, then each size's own deviation, all weighted by FRESH evidence. Evidence that is not renewed fades back to the
// prior, so no estimate can lock the controller out of drafting.
void SpecController::base_cost_all(double out[kCtlMaxT + 1]) const {
    double w1 = 0.0;
    const double measured = fresh_mean(1, w1);
    const double plain = m_[1] > 0 ? measured : cfg_.prior_plain_ms;
    out[0] = 0.0;
    out[1] = plain;
    const double row_prior = (cfg_.prior_row_ms + cfg_.prior_draft_row_ms) / cfg_.prior_plain_ms;
    auto prior = [&](int b) { return 1.0 + cfg_.prior_draft_ms / cfg_.prior_plain_ms + row_prior * (b - 1); };
    double dev[kCtlMaxT + 1] = {}, w[kCtlMaxT + 1] = {};
    double sw = 0, sx = 0, sd = 0;
    for (int b = 2; b <= kCtlMaxT; ++b) {
        if (m_[b] == 0) continue;
        dev[b] = fresh_mean(b, w[b]) - prior(b);
        w[b] = std::min(w[b], 8.0);
        sw += w[b]; sx += w[b] * b; sd += w[b] * dev[b];
    }
    const double mx = sw > 0 ? sx / sw : 0.5 * (2 + kCtlMaxT);
    const double offset = sd / (sw + kOffsetPrior);
    double cov = 0, var = 0;
    for (int b = 2; b <= kCtlMaxT; ++b) {
        cov += w[b] * (b - mx) * (dev[b] - offset);
        var += w[b] * (b - mx) * (b - mx);
    }
    const double slope = cov / (var + kSlopePrior);
    double raw[kCtlMaxT - 1] = {}, wts[kCtlMaxT - 1] = {};
    for (int b = 2; b <= kCtlMaxT; ++b) {
        double est = prior(b) + offset + std::max(slope, -0.8 * row_prior) * (b - mx);
        if (m_[b] > 0) est += (prior(b) + dev[b] - est) * w[b] / (w[b] + kSizeShrink);
        raw[b - 2] = std::max(est, 1.0);
        wts[b - 2] = w[b] + 1.0;
    }
    // Enforce strict monotonicity across window sizes so a noisy/early measurement can never invert cost(T) and starve smaller T.
    pav_monotone(raw, wts, kCtlMaxT - 1, 0.25 * row_prior);
    for (int b = 2; b <= kCtlMaxT; ++b) out[b] = plain * std::max(raw[b - 2], 1.0);
}

double SpecController::base_cost(int T) const {
    double out[kCtlMaxT + 1];
    base_cost_all(out);
    return out[std::clamp(T, 1, kCtlMaxT)];
}

double SpecController::planner_miss_us() const {
    if (m_[1] == 0) return miss_cost_us();
    return miss_cost_us() * cfg_.planner_token_ms / std::max(cost_ms(1), 1e-3);
}

double SpecController::planner_file_us() const {
    if (m_[1] == 0) return file_cost_us();
    return file_cost_us() * cfg_.planner_token_ms / std::max(cost_ms(1), 1e-3);
}

int SpecController::t_cap() const { return cfg_.fixed_t > 0 || calibrated() ? cfg_.t_max : std::min(cfg_.t_max, std::max(1, cfg_.cold_t)); }

// base_cost holds the cycle times net of ALL misses they carried; both plain misses and per-T extra window-row misses are added back.
void SpecController::cost_ms_all(double out[kCtlMaxT + 1]) const {
    base_cost_all(out);
    const double m1_term = miss1_known_ ? cfg_.miss_ms * miss1_ : 0.0;
    out[1] += m1_term;
    double prev_mr = 0.0;
    for (int b = 2; b <= kCtlMaxT; ++b) {
        double mr = miss_row_known_ ? cfg_.miss_ms * miss_row_ * miss_scale_[b] * (b - 1) : 0.0;
        if (mr < prev_mr) mr = prev_mr;
        prev_mr = mr;
        out[b] += m1_term + mr;
    }
}

double SpecController::cost_ms(int T) const {
    double out[kCtlMaxT + 1];
    cost_ms_all(out);
    return out[std::clamp(T, 1, kCtlMaxT)];
}

int SpecController::choose() {
    ++cycle_;
    probing_ = false;
    if (cfg_.fixed_t > 0) return std::min(cfg_.fixed_t, cfg_.t_max);
    if (cfg_.t_max <= 1) return 1;

    // Warm-up: stay on plain T = 1 until at least one back-to-back plain step has been recorded (m_[1] >= 1; capped at 3 cycles:
    // at queue_depth=2, cy1 is unmeasured, cy2 sets seen_[1]=1, cy3 sets m_[1]=1 while cy4 (first T=2, seen_[2]=0) is in flight,
    // so m_[1] >= 1 is guaranteed before cy5 records the first drafted ratio and before steady-state choose()/trim() begins).
    if (m_[1] < 1 && warm_plain_ < 3) {
        ++warm_plain_;
        last_used_[1] = cycle_;
        probing_ = true;
        return 1;
    }
    // Two T = 2 warm-up cycles (first is setup, second records m_[2] = 1). If that single sample spiked and makes T = 2 look
    // worse than plain, take one extra T = 2 cycle so lower-median spike rejection can separate a cold-miss outlier from true cost.
    if (warm_t2_ < 2 || (warm_t2_ < 3 && m_[2] < 2 && rate(2) <= rate(1))) {
        ++warm_t2_;
        last_used_[2] = cycle_;
        probing_ = true;
        return 2;
    }

    if (hold_ > 0) {   // guard: drafting lost to plain, stay plain for a while
        --hold_;
        ++held_cycles_;
        last_used_[1] = cycle_;
        return 1;
    }

    int cap = t_cap();
    int best = 1;
    for (int b = 2; b <= cap; ++b)
        if (rate(b) > rate(best)) best = b;
    if (!warm_ || (best != cur_ && rate(best) > rate(std::min(cur_, cfg_.t_max)) * kSwitchGain)) {
        cur_ = best;
        probe_gap_ = kProbeMin;
        quick_gap_ = kQuickGapMin;
        warm_ = true;
    }

    // Until calibrated a settle on plain rests on one or two cost samples of a cache that is still filling: look again soon (a quick drafted
    // probe) instead of after the usual 16+ cycles. Its gap grows with every probe and it ends after kQuickLostMax probes in a row that lost to
    // plain: a drafter that does not pay is not probed every few cycles for as long as its positions take to calibrate (a probe tests one
    // position while the window stays at two rows).
    const bool quick = cur_ == 1 && !calibrated() && quick_lost_ < kQuickLostMax;
    if (quick) next_probe_ = std::min(next_probe_, cycle_ + static_cast<uint64_t>(quick_gap_));
    if (cycle_ >= next_probe_) {   // keep the neighbouring sizes and the plain / drafted alternative measured
        int cand[3];
        // in plain mode a draft is the only way to see a regime change; the cheapest one is enough (DFlash2 reports all seven
        // confidences from it, and from there the neighbours are probed upwards)
        if (cur_ == 1) { cand[0] = cand[1] = cand[2] = 2; }
        else { cand[0] = cur_ - 1; cand[1] = cur_ + 1; cand[2] = 1; }
        int pick = 0;
        for (int i = 0; i < 3; ++i) {
            const int b = cand[(i + probe_turn_) % 3];
            if (b < 1 || b > cap || b == cur_) continue;
            if (!pick || last_used_[b] < last_used_[pick]) pick = b;
        }
        ++probe_turn_;
        if (quick) {
            next_probe_ = cycle_ + static_cast<uint64_t>(quick_gap_);
            quick_gap_ = std::min(kProbeMax, quick_gap_ + quick_gap_ / 2);
            if (pick > 1) quick_idx_ = cycle_;
        } else {
            next_probe_ = cycle_ + static_cast<uint64_t>(probe_gap_);
            probe_gap_ = std::min(kProbeMax, probe_gap_ + probe_gap_ / 2);
        }
        if (pick) {
            last_used_[pick] = cycle_;
            probing_ = true;
            ++probe_cycles_;
            return pick;
        }
    }
    last_used_[cur_] = cycle_;
    return cur_;
}

void SpecController::window_ms_all(double out[kCtlMaxT + 1]) const {
    cost_ms_all(out);
    for (int t = 2; t <= kCtlMaxT; ++t) out[t] = std::max(out[1], out[t] - cfg_.prior_draft_ms - cfg_.prior_draft_row_ms * (t - 1));
}

int SpecController::trim(const float* conf, int n_conf, int max_T) const {
    int top = std::clamp(max_T, 1, cfg_.cold_trim ? t_cap() : cfg_.t_max);
    if (cfg_.fixed_t > 0) return std::min(cfg_.fixed_t, top);
    double c[kCtlMaxT + 1];
    cost_ms_all(c);
    const double c1 = c[1];
    const double ema_rate = ms_ema_ > 0.0 ? tok_ema_ / ms_ema_ : 1.0 / c1;
    const double rate = std::max(ema_rate, 1.0 / c1);
    // the draft is already paid for: compare the windows alone
    int best = 1;
    double best_v = 1.0 - rate * c1;
    double e = 1.0, pr = 1.0;
    for (int T = 2; T <= top; ++T) {
        const int j = T - 1;
        pr *= (j <= n_conf) ? p_acc(j, bin_of(conf[j - 1])) : p_pos(j);
        e += pr;
        const double window = std::max(c1, c[T] - cfg_.prior_draft_ms - cfg_.prior_draft_row_ms * j);
        const double v = e - rate * window;
        if (v > best_v + kTrimMargin) { best_v = v; best = T; }
    }
    return best;
}

void SpecController::draft_chances(const float* conf, int n_conf, int max_j, double* out) const {
    double pr = 1.0;
    for (int j = 1; j <= max_j && j < kCtlMaxT; ++j) {
        pr *= (conf && j <= n_conf) ? p_acc(j, bin_of(conf[j - 1])) : p_pos(j);
        out[j - 1] = pr;
    }
}

void SpecController::observe(const CycleObs& o) {
    const int T = std::clamp(o.T, 1, kCtlMaxT);
    ++observed_;
    const bool first_of_size = !o.drafted_plain && seen_[T] == 0;
    const double exp_tok = T <= 1 ? 1.0 : (o.lookup && o.expect >= 0.0) ? o.expect
                         : (o.conf && o.n_conf > 0 ? expected_tokens_conf(T, o.conf, o.n_conf) : expected_tokens(T));   // before this cycle teaches the model
    if (o.ms >= 0.0) {
        tok_ema_ = kTrimEmaKeep * tok_ema_ + o.n_keep;
        ms_ema_ = kTrimEmaKeep * ms_ema_ + o.ms;
    }
    if (o.ms >= 0.0 && !o.drafted_plain) {
        if (seen_[T] > 0) {
            // a chain drafter that drafted more than the window used: those steps are not part of this size's cost
            double ms = std::max(0.5 * o.ms, o.ms - cfg_.prior_draft_row_ms * o.unused_drafts);
            if (o.delta_misses >= 0)                                 // net of ALL misses this cycle carried (cost_ms adds both miss1 and miss_row back)
                ms = std::max(0.30 * o.ms, ms - cfg_.miss_ms * static_cast<double>(o.delta_misses));
            if (T == 1) {
                times_[1][m_[1] % kCtlTimes] = ms;
                stamp_[1][m_[1] % kCtlTimes] = cycle_;
                ++m_[1];
            } else if (m_[1] > 0) {
                // Only record relative ratios once a real plain step has been measured (the priors would inflate them).
                // A drafted window runs T >= 2 rows + draft, so its miss-free multiple cannot be below 1.0 (protects against the spikes of cold plain steps).
                times_[T][m_[T] % kCtlTimes] = std::max(1.0, ms / base_cost(1));
                stamp_[T][m_[T] % kCtlTimes] = cycle_;
                ++m_[T];
            }
        }
        ++seen_[T];
    }
    if (quick_idx_ != 0 && observed_ >= quick_idx_) {
        // The result of a quick probe: it lost when its drafted cycle committed fewer tokens per ms than a plain step does (the first cycle of
        // a size pays the one-time setup and says nothing), and a probe that did not lose ends the run of losses.
        quick_idx_ = 0;
        if (T >= 2 && !o.drafted_plain && !first_of_size && o.ms > 0.0 && m_[1] > 0) {
            if (static_cast<double>(o.n_keep) * cost_ms(1) < o.ms) ++quick_lost_;
            else quick_lost_ = 0;
        }
    }
    // Update miss EWMAs before guard_check() so cost_ms(1) reflects the current plain miss rate.
    // Note: drafted_plain runs T = 1 target verify (DFlash2 never touches MoE experts), so its delta_misses is an exact miss1 observation.
    // Skip seeding miss1_ from the very first plain observation (seen_[1] == 1 just incremented from 0) so post-prefill cold-KV misses don't stick.
    if (T == 1 || o.drafted_plain || o.delta_misses < 0) miss_row_ *= kMissFade;
    if (o.delta_misses >= 0) {
        const double dm = static_cast<double>(o.delta_misses);
        if (T == 1) {
            if (o.drafted_plain || seen_[1] > 1) {
                miss1_ = miss1_known_ ? kMissKeepPlain * miss1_ + (1.0 - kMissKeepPlain) * dm : dm;
                miss1_known_ = true;
            }
        } else if (!o.drafted_plain && miss1_known_) {
            if (dm < miss1_) miss1_ = 0.9 * miss1_ + 0.1 * dm;       // a multi-row window cannot sustain fewer misses than a plain step; sheds cold-start bias
            const double per_row = std::max(0.0, dm - miss1_) / static_cast<double>(T - 1);
            miss_row_ = miss_row_known_ ? kMissKeep * miss_row_ + (1.0 - kMissKeep) * per_row : per_row;
            miss_row_known_ = true;
            if (miss_row_ >= 1.0) {
                const double ratio = std::clamp((per_row + 1.0) / (miss_row_ + 1.0), 0.5, 3.0);
                miss_scale_[T] = 0.8 * miss_scale_[T] + 0.2 * ratio;
            }
        }
    }
    // guard: REALIZED cycle times of ALL drafted cycles (including drafted_plain, which paid for the draft!).
    // Expected tokens (low variance) feed gf_tok_/gs_tok_; realized committed tokens o.n_keep also feed gs_real_tok_ (checked at wider
    // margin kGuardReal) so an overconfident drafter (few drafts accepted, as in a very long context) cannot hide behind optimistic priors.
    if (cfg_.guard && cfg_.fixed_t == 0 && o.ms > 0.0 && (o.drafted_plain || (T > 1 && seen_[T] > 1))) {
        const double e = o.drafted_plain ? 1.0 : exp_tok;
        const double real_tok = o.drafted_plain ? 1.0 : static_cast<double>(std::max(1, o.n_keep));
        gf_tok_ = kGuardKeepFast * gf_tok_ + e;
        gf_ms_ = kGuardKeepFast * gf_ms_ + o.ms;
        gs_tok_ = kGuardKeepSlow * gs_tok_ + e;
        gs_real_tok_ = kGuardKeepSlow * gs_real_tok_ + real_tok;
        gs_ms_ = kGuardKeepSlow * gs_ms_ + o.ms;
        ++g_n_;
        if (guard_check()) {
            ++guard_trips_;
            hold_ = hold_gap_;
            hold_gap_ = std::min(kCtlGuardHoldMax, 2 * hold_gap_);
            g_n_ = 0;
            gf_tok_ = gf_ms_ = gs_tok_ = gs_real_tok_ = gs_ms_ = 0.0;
        }
    }
    const int n_conf = o.conf && !o.lookup ? std::min(o.n_conf, kCtlMaxT - 1) : 0;
    for (int j = 1; j <= T - 1 && !o.lookup; ++j) {   // a lookup window's drafts are not the drafter's: they say nothing of its acceptance
        if (j > o.n_keep) break;                     // an earlier position failed: j was never tested
        if (o.cut && j == o.n_keep) break;           // generation stopped at row j - 1: position j was never offered
        // Cold start: a row the planner dropped while the expert cache is still filling says nothing about the drafter; the dropped row is
        // not counted until the controller is calibrated (otherwise one early cut decides plain-or-drafted for the first dozens of cycles).
        if (o.truncated && j == o.n_keep && !calibrated()) break;
        // A row the planner dropped (o.truncated) is NOT skipped: its draft still matched, so position j would have been committed, but it
        // was not. The statistics estimate the probability that a row is COMMITTED under the planner's current behaviour, which is what
        // expected_tokens() and the guard price: with a cold expert cache the planner cuts almost every window to one row, and a model that
        // ignored the cuts expected 3-5 tokens from windows that commit 1. The cell forgets like any other,
        // so a cache that warms up shows again in the probes.
        ++n_tests_;
        const double x = (o.n_keep > j) ? 1.0 : 0.0;
        const int c = (j <= n_conf) ? bin_of(o.conf[j - 1]) : kCtlBins / 2;
        s_[j][c] = s_[j][c] * kKeepCell + x;
        n_[j][c] = n_[j][c] * kKeepCell + 1.0;
        S_[c] = S_[c] * kKeepPool + x;
        N_[c] = N_[c] * kKeepPool + 1.0;
    }
    if (n_conf > 0) {
        for (int j = 0; j < n_conf; ++j) hist_[hist_head_][j] = static_cast<uint8_t>(bin_of(o.conf[j]));
        hist_len_[hist_head_] = n_conf;
        hist_head_ = (hist_head_ + 1) % kCtlHistory;
        hist_n_ = std::min(hist_n_ + 1, kCtlHistory);
    }
    if (price_listener_) price_listener_(planner_miss_us(), planner_file_us());
}

// plain = the measured plain step (cost_ms(1): miss-adjusted to current plain miss rate). A passing slow check (>= kGuardMinSlow cycles) resets the hold.
bool SpecController::guard_check() {
    if (m_[1] == 0) return false;                                   // no plain step measured yet: nothing to compare with
    const double plain_rate = 1.0 / cost_ms(1);
    if (g_n_ >= kGuardMinFast && gf_ms_ > 0.0 && gf_tok_ / gf_ms_ < kGuardFast * plain_rate) return true;
    if (g_n_ >= kGuardMinSlow && gs_ms_ > 0.0) {
        if (gs_tok_ / gs_ms_ < kGuardSlow * plain_rate) return true;
        if (gs_real_tok_ / gs_ms_ < kGuardReal * plain_rate) return true;
        hold_gap_ = kCtlGuardHoldMin;                               // drafting pays: the next failure starts from the short hold
    }
    return false;
}

std::string SpecController::describe() const {
    char buf[768];
    int o = std::snprintf(buf, sizeof(buf), "T=%d cap=%d misses plain %.1f row %.1f | ms(samples) E tok/s:", cur_, t_cap(), miss1_, miss_row_);
    for (int b = 1; b <= cfg_.t_max && o < static_cast<int>(sizeof(buf)) - 48; ++b)
        o += std::snprintf(buf + o, sizeof(buf) - o, " %d:%.2f(%d) %.2f %.0f", b, cost_ms(b), m_[b], expected_tokens(b), 1000.0 * rate(b));
    return std::string(buf);
}

}  // namespace bfuzed
