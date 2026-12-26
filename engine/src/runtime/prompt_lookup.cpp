// PromptLookup (see prompt_lookup.hpp).
#include "runtime/prompt_lookup.hpp"

#include <algorithm>

namespace bfuzed {
namespace {
constexpr int kMaxMatch = 64;            // the longest backward match the drafter measures
constexpr double kMargin = 0.03;         // the lookup window must beat the drafter's tokens per ms by this much
constexpr double kDecay = 0.97;          // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation; worth 4
// observations, so a few real windows override it
constexpr double kPriorQ[PromptLookup::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;               // a lookup window size is tried this often before its guessed cost can veto it
constexpr double kProbeQ = 0.85;         // ... while the lookup is at least this confident
constexpr float kUnsureFirst = 0.85f;    // a drafter's first draft below this confidence may be overridden by a long match

}  // namespace

PromptLookup::PromptLookup(int min_match, size_t capacity_tokens)
    : min_match_(min_match), sfx_(std::max(1, min_match), kMaxMatch, min_match > 0 ? capacity_tokens : 16) {}

void PromptLookup::begin(const int32_t* tokens, size_t n) {
    if (on()) sfx_.sync(tokens, n);
}

int PromptLookup::bucket(int match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }

double PromptLookup::rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

PromptLookup::Pick PromptLookup::choose(const int32_t* pending, int n_pending, int32_t first, const float* conf, int n_conf, int t_drafter,
                                        int limit, const SpecController& ctl, int32_t* drafts, float* dconf, bool override_first) {
    Pick pk;
    last_ = kNoProposal;
    if (!on() || limit < 2) return pk;
    int32_t sbuf[kCtlMaxT] = {};
    int match = 0;
    const int k = sfx_.propose_after(pending, static_cast<size_t>(std::max(0, n_pending)), std::min(limit, kCtlMaxT) - 1, sbuf, &match);
    if (k <= 0) return pk;
    ++proposals_;
    // the drafter's first draft and the lookup's must agree, unless the match is long and the drafter unsure
    const bool replace_first = override_first && match >= SuffixDrafter::LONG_ORDER && (n_conf <= 0 || conf[0] < kUnsureFirst);
    last_ = kFirstDiffers;
    if (first >= 0 && sbuf[0] != first && !replace_first) return pk;
    last_ = kDrafterBetter;
    // the drafter's window: its expected tokens at its cost (the draft is paid for: window costs, as the trim). One pass of the cost model for
    // every size: the host decides here while the card waits for the window
    double wms[kCtlMaxT + 1];
    ctl.window_ms_all(wms);
    const int td = std::clamp(t_drafter, 1, std::min(limit, kCtlMaxT));
    double chance[kCtlMaxT] = {};
    if (td > 1) ctl.draft_chances(conf, n_conf, td - 1, chance);
    double e_d = 1.0;
    for (int j = 0; j + 1 < td; ++j) e_d += chance[j];
    const double base = e_d / wms[td];
    // the lookup window of each length up to the proposal: E(k) = 1 + q + ... + q^k
    const double q = rate(match);
    double e = 1.0, qi = 1.0, best = 0.0, e_at[kCtlMaxT + 1] = {};
    int best_t = 0;
    const int most = std::min(k, limit - 1);
    for (int n = 1; n <= most; ++n) {
        qi *= q;
        e += qi;
        e_at[n + 1] = e;
        const double r = e / wms[n + 1];
        if (r > best) { best = r; best_t = n + 1; }
    }
    int t = 0;
    if (best_t > 0 && best > base * (1.0 + kMargin)) t = best_t;
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would need a size the controller has not
    // measured, it is tried (verification keeps the output; only the one window's speed is at stake)
    else if (most + 1 > td && ctl.cost_samples(most + 1) < kProbes && q >= kProbeQ) t = most + 1;
    if (t < 2) return pk;
    last_ = kTaken;
    pk.t = t;
    pk.match = match;
    pk.expect = e_at[t];
    for (int i = 0; i + 1 < t; ++i) {
        drafts[i] = sbuf[i];
        dconf[i] = static_cast<float>(q);
    }
    return pk;
}

void PromptLookup::observe(int t, int accepted, int match, bool refused) {
    (void)t;
    const int b = bucket(match);
    ok_[b] = kDecay * ok_[b] + static_cast<double>(accepted);
    bad_[b] = kDecay * bad_[b] + (refused ? 1.0 : 0.0);
}

}  // namespace bfuzed
