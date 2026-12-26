#pragma once
// Prompt lookup for a request alone (--suffix-draft): the suffix drafter (runtime/suffix_drafter.hpp) proposes the tokens that followed an earlier
// repeat of the context, and for every drafted window the policy below decides whether the window verifies those tokens instead of the drafter's.
//
// Taken whenever it proposes more than the drafter, the lookup window would lose 2-8 % on ordinary text: a long window costs more to verify
// than the drafter's usual one and pays only when enough of it is accepted. The policy compares expected committed tokens per millisecond:
//   drafter  E = the expected tokens of the window the confidence trim chose (the controller's calibrated chances of its drafts), at that
//            window's cost
//   lookup   E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose match was about as long (4 buckets
//            of match length, decayed counts, priors 0.75 / 0.88 / 0.93 / 0.96 worth 4 windows), at the cost of a window of k + 1 rows
// and takes the lookup window only when its best E / cost beats the drafter's by 3 %. Both costs are the controller's window costs with the draft
// already paid for (SpecController::window_ms: the choice is made once the drafter's draft is there, as the trim's). A lookup size the controller has
// not measured yet is tried while the lookup is confident (q >= 0.85), so a guessed cost cannot rule it out for good. A lookup proposal whose first
// token is not the drafter's first draft is not taken, unless its match is long (>= 8 tokens) and the drafter is unsure of that draft (< 0.85).
//
// Only which drafts a window verifies changes: every row is verified by the accept, so the reply is the same with or without the lookup.
#include <array>
#include <cstddef>
#include <cstdint>

#include "runtime/controller.hpp"
#include "runtime/suffix_drafter.hpp"

namespace bfuzed {
class PromptLookup {
public:
    static constexpr int kBuckets = 4;
    static constexpr int kDefaultMinMatch = 3;   // --suffix-draft default: an earlier repeat of at least 3 tokens

    // `min_match` <= 0: off. `capacity_tokens`: the history the index is sized for (it grows with the history up to that).
    explicit PromptLookup(int min_match = kDefaultMinMatch, size_t capacity_tokens = 1u << 19);
    bool on() const { return min_match_ > 0; }

    // The history at the start of a turn (or of its continuation): every token before the anchor and the anchor (prompt + emitted tokens).
    void begin(const int32_t* tokens, size_t n);
    void append(int32_t token) { if (on()) sfx_.append(token); }   // an emitted token, in order

    struct Pick {
        int t = 0;             // >= 2: the lookup window (drafts[0 .. t - 1)); 0: the drafter's window
        int match = 0;         // the match behind the proposal
        double expect = 1.0;   // the expected committed tokens of the lookup window
    };
    // `pending`: the tokens of the windows in flight (committed on the device, not emitted yet), after the history; `first`: the drafter's first
    // draft (< 0: none); `conf`: its confidences; `t_drafter`: the window the trim chose; `limit`: the largest window allowed now. Writes the
    // drafts and their stated chances (the planner's row value) when the lookup window is taken. `override_first`: a long match may replace an
    // unsure drafter's first draft (a request alone; the batch rounds of several requests never do).
    Pick choose(const int32_t* pending, int n_pending, int32_t first, const float* conf, int n_conf, int t_drafter, int limit,
                const SpecController& ctl, int32_t* drafts, float* dconf, bool override_first = true);
    // After a lookup window of `t` rows: `accepted` drafts were committed; `refused` = draft `accepted` was compared and refused (not a stop token,
    // the budget or the planner's row cut).
    void observe(int t, int accepted, int match, bool refused);

    double rate(int match) const;   // the current acceptance rate of lookup drafts behind a match this long
    size_t bytes() const { return sfx_.bytes(); }
    // Why the last choose() returned what it did (counters of the batch rounds): no proposal, the first token differed from the drafter's, the
    // policy priced the drafter's window higher, the lookup window taken.
    enum Outcome { kNoProposal = 0, kFirstDiffers = 1, kDrafterBetter = 2, kTaken = 3, kOutcomes = 4 };
    Outcome last_outcome() const { return last_; }

private:
    static int bucket(int match);
    int min_match_;
    SuffixDrafter sfx_;
    std::array<double, kBuckets> ok_{}, bad_{};   // lookup drafts accepted / windows cut short, decayed
    uint64_t proposals_ = 0;
    Outcome last_ = kNoProposal;
};

}  // namespace bfuzed
