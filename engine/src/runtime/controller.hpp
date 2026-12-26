#pragma once
// Window-size controller of the speculative runner (pure host code, no CUDA).
//
// The host chooses the window size T of a cycle BEFORE it is enqueued (Q cycles ahead of the results), so the choice is made
// from statistics:  T* = argmax_T  E_T / cycle_ms(T),  T in 1..t_max, T = 1 = plain decode (always a candidate).
//   E_T      = expected committed tokens of a T-row window = average over the recent drafts of  1 + p1 + p1 p2 + ... +
//              p1..p_{T-1},  p_j = P(draft position j accepted | positions before it accepted, drafter confidence of j),
//              measured per (position, confidence bin) with a pooled per-bin estimate behind it.
//   cycle_ms = measured per T: recency-weighted mean of the last samples without the spikes far above their median, then
//              pulled towards a line in T across the sizes in proportion to how little fresh evidence the size has. A rare
//              hiccup is ignored, a lasting change is followed, and a size that was not run for a while is priced from the
//              sizes that were. (The mean, not the median: throughput is tokens over total time, and a window with rejected
//              rows is legitimately slower.)
// Adding a row pays when p1..p_j / E_T > marginal_ms / cycle_ms(T): the argmax applies exactly that stop rule.
//
// Cold start: until `cold_tests` draft positions have been tested, no window above `cold_t` rows is chosen (a large window of drafts that were never
// calibrated is the most expensive cycle).
// Miss cost: the cycle record carries the expert-cache miss counter (AcceptOut::cum_misses); the extra misses of a
// drafted window over a plain step, per added row, are an EWMA (miss_row), priced at `miss_ms` per miss and added to cost_ms(T).
// The measured cycle times are stored net of the misses of their own cycle, so a cache that warms up (or goes cold) moves the
// price of every size at once instead of after cost_memory cycles.
// Realized-throughput guard: the cost model above prices a size from its measured cycle times, with spikes (> 1.7 x the
// median) discarded, so a cost that is bimodal or that no model sees (a degenerate kernel path that hits one cycle in two) can still
// make drafting lose to plain. The guard does not model the cost: it divides the tokens the acceptance model EXPECTS of the drafted
// windows by the cycle times they REALLY took (two exponentially forgotten sums; fast: ~7 cycles, below 55 % of the plain rate;
// slow: ~20 cycles, below 85 %) and compares with the measured plain step. Expected, not committed, tokens: a few cycles of
// rejected drafts are luck and must not hold drafting back; a cost is not luck. When drafting loses, choose() returns plain for `hold` cycles (24, doubling per consecutive failure up to
// 384, back to 24 after a pass), then drafting is measured again from scratch. Runs with a fixed T are not guarded.
//
// Nothing here changes which tokens are committed: only whether and how wide a window is drafted.
#include "model_sizes.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace bfuzed {
inline constexpr int kCtlMaxT = kMaxWindowRows;
inline constexpr int kCtlBins = 8;
inline constexpr int kCtlHistory = 24;           // recent draft confidence vectors that define the current regime
inline constexpr int kCtlTimes = 16;             // cost samples kept per window size

struct ControllerConfig {
    int t_max = kCtlMaxT;                        // largest window (--draft-max + 1)
    int fixed_t = 0;                             // > 0: always this T; 0: adaptive
    // cost priors (ms), used only until a size has been measured
    double prior_plain_ms = 4.8;
    double prior_draft_ms = 0.72;                // draft + drafter commit, per drafted cycle
    double prior_draft_row_ms = 0.0;             // extra draft cost per drafted token (MTP chain)
    double prior_row_ms = 0.9;                   // extra verify cost per added row
    int cold_t = 4;                              // window cap until calibrated
    bool cold_trim = false;                      // also cap trim() (the window sized from its own draft); default: only the statistical choice
    int cold_tests = 40;                         // draft positions tested (accepted / rejected) that calibrate the controller
    double planner_token_ms = 4.0;               // the value of one committed token that the planner's row-cut decision is built on (WindowEngineInit::t_tok_ms)
    double miss_ms = 0.05;                       // exposed cost of one extra expert miss of a drafted window (PCIe fill 0.09 ms, mostly overlapped)
    double file_ms = 1.0;                        // exposed wait of one extra read of an expert from the model file (SSD tier; kFallbackFileQd1Ms)
    bool guard = true;                           // realized-throughput guard (drafting must never run slower than plain), see choose()
};

struct CycleObs {
    int T = 1;                       // rows the cycle ran with
    int n_keep = 1;                  // rows it committed
    bool cut = false;                // generation stopped at row n_keep-1 (stop token / budget): its draft was not compared
    bool truncated = false;          // the planner dropped rows >= n_keep (dead_from): the draft of row n_keep was not compared either
    const float* conf = nullptr;     // drafter confidence of positions 1..n_conf (conf[0] = position 1)
    int n_conf = 0;
    double ms = -1.0;                // cycle time; < 0: not a cost sample
    bool drafted_plain = false;      // T = 1 chosen AFTER a draft: its time is not the cost of a plain step
    int unused_drafts = 0;           // drafted tokens beyond the T-1 the window used (trim); negative: a lookup window wider than a chain drafter's draft
    int64_t delta_misses = -1;       // expert misses planned by the cycle (cum_misses delta, all layers); < 0: unknown
    // a prompt-lookup window (runtime/prompt_lookup.hpp): its drafts are not the drafter's, so they teach the drafter's acceptance nothing; its
    // cost is that of any window of its size, and `expect` (its expected tokens) stands in for the drafter's in the guard
    bool lookup = false;
    double expect = -1.0;
};

inline constexpr int kCtlGuardHoldMin = 24;      // plain cycles after the first failed guard check
inline constexpr int kCtlGuardHoldMax = 384;

class SpecController {
public:
    explicit SpecController(const ControllerConfig& cfg = {});
    void new_sequence();                         // new prompt: forget the regime, keep calibration and costs
    int choose();                                // T of the next cycle to enqueue
    bool probing() const { return probing_; }    // the last choose() was a measurement: run exactly that size, do not trim
    // Confidence trim: T of a window whose draft is already there, = argmax_T E_T(these confidences) - rate x cycle_ms(T),
    // rate = tokens per ms achieved recently (adding a row pays while its chance to count beats its time at that rate).
    // max_T = the largest window the draft covers.
    int trim(const float* conf, int n_conf, int max_T) const;
    // The chance that the first j drafts of a draft with these confidences are all accepted, j = 1..max_j (out[j - 1]): the calibrated acceptance of
    // each position and confidence bin (what trim() weighs), multiplied in order. The batch windows split their rows by it (runtime/batch_budget.hpp).
    void draft_chances(const float* conf, int n_conf, int max_j, double* out) const;
    void observe(const CycleObs& o);
    double expected_tokens(int T) const;
    double cost_ms(int T) const;                 // predicted
    // The cost of a window of T rows whose draft is already paid for (what trim() compares): cost_ms(T) without the draft, at least a plain step.
    void window_ms_all(double out[kCtlMaxT + 1]) const;   // the same for T = 1..kCtlMaxT at once (out[0] unused): one pass of the cost model
    int cost_samples(int T) const { return m_[T < 1 ? 1 : (T > kCtlMaxT ? kCtlMaxT : T)]; }   // cost samples of size T so far
    double rate(int T) const { return expected_tokens(T) / cost_ms(T); }   // tokens per ms
    int current() const { return cur_; }
    bool calibrated() const { return n_tests_ >= static_cast<uint64_t>(cfg_.cold_tests); }
    int t_cap() const;                           // largest window the controller may choose now (cold start ramp)
    double miss_cost_us() const { return cfg_.miss_ms * 1000.0; }   // exposed cost of one extra expert miss
    double file_cost_us() const { return cfg_.file_ms * 1000.0; }   // exposed wait of one extra read from the model file
    // The price of a miss in the planner's row-cut decision. That decision compares misses x price with the value of the rows (a committed
    // token = planner_token_ms, fixed in the graphs); a token is really worth the measured plain step, so the price is scaled by
    // planner_token_ms / plain step: on a card whose experts miss often a plain step takes 2-3 times longer and a row is worth that much more.
    // Equal to miss_cost_us() until a plain step has been measured.
    double planner_miss_us() const;
    // The price of one extra read from the model file in the same decision (an expert that lives only in the file: the read, then the
    // miss above), scaled the same way. Equal to file_cost_us() until a plain step has been measured.
    double planner_file_us() const;
    // Called with planner_miss_us() and planner_file_us() after every observed cycle (the owner forwards them to the device words the planner reads).
    void set_price_listener(std::function<void(double miss_us, double file_us)> f) { price_listener_ = std::move(f); }
    int t_max() const { return cfg_.t_max; }
    std::string describe() const;

private:
    static int bin_of(float conf);
    double p_acc(int j, int bin) const;          // position j = 1..kCtlMaxT - 1
    double p_pos(int j) const;                   // confidence-free acceptance of position j
    double expected_tokens_conf(int T, const float* conf, int n_conf) const;
    void base_cost_all(double out[kCtlMaxT + 1]) const;
    void cost_ms_all(double out[kCtlMaxT + 1]) const;
    double base_cost(int T) const;
    double fresh_mean(int T, double& weight) const;    // spike-free recency-weighted mean of a measured size

    ControllerConfig cfg_;
    // acceptance, with exponential forgetting
    double s_[kCtlMaxT][kCtlBins] = {}, n_[kCtlMaxT][kCtlBins] = {};   // [position][bin]
    double S_[kCtlBins] = {}, N_[kCtlBins] = {};                        // pooled over positions
    // regime: recent confidence vectors (ring)
    uint8_t hist_[kCtlHistory][kCtlMaxT - 1] = {};
    int hist_len_[kCtlHistory] = {};
    int hist_n_ = 0, hist_head_ = 0;
    // costs
    double times_[kCtlMaxT + 1][kCtlTimes] = {}; // last samples per size: T = 1 in ms, T >= 2 in plain steps
    uint64_t stamp_[kCtlMaxT + 1][kCtlTimes] = {}; // cycle at which each was taken
    int m_[kCtlMaxT + 1] = {};                   // cost samples per size (all time)
    int seen_[kCtlMaxT + 1] = {};                // cycles observed per size (the first one pays one-time setup)
    uint64_t last_used_[kCtlMaxT + 1] = {};
    std::function<void(double, double)> price_listener_;
    // choice
    int cur_ = 1;
    uint64_t cycle_ = 0;
    uint64_t next_probe_ = 0;
    int probe_gap_ = 24;
    int probe_turn_ = 0;
    // quick probing while settled on plain before the controller is calibrated (see choose())
    int quick_gap_ = 6;                          // cycles to the next quick probe; grows with every probe
    int quick_lost_ = 0;                         // quick probes in a row whose drafted cycle committed fewer tokens per ms than a plain step would have
    uint64_t quick_idx_ = 0;                     // choice index of the quick probe whose result is not in yet (0 = none)
    int warm_plain_ = 0;                         // warm-up T = 1 cycles emitted (runs until m_[1] >= 1, capped at 4)
    int warm_t2_ = 0;                            // warm-up T = 2 cycles emitted (2)
    bool warm_ = false;                          // warm-up done
    double tok_ema_ = 0.0, ms_ema_ = 0.0;        // recent tokens and time (the rate of trim())
    bool probing_ = false;
    // calibration / misses
    uint64_t n_tests_ = 0;                       // draft positions tested so far
    double miss1_ = 0.0, miss_row_ = 0.0;
    double miss_scale_[kCtlMaxT + 1] = {};       // per-T relative miss intensity (captures superlinear wrong-row misses at large T)
    bool miss1_known_ = false, miss_row_known_ = false;
    // realized-throughput guard
    double gf_tok_ = 0.0, gf_ms_ = 0.0, gs_tok_ = 0.0, gs_real_tok_ = 0.0, gs_ms_ = 0.0;   // forgotten sums over drafted cycles (fast / slow / realized)
    int g_n_ = 0;                                // drafted cycles since the last (re)start of the guard window
    int hold_ = 0;                               // plain cycles still to run
    int hold_gap_ = kCtlGuardHoldMin;
    uint64_t guard_trips_ = 0;
    bool guard_check();                          // true: drafting loses to plain (and starts the hold)
private:
    uint64_t held_cycles_ = 0, probe_cycles_ = 0;
    uint64_t observed_ = 0;                      // cycles observed so far
};

}  // namespace bfuzed
