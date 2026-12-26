#pragma once
// SpecRunner = the decode phase of every request, plain (--spec none) and speculative (--spec dflash2 | mtp).
// One loop (gen_loop.hpp) over WindowEngine cycles; every token, the first one included, comes from the device accept /
// sample kernel, so plain and speculative runs draw from the same RNG stream and are token-identical.
#include "gen_loop.hpp"
#include "../sampler.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed {
class WindowEngine;
class Drafters;
class DraftTap;
class SpecController;

enum class DraftKind { None, DFlash2, Mtp };

struct SpecOptions {
    DraftKind kind = DraftKind::None;   // --spec none | dflash2 | mtp
    int k_max = 7;              // --draft-max: largest number of draft tokens in a window (1..7)
    int fixed_k = 0;            // > 0 exactly that many drafts, < 0 never draft, 0 = the controller chooses
    int queue_depth = 2;        // cycles in flight
    // Size each drafted window from its own draft's confidences: one draft -> window round trip per
    // drafted cycle. Off: the window size is chosen ahead from statistics only.
    bool trim = true;
    double miss_ms = 0.0;       // <= 0: controller default (0.05 ms); > 0: calibrated avg_expert_bytes / H2D_BW
    double file_ms = 0.0;       // <= 0: controller default; > 0: one read of an expert from the model file (SSD tier), measured at start
    int suffix_draft = 3;       // --suffix-draft: prompt lookup beside the drafter (runtime/prompt_lookup.hpp), the shortest earlier repeat; 0 = off
};

class TokenGuard;   // serve/token_guard.hpp

struct SpecRequest {
    SamplingParams sampling;
    const int32_t* prompt = nullptr;      // every token before the turn (penalty history); resume: the whole history up to the anchor (prompt lookup)
    size_t n_prompt = 0;
    const int32_t* stop_ids = nullptr;    // a stop token ends the turn and is not emitted
    int n_stop = 0;
    int max_new = 0;                      // tokens of the turn, the first one included
    int pos = 0;                          // tokens in the committed state (the prefilled length)
    int max_seq = 0;
    bool want_logits = false;             // on_token receives the logits that selected the token
    TokenGuard* guard = nullptr;          // constrains the tokens (a grammar); must outlive the request
    int logprob_top = -1;                 // >= 0: on_token receives the log-probability record of the token (runtime/logprobs.hpp), with that many candidates
    // Server use: see GenRequest::pause. A paused turn is continued with `resume`: the same accept state, controller and drafter context.
    std::function<bool()> pause;
    bool resume = false;                  // continue a paused turn: no new request, no first token
    int32_t anchor = 0, prev0 = -1, prev1 = -1;   // resume: the last emitted token (the next anchor) and the two tokens before it
                                          // (max_new = tokens still to emit, pos = the anchor's position)
};

class SpecRunner {
public:
    SpecRunner();
    ~SpecRunner();
    SpecRunner(const SpecRunner&) = delete;
    SpecRunner& operator=(const SpecRunner&) = delete;

    // `drafters` is null (or empty) for plain decoding. Captures the draft graphs on the engine's stream. The runner (and with
    // it the measured costs and the confidence calibration) lives as long as the engine, across requests.
    bool init(WindowEngine& we, Drafters* drafters, const SpecOptions& opt, std::string& err);
    // The same with any Drafter. `begin` is its new-sequence hook (may be empty); opt.kind says how its confidences
    // are laid out (DFlash2: seven per draft; MTP: one per drafted token).
    using DraftBegin = std::function<void(int32_t anchor, int pos, cudaStream_t)>;
    bool init(WindowEngine& we, Drafter* drafter, DraftBegin begin, const SpecOptions& opt, std::string& err);
    // The whole turn. The prefill must have left its last logits in row 0 of the engine's logits buffer.
    // `st` receives the decode cycles (the first token comes from the prefill and is not a cycle).
    bool generate(const SpecRequest& rq, const OnToken& on_token, GenStats& st, std::string& err);
    bool drafting() const;                // a drafter is attached
    // The batch windows draft the primary slot's rows with the solo path's drafter (runtime/batch_draft.hpp): its tap and its controller (null without a
    // drafter). Engine thread only, between generations.
    DraftTap* draft_tap();
    const SpecController* controller() const;
    // The solo path's prompt lookup (--suffix-draft; null when off or without a drafter): the batch windows' primary slot keeps the same index, so a
    // request that moves between the solo path and the batch keeps one history. Engine thread only, between generations.
    PromptLookup* lookup();
    const SpecOptions& options() const;
    const char* label() const;            // "DFlash2" | "MTP" | "none"

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bfuzed
