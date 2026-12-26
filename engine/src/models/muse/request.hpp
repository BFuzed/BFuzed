#pragma once
// A request as every decode of this model takes it (runner.hpp, two_clock.hpp), and what a reply says about itself.
#include "sampler.hpp"
#include "serve/token_guard.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace bfuzed { class MediaPrompt; }

namespace bfuzed::muse {
using OnToken = std::function<bool(int32_t token, const float* logprobs)>;        // logprobs: a record of runtime/logprobs.hpp or null; false ends the reply

struct Request {
    SamplingParams sampling;
    const int32_t* prompt = nullptr;                          // the conversation so far; all of it but the last token may be in the caches already
    int64_t n_prompt = 0;
    const int32_t* stop = nullptr;                            // a stop token ends the reply and is not emitted
    int n_stop = 0;
    int max_new = 0;
    TokenGuard* guard = nullptr;                              // a grammar
    int logprob_top = -1;                                     // >= 0: log probabilities with that many candidates
};

// Whether the replies to a request with these parameters may be checked as trees (draft_tree.hpp): what a row draws from must not depend on the tokens before it. Nor may the request
// want log probabilities or have a grammar.
inline bool tree_takes(const SamplingParams& sp) { return !sp.has_penalties() && !sp.has_think_phase(); }

struct ReplyStats {
    uint64_t cycles = 0;                                      // windows whose tokens were chosen
    uint64_t tokens = 0;                                      // emitted
    double ms = 0;
    bool hit_stop = false;
    bool paused = false;                                      // `pause` ended the call, not the reply: call again
    uint64_t drafted = 0, kept = 0;                           // tokens that stood in its windows as drafts, those of a tree's other branches included, and those of them that were emitted
};

// One conversation that answers, whichever way it runs: windows on one stream (Runner), or an exact pass behind a fast one (TwoClock). The caches are the conversation's (Session).
class Decode {
public:
    virtual ~Decode() = default;
    // Computes tokens[from .. n), the caches holding 0 .. from - 1; ends with the logits of the last token ready for start(). `stop` may end it early (then false, err empty).
    // `media`: the pictures of the prompt, or null.
    // `from`: where the prompt goes on by prompt_reuse.hpp, which also says what is read how. `back`: the caches were brought back to that place: nothing they had behind it counts, nor what the
    // drafter knows.
    virtual bool prefill(const int32_t* tokens, int64_t from, int64_t n, const std::function<bool()>& stop, std::string& err, MediaPrompt* media = nullptr, bool back = false) = 0;
    // After the prefill of the whole prompt: the first token of the reply.
    virtual bool start(const Request& r, int32_t& first, std::string& err) = 0;
    // The rest of the reply, until it ends or `pause` says so (then st.paused; call it again to go on). `left`: tokens that may still be emitted.
    virtual bool run(int left, const OnToken& on_token, const std::function<bool()>& pause, ReplyStats& st, std::string& err) = 0;
    virtual const float* first_logprobs() const = 0;          // the record of start()'s token, until run(); null without log probabilities
    virtual int64_t position() const = 0;                     // of the last chosen token, which no window has computed yet: the caches hold the tokens before it
    virtual int64_t reach() const = 0;                        // past the last position any window has written to the caches since the last prefill from 0 or `back`
    virtual uint64_t refusals() const = 0;                    // tokens a grammar has refused, and the seconds its masks took
    virtual double mask_seconds() const = 0;
};

}  // namespace bfuzed::muse
