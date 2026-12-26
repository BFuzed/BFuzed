#pragma once
// The guard of a request that thinks: it counts the thinking, and when the budget is used up (or the client asks to answer now) it forces the
// closing tokens, one by one, through the engine's ordinary refuse / redraw protocol. It decides from the committed tokens only, so a drafted or
// batched run writes the same text as one-token-at-a-time decoding. A grammar guard may sit inside it and takes every token that is not forced.
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "serve/chat_dialect.hpp"
#include "serve/token_guard.hpp"

namespace bfuzed {
// Where a request is in its reply, as the answer-now route sees it.
enum class ThinkPhase : int { Off = 0, Queued = 1, Thinking = 2, Answering = 3 };

// Shared between the guard (the engine thread) and the connection threads: the client's "answer now" and the guard's phase.
struct ThinkControl {
    std::atomic<bool> answer_now{false};
    std::atomic<int> phase{static_cast<int>(ThinkPhase::Off)};

    ThinkPhase get() const { return static_cast<ThinkPhase>(phase.load(std::memory_order_acquire)); }
    void set(ThinkPhase p) { phase.store(static_cast<int>(p), std::memory_order_release); }
};

struct BudgetConfig {
    int budget = 0;                          // thinking tokens after which the closing starts (0: none)
    int max_new = 0;                         // the cap of the whole reply
    int32_t think_close = -1;                // the token that closes the thinking
    std::vector<int32_t> wrap_up;            // the sentence and the closing token that follow a budget that ran out
    bool wrap_up_fits = true;                // false: the cap leaves no room for the sentence, the closing token alone is forced
    std::function<std::string(int32_t)> piece;   // the bytes of a token (to wait for the end of a multi-byte character); may be empty
    // Models whose thinking may open again, or does not open with the reply (null: the reply starts in its thinking and think_close ends it for good).
    const ChatDialect* dialect = nullptr;
    const BpeTokenizer* tok = nullptr;
    std::vector<int32_t> close;              // what closes the thinking without the sentence (empty: think_close)
    std::vector<int32_t> close_again;        // what closes it when it opened once more after that
};

class BudgetGuard : public TokenGuard {
public:
    // `inner`: the constraint of the reply (a grammar), or null. `control`: may be null.
    BudgetGuard(std::unique_ptr<TokenGuard> inner, BudgetConfig cfg, ThinkControl* control);

    int scan(const int32_t* rows, int n) override;
    bool fill_allowed(uint8_t* allow, size_t n_vocab) override;
    bool take(int32_t token) override;
    int32_t best_allowed(const float* logits, size_t n_vocab) override;
    bool lazy() const override { return !inner_; }
    bool idle(int max_unobserved) override;
    void observe(int32_t token) override;

    TokenGuard* inner() const { return inner_.get(); }

private:
    // What the committed tokens have made of the thinking.
    struct Count {
        ReplyPhase phase;    // the thinking is open; or a header that may open it is arriving
        int thought = 0;     // committed thinking tokens (the closing token is not one)
        int total = 0;       // all committed tokens
        int need = 0;        // continuation bytes an unfinished character still owes
    };

    bool reopens() const { return cfg_.dialect && cfg_.dialect->thinks_again(); }
    void step(Count& c, int32_t token) const;
    bool due(const Count& c) const;
    void begin_closing();
    void latch_ask();
    void publish() const;

    std::unique_ptr<TokenGuard> inner_;
    BudgetConfig cfg_;
    ThinkControl* ctl_;
    Count now_;
    bool armed_;                 // the budget has not fired yet
    bool closed_ = false;        // the thinking was closed from here: when it opens again it is closed at once
    bool asked_ = false;         // the client asked to answer now
    bool no_room_ = false;       // the cap leaves no room to close and answer: nothing is forced
    bool forcing_ = false;
    std::vector<int32_t> forced_;
    size_t pos_ = 0;
    bool idle_seen_ = false;
    long long observed_ = 0;
};

}  // namespace bfuzed
