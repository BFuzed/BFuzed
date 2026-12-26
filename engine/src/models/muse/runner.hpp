#pragma once
// One conversation of Muse Glimmer that answers: the prompt, then the decode that drives itself. A prompt is read in long chunks (models/muse/prompt.hpp) but for its last token, which
// a window takes and which gives the first logits; without a prompt path, and when only a few tokens are new, windows read all of it.
//
// A cycle, all of it on the card and on one stream: window (one row, or with a drafter the anchor and its drafts) -> accept (runtime/accept_sample.hpp) -> the position and the anchor move
// on -> the kept rows join the drafter's context, and it drafts the next window. The host queues cycles ahead and reads their records in mapped memory; it takes
// no decision between two cycles, and no token travels from it to the card. The loop itself, with stop tokens, budget and statistics, is the one of runtime/gen_loop.hpp.
//
//   * While a drafter runs a window checks a tree of drafts (draft_tree.hpp), or the drafter's best path of 15: for a request whose choices depend on more than the row and its random bits
//     (penalties, a grammar), that wants log probabilities, and where the budget or the context ends. 16 rows cost 5 to 16 % more than one. Rows past an end are computed and not kept.
//   * The rows that a tree keeps move into place, caches and taps, before anything else reads them: from there on the cycle is that of a path.
//   * Behind a cycle whose drafts hold a stop token none is queued until its result is there: most replies end where the drafter says so, and the cycle behind the end would run for nothing. When
//     the reply goes on after all, the card is still busy with the next drafts.
//   * The first token of a reply and every later one come from the same accept kernels, so a drafted reply is the plain one, token for token, sampled or not.
#include "models/muse/prompt_pictures.hpp"
#include "models/muse/request.hpp"
#include "models/muse/runtime.hpp"
#include "models/muse/session.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
class Runner : public Decode {
public:
    static constexpr int kQueue = 2;                          // cycles in flight: the host needs 0.05 ms for a cycle of 25, and what is queued behind a stop token runs for nothing

    // `s`, `d` (null: no drafts) and `p` (null: no prompt path) live longer than the runner. With a drafter the session keeps taps, and the drafter's output is its drafts. `tree_rows`: of a
    // window that checks a tree, dense::kRows .. kTreeRows; the session has the tree then. 0: always the path.
    Runner(Session& s, Drafter* d, PromptPath* p = nullptr, int tree_rows = 0) : s_(s), d_(d), prompt_(p), tree_rows_(d ? tree_rows : 0) {}
    ~Runner() override;
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;
    bool init(std::string& err);

    bool prefill(const int32_t* tokens, int64_t from, int64_t n, const std::function<bool()>& stop, std::string& err, MediaPrompt* media = nullptr, bool back = false) override;
    bool start(const Request& r, int32_t& first, std::string& err) override;                      // also the first draft
    bool run(int left, const OnToken& on_token, const std::function<bool()>& pause, ReplyStats& st, std::string& err) override;
    bool run(int left, const OnToken& on_token, const std::function<bool()>& pause, rt::GenStats& st, std::string& err);   // the same with all that the loop counts

    const float* first_logprobs() const override { return lp_.top >= 0 ? lp_.host_record(1) : nullptr; }
    int64_t position() const override { return pos_; }
    int64_t reach() const override { return reach_; }
    int rows() const { return d_ ? dense::kRows : 1; }
    uint64_t refusals() const override { return guarded_.refusals(); }
    double mask_seconds() const override { return guarded_.mask_seconds(); }

private:
    friend struct CyclePort;
    friend struct EndAhead;
    static constexpr int kRecords = 8;                        // of the ring of accept records, a power of two above kQueue
    bool accept(const float* logits, const int32_t* draft, int rows, std::string& err);
    rt::AcceptArgs accept_args(const float* logits, int rows);
    bool healthy(std::string& err) const;

    Session& s_;
    Drafter* const d_;
    PromptPath* const prompt_;
    const int tree_rows_;
    bool tree_ = false;                                       // this request's windows check trees
    KeptWay* kept_ = nullptr;                                 // on the card: the rows of the last tree that the reply went through
    SamplingParams sampling_;
    std::vector<int32_t> stop_;
    TokenGuard* guard_ = nullptr;
    rt::GuardedAccept guarded_;
    rt::LpRing lp_;
    uint64_t* state_ = nullptr;                               // the request's accept state on the card
    size_t state_bytes_ = 0;
    DraftDraw* draw_ = nullptr;                               // on the card: how the drafter draws
    void draft();
    uint32_t drafts_before_ = 0;                              // the drafter's count before this request's first draft
    rt::AcceptOut *out_ = nullptr, *ring_ = nullptr;          // the last record on the card; the ring in mapped memory
    uint32_t queued_ = 0, read_ = 0;                          // records so far (their sequence numbers start at 1)
    int64_t pos_ = 0, bound_ = 0;                             // the anchor's position when all queued cycles are read; the most it can be when they have run
    int64_t reach_ = 0;
    int last_row_ = 0;                                        // of the prompt's last window
};

}  // namespace bfuzed::muse
