#pragma once
// The lossless model on a card that cannot hold all of it, with the card and the bus both at work: two clocks.
//
// An exact window needs the low planes of every matrix. They lie in RAM, so the bus sets its pace (about 150 ms), whatever it computes. The high planes lie on the card and are a model of their
// own that chooses the same token in 99 of 100 places.
//   * The fast clock runs ahead on the high planes: the usual cycle of a window of 16 rows, a tree of drafts where the request allows it (draft_tree.hpp), on a stream of its own. What it chooses goes
//     into a log of tokens on the card.
//   * The exact clock is the plain decode with windows of up to 64 rows whose drafts are the log's tokens: what the fast clock chose, and behind that the drafts it is just checking. It alone
//     chooses, so a reply is the plain one, token for token, whatever the log holds: a row's own token never comes from the log, and the fast clock never writes a cell the exact one reads
//     (its rows lie in rings of their own, KvAhead; it takes the exact cells as far as the exact clock has come).
//   * Behind its accept the exact clock compares. As long as the fast clock chose the same, it goes on; else a new epoch begins and its next cycle starts at the exact front, with the exact clock's
//     sampling state: both draw a position's token with the same random number, so sampled tokens agree as well as greedy ones.
// All of this happens between kernels of the two streams. The host keeps cycles of the fast clock queued and starts the passes of the exact one: when, says two_clock.cpp.
#include "models/muse/drafter.hpp"
#include "models/muse/prompt.hpp"
#include "models/muse/request.hpp"
#include "models/muse/session.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace bfuzed::muse {
struct ClockStats {
    uint64_t passes = 0, rows = 0, kept = 0;                  // of the exact clock: passes, their rows, the tokens they gave
    uint64_t cycles = 0, lost = 0, ahead = 0;                 // of the fast clock: cycles, those whose epoch had ended when they did, and the tokens that the others chose
    uint64_t restarts = 0;                                    // epochs that ended
    uint64_t close = 0, foreseen = 0;                         // tokens that the fast clock chose by a hair, and epochs that ended at one of them
    double pass_ms = 0, wait_ms = 0;                          // the exact clock at work, and between two passes
};

class TwoClock : public Decode {
public:
    static constexpr int kPassRows = dense::kMaxRows;         // of an exact pass at most
    static constexpr int kLogCells = 4096;                    // the token of position p lies in cell p % kLogCells of the log

    static WindowConfig exact_window() { WindowConfig c; c.rows = kPassRows, c.taps = true; return c; }
    static WindowConfig fast_window() { WindowConfig c; c.taps = c.high_only = c.rough = true; return c; }
    static uint64_t bytes();                                  // on the card, beside the two windows, the conversation and the drafter

    // The conversation, bound to an exact window; the fast window, on another stream; the fast clock's drafter; what reads long prompts (null: exact windows). All live longer than this.
    TwoClock(Session& exact, Window& fast, Drafter& drafter, PromptPath* prompt = nullptr);
    ~TwoClock() override;
    TwoClock(const TwoClock&) = delete;
    TwoClock& operator=(const TwoClock&) = delete;
    bool init(std::string& err);

    bool prefill(const int32_t* tokens, int64_t from, int64_t n, const std::function<bool()>& stop, std::string& err, MediaPrompt* media = nullptr, bool back = false) override;
    bool start(const Request& r, int32_t& first, std::string& err) override;
    bool run(int left, const OnToken& on_token, const std::function<bool()>& pause, ReplyStats& st, std::string& err) override;
    const float* first_logprobs() const override;
    int64_t position() const override;
    int64_t reach() const override;
    uint64_t refusals() const override;
    double mask_seconds() const override;

    const ClockStats& clocks() const;                         // of the last request
    int32_t* log() const;                                     // on the card [kLogCells]

private:
    friend struct PassPort;
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed::muse
