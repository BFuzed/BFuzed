// guard.hpp - one request's grammar state checked against the tokens of a verify window.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "grammar/grammar.hpp"
#include "grammar/schema.hpp"

namespace bfuzed::grammar {
/// The vocabulary a guard works over, and the ids of the think-block tags (-1 when the tokenizer has none).
struct PackVocab {
    std::shared_ptr<const Vocab> vocab;
    int32_t think_open = -1;
    int32_t think_close = -1;
    std::vector<int32_t> by_id;   ///< control tokens without text that a grammar may name by their id (ToolForm::control)
};

class Guard {
public:
    Guard() = default;
    explicit Guard(PackVocab vocab) : pack_(std::move(vocab)) {}

    /// Starts a request from the grammar spec text. False with `err` when the spec is unusable.
    bool begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err);
    /// Starts from a compiled grammar. A null grammar leaves the guard off (nothing is checked). An open <think> block at
    /// the end of the prompt defers the grammar until it is closed.
    bool begin(const RequestGrammar& compiled, const int64_t* prompt, size_t n_prompt, std::string& err);

    bool on() const { return on_; }

    /// Feeds out[first..rows) in order; returns the index of the first refused row (the state has advanced over the rows before it), or -1.
    int scan(const int32_t* out_tokens, int rows, int first);
    /// One token: true if the grammar allows it (and the state advances). While thinking or when off, everything is allowed.
    bool take(int32_t token);
    /// The mask of tokens allowed next (vocabulary size). False (and the guard switches off) when nothing at all is allowed.
    bool fill_allowed(bool use_cache, std::vector<uint8_t>& allow);

    void count_fallback() { ++fallbacks_; }
    int64_t windows() const { return windows_; }
    int64_t misses() const { return misses_; }
    double ms() const { return static_cast<double>(ns_) / 1e6; }

private:
    bool is_end_token(int32_t token) const;

    PackVocab pack_;
    GrammarState state_;
    bool on_ = false;
    bool thinking_ = false;
    int64_t windows_ = 0, misses_ = 0, fallbacks_ = 0;
    int64_t ns_ = 0;
};

}  // namespace bfuzed::grammar
