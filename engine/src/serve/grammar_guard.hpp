#pragma once
// The engine-facing TokenGuard over a grammar::Guard: one per request.
#include <memory>
#include <string>
#include <vector>

#include "grammar/guard.hpp"
#include "serve/grammar_request.hpp"
#include "serve/token_guard.hpp"
#include "tokenizer.hpp"

namespace bfuzed {
class GrammarTokenGuard : public TokenGuard {
public:
    GrammarTokenGuard(const grammar::PackVocab& vocab) : guard_(vocab) {}
    // Starts the request from a compiled grammar; `prompt` is the full prompt (an open think block defers the grammar).
    bool begin(const grammar::RequestGrammar& compiled, const std::vector<int32_t>& prompt, std::string& err);

    int scan(const int32_t* rows, int n) override;
    bool fill_allowed(uint8_t* allow, size_t n_vocab) override;
    bool take(int32_t token) override;
    int32_t best_allowed(const float* logits, size_t n_vocab) override;

    const grammar::Guard& guard() const { return guard_; }

private:
    grammar::Guard guard_;
    std::vector<uint8_t> mask_;
    bool retry_ = false;   // the last masked draw was refused: the next mask is built without the cache
};

// The process-wide vocabulary of the grammar library, built from the tokenizer on first use (thread safe). False with `err` when it cannot be built.
bool shared_grammar_vocab(const BpeTokenizer& tok, size_t n_vocab, const std::vector<int32_t>& end_ids, grammar::PackVocab& out, std::string& err);

}  // namespace bfuzed
