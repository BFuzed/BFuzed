#include "serve/grammar_guard.hpp"

#include <cstring>
#include <mutex>

#include "serve/grammar_vocab.hpp"

namespace bfuzed {
bool GrammarTokenGuard::begin(const grammar::RequestGrammar& compiled, const std::vector<int32_t>& prompt, std::string& err) {
    std::vector<int64_t> p(prompt.begin(), prompt.end());
    return guard_.begin(compiled, p.data(), p.size(), err);
}

int GrammarTokenGuard::scan(const int32_t* rows, int n) { return guard_.scan(rows, n, 0); }

bool GrammarTokenGuard::fill_allowed(uint8_t* allow, size_t n_vocab) {
    const bool use_cache = !retry_;
    retry_ = false;
    if (!guard_.fill_allowed(use_cache, mask_)) return false;
    const size_t n = std::min(n_vocab, mask_.size());
    std::memcpy(allow, mask_.data(), n);
    if (n < n_vocab) std::memset(allow + n, 0, n_vocab - n);
    return true;
}

bool GrammarTokenGuard::take(int32_t token) {
    const bool ok = guard_.take(token);
    if (!ok) retry_ = true;
    return ok;
}

int32_t GrammarTokenGuard::best_allowed(const float* logits, size_t n_vocab) {
    if (!guard_.fill_allowed(false, mask_)) return -1;
    int32_t best = -1;
    for (size_t i = 0; i < n_vocab && i < mask_.size(); ++i) {
        if (!mask_[i]) continue;
        if (best < 0 || logits[i] > logits[best]) best = static_cast<int32_t>(i);
    }
    if (best >= 0) guard_.count_fallback();
    return best;
}

bool shared_grammar_vocab(const BpeTokenizer& tok, size_t n_vocab, const std::vector<int32_t>& end_ids, grammar::PackVocab& out, std::string& err) {
    static std::mutex mu;
    static grammar::PackVocab cached;
    static bool built = false;
    std::lock_guard<std::mutex> lk(mu);
    if (!built) {
        if (!grammar::vocab_from_tokenizer(tok, n_vocab, end_ids, cached, err)) return false;
        for (const auto& c : grammar::tool_form().control) cached.by_id.push_back(c.second);
        built = true;
    }
    out = cached;
    return true;
}

}  // namespace bfuzed
