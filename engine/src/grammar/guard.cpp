// guard.cpp - see guard.hpp.
#include "grammar/guard.hpp"

#include <algorithm>
#include <chrono>

#include "util/console.hpp"

namespace bfuzed::grammar {
namespace {
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

bool Guard::begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err) {
    on_ = false;
    err.clear();
    const RequestGrammar compiled = grammar_from_request(grammar_json, err);
    if (!err.empty()) return false;
    return begin(compiled, prompt, n_prompt, err);
}

bool Guard::begin(const RequestGrammar& compiled, const int64_t* prompt, size_t n_prompt, std::string& err) {
    on_ = false;
    windows_ = misses_ = fallbacks_ = 0;
    ns_ = 0;
    if (!compiled.grammar) return true;
    try {
        state_ = GrammarState(compiled.grammar, compiled.triggers);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    thinking_ = false;
    for (size_t i = n_prompt; i-- > 0;) {
        const int64_t t = prompt[i];
        if (pack_.think_close >= 0 && t == pack_.think_close) break;
        if (pack_.think_open >= 0 && t == pack_.think_open) {
            thinking_ = true;
            break;
        }
    }
    on_ = true;
    return true;
}

bool Guard::is_end_token(int32_t token) const {
    if (!pack_.vocab) return false;
    const std::vector<int32_t>& ends = pack_.vocab->end_ids();
    return std::find(ends.begin(), ends.end(), token) != ends.end();
}

bool Guard::take(int32_t token) {
    if (!on_) return true;
    if (thinking_) {
        if (pack_.think_close >= 0 && token == pack_.think_close) thinking_ = false;
        return true;
    }
    if (is_end_token(token)) return !state_.active() || state_.accepting();
    if (!pack_.vocab || token < 0 || static_cast<size_t>(token) >= pack_.vocab->size()) return !state_.active();
    const std::string& bytes = pack_.vocab->bytes(token);
    if (bytes.empty()) return !state_.active() || (std::find(pack_.by_id.begin(), pack_.by_id.end(), token) != pack_.by_id.end() && state_.accept_named(token));
    return state_.accept(bytes, token);
}

int Guard::scan(const int32_t* out_tokens, int rows, int first) {
    const int64_t t0 = now_ns();
    int miss = -1;
    for (int t = first; t < rows; ++t) {
        if (!take(out_tokens[t])) {
            miss = t;
            break;
        }
    }
    ++windows_;
    if (miss >= 0) {
        ++misses_;
        ns_ += now_ns() - t0;
    }
    return miss;
}

bool Guard::fill_allowed(bool use_cache, std::vector<uint8_t>& allow) {
    const size_t V = pack_.vocab ? pack_.vocab->size() : 0;
    if (!on_ || thinking_ || !pack_.vocab) {
        allow.assign(V, 1);
        return true;
    }
    const int64_t t0 = now_ns();
    state_.fill_mask(*pack_.vocab, allow, use_cache);
    ns_ += now_ns() - t0;
    for (uint8_t a : allow)
        if (a) return true;
    console::detail("[grammar] %zu live stacks, %s, %s\n", state_.stack_count(), state_.accepting() ? "complete" : "incomplete", state_.dead() ? "dead end" : "open");
    console::warn("A reply ended early, its grammar allows no further token\n");
    on_ = false;
    return false;
}

}  // namespace bfuzed::grammar
