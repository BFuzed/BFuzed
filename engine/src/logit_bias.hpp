#pragma once
// OpenAI `logit_bias`: validation and the text form of the --logit-bias flag. The arithmetic is in sampler.hpp (logit_bias_apply).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "sampler.hpp"

namespace bfuzed {
inline constexpr size_t kMaxLogitBiasEntries = 300;   // OpenAI's limit

// Sorts `v` by token id and checks it: at most kMaxLogitBiasEntries entries, ids in [0, vocab) and unique, biases finite in [-100, 100].
inline bool logit_bias_finish(LogitBiasList& v, int vocab, std::string& err) {
    if (v.size() > kMaxLogitBiasEntries) {
        err = "logit_bias: at most " + std::to_string(kMaxLogitBiasEntries) + " entries are allowed";
        return false;
    }
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].first < 0 || v[i].first >= vocab) { err = "logit_bias: token id " + std::to_string(v[i].first) + " is outside the model's vocabulary"; return false; }
        if (i > 0 && v[i].first == v[i - 1].first) { err = "logit_bias: token id " + std::to_string(v[i].first) + " appears twice"; return false; }
        if (!std::isfinite(v[i].second) || v[i].second < -100.0f || v[i].second > 100.0f) {
            err = "logit_bias: the bias of token " + std::to_string(v[i].first) + " must be a number from -100 to 100";
            return false;
        }
    }
    return true;
}

// "id:value,id:value" (the --logit-bias flag). False with `err` for malformed text or an invalid list.
inline bool parse_logit_bias_text(const std::string& text, int vocab, LogitBiasList& out, std::string& err) {
    out.clear();
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t comma = std::min(text.find(',', pos), text.size());
        const std::string item = text.substr(pos, comma - pos);
        const size_t colon = item.find(':');
        if (colon == std::string::npos || colon == 0) { err = "logit_bias: expected id:value, got '" + item + "'"; return false; }
        char* e1 = nullptr;
        char* e2 = nullptr;
        const long id = std::strtol(item.c_str(), &e1, 10);
        const float val = std::strtof(item.c_str() + colon + 1, &e2);
        if (e1 != item.c_str() + colon || *e2 != '\0' || e2 == item.c_str() + colon + 1) { err = "logit_bias: expected id:value, got '" + item + "'"; return false; }
        out.emplace_back(static_cast<int32_t>(id), val);
        pos = comma + 1;
    }
    if (out.empty()) { err = "logit_bias: the list is empty"; return false; }
    return logit_bias_finish(out, vocab, err);
}

}  // namespace bfuzed
