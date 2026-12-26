#pragma once
// The speed figures of a reply, in llama.cpp's "timings" shape.
#include <algorithm>
#include <cstdio>
#include <string>

#include "serve/events.hpp"

namespace bfuzed {
// prompt_n counts the prompt tokens the engine processed (the prefix cache's tokens are cache_n). predicted_per_second is the decode rate over the
// tokens after the first (the first token ends the prompt phase). A request with n > 1 reports the longest phase of its choices and all their tokens.
inline std::string timings_json(const EndInfo& u) {
    const int prompt_n = std::max(0, u.prompt_tokens - u.cached_tokens);
    const int predicted_n = u.completion_tokens;
    const int later = std::max(0, predicted_n - 1);
    auto per = [](double ms, int k) { return k > 0 ? ms / k : 0.0; };
    auto rate = [](double ms, int k) { return ms > 0.0 && k > 0 ? 1000.0 * k / ms : 0.0; };
    char b[512];
    std::snprintf(b, sizeof(b),
                  "{\"cache_n\":%d,\"prompt_n\":%d,\"prompt_ms\":%.3f,\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%d,\"predicted_ms\":%.3f,\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.3f}",
                  u.cached_tokens, prompt_n, u.prompt_ms, per(u.prompt_ms, prompt_n), rate(u.prompt_ms, prompt_n), predicted_n, u.predicted_ms, per(u.predicted_ms, later),
                  rate(u.predicted_ms, later));
    return b;
}

}  // namespace bfuzed
