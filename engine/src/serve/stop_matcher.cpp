#include "serve/stop_matcher.hpp"

#include <algorithm>

namespace bfuzed {
StopMatcher::StopMatcher(std::vector<std::string> stops) {
    for (auto& s : stops)
        if (!s.empty()) stops_.push_back(std::move(s));
}

namespace {
// Start of the earliest full occurrence of any stop string in `buf`, or npos.
size_t earliest_match(const std::string& buf, const std::vector<std::string>& stops) {
    size_t at = std::string::npos;
    for (const auto& s : stops) {
        const size_t p = buf.find(s);
        if (p != std::string::npos && (at == std::string::npos || p < at)) at = p;
    }
    return at;
}

// Smallest q such that buf[q..] is a proper prefix of some stop string (a match that may still complete), or npos.
size_t earliest_partial(const std::string& buf, const std::vector<std::string>& stops) {
    size_t best = std::string::npos;
    for (const auto& s : stops) {
        const size_t top = std::min(s.size() - 1, buf.size());
        for (size_t k = top; k >= 1; --k) {
            const size_t q = buf.size() - k;
            if (q >= best) break;
            if (buf.compare(q, k, s, 0, k) == 0) { best = q; break; }
        }
    }
    return best;
}

}  // namespace

void StopMatcher::note_match(const std::string& buf, size_t at) {
    hit_ = true;
    for (const auto& s : stops_)
        if (buf.compare(at, s.size(), s) == 0) { matched_ = s; return; }
}

std::string StopMatcher::push(const std::string& text) {
    if (hit_) return {};
    if (stops_.empty()) return text;
    std::string buf = held_ + text;
    held_.clear();
    const size_t at = earliest_match(buf, stops_);
    const size_t partial = earliest_partial(buf, stops_);
    // a longer stop string that started before the match may still complete: its text is held until that is decided
    if (partial != std::string::npos && (at == std::string::npos || partial < at)) {
        held_ = buf.substr(partial);
        buf.resize(partial);
        return buf;
    }
    if (at != std::string::npos) {
        note_match(buf, at);
        buf.resize(at);
    }
    return buf;
}

std::string StopMatcher::flush() {
    std::string r;
    r.swap(held_);
    const size_t at = earliest_match(r, stops_);
    if (at != std::string::npos) {
        note_match(r, at);
        r.resize(at);
    }
    return r;
}

}  // namespace bfuzed
