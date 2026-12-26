#pragma once
// How models are called in the API: one official name for each, short and without blanks. A model: its family with the version, a hyphen, its size ("qwen4-35b"); the catalogue says it. One of its levels: that name
// and the number of the level behind a colon ("qwen4-35b:6.59"). Whoever shows, lists or answers with such a name takes it from here; what else is understood as the same stands in level_book.cpp.
#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

#include "product.hpp"

namespace bfuzed::names {
constexpr size_t kLongest = 40;                               // signs of a name

inline bool sign(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '_' || c == '.'; }

// `told`: by the catalogue. One that was made before it told names, or that tells something no name can be, leaves it to this program.
inline std::string of_model(const std::string& family, const std::string& told) {
    if (!told.empty() && told.size() <= kLongest && std::all_of(told.begin(), told.end(), sign)) return told;
    return family == "muse-30b" ? "muse1.5-30b" : family;
}

inline std::string number_of(std::string_view level) {        // "BFuzed6.59": "6.59"
    const std::string_view mark = kProductName;
    return std::string(level.substr(0, mark.size()) == mark ? level.substr(mark.size()) : level);
}

inline std::string of_level(const std::string& model, std::string_view level) { return model + ":" + number_of(level); }               // "qwen4-35b", "BFuzed6.59"

// As names are compared: small letters, without blanks, '-', '_', '/' and ':'. So "Qwen 4 35B BFuzed6.59", "qwen4-35b/BFuzed6.59" and "qwen_4-35b:bfuzed6.59" are the same.
inline std::string plain(std::string_view s) {
    std::string r;
    r.reserve(s.size());
    for (const char c : s)
        if (c != ' ' && c != '-' && c != '_' && c != '/' && c != ':') r += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

}  // namespace bfuzed::names
