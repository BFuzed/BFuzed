#include "doc_pages.hpp"

#include <algorithm>
#include <utility>

#include "doc_text.hpp"

namespace bfuzed {
namespace {
constexpr uint64_t kHuge = 1000000000000ull;   // a number with more than 12 digits counts as this: past any real end

bool all_digits(std::string_view s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

uint64_t digits_value(std::string_view s) {
    if (s.size() > 12) return kHuge;
    uint64_t v = 0;
    for (const char c : s) v = v * 10 + static_cast<uint64_t>(c - '0');
    return v;
}

std::string value_text(const Json& v) {
    switch (v.type) {
        case Json::Str: return doctext::repr(v.s);
        case Json::Num: return v.s;
        case Json::Bool: return v.b ? "True" : "False";
        case Json::Null: return "None";
        default: return json_dumps(v);
    }
}

}  // namespace

std::string pages_key_text(const Json* want) { return want ? value_text(*want) : std::string("None"); }

bool select_pages(const Json* want, int total, const std::string& name, size_t max_pages, std::vector<int>& chosen, std::string& read_attr,
                  std::string& err) {
    chosen.clear();
    read_attr.clear();
    const std::string label = doctext::repr(name);
    std::vector<std::pair<uint64_t, uint64_t>> ranges;   // inclusive
    const bool named = want && want->type != Json::Null;
    if (!named) {
        if (total > 0) ranges.push_back({1, static_cast<uint64_t>(total)});
    } else {
        auto usage = [&]() {
            err = "document " + label + ": pages must name pages and ranges such as \"1-5,8\", not " + value_text(*want);
            return false;
        };
        std::string_view text;
        if (want->type == Json::Str) text = want->s;
        else if (want->type == Json::Num && all_digits(want->s)) text = want->s;
        else return usage();
        size_t pos = 0;
        for (;;) {
            size_t comma = text.find(',', pos);
            const bool last = comma == std::string_view::npos;
            const std::string_view piece = doctext::trim_ascii(text.substr(pos, last ? std::string_view::npos : comma - pos));
            const size_t dash = piece.find('-');
            const std::string_view a_text = doctext::trim_ascii(piece.substr(0, dash));
            const std::string_view b_text = dash == std::string_view::npos ? a_text : doctext::trim_ascii(piece.substr(dash + 1));
            if (!all_digits(a_text) || !all_digits(b_text)) return usage();
            const uint64_t a = digits_value(a_text), b = digits_value(b_text);
            if (a < 1 || b < a) return usage();
            if (b > static_cast<uint64_t>(total)) {
                err = "document " + label + ": page " + std::string(b_text) + " is past its end (" + std::to_string(total) + " pages)";
                return false;
            }
            ranges.push_back({a, b});
            if (last) break;
            pos = comma + 1;
        }
    }
    // union of the ranges, as maximal runs
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uint64_t, uint64_t>> runs;
    for (const auto& r : ranges) {
        if (!runs.empty() && r.first <= runs.back().second + 1) runs.back().second = std::max(runs.back().second, r.second);
        else runs.push_back(r);
    }
    uint64_t count = 0;
    for (const auto& r : runs) count += r.second - r.first + 1;
    if (count > max_pages) {
        err = "document " + label + ": " + std::to_string(count) + " pages; at most " + std::to_string(max_pages) +
              " are read per document (name the ones to read with \"pages\")";
        return false;
    }
    for (const auto& r : runs)
        for (uint64_t p = r.first; p <= r.second; ++p) chosen.push_back(static_cast<int>(p));
    if (named) {
        for (size_t i = 0; i < runs.size(); ++i) {
            if (i) read_attr.push_back(',');
            read_attr += std::to_string(runs[i].first);
            if (runs[i].second > runs[i].first) read_attr += "-" + std::to_string(runs[i].second);
        }
    }
    return true;
}

}  // namespace bfuzed
