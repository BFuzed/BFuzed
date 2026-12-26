#include "serve/code_tracker.hpp"

namespace bfuzed {
namespace {
bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; }

bool all_ws(const std::string& s, size_t from) {
    for (size_t i = from; i < s.size(); ++i)
        if (!is_ws(s[i])) return false;
    return true;
}

// The text of a line without its leading whitespace.
std::string strip_front(const std::string& line) {
    size_t i = 0;
    while (i < line.size() && is_ws(line[i])) ++i;
    return line.substr(i);
}

// Number of maximal groups of backticks.
int count_runs(const std::string& s) {
    int runs = 0;
    bool inside = false;
    for (char c : s) {
        if (c == '`') {
            if (!inside) ++runs;
            inside = true;
        } else {
            inside = false;
        }
    }
    return runs;
}

// Length of the run of `c` that starts at s[0] (0 when s does not start with it).
size_t lead_run(const std::string& s, char c) {
    size_t n = 0;
    while (n < s.size() && s[n] == c) ++n;
    return n;
}

// True when `c` appears three times in a row somewhere at or after `from`.
bool has_triple_from(const std::string& s, size_t from, char c) {
    size_t streak = 0;
    for (size_t i = from; i < s.size(); ++i) {
        streak = s[i] == c ? streak + 1 : 0;
        if (streak >= 3) return true;
    }
    return false;
}

bool starts_indented(const std::string& s) { return s.compare(0, 4, "    ") == 0 || (!s.empty() && s[0] == '\t'); }

}  // namespace

void CodeTracker::feed(const std::string& text) {
    for (char c : text) {
        if (c == '\n') {
            finish_line();
            line_.clear();
        } else {
            line_ += c;
        }
    }
}

void CodeTracker::reset() { *this = CodeTracker(); }

bool CodeTracker::at_line_start() const { return all_ws(line_, 0); }

bool CodeTracker::in_code() const {
    if (fence_char_ != 0) return true;
    if ((prev_blank_ || in_indented_) && starts_indented(line_)) return true;
    const int r = count_runs(line_);
    if ((para_runs_ % 2) == 1 && para_open_ended_) return (r % 2) == 0;
    return (r % 2) == 1;
}

void CodeTracker::finish_line() {
    const std::string& L = line_;
    const std::string s = strip_front(L);
    const bool fenced_before = fence_char_ != 0;

    // a line that starts a fence: the leading run of ` or ~ (3 or more) with no further triple of that character on the line
    auto marker_char = [&]() -> char {
        if (s.compare(0, 3, "```") == 0) return '`';
        if (s.compare(0, 3, "~~~") == 0) return '~';
        return 0;
    };

    if (fenced_before) {
        const size_t run = lead_run(s, fence_char_);
        if (run >= fence_len_ && all_ws(s, run)) {
            fence_char_ = 0;
            fence_len_ = 0;
        } else if (const char m = marker_char()) {
            const size_t opener = lead_run(s, m);
            if (!has_triple_from(s, opener, m)) {
                fence_char_ = m;
                fence_len_ = opener;
            }
        }
    } else if (const char m = marker_char()) {
        const size_t opener = lead_run(s, m);
        if (!has_triple_from(s, opener, m)) {
            fence_char_ = m;
            fence_len_ = opener;
        }
        // else: inline code on one line; it does not count for the paragraph
    } else if (s.empty()) {
        para_runs_ = 0;
        para_open_ended_ = false;
    } else {
        const int r = count_runs(L);
        para_runs_ += r;
        if (r > 0) para_open_ended_ = !L.empty() && L.back() == '`';
    }

    // indented blocks
    const bool fenced_now = fence_char_ != 0;
    if (fenced_before || fenced_now) {
        prev_blank_ = false;
        in_indented_ = false;
    } else if (s.empty()) {
        prev_blank_ = true;
    } else if (starts_indented(L)) {
        in_indented_ = prev_blank_ || in_indented_;
        prev_blank_ = false;
    } else {
        prev_blank_ = false;
        in_indented_ = false;
    }
}

}  // namespace bfuzed
