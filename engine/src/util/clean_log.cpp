#include "util/clean_log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <string_view>

#include "util/run_log.hpp"

namespace bfuzed::runlog {
namespace {
constexpr size_t kDay = 10;                                   // letters of "2026-12-26"

std::string day_of(double time) {
    char room[16];
    inner::Page page(room, sizeof(room));
    inner::put_date(page, time);
    return std::string(page.text());
}

// When the file of a run was begun, out of its name: "2026-12-26_14-05-33_server.log", by the clock on the wall.
double begun(const std::string& name) {
    std::tm t{};
    if (std::sscanf(name.c_str(), "%4d-%2d-%2d_%2d-%2d-%2d_", &t.tm_year, &t.tm_mon, &t.tm_mday, &t.tm_hour, &t.tm_min, &t.tm_sec) != 6) return 0.0;
    t.tm_year -= 1900, t.tm_mon -= 1, t.tm_isdst = -1;
    return static_cast<double>(std::mktime(&t));
}

// How long the run had gone on when its file was begun: "BFuzed 1.1.0, begun at +0.4 s".
double begun_at(std::string_view text) {
    const std::string_view first = text.substr(0, text.find('\n'));
    const size_t at = first.find(inner::kBegunAt);
    return at == std::string_view::npos ? 0.0 : std::strtod(std::string(first.substr(at + inner::kBegunAt.size() + 1)).c_str(), nullptr);
}

// Goes through the text of a clean copy: `line(day, after, rest)` for each line, `rest` with the word of its level.
template <class F>
void walk(std::string_view text, const F& line) {
    std::string day;
    while (!text.empty()) {
        const size_t end = text.find('\n');
        std::string_view l = text.substr(0, end);
        text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
        if (!l.empty() && l.back() == '\r') l.remove_suffix(1);
        if (l.size() >= 3 + kDay && l.substr(0, 3) == "-- ") day = l.substr(3, kDay);
        const size_t gap = l.find(" s  ");
        if (l.empty() || l[0] != '+' || gap == std::string_view::npos) continue;
        line(day, std::strtod(std::string(l.substr(1, gap - 1)).c_str(), nullptr), l.substr(gap + 4));
    }
}

std::string with_seconds(double after, std::string_view rest) {
    char b[40];
    std::snprintf(b, sizeof(b), "+%.1f s  ", std::max(after, 0.0));
    return b + std::string(rest);
}

std::string with_word(const CleanLine& line) { return std::string(inner::word_of(line.level)).append(inner::without_word(line.level, line.text)); }

}  // namespace

std::string clean_text(const CleanLine& line) {
    return with_seconds(line.after, with_word(line));
}

std::vector<CleanLine> clean_before(double time, size_t most) {
    std::vector<CleanLine> lines;
    inner::CleanMemory now = inner::clean_memory(time, most);
    if (now.whole) return std::move(now.lines);               // the moment lies in this run
    inner::clean_flush();
    std::string found;
    for (const File& f : files(Kind::Clean)) {                // the last one that was begun before it
        const double at = begun(f.name);
        if (at > 0.0 && at <= time + 1.0 && (found.empty() || at > begun(found))) found = f.name;
    }
    std::string text, err;
    if (found.empty() || !read(Kind::Clean, found, 0, text, err)) return std::move(now.lines);
    const double start = begun(found) - begun_at(text);
    walk(text, [&](const std::string&, double after, std::string_view rest) {
        if (start + after > time + 0.1) return;               // (the name of a file knows whole seconds: a line may seem up to one second earlier than it was)
        CleanLine l;
        l.after = after;
        for (const console::Level level : {console::Level::Warning, console::Level::Error})
            if (const std::string_view word = inner::word_of(level); rest.substr(0, word.size()) == word) rest.remove_prefix(word.size()), l.level = level;
        l.text = rest;
        lines.push_back(std::move(l));
    });
    if (lines.size() > most) lines.erase(lines.begin(), lines.end() - static_cast<std::ptrdiff_t>(most));
    return lines;
}

std::string clean_day(const std::string& day, size_t most) {
    inner::clean_flush();
    std::string out;
    double start = -1e18, until = -1.0, base = 0.0;           // of the run whose lines were added last: when it began, its newest line, and what counts as 0 in it
    // The lines of a file, or of the memory. When it was begun in the middle of a run, it has lines in it which the file before it has as well.
    const auto add = [&](double of, double begun, double after, std::string_view rest, double covered) {
        if (after < begun && after <= covered) return;
        if (std::fabs(of - start) > 3.0) {
            if (!out.empty()) out += "-- started again --\n";
            start = of, until = -1.0, base = day_of(of) < day ? after : 0.0;
        }
        (out += with_seconds(after - base, rest)) += '\n';
        until = std::max(until, after);
    };
    const auto covered = [&](double of) { return std::fabs(of - start) > 3.0 ? -1.0 : until; };
    std::vector<File> all = files(Kind::Clean);
    std::sort(all.begin(), all.end(), [](const File& a, const File& b) { return a.name < b.name; });
    for (const File& f : all) {
        if (f.name.compare(0, kDay, day) > 0 || (!f.recording && day_of(f.time) < day)) continue;
        std::string text, err;
        if (!read(Kind::Clean, f.name, 0, text, err)) continue;
        const double at = begun_at(text), of = begun(f.name) - at, before = covered(of);
        walk(text, [&](const std::string& d, double after, std::string_view rest) { if (d == day) add(of, at, after, rest, before); });
    }
    const inner::CleanMemory now = inner::clean_memory(1e18, kKept);                           // perhaps no log is kept, or not of all of it
    const double before = covered(now.began) + 0.05;          // (the files have tenths of a second)
    for (const CleanLine& l : now.lines)
        if (day_of(now.began + l.after) == day) add(now.began, 1e18, l.after, with_word(l), before);
    if (out.size() <= most) return out;
    const size_t half = most / 2, head = out.rfind('\n', half), tail = out.find('\n', out.size() - half);
    const size_t begin = head == std::string::npos ? 0 : head + 1, end = tail == std::string::npos ? out.size() : tail + 1;
    const auto left = std::count(out.begin() + static_cast<std::ptrdiff_t>(begin), out.begin() + static_cast<std::ptrdiff_t>(end), '\n');
    return out.substr(0, begin) + "... " + console::grouped(left) + " lines are left out here ...\n" + out.substr(end);
}

std::vector<std::string> clean_days() {
    std::vector<std::string> days;
    for (const File& f : files(Kind::Clean)) {                // from the day in its name to that of its last line
        const double from = begun(f.name), to = f.recording ? inner::now() : f.time;
        for (double t = from; from > 0.0; t += 86400.0) {
            days.push_back(day_of(std::min(t, std::max(to, from))));
            if (t >= to) break;
        }
    }
    if (const inner::CleanMemory now = inner::clean_memory(1e18, 1); !now.lines.empty()) days.push_back(day_of(now.began + now.lines.back().after));
    std::sort(days.begin(), days.end(), std::greater<>());
    days.erase(std::unique(days.begin(), days.end()), days.end());
    return days;
}

}  // namespace bfuzed::runlog
