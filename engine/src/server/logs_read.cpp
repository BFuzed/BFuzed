#include "server/logs_read.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include "util/fault.hpp"

namespace bfuzed {
namespace {
std::string_view next_line(std::string_view& text) {          // without its end
    const size_t end = text.find('\n');
    std::string_view line = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    return line;
}

bool digits(std::string_view s, size_t at, size_t n, int& v) {
    if (s.size() < at + n) return false;
    v = 0;
    for (size_t i = at; i < at + n; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + (s[i] - '0');
    }
    return true;
}

struct Date { int year = 1970, month = 1, day = 1; };
bool read_date(std::string_view s, Date& d) {                 // "YYYY-MM-DD" at the beginning
    Date r;
    if (!digits(s, 0, 4, r.year) || s[4] != '-' || !digits(s, 5, 2, r.month) || s.size() < 8 || s[7] != '-' || !digits(s, 8, 2, r.day)) return false;
    d = r;
    return true;
}
bool read_clock(std::string_view s, char between, int (&v)[3]) { return digits(s, 0, 2, v[0]) && s.size() > 2 && s[2] == between && digits(s, 3, 2, v[1]) && s.size() > 5 && s[5] == between && digits(s, 6, 2, v[2]); }

double time_of(const Date& d, const int (&clock)[3]) {
    std::tm t{};
    t.tm_year = d.year - 1900, t.tm_mon = d.month - 1, t.tm_mday = d.day, t.tm_hour = clock[0], t.tm_min = clock[1], t.tm_sec = clock[2], t.tm_isdst = -1;
    const std::time_t at = std::mktime(&t);
    return at < 0 ? 0.0 : static_cast<double>(at);
}

// "14:05:33.120  WARNING  text". What has no time belongs to the line before it.
void read_line(std::string_view s, const Date& day, double before, runlog::Line& l) {
    int clock[3], milli = 0;
    l.time = before;
    l.level = console::Level::Info;
    if (read_clock(s, ':', clock) && s.size() > 13 && s[8] == '.' && digits(s, 9, 3, milli) && s.substr(12, 2) == "  ") {
        l.time = time_of(day, clock) + milli / 1000.0;
        s.remove_prefix(14);
        for (const auto& [word, level] : {std::pair{std::string_view("WARNING  "), console::Level::Warning}, std::pair{std::string_view("ERROR    "), console::Level::Error}})
            if (s.substr(0, word.size()) == word) s.remove_prefix(word.size()), l.level = level;
    }
    l.text = std::string(s);
}

bool is_day(std::string_view line, Date& d) { return line.size() == 16 && line.substr(0, 3) == "-- " && line.substr(13) == " --" && read_date(line.substr(3), d); }

std::vector<std::string> pieces(const std::string& s) {       // a thing in each line
    std::vector<std::string> all;
    std::string_view rest = s;
    while (!rest.empty())
        if (const std::string_view l = next_line(rest); !l.empty()) all.emplace_back(l);
    return all;
}

// The head of an error file: names in the first column, further lines of a value below its first.
std::vector<std::pair<std::string, std::string>> read_rows(std::string_view& text) {
    std::vector<std::pair<std::string, std::string>> rows;
    while (!text.empty()) {
        std::string_view line = next_line(text);
        if (line.empty()) break;
        const size_t indent = std::min(line.find_first_not_of(' '), line.size());
        if (indent > 0) {
            if (!rows.empty()) (rows.back().second += '\n') += line.substr(std::min(indent, runlog::inner::kColumn));
            continue;
        }
        const size_t gap = std::min(line.find("  "), line.size());
        rows.emplace_back(std::string(line.substr(0, gap)), std::string(line.substr(std::min(line.find_first_not_of(' ', gap), line.size()))));
    }
    return rows;
}

}  // namespace

RunPage read_run(std::string_view text, uint64_t before, size_t limit) {
    RunPage page;
    Date day;
    next_line(text);                                          // the program
    if (!read_date(text, day)) return page;
    next_line(text);
    next_line(text);
    if (int clock[3]; !read_clock(text, ':', clock)) read_rows(text);                            // the facts of the run
    // where each hundredth line begins is not worth keeping: a whole file is counted in some milliseconds
    struct At { std::string_view line; Date day; uint64_t n; };
    std::vector<At> last;                                     // a ring of the lines that may be wanted
    last.reserve(std::min<size_t>(limit, 4096));
    size_t next = 0;
    double time = 0.0;
    while (!text.empty()) {
        const std::string_view line = next_line(text);
        if (is_day(line, day)) continue;
        if (line.empty() && text.empty()) break;
        ++page.count;
        if (limit == 0 || (before != 0 && page.count >= before)) continue;
        if (last.size() < limit) last.push_back({line, day, page.count});
        else last[next] = {line, day, page.count}, next = (next + 1) % limit;
    }
    for (size_t i = 0; i < last.size(); ++i) {
        const At& at = last[(next + i) % last.size()];
        runlog::Line l;
        l.n = at.n;
        l.engine = false;
        read_line(at.line, at.day, time, l);
        time = l.time;
        page.lines.push_back(std::move(l));
    }
    return page;
}

double begun(const std::string& name) {
    Date d;
    int clock[3];
    return name.size() > 19 && read_date(name, d) && name[10] == '_' && read_clock(std::string_view(name).substr(11), '-', clock) ? time_of(d, clock) : 0.0;
}

bool read_error(std::string_view text, ErrorFile& f) {
    f = ErrorFile();
    if (!fault::read_head(text, f.title, f.message, f.model)) return false;
    next_line(text), next_line(text);
    Date day;
    for (const auto& [name, value] : read_rows(text)) {
        int clock[3];
        if (name == "When" && read_date(value, day) && value.size() > 11 && read_clock(std::string_view(value).substr(11), ':', clock)) f.time = time_of(day, clock);
        if (name == "Requests") f.requests = pieces(value);
        if (name == "Settings") f.settings = pieces(value);
    }
    double time = f.time;
    bool log = false;
    while (!text.empty()) {
        const std::string_view line = next_line(text);
        if (line == "The last lines of the log") { log = true; continue; }
        if (line.substr(0, 9) == "Again at ") { ++f.times; continue; }
        if (!log || line.empty() || is_day(line, day)) continue;
        runlog::Line l;
        l.n = f.lines.size() + 1;
        l.engine = false;
        read_line(line, day, time, l);
        time = l.time;
        f.lines.push_back(std::move(l));
    }
    return true;
}

WayOut way_out(const ErrorFile& f, const std::string& level) {
    using Key = Note::Key;
    const std::string model = level.empty() ? std::string() : "#models/" + level.substr(0, level.find('/'));
    const Key none{}, load = level.empty() ? none : Key{Key::Call, "Load again", "/v1/load", JsonObject()("model", level)("wait", false).str()};
    const Key smaller = model.empty() ? none : Key{Key::Go, "Choose a smaller level", model, ""}, files = model.empty() ? none : Key{Key::Go, "Show the files", model, ""};
    const Key context{Key::Go, "Context length", "#settings/max-seq", ""}, port{Key::Go, "Change port", "#api/port", ""}, requests{Key::Go, "All requests", "#activity/requests", ""}, downloads{Key::Go, "Show the download", "#models/downloads", ""};
    const struct { const char* title; const char* advice; std::vector<Key> keys; } kWays[] = {
        {"The engine stopped unexpectedly", "The next request loads the model again. If it happens again: test the RAM of this computer, and set the GPU back to its normal clock.", {load}},
        {"BFuzed stopped unexpectedly", "It runs again now. If it happens again: test the RAM of this computer, and send this error.", {}},
        {"Not enough VRAM", "Close programs that use the GPU, shorten the context, or choose a smaller level.", {smaller, context}},
        {"Not enough RAM", "Close programs that use much RAM, or choose a smaller level.", {smaller}},
        {"Damaged model file", "A repair downloads only the damaged parts again.", {files}},
        {"Model file not found", "It was moved or deleted, or its drive is not connected.", {files}},
        {"Drive error", "The drive did not deliver the file. Check its cable and its state, or move the models to another drive.", {files}},
        {"Damaged weights in memory", "Load the model again. If it happens again, test the RAM of this computer.", {load}},
        {"GPU error", "Restart this computer. If it happens again: set the GPU back to its normal clock, and install its driver again.", {}},
        {"Port is taken", "Another program uses the port.", {port}},
        {"Request failed", "Only this request was concerned.", {requests}},
        {"Model did not load", "Nothing is loaded again by itself until something has changed.", {load}},
        {"Update failed", "The version from before runs, with everything as it was.", {Key{Key::Go, "Show the update", "#settings/about", ""}}},
        {"Download failed", "What has arrived is kept. Try it again later; if it stops again, send this error.", {downloads}},
        {"Damaged download", "Only the damaged parts are fetched again when you try it again. If it stops again, send this error.", {downloads}},
        {"Page error", "Load the page again. Everything else goes on.", {}},
        {"Server error", "BFuzed itself had a problem and went on. If it happens again, send this error.", {}},
        {"Engine error", "Load the model again. If it happens again, send this error.", {load}}};
    for (const auto& w : kWays)
        if (f.title == w.title) {
            WayOut out{w.advice, w.keys};
            std::erase_if(out.keys, [](const Key& k) { return k.text.empty(); });
            return out;
        }
    return {};
}

std::string for_a_report(std::string_view text) {
    std::string s(text);
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    const std::string own = home ? home : "";
    const size_t name = own.find_last_of("/\\");
    if (name == std::string::npos || name + 1 >= own.size() || own.size() < 5) return s;
    const auto same = [](char a, char b) {
#ifdef _WIN32
        if (a == '/') a = '\\';
        if (b == '/') b = '\\';
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
#else
        return a == b;
#endif
    };
    for (auto at = s.begin(); (at = std::search(at, s.end(), own.begin(), own.end(), same)) != s.end();) {
        const size_t begins = static_cast<size_t>(at - s.begin()), end = begins + own.size();
        if (end < s.size() && (std::isalnum(static_cast<unsigned char>(s[end])) || s[end] == '-' || s[end] == '_')) { ++at; continue; }                        // another, longer name
        s.replace(begins + name + 1, own.size() - name - 1, "(user)");
        at = s.begin() + static_cast<std::ptrdiff_t>(begins + name + 1);
    }
    return s;
}

}  // namespace bfuzed
