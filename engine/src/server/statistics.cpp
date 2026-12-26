#include "server/statistics.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "chat_format.hpp"
#include "product.hpp"
#include "serve/request_book.hpp"
#include "serve/utf8.hpp"
#include "platform/file_facts.hpp"
#include "util/console.hpp"
#include "util/json_out.hpp"
#include "util/whole_file.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
constexpr int kVersion = 1;                                   // of the lines
constexpr double kEnoughOutput = 50, kEnoughPrompt = 500;     // tokens: fewer say nothing about a speed
constexpr double kLongPrompt = 1000;                          // tokens that were read at once: with fewer the start of the engine counts more than its speed
constexpr size_t kNames = 50;                                 // clients that stay apart in a month
constexpr size_t kParts = 12;                                 // clients or models that a step tells apart
constexpr int kMonthsByHour = 1;                              // besides the present one
constexpr const char* kOther = "Other";

// ---------------------------------------------------------------------------------------------------------------- days and hours

using Day = int64_t;                                          // since 1970, by the clock on the wall

Day day_of(int year, unsigned month, unsigned day) {
    return std::chrono::sys_days(std::chrono::year(year) / std::chrono::month(month) / std::chrono::day(day)).time_since_epoch().count();
}
std::chrono::year_month_day date_of(Day d) { return std::chrono::sys_days(std::chrono::days(d)); }

std::string day_text(Day d) {
    const auto date = date_of(d);
    char b[40];
    std::snprintf(b, sizeof(b), "%04d-%02u-%02u", static_cast<int>(date.year()), static_cast<unsigned>(date.month()), static_cast<unsigned>(date.day()));
    return b;
}
std::optional<Day> day_from(std::string_view s) {             // "YYYY-MM-DD", whatever stands behind it
    if (s.size() < 10 || s[4] != '-' || s[7] != '-') return std::nullopt;
    int v[3] = {};
    constexpr struct { size_t at, n; } kPieces[] = {{0, 4}, {5, 2}, {8, 2}};
    for (int i = 0; i < 3; ++i)
        for (size_t k = 0; k < kPieces[i].n; ++k) {
            const char c = s[kPieces[i].at + k];
            if (c < '0' || c > '9') return std::nullopt;
            v[i] = v[i] * 10 + (c - '0');
        }
    const std::chrono::year_month_day date{std::chrono::year(v[0]), std::chrono::month(static_cast<unsigned>(v[1])), std::chrono::day(static_cast<unsigned>(v[2]))};
    if (!date.ok()) return std::nullopt;
    return std::chrono::sys_days(date).time_since_epoch().count();
}
int weekday(Day d) { return static_cast<int>(((d % 7) + 11) % 7); }                             // 0: Sunday; 1 January 1970 was a Thursday

struct Local { Day day = 0; int hour = 0, minute = 0, second = 0, offset = 0; };                // offset: minutes from UTC

void look_at_zone() {                                         // the user may have travelled
#ifdef _WIN32
    _tzset();
#else
    ::tzset();
#endif
}
Local local_of(double time) {
    const std::time_t t = static_cast<std::time_t>(std::floor(time));
    std::tm l{};
#ifdef _WIN32
    localtime_s(&l, &t);
#else
    localtime_r(&t, &l);
#endif
    Local r;
    r.day = day_of(l.tm_year + 1900, static_cast<unsigned>(l.tm_mon + 1), static_cast<unsigned>(l.tm_mday));
    r.hour = l.tm_hour, r.minute = l.tm_min, r.second = l.tm_sec;
    r.offset = static_cast<int>((r.day * 86400 + r.hour * 3600 + r.minute * 60 + r.second - static_cast<int64_t>(t)) / 60);
    return r;
}
double midnight(Day d) {
    const auto date = date_of(d);
    std::tm l{};
    l.tm_year = static_cast<int>(date.year()) - 1900;
    l.tm_mon = static_cast<int>(static_cast<unsigned>(date.month())) - 1;
    l.tm_mday = static_cast<int>(static_cast<unsigned>(date.day()));
    l.tm_isdst = -1;
    return static_cast<double>(std::mktime(&l));
}
// "2026-12-25T18+02:00": the hour on the wall and how far it is from UTC, so that the hour that comes twice in autumn is two hours.
std::string hour_text(const Local& l) {
    char b[48];
    std::snprintf(b, sizeof(b), "T%02d%c%02d:%02d", l.hour, l.offset < 0 ? '-' : '+', std::abs(l.offset) / 60, std::abs(l.offset) % 60);
    return day_text(l.day) + b;
}
std::string minute_text(const Local& l) {
    char b[48];
    std::snprintf(b, sizeof(b), "T%02d:%02d%c%02d:%02d", l.hour, l.minute, l.offset < 0 ? '-' : '+', std::abs(l.offset) / 60, std::abs(l.offset) % 60);
    return day_text(l.day) + b;
}
bool has_hour(std::string_view at) { return at.size() > 13 && at[10] == 'T'; }
int hour_in(std::string_view at) { return (at[11] - '0') * 10 + (at[12] - '0'); }

// A clock that shows a time long before this program was made is not set (its battery is empty, the computer has no network yet).
bool plausible(double time) { return time >= static_cast<double>(day_of(2026, 1, 1)) * 86400.0 && time < 1e11; }

// ---------------------------------------------------------------------------------------------------------------- figures

std::string short_number(double v) {                          // four digits that count
    const int before = v > 0 ? static_cast<int>(std::floor(std::log10(v))) + 1 : 1;
    return json_text(v, std::clamp(4 - before, 0, 9));
}

// How often which value came, in steps of 9 %: enough for a middle value, and small enough to keep. A step knows the mean of what fell into it, so a value that comes again and again is kept as it is.
class Spread {
public:
    void add(double value, double times = 1.0) {
        if (!(value > 0.0) || !std::isfinite(value) || !(times > 0.0)) return;
        Step& s = steps_[static_cast<int>(std::floor(8.0 * std::log2(value)))];
        s.mean += (value - s.mean) * times / (s.n + times);
        s.n += times;
    }
    void add(const Spread& o) { for (const auto& [k, s] : o.steps_) add(s.mean, s.n); }
    bool empty() const { return steps_.empty(); }
    uint64_t count() const {
        double n = 0.0;
        for (const auto& [k, s] : steps_) n += s.n;
        return static_cast<uint64_t>(std::llround(n));
    }
    void take_away(const Spread& o) {                         // a part of what is in here
        for (const auto& [k, s] : o.steps_) {
            const auto it = steps_.find(k);
            if (it == steps_.end()) continue;
            const double left = it->second.n - s.n;
            if (left < 0.5) { steps_.erase(it); continue; }
            it->second.mean = std::clamp((it->second.mean * it->second.n - s.mean * s.n) / left, std::exp2(k / 8.0), std::exp2((k + 1) / 8.0));
            it->second.n = left;
        }
    }
    double at(double share) const {                           // 0.5: half of them are below
        double all = 0.0, seen = 0.0;
        for (const auto& [k, s] : steps_) all += s.n;
        const double rank = share * (all - 1.0);              // 0: the first one
        double last = 0.0;
        for (const auto& [k, s] : steps_) {
            if (rank < seen) return last + (s.mean - last) * (rank - (seen - 1.0));             // between two steps: in a straight line
            if (rank <= seen + s.n - 1.0) {                   // in a step its values lie evenly around their mean
                const double low = std::exp2(k / 8.0), high = std::exp2((k + 1) / 8.0), place = s.n > 1.0 ? (rank - seen) / (s.n - 1.0) - 0.5 : 0.0;
                return std::clamp(s.mean + place * (high - low) * (s.n - 1.0) / (s.n + 1.0), low, high);
            }
            seen += s.n;
            last = s.mean;
        }
        return last;
    }
    std::string text() const {
        JsonObject o;
        for (const auto& [k, s] : steps_) o(short_number(s.mean), s.n, 0);
        return o.str();
    }
    void coarser() {                                          // two steps become one
        std::map<int, Step> all;
        for (const auto& [k, s] : steps_) {
            Step& to = all[k - (k & 1)];
            to.mean += (s.mean - to.mean) * s.n / (to.n + s.n);
            to.n += s.n;
        }
        steps_ = std::move(all);
    }
    void read(const Json& j) {
        for (const auto& [value, n] : j.o)
            if (n.type == Json::Num) add(std::strtod(value.c_str(), nullptr), std::strtod(n.s.c_str(), nullptr));
    }

private:
    struct Step { double n = 0.0, mean = 0.0; };
    std::map<int, Step> steps_;
};

struct Sums {
    double requests = 0, failed = 0, cancelled = 0, refused = 0, length = 0;
    double prompt = 0, cached = 0, output = 0, reasoning = 0;
    double waited = 0, prefill_seconds = 0, output_seconds = 0;
    double replies = 0, read = 0;                             // replies: of so many requests there was at least one token; read: so much of their prompts was not in the prompt cache
    double long_read = 0, long_seconds = 0;                   // the same of those that had much to read
    double best_output = 0, best_prefill = 0;                 // the fastest ones
    Spread outputs, prefills, firsts;                         // tokens a second; seconds until the first token
    // of the engine, whoever asked: seconds in which at least one request was worked on, or written
    double working = 0, writing = 0;
    double loads = 0, failed_loads = 0, load_seconds = 0, loaded_seconds = 0;
    // for reports about a day (report()): kept as long as the hours are
    double tools = 0, full = 0, gone = 0;                     // of the requests: ended with a call; of `length`: the context was full; of `cancelled`: the client has left
    double largest_prompt = 0;                                // tokens
    double drafted = 0, kept = 0;                             // tokens that a draft had proposed, and those of them that became part of a reply
    Spread prompts, load_times;                               // tokens; seconds
    Spread among4, among8, among_more;                        // the part of `outputs` that had one to three others beside it, up to seven, more
    double context = 0, parallel = 0, vram = 0, ram = 0;      // how the level ran: the largest of each
    std::string settings;                                     // and the settings that were not Auto, by their titles; as JSON

    void add(const Sums& o);
    void for_good();                                          // without what only a report of these days would need
    bool any() const;
};

constexpr struct Field { const char* name; double Sums::*at; bool best; } kFields[] = {
    {"requests", &Sums::requests, false}, {"failed", &Sums::failed, false}, {"cancelled", &Sums::cancelled, false}, {"refused", &Sums::refused, false}, {"length", &Sums::length, false},
    {"prompt", &Sums::prompt, false}, {"cached", &Sums::cached, false}, {"output", &Sums::output, false}, {"reasoning", &Sums::reasoning, false}, {"waited", &Sums::waited, false},
    {"prefill_seconds", &Sums::prefill_seconds, false}, {"output_seconds", &Sums::output_seconds, false}, {"replies", &Sums::replies, false}, {"read", &Sums::read, false},
    {"long_read", &Sums::long_read, false}, {"long_seconds", &Sums::long_seconds, false}, {"best_output", &Sums::best_output, true}, {"best_prefill", &Sums::best_prefill, true},
    {"working", &Sums::working, false}, {"writing", &Sums::writing, false}, {"loads", &Sums::loads, false}, {"failed_loads", &Sums::failed_loads, false}, {"load_seconds", &Sums::load_seconds, false},
    {"loaded_seconds", &Sums::loaded_seconds, false}, {"tool_calls", &Sums::tools, false}, {"context_full", &Sums::full, false}, {"client_left", &Sums::gone, false}, {"largest_prompt", &Sums::largest_prompt, true},
    {"drafted", &Sums::drafted, false}, {"drafted_kept", &Sums::kept, false}, {"context", &Sums::context, true}, {"parallel", &Sums::parallel, true}, {"vram", &Sums::vram, true}, {"ram", &Sums::ram, true}};
constexpr struct SpreadField { const char* name; Spread Sums::*at; } kSpreads[] = {{"output_speeds", &Sums::outputs}, {"prefill_speeds", &Sums::prefills}, {"first_tokens", &Sums::firsts},
    {"prompt_sizes", &Sums::prompts}, {"load_times", &Sums::load_times}, {"output_speeds_2_to_4", &Sums::among4}, {"output_speeds_5_to_8", &Sums::among8}, {"output_speeds_9_and_more", &Sums::among_more}};

void Sums::add(const Sums& o) {
    for (const Field& f : kFields) this->*f.at = f.best ? std::max(this->*f.at, o.*f.at) : this->*f.at + o.*f.at;
    for (const SpreadField& f : kSpreads) (this->*f.at).add(o.*f.at);
    if (!o.settings.empty()) settings = o.settings;
}
void Sums::for_good() {
    for (Spread* s : {&prompts, &load_times, &among4, &among8, &among_more}) *s = Spread();
    tools = full = gone = largest_prompt = drafted = kept = context = parallel = vram = ram = 0.0;
    settings.clear();
}
bool Sums::any() const {
    return std::any_of(std::begin(kFields), std::end(kFields), [this](const Field& f) { return this->*f.at != 0.0; });
}

// ---------------------------------------------------------------------------------------------------------------- lines

struct Key {
    std::string at;                                           // "YYYY-MM-DDT18+02:00" or "YYYY-MM-DD"; empty: when the clock was wrong
    std::string model, client, api;                           // no api: the engine's own figures
    bool test = false;
    auto operator<=>(const Key&) const = default;
};
using Rows = std::map<Key, Sums>;
struct Mark { std::string at, what, value, text, model; };

std::string line_of(const Key& k, const Sums& s) {
    JsonObject o;
    o("at", k.at);                                            // first: whoever looks for some days need not read the rest of the line
    if (!k.model.empty()) o("model", k.model);
    if (!k.client.empty()) o("client", k.client);
    if (!k.api.empty()) o("api", k.api);
    if (k.test) o("test", true);
    for (const Field& f : kFields)
        if (const double v = s.*f.at; v != 0.0) o(f.name, v);
    for (const SpreadField& f : kSpreads)
        if (!(s.*f.at).empty()) o(f.name, Raw{(s.*f.at).text()});
    if (!s.settings.empty()) o("settings", Raw{s.settings});
    return o.str();
}
std::string line_of(const Mark& m) {
    JsonObject o;
    o("at", m.at)("mark", m.what)("value", m.value)("text", m.text);
    if (!m.model.empty()) o("model", m.model);
    return o.str();
}

struct Line {
    Key key;
    Sums sums;
    std::optional<Mark> mark;
};
bool good_time(const std::string& at) { return at.empty() || (day_from(at) && (at.size() == 10 || has_hour(at))); }

bool read_line(const Json& j, Line& l) {
    const auto text = [&j](const char* name) { const Json* v = j.get(name); return v && v->is_str() ? v->s : std::string(); };
    if (j.type != Json::Obj || !j.get("at")) return false;
    l = Line();
    l.key.at = text("at");
    if (!good_time(l.key.at)) return false;
    l.key.model = text("model");
    if (const Json* m = j.get("mark")) {
        if (!m->is_str() || l.key.at.empty()) return false;
        l.mark = Mark{l.key.at, m->s, text("value"), text("text"), l.key.model};
        return true;
    }
    l.key.client = text("client");
    l.key.api = text("api");
    if (const Json* t = j.get("test")) l.key.test = t->type == Json::Bool && t->b;
    for (const auto& [name, v] : j.o) {
        if (v.type == Json::Num) {
            for (const Field& f : kFields)
                if (name == f.name) {
                    const double x = std::strtod(v.s.c_str(), nullptr);
                    if (std::isfinite(x) && x >= 0.0) l.sums.*f.at = x;
                    break;
                }
        } else if (v.type == Json::Obj) {
            for (const SpreadField& f : kSpreads)
                if (name == f.name) (l.sums.*f.at).read(v);
            if (name == "settings") l.sums.settings = json_dumps(v);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- files

fs::path path_of(const std::string& s) { return fs::path(reinterpret_cast<const char8_t*>(s.c_str())); }

std::string month_of(const std::string& at) { return at.empty() ? "undated" : at.substr(0, 7); }
int month_number(const std::string& month) { return std::atoi(month.substr(0, 4).c_str()) * 12 + std::atoi(month.substr(5, 2).c_str()); }

// Only one program changes the files at a time. It is held for some milliseconds.
class FolderLock {
public:
    explicit FolderLock(const std::string& dir) {
        const fs::path file = path_of(dir) / "lock";
        for (int tries = 0; tries < 200 && !held(); ++tries) {
            if (tries) std::this_thread::sleep_for(std::chrono::milliseconds(10));
#ifdef _WIN32
            h_ = CreateFileW(file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
            if (held()) break;
            const DWORD e = GetLastError();
            others_ = e == ERROR_SHARING_VIOLATION || e == ERROR_ACCESS_DENIED || e == ERROR_DELETE_PENDING;
            why_ = others_ ? "another program holds the folder" : e == ERROR_DISK_FULL ? "the drive is full" : e == ERROR_PATH_NOT_FOUND ? "the folder cannot be made" : "Windows error " + std::to_string(e);
            if (!others_) break;
#else
            fd_ = ::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
            if (fd_ < 0) { why_ = errno == ENOSPC || errno == EDQUOT ? "the drive is full" : std::strerror(errno); break; }
            if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) break;
            others_ = true;
            why_ = "another program holds the folder";
            const bool taken = errno == EWOULDBLOCK;
            if (!taken) break;                                // a drive that knows no locks: then there is nobody else either, as far as can be told
            ::close(fd_);
            fd_ = -1;
#endif
        }
    }
    ~FolderLock() {
#ifdef _WIN32
        if (held()) CloseHandle(h_);
#else
        if (held()) ::close(fd_);
#endif
    }
    FolderLock(const FolderLock&) = delete;
    FolderLock& operator=(const FolderLock&) = delete;
    bool held() const {
#ifdef _WIN32
        return h_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }
    const std::string& why() const { return why_; }           // it is not held
    bool by_others() const { return !held() && others_; }

private:
    bool others_ = false;
    std::string why_;
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

std::string head_line(bool by_day, Day tidied) {
    JsonObject o;
    o("version", kVersion)("about", std::string(kProductName) + ": sums of requests, a line for each " + (by_day ? "day" : "hour") + ", model, client and kind of API. No questions, no answers.")("by", by_day ? "day" : "hour")(
        "tidied", day_text(tidied));
    return o.str() + "\n";
}
struct Head { int version = 0; bool by_day = false; std::string tidied; };
Head read_head(const std::string& line) {
    Head h;
    Json j;
    std::string err;
    if (!json_parse(line, j, err) || j.type != Json::Obj) return h;
    const Json *v = j.get("version"), *by = j.get("by"), *t = j.get("tidied");
    if (v && v->type == Json::Num) h.version = std::atoi(v->s.c_str());
    h.by_day = by && by->is_str() && by->s == "day";
    if (t && t->is_str()) h.tidied = t->s;
    return h;
}

// Behind what is there. A last line that was cut off (a power cut) stays alone: a new one begins.
bool append_lines(const fs::path& file, const std::string& head, const std::string& lines, std::string& err) {
#ifdef _WIN32
    HANDLE f = INVALID_HANDLE_VALUE;
    for (int tries = 0; tries < 40; ++tries) {                // a virus scanner has it for a moment
        f = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f != INVALID_HANDLE_VALUE || GetLastError() != ERROR_SHARING_VIOLATION) break;
        Sleep(25);
    }
    const auto fail = [&] {
        const DWORD e = GetLastError();
        err = e == ERROR_DISK_FULL || e == ERROR_HANDLE_DISK_FULL ? "the drive is full" : "Windows error " + std::to_string(e);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
        return false;
    };
    LARGE_INTEGER size{};
    if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &size)) return fail();
    std::string text = size.QuadPart == 0 ? head : "";
    DWORD n = 0;
    if (size.QuadPart > 0) {
        LARGE_INTEGER last{};
        last.QuadPart = size.QuadPart - 1;
        char c = 0;
        if (!SetFilePointerEx(f, last, nullptr, FILE_BEGIN) || !ReadFile(f, &c, 1, &n, nullptr)) return fail();
        if (c != '\n') text = "\n";
    }
    text += lines;
    if (!SetFilePointerEx(f, size, nullptr, FILE_BEGIN)) return fail();
    if (!WriteFile(f, text.data(), static_cast<DWORD>(text.size()), &n, nullptr) || n != text.size() || !FlushFileBuffers(f)) {
        const DWORD e = GetLastError();
        if (SetFilePointerEx(f, size, nullptr, FILE_BEGIN)) SetEndOfFile(f);                    // all of it or nothing, else half of it would be counted twice
        SetLastError(e);
        return fail();
    }
    CloseHandle(f);
    return true;
#else
    const int f = ::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    const auto fail = [&] {
        err = errno == ENOSPC || errno == EDQUOT ? "the drive is full" : std::strerror(errno);
        if (f >= 0) ::close(f);
        return false;
    };
    struct stat s {};
    if (f < 0 || ::fstat(f, &s) != 0) return fail();
    std::string text = s.st_size == 0 ? head : "";
    if (s.st_size > 0) {
        char c = 0;
        if (::pread(f, &c, 1, s.st_size - 1) != 1) return fail();
        if (c != '\n') text = "\n";
    }
    text += lines;
    for (size_t at = 0; at < text.size();) {
        const ssize_t n = ::pwrite(f, text.data() + at, text.size() - at, s.st_size + static_cast<off_t>(at));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            const int e = errno;
            if (::ftruncate(f, s.st_size) != 0) {}
            errno = e;
            return fail();
        }
        at += static_cast<size_t>(n);
    }
    if (::fsync(f) != 0) return fail();
    ::close(f);
    return true;
#endif
}

// `f` gets every line of a file without its end; false ends it.
template <class F>
void each_line(const std::string& text, F&& f) {
    for (size_t at = 0; at < text.size();) {
        const size_t end = std::min(text.find('\n', at), text.size());
        if (end > at && !f(std::string_view(text).substr(at, end - at))) return;
        at = end + 1;
    }
}

// ---------------------------------------------------------------------------------------------------------------- names

std::string clean_name(std::string_view s) {
    std::string r;
    for (const char c : sanitize_utf8(std::string(s))) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 32 || u == 127) continue;
        if (c == ' ' && (r.empty() || r.back() == ' ')) continue;
        r += c;
    }
    size_t letters = 0, at = 0;                               // cut between two letters, not in the middle of one
    while (at < r.size() && letters < 40) {
        ++at, ++letters;
        while (at < r.size() && (static_cast<unsigned char>(r[at]) & 0xC0) == 0x80) ++at;
    }
    r.resize(at);
    while (!r.empty() && r.back() == ' ') r.pop_back();
    return r;
}

// "Cline 3.2.1", "my-tool/0.4": without the version.
std::string without_version(std::string s) {
    const size_t cut = s.find_last_of(" /");
    if (cut == std::string::npos || cut == 0) return s;
    size_t v = cut + 1;
    if (v < s.size() && (s[v] == 'v' || s[v] == 'V')) ++v;
    const std::string_view tail = std::string_view(s).substr(v);
    if (tail.empty() || tail.find('.') == std::string_view::npos || tail.find_first_not_of("0123456789.") != std::string_view::npos) return s;
    s.resize(cut);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

std::string family_of(const std::string& model) { return model.substr(0, model.find('/')); }
std::string level_of(const std::string& model) { const size_t p = model.find('/'); return p == std::string::npos ? "" : model.substr(p + 1); }
bool model_fits(const std::string& wanted, const std::string& model) { return wanted.empty() || model == wanted || family_of(model) == wanted; }

Json text_json(const std::string& s) { Json j; j.type = Json::Str; j.s = s; return j; }

std::string percent_decoded(std::string_view s) {
    std::string r;
    for (size_t i = 0; i < s.size(); ++i) {
        const auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
        if (s[i] == '%' && i + 2 < s.size() && digit(s[i + 1]) >= 0 && digit(s[i + 2]) >= 0) r += static_cast<char>(digit(s[i + 1]) * 16 + digit(s[i + 2])), i += 2;
        else r += s[i] == '+' ? ' ' : s[i];
    }
    return r;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------- the object

struct Statistics::Impl : std::enable_shared_from_this<Statistics::Impl> {
    Impl(Timers& t, StatisticsOptions o) : timers(t), opt(std::move(o)) {}

    Timers& timers;
    const StatisticsOptions opt;

    std::mutex file_mu;                                       // the files, the notes; taken before `mu`
    std::string cleared;                                      // lines that were cleared last,
    double cleared_at = 0.0;
    Day tidy_day = -1;                                        // when this run has tidied up last
    bool told_trouble = false;

    std::mutex mu;                                            // what is in memory
    bool on = true;
    Rows fresh;                                               // not on the drive yet
    std::vector<Mark> fresh_marks;
    std::set<std::string> clients;                            // those that this run has seen
    struct Busy { std::vector<std::pair<double, double>> working, writing; };
    std::map<std::string, Busy> busy;                         // by model: the times that have been counted
    std::string model;                                        // the one that is loaded,
    double since = 0.0;                                       // rule_now(): until then its time has been counted
    Timers::Id due = 0;
    std::optional<std::pair<Day, Today>> day;                 // the sums of today
    std::pair<Day, Today> meanwhile;                          // what has come of a day since each() has taken what is not on the drive yet
    std::optional<std::pair<Day, std::map<std::string, Spread>>> speeds;                         // of the replies of each level in the last 30 days, as of this day
    bool have_notes = false;
    std::map<std::string, std::string> names, last;           // of clients: what the user calls them; of marks: the last value

    std::mutex writer_mu;
    std::thread writer;                                       // there while something is written: the drive may take its time, and nobody waits for it
    bool writes = false, again = false;
    std::atomic<bool> ends{false};

    double now() const { return opt.now ? opt.now() : wall_now(); }
    fs::path file(const std::string& month) const { return path_of(opt.dir) / (month + ".jsonl"); }
    std::string file_text(const std::string& month) const { const std::u8string s = file(month).u8string(); return std::string(s.begin(), s.end()); }
    std::string notes_file() const { const std::u8string s = (path_of(opt.dir) / "names.json").u8string(); return std::string(s.begin(), s.end()); }

    std::vector<std::string> months() const {                 // that there are files of, oldest first
        std::vector<std::string> all;
        std::error_code ec;
        for (const fs::directory_entry& e : fs::directory_iterator(path_of(opt.dir), ec)) {
            const std::string name = e.path().filename().string();
            if (name.size() == 13 && name.compare(7, 6, ".jsonl") == 0 && day_from(name.substr(0, 7) + "-01")) all.push_back(name.substr(0, 7));
        }
        std::sort(all.begin(), all.end());
        return all;
    }

    Head head_of(const std::string& month) const {            // without reading the rest
        std::ifstream f(file(month), std::ios::binary);
        std::string line;
        std::getline(f, line);
        return read_head(line);
    }

    // ---- notes: names and the last marks ----
    void read_notes() {                                       // mu is held
        if (have_notes) return;
        have_notes = true;
        std::string note;
        const Json j = read_own_json(notes_file(), note);
        if (!note.empty()) console::warn("%s\n", console::reason(note));
        const auto take = [&j](const char* name, std::map<std::string, std::string>& to) {
            if (const Json* o = j.get(name))
                for (const auto& [k, v] : o->o)
                    if (v.is_str()) to[k] = v.s;
        };
        take("names", names);
        take("last", last);
    }
    bool write_notes(std::string& err) {                      // mu is held
        const auto object = [](const std::map<std::string, std::string>& m) {
            JsonObject o;
            for (const auto& [k, v] : m) o(k, v);
            return o;
        };
        JsonObject o;
        o("version", kVersion)("names", object(names))("last", object(last));
        return write_whole(notes_file(), o.str() + "\n", err);
    }
    std::string shown(const std::string& client) const {
        const auto it = names.find(client);
        return it == names.end() ? client : it->second;
    }

    // ---- what happens; mu is held ----
    void later() {
        if (due) return;
        due = timers.after(opt.write_after, [w = weak_from_this()] { if (const auto p = w.lock()) p->time_is_up(); });
    }
    void time_is_up() {
        {
            const std::lock_guard<std::mutex> lock(mu);
            due = 0;
        }
        write_soon();
    }
    void write_soon() {
        const std::lock_guard<std::mutex> lock(writer_mu);
        if (ends) return;
        again = true;
        if (writes) return;
        if (writer.joinable()) writer.join();                 // it has ended already
        writes = true;
        writer = std::thread([this] {
            for (;;) {
                {
                    const std::lock_guard<std::mutex> l(writer_mu);
                    if (!again || ends) { writes = false; return; }
                    again = false;
                }
                write(false);
            }
        });
    }
    std::string client_name_of(const std::string& name) {
        const std::string c = clean_name(name);
        if (c.empty() || clients.count(c)) return c;
        if (clients.size() >= kNames) return kOther;          // one that calls itself something else each time
        clients.insert(c);
        return c;
    }
    // The part of from..to that was not counted yet. Requests end in the order of their ends, so what lies far behind is not touched any more.
    static double count_time(std::vector<std::pair<double, double>>& seen, double from, double to) {
        if (!(to > from)) return 0.0;
        double fresh = to - from;
        std::pair<double, double> all{from, to};
        std::erase_if(seen, [&](const std::pair<double, double>& s) {
            if (s.second < from || s.first > to) return false;
            fresh -= std::min(s.second, to) - std::max(s.first, from);
            all = {std::min(all.first, s.first), std::max(all.second, s.second)};
            return true;
        });
        seen.push_back(all);
        if (seen.size() > 256) seen.erase(seen.begin());
        return std::max(0.0, fresh);
    }
    Local time_of(double t, std::string& at) const {
        const Local l = local_of(t);
        at = plausible(t) ? hour_text(l) : "";
        return l;
    }

    void add(const FinishedRequest& r) {
        const std::lock_guard<std::mutex> lock(mu);
        if (!on) return;
        const double ended = r.ended > 0.0 ? r.ended : now();
        Key k;
        const Local l = time_of(ended, k.at);
        k.model = r.model;
        k.client = client_name_of(r.client);
        k.api = r.api.empty() ? "other" : r.api;
        k.test = r.test;
        Sums s;
        if (r.end == "refused") {
            s.refused = 1;
        } else {
            s.requests = 1;
            s.failed = r.end == "failed";
            s.cancelled = r.end == "cancelled" || r.end == "gone";
            s.length = r.end == "length" || r.end == "context";
            s.tools = r.end == "tool", s.full = r.end == "context", s.gone = r.end == "gone";
            s.largest_prompt = static_cast<double>(r.prompt), s.prompts.add(s.largest_prompt);
            s.prompt = static_cast<double>(r.prompt);
            s.cached = static_cast<double>(std::min(r.cached, r.prompt));
            s.output = static_cast<double>(r.output);
            s.reasoning = static_cast<double>(std::min(r.reasoning, r.output));
            s.drafted = static_cast<double>(r.drafted), s.kept = static_cast<double>(std::min(r.kept, r.drafted));
            s.waited = std::max(0.0, r.waited);
            if (r.output > 0) {
                s.replies = 1;
                s.read = s.prompt - s.cached;
                s.prefill_seconds = std::max(0.0, r.prefill_seconds);
                s.output_seconds = std::max(0.0, r.output_seconds);
                s.firsts.add(s.waited + s.prefill_seconds);
                if (s.prefill_seconds > 0.0) {
                    if (s.read >= kEnoughPrompt) s.best_prefill = s.read / s.prefill_seconds, s.prefills.add(s.best_prefill);
                    if (s.read >= kLongPrompt) s.long_read = s.read, s.long_seconds = s.prefill_seconds;
                }
                if (s.output_seconds > 0.0 && s.output >= kEnoughOutput) {
                    s.best_output = (s.output - 1) / s.output_seconds, s.outputs.add(s.best_output);
                    if (r.at_once >= 1.5) (r.at_once < 4.5 ? s.among4 : r.at_once < 8.5 ? s.among8 : s.among_more).add(s.best_output);
                }
            }
        }
        fresh[k].add(s);
        if (!r.test && s.output_seconds + s.prefill_seconds > 0.0) {
            Busy& b = busy[r.model];
            Sums e;
            e.working = count_time(b.working, ended - s.output_seconds - s.prefill_seconds, ended);
            e.writing = count_time(b.writing, ended - s.output_seconds, ended);
            if (e.any()) fresh[{k.at, r.model, "", "", false}].add(e);
        }
        if (day && day->first == l.day && !r.test) count_today(day->second, s);
        if (meanwhile.first == l.day && !r.test) count_today(meanwhile.second, s);
        if (speeds && !r.test && !s.outputs.empty()) speeds->second[r.model].add(s.outputs);
        later();
    }
    static void count_today(Today& t, const Sums& s) {
        t.requests += static_cast<uint64_t>(s.requests);
        t.refused += static_cast<uint64_t>(s.refused);
        t.prompt += static_cast<uint64_t>(s.prompt);
        t.output += static_cast<uint64_t>(s.output);
    }

    // The time the loaded model has lain in memory since it was counted last, by days.
    void count_loaded(Rows& to, bool for_good) {
        if (model.empty()) return;
        const double t = rule_now(), end = now();
        double from = end - std::max(0.0, t - since);
        while (from < end) {
            const Local l = local_of(from);
            const double until = std::min(end, from + 86400.0 - (l.hour * 3600 + l.minute * 60 + l.second));
            Sums s;
            s.loaded_seconds = until - from;
            to[{plausible(from) ? day_text(l.day) : "", model, "", "", false}].add(s);
            from = until;
        }
        if (for_good) since = t;
    }
    void loaded(const std::string& m, double seconds) {
        const std::lock_guard<std::mutex> lock(mu);
        count_loaded(fresh, true);
        model = m;
        since = rule_now();
        if (!on) return;
        std::string at;
        const Local l = time_of(now(), at);
        Sums s;
        s.loads = 1;
        s.load_seconds = std::max(0.0, seconds);
        s.load_times.add(seconds);
        fresh[{at.empty() ? "" : day_text(l.day), m, "", "", false}].add(s);
        note_mark("level", level_of(m), level_of(m), family_of(m));
        later();
    }
    void runs(const std::string& m, const Setup& setup) {
        const std::lock_guard<std::mutex> lock(mu);
        if (!on) return;
        std::string at;
        const Local l = time_of(now(), at);
        Sums s;
        s.context = static_cast<double>(std::max<int64_t>(0, setup.context)), s.parallel = std::max(0, setup.parallel), s.vram = static_cast<double>(setup.vram), s.ram = static_cast<double>(setup.ram);
        JsonObject settings;
        for (const ReportSetting& x : setup.settings) settings(x.name, x.value);
        s.settings = settings.str();
        fresh[{at.empty() ? "" : day_text(l.day), m, "", "", false}].add(s);
        later();
    }
    void note_mark(const std::string& what, const std::string& value, const std::string& text, const std::string& of) {
        if (!on) return;
        read_notes();
        std::string& before = last[of.empty() ? what : what + " " + of];
        if (before == value) return;
        const bool news = !before.empty();
        before = value;
        std::string at;
        const Local l = time_of(now(), at);
        if (news && !at.empty()) fresh_marks.push_back({minute_text(l), what, value, text, of});
        notes_changed = true;
        later();
    }
    bool notes_changed = false;

    // ---- writing ----
    // One line for each key; `by_day`: the hours of a day together. Clients beyond the first fifty become one.
    static std::string text_of(Rows rows, const std::vector<Mark>& marks, bool by_day, Day today) {
        std::map<std::string, double> tokens;
        for (const auto& [k, s] : rows)
            if (!k.client.empty()) tokens[k.client] += s.prompt + s.output + 1;
        std::set<std::string> rare;
        if (tokens.size() > kNames) {
            std::vector<std::pair<double, std::string>> order;
            for (const auto& [name, n] : tokens) order.push_back({-n, name});
            std::sort(order.begin(), order.end());
            for (size_t i = kNames; i < order.size(); ++i) rare.insert(order[i].second);
        }
        Rows all;
        for (auto& [k, s] : rows) {
            Key to = k;
            if (by_day && to.at.size() > 10) to.at.resize(10);
            if (rare.count(to.client)) to.client = kOther;
            all[to].add(s);
        }
        if (by_day)
            for (auto& [k, s] : all) {
                s.for_good();
                for (const SpreadField& f : kSpreads) (s.*f.at).coarser();
            }
        std::string text = head_line(by_day, today);
        for (const auto& [k, s] : all) text += line_of(k, s) + "\n";
        for (const Mark& m : marks) text += line_of(m) + "\n";
        return text;
    }
    bool replace(const std::string& month, const std::string& text, std::string& err) const {
        if (!write_whole(file_text(month), text, err)) return false;
        std::error_code ec;
        fs::remove(path_of(file_text(month) + ".old"), ec);   // what was put together or cleared is not kept a second time
        return true;
    }
    static void read_rows(const std::string& text, Rows& rows, std::vector<Mark>& marks) {
        each_line(text, [&](std::string_view line) {
            Json j;
            std::string err;
            Line l;
            if (json_parse(std::string(line), j, err) && read_line(j, l)) {
                if (l.mark) marks.push_back(*l.mark);
                else rows[l.key].add(l.sums);
            }
            return true;
        });
    }
    // Once a day, before something is added: lines that belong together become one, months that are over for a while keep only days. file_mu and the folder's lock are held.
    void tidy(Day today) {
        if (tidy_day == today) return;
        tidy_day = today;
        const int present = month_number(day_text(today));
        for (const std::string& month : months()) {
            const int age = present - month_number(month);
            if (age < 0) continue;
            const Head h = head_of(month);
            const bool by_day = age > kMonthsByHour;
            const bool done = by_day ? h.by_day : age == 0 ? h.tidied == day_text(today) : h.tidied.substr(0, 7) > month;
            if (h.version > kVersion || h.by_day || done) continue;                             // a newer program knows more about these lines than this one
            std::string text, err;
            if (read_whole(file_text(month), text, err) != FileRead::Yes) continue;
            Rows rows;
            std::vector<Mark> marks;
            read_rows(text, rows, marks);
            replace(month, text_of(std::move(rows), marks, by_day, today), err);
        }
    }

    bool write(bool for_good) {
        const std::lock_guard<std::mutex> files(file_mu);
        Rows rows;
        std::vector<Mark> marks;
        bool notes = false;
        {
            const std::lock_guard<std::mutex> lock(mu);
            if (on && (for_good || !fresh.empty())) count_loaded(fresh, true);
            rows.swap(fresh);
            marks.swap(fresh_marks);
            notes = std::exchange(notes_changed, false);
            timers.cancel(due);
            due = 0;
        }
        if (!cleared.empty() && now() - cleared_at > 60.0) cleared = std::string();              // nobody presses "Undo" any more
        if (rows.empty() && marks.empty() && !notes) return true;
        std::error_code ec;
        fs::create_directories(path_of(opt.dir), ec);
        look_at_zone();
        std::string err;
        bool ok = false;
        {
            const FolderLock folder(opt.dir);
            const Day today = local_of(now()).day;
            if (folder.held()) tidy(today);
            else err = folder.why();
            ok = folder.held() || (ends && folder.by_others());                                  // there is no later any more; two that only add do not harm each other
            std::map<std::string, std::string> by_month;
            for (const auto& [k, s] : rows) by_month[month_of(k.at)] += line_of(k, s) + "\n";
            for (const Mark& m : marks) by_month[month_of(m.at)] += line_of(m) + "\n";
            for (const auto& [month, lines] : by_month) {
                if (!ok || !append_lines(file(month), head_line(false, today), lines, err)) { ok = false; continue; }
                std::erase_if(rows, [&](const auto& r) { return month_of(r.first.at) == month; });
                std::erase_if(marks, [&](const Mark& m) { return month_of(m.at) == month; });
            }
        }
        const std::lock_guard<std::mutex> lock(mu);
        if (ok && notes) ok = write_notes(err);
        if (ok) { told_trouble = false; return true; }
        for (const auto& [k, s] : rows) fresh[k].add(s);      // tried again later
        fresh_marks.insert(fresh_marks.begin(), marks.begin(), marks.end());
        notes_changed |= notes;
        if (!ends) later();
        if (!told_trouble) console::warn("Statistics not saved, kept in memory: %s\n", console::reason(err));
        told_trouble = true;
        return false;
    }

    // ---- asking ----
    // Every line of the days from..to: what is on the drive and what is not yet. `undated`: also what was counted while the clock was wrong. file_mu is held.
    template <class F>
    void each(Day from, Day to, bool undated, F&& f) {
        const std::string first = day_text(from), end = day_text(to);
        const auto tell = [&](Line& l) {
            if (l.key.at.compare(0, 10, end) > 0) {           // the clock was ahead when this was counted
                if (l.mark || !undated) return;
                l.key.at.clear();
            }
            if (l.key.at.empty() ? undated : l.key.at.compare(0, 10, first) >= 0) f(l);
        };
        const auto look = [&](const std::string& month) {
            std::string text, err;
            if (read_whole(file_text(month), text, err) != FileRead::Yes) return;
            each_line(text, [&](std::string_view line) {
                constexpr std::string_view kBegin = "{\"at\":\"";
                if (month != "undated" && line.size() > 20 && line.compare(0, kBegin.size(), kBegin) == 0) {
                    const std::string_view d = line.substr(kBegin.size(), 10);
                    if (d < first || (d > end && !undated)) return true;                          // most lines need no closer look
                }
                Json j;
                Line l;
                if (!json_parse(std::string(line), j, err) || !read_line(j, l)) return true;
                tell(l);
                return true;
            });
        };
        for (const std::string& month : months())
            if (month >= first.substr(0, 7) && (undated || month <= end.substr(0, 7))) look(month);
        if (undated) look("undated");
        Rows rows;
        std::vector<Mark> marks;
        {
            const std::lock_guard<std::mutex> lock(mu);
            rows = fresh;
            marks = fresh_marks;
            meanwhile = {to, Today()};
            if (on) count_loaded(rows, false);
        }
        for (const auto& [k, s] : rows) {
            Line l{k, s, std::nullopt};
            tell(l);
        }
        for (const Mark& m : marks) {
            Line l{{m.at, m.model, "", "", false}, {}, m};
            tell(l);
        }
    }
    // A day of each model, over all clients.
    ReportDay report(const std::string& text) {
        ReportDay r;
        const std::lock_guard<std::mutex> files(file_mu);
        const std::optional<Day> of = day_from(text);
        if (!of) return r;
        std::map<std::string, Sums> models;
        each(*of, *of, false, [&models](const Line& l) {
            if (!l.mark && !l.key.test && !l.key.model.empty()) models[l.key.model].add(l.sums);
        });
        const auto count = [](double v) { return static_cast<uint64_t>(std::llround(std::max(0.0, v))); };
        const auto range = [](const Spread& s) { return ReportRange{s.count(), s.at(0.1), s.at(0.5), s.at(0.9), s.at(1.0)}; };
        for (const auto& [id, s] : models) {
            r.hours += s.working / 3600.0;
            if (s.requests + s.refused + s.loads + s.failed_loads <= 0.0) continue;             // it only lay in memory
            ReportLevel l;
            l.level = report_level(id);
            l.loads = count(s.loads), l.failed_loads = count(s.failed_loads);
            if (!s.load_times.empty()) l.load_quickest = s.load_times.at(0.0), l.load_middle = s.load_times.at(0.5), l.load_slowest = s.load_times.at(1.0);
            l.context = static_cast<int64_t>(s.context), l.parallel = static_cast<int>(s.parallel), l.vram = count(s.vram), l.ram = count(s.ram);
            Json settings;
            std::string err;
            if (json_parse(s.settings, settings, err))
                for (const auto& [name, value] : settings.o) l.settings.push_back({name, value.s});
            l.done = count(s.requests - s.failed - s.cancelled - s.length - s.tools), l.tool = count(s.tools), l.length = count(s.length - s.full), l.context_full = count(s.full);
            l.cancelled = count(s.cancelled - s.gone), l.gone = count(s.gone), l.failed = count(s.failed), l.refused = count(s.refused);
            l.prompt = range(s.prompts), l.prompt.most = s.largest_prompt;
            if (s.prompt > 0.0) l.cached = s.cached / s.prompt;
            if (s.drafted > 0.0) l.accepted = s.kept / s.drafted;
            l.prefill = range(s.prefills), l.first = range(s.firsts);
            Spread alone = s.outputs;
            for (const Spread* among : {&s.among4, &s.among8, &s.among_more}) alone.take_away(*among);
            l.output = {range(alone), range(s.among4), range(s.among8), range(s.among_more)};
            r.levels.push_back(std::move(l));
        }
        const auto all = [](const ReportLevel& l) { return l.done + l.tool + l.length + l.context_full + l.cancelled + l.gone + l.failed + l.refused; };
        std::stable_sort(r.levels.begin(), r.levels.end(), [&](const ReportLevel& a, const ReportLevel& b) { return all(a) != all(b) ? all(a) > all(b) : a.loads > b.loads; });
        return r;
    }
    std::optional<Day> first_day() {                          // of which anything is known; file_mu is held
        std::optional<Day> first;
        const auto see = [&first](const std::string& at) {
            if (const auto d = day_from(at); d && (!first || *d < *first)) first = d;
        };
        for (const std::string& month : months()) {
            std::string text, err;
            if (read_whole(file_text(month), text, err) != FileRead::Yes) continue;
            each_line(text, [&](std::string_view line) {
                if (line.compare(0, 7, "{\"at\":\"") == 0) see(std::string(line.substr(7, 10)));
                return true;
            });
            if (first) break;
        }
        const std::lock_guard<std::mutex> lock(mu);
        for (const auto& [k, s] : fresh) see(k.at);
        return first;
    }

    struct Span { Day from = 0, to = 0, today = 0; bool all = false; int hour = 0; std::optional<Day> first; };
    Span span_of(const StatisticsQuestion& q) {
        Span s;
        const Local l = local_of(now());
        s.today = s.to = l.day;
        s.hour = l.hour;
        s.first = first_day();
        const Day oldest = s.first ? std::min(*s.first, s.today) : s.today;
        if (!q.from.empty() || !q.to.empty()) {
            s.from = q.from.empty() ? oldest : day_from(q.from).value_or(s.today);
            s.to = std::min(q.to.empty() ? s.today : day_from(q.to).value_or(s.today), s.today);
            s.from = std::min(s.from, s.to);
        } else if (q.range == StatisticsQuestion::Range::All) {
            s.all = true;
            s.from = oldest;
        } else {
            s.from = s.today - std::clamp(q.days, 1, 100000) + 1;
        }
        return s;
    }
    using Step = StatisticsQuestion::Step;
    Step step_of(const StatisticsQuestion& q, const Span& s) {
        const Day days = s.to - s.from + 1;
        Step step = q.step != Step::Fit ? q.step : days <= 2 ? Step::Hour : days <= 45 ? Step::Day : days <= 400 ? Step::Week : Step::Month;
        if (step == Step::Hour) {                             // months that only know their days
            const std::string to = day_text(s.to).substr(0, 7);
            for (const std::string& month : months()) {
                if (month >= day_text(s.from).substr(0, 7) && month <= to && head_of(month).by_day) step = Step::Day;
            }
        }
        if (step == Step::Hour && days > 16) step = Step::Day;
        if (step == Step::Day && days > 400) step = Step::Week;
        if (step == Step::Week && days > 400 * 7) step = Step::Month;
        return step;
    }
    static std::string label(const std::string& at, Step step, int week_begins) {
        if (step == Step::Hour) return at.size() > 13 ? at.substr(0, 13) + ":00" + at.substr(13) : "";
        if (step == Step::Month) return at.substr(0, 7);
        if (step == Step::Day) return at.substr(0, 10);
        const Day d = day_from(at).value_or(0);
        return day_text(d - (weekday(d) - week_begins + 7) % 7);
    }
    static std::vector<std::string> axis(const Span& s, Step step, int week_begins) {
        std::vector<std::string> all;
        const auto add = [&all](std::string l) { if (all.empty() || all.back() != l) all.push_back(std::move(l)); };
        if (step == Step::Hour) {
            for (double t = midnight(s.from), end = midnight(s.to + 1); t < end; t += 900.0) add(label(hour_text(local_of(t)), step, week_begins));
        } else {
            for (Day d = s.from; d <= s.to; ++d) add(label(day_text(d), step, week_begins));
        }
        return all;
    }

    // The speed at which this model reads long prompts here, as seconds for a token; what the prompt cache spares.
    static std::optional<double> token_time(const Sums& s) {
        if (s.long_read > 0.0) return s.long_seconds / s.long_read;
        if (s.best_prefill > 0.0) return 1.0 / s.best_prefill;
        return std::nullopt;
    }
    static Raw spread_json(const Spread& s, std::optional<double> average, double best, bool tail) {
        if (s.empty()) return {"null"};
        const int digits = tail ? 3 : 1;
        JsonObject o;
        o("typical", s.at(0.5), digits)("low", s.at(0.25), digits)("high", s.at(0.75), digits);
        if (tail) o("slow", s.at(0.95), digits);
        else o("average", average ? Raw{json_text(*average, digits)} : Raw{"null"})("best", best, digits);
        return {o.str()};
    }
    // `whole`: all clients are in it, so what the engine tells of itself belongs to it.
    static JsonObject figures(const Sums& s, bool whole, std::optional<double> saved = std::nullopt) {
        JsonObject o;
        o("requests", s.requests, 0)("failed", s.failed, 0)("cancelled", s.cancelled, 0)("refused", s.refused, 0)("length", s.length, 0);
        o("prompt_tokens", s.prompt, 0)("cached_tokens", s.cached, 0)("output_tokens", s.output, 0)("reasoning_tokens", s.reasoning, 0);
        const double timed = s.output - s.replies;            // the first token of a reply has no time of its own
        o("output_speed", spread_json(s.outputs, s.output_seconds > 0.0 ? std::optional<double>(timed / s.output_seconds) : std::nullopt, s.best_output, false));
        o("prompt_speed", spread_json(s.prefills, s.prefill_seconds > 0.0 ? std::optional<double>(s.read / s.prefill_seconds) : std::nullopt, s.best_prefill, false));
        o("first_token", spread_json(s.firsts, std::nullopt, 0.0, true));
        o("together_speed", whole && s.writing > 0.0 ? Raw{json_text(timed / s.writing, 1)} : Raw{"null"});
        o("working_seconds", whole ? s.working : s.prefill_seconds + s.output_seconds, 1);
        o("saved_seconds", saved ? Raw{json_text(*saved, 1)} : Raw{"null"});
        return o;
    }

    bool wanted(const StatisticsQuestion& q, const Key& k) const {                               // mu is not needed: names were copied
        if (!model_fits(q.model, k.model)) return false;
        if (k.api.empty()) return q.client.empty() && q.api.empty();
        if (!q.api.empty() && k.api != q.api) return false;
        return q.client.empty() || (q.client == "-" ? k.client.empty() : shown_in(k.client) == q.client);
    }
    std::map<std::string, std::string> asked_names;           // a copy for the question that is being answered; file_mu is held
    std::string shown_in(const std::string& client) const {
        const auto it = asked_names.find(client);
        return it == asked_names.end() ? client : it->second;
    }
    void begin_question() {
        look_at_zone();
        const std::lock_guard<std::mutex> lock(mu);
        read_notes();
        asked_names = names;
    }

    std::string json(const StatisticsQuestion& q) {
        const std::lock_guard<std::mutex> files(file_mu);
        begin_question();
        const Span s = span_of(q);
        const Step step = step_of(q, s);
        const Day days = s.to - s.from + 1;
        const bool compares = !s.all && s.first && *s.first <= s.from - days, whole = q.client.empty() && q.api.empty();
        Sums total, before, tests;
        std::map<std::string, Sums> series, models, by_name;
        std::map<std::string, std::map<std::string, Sums>> parts;
        std::vector<Mark> marks;
        double undated = 0.0;
        const std::string from = day_text(s.from), last_before = day_text(s.to - days);
        each(compares ? s.from - days : s.from, s.to, s.all, [&](const Line& l) {
            if (l.mark) {
                if (l.key.at.compare(0, 10, from) >= 0 && (l.mark->model.empty() || model_fits(q.model, l.mark->model) || family_of(q.model) == l.mark->model)) marks.push_back(*l.mark);
                return;
            }
            const Key& k = l.key;
            if (!wanted(q, k)) return;
            if (!k.at.empty() && k.at.compare(0, 10, from) < 0) {
                // the span before ends at the same time of the day as this one, as far as its hours are known
                const bool later_that_day = s.to == s.today && has_hour(k.at) && k.at.compare(0, 10, last_before) == 0 && hour_in(k.at) > s.hour;
                if (!k.test && !later_that_day) before.add(l.sums);
                return;
            }
            if (k.test) { tests.add(l.sums); return; }
            total.add(l.sums);
            const std::string client = shown_in(k.client), at = k.at.empty() ? "" : label(k.at, step, q.week_begins);
            if (k.at.empty()) undated += l.sums.requests;
            if (!k.model.empty()) models[k.model].add(l.sums);
            if (!k.api.empty()) by_name[client].add(l.sums);
            if (at.empty()) return;
            series[at].add(l.sums);
            if (q.split == StatisticsQuestion::Split::Client && !k.api.empty()) parts[at][client].add(l.sums);
            if (q.split == StatisticsQuestion::Split::Model && !k.model.empty()) parts[at][k.model].add(l.sums);
        });

        const auto in_order = [](const std::map<std::string, Sums>& of) {
            std::vector<const std::pair<const std::string, Sums>*> order;
            for (const auto& x : of) order.push_back(&x);
            std::stable_sort(order.begin(), order.end(), [](const auto* a, const auto* b) {
                const double x = a->second.prompt + a->second.output, y = b->second.prompt + b->second.output;
                return x != y ? x > y : a->second.requests > b->second.requests;
            });
            return order;
        };
        std::optional<double> saved;
        std::map<std::string, std::optional<double>> saved_by;
        for (const auto& [m, sums] : models)
            if (const auto t = token_time(sums); t && sums.cached > 0.0) saved_by[m] = sums.cached * *t, saved = saved.value_or(0.0) + sums.cached * *t;

        JsonObject o;
        {
            const std::lock_guard<std::mutex> lock(mu);
            o("on", on);
        }
        constexpr const char* kSteps[] = {"fit", "hour", "day", "week", "month"};
        o("first", s.first ? text_or_null(day_text(*s.first)) : Raw{"null"})("from", from)("to", day_text(s.to))("by", kSteps[static_cast<int>(step)]);
        o("total", figures(total, whole, saved));
        o("before", compares ? Raw{figures(before, whole).str()} : Raw{"null"});

        // the parts that are told apart: the largest of the whole span
        std::set<std::string> large;
        const auto order = in_order(q.split == StatisticsQuestion::Split::Model ? models : by_name);
        for (size_t i = 0; i < order.size() && i < (order.size() > kParts ? kParts - 1 : kParts); ++i) large.insert(order[i]->first);
        std::vector<std::string> steps = axis(s, step, q.week_begins);
        for (const auto& [at, sums] : series)                 // hours of another time zone, where the user was then
            if (std::find(steps.begin(), steps.end(), at) == steps.end())
                steps.insert(std::find_if(steps.begin(), steps.end(), [&at = at](const std::string& x) { return x.substr(0, 13) > at.substr(0, 13); }), at);
        JsonArray list;
        for (const std::string& at : steps) {
            JsonObject x;
            x("at", at);
            const auto it = series.find(at);
            if (it == series.end() || !it->second.any()) x("requests", 0);
            else x.members(figures(it->second, whole));
            if (q.split != StatisticsQuestion::Split::No && parts.count(at)) {
                JsonObject p;
                Sums rest;
                for (const auto& [name, sums] : parts[at]) {
                    if (!large.count(name)) rest.add(sums);
                    else if (sums.requests + sums.refused > 0.0) p(name, figures(sums, q.split == StatisticsQuestion::Split::Model && whole));
                }
                if (rest.requests + rest.refused > 0.0) p("*", figures(rest, false));
                x("parts", p);
            }
            list(x);
        }
        o("series", list);

        JsonArray by_model, by_client;
        for (const auto* m : in_order(models)) {
            const Sums& x = m->second;
            JsonObject r;
            r("id", m->first)("model", family_of(m->first))("level", level_of(m->first)).members(figures(x, whole, saved_by[m->first]));
            if (whole) r("loads", x.loads, 0)("failed_loads", x.failed_loads, 0)("load_seconds", x.load_seconds, 1)("loaded_seconds", x.loaded_seconds, 0);
            by_model(r);
        }
        for (const auto* c : in_order(by_name)) {
            JsonObject r;
            r("client", text_or_null(c->first)).members(figures(c->second, false));
            JsonArray own;
            for (const auto& [name, called] : asked_names)
                if (called == c->first && name != called) own(name);
            r("renamed", !own.empty());
            if (!own.empty()) r("names", own);                // how they call themselves
            by_client(r);
        }
        o("models", by_model)("clients", by_client);
        std::sort(marks.begin(), marks.end(), [](const Mark& a, const Mark& b) { return a.at < b.at; });
        JsonArray m;
        for (const Mark& x : marks) m(JsonObject()("at", x.at)("what", x.what)("value", x.value)("text", x.text)("model", text_or_null(x.model)));
        o("marks", m)("undated", undated, 0)("tests", tests.any() ? Raw{figures(tests, false).str()} : Raw{"null"})("can_undo", !cleared.empty());
        return o.str();
    }

    std::string csv(const StatisticsQuestion& q) {
        const std::lock_guard<std::mutex> files(file_mu);
        begin_question();
        const Span s = span_of(q);
        const Step step = step_of(q, s);
        std::map<std::pair<std::string, Key>, Sums> rows;
        each(s.from, s.to, s.all, [&](const Line& l) {
            if (l.mark || l.key.api.empty() || l.key.test || !wanted(q, l.key)) return;
            Key k = l.key;
            const std::string at = k.at.empty() ? "" : label(k.at, step, q.week_begins);
            k.at.clear();
            k.client = shown_in(k.client);
            rows[{at, k}].add(l.sums);
        });
        const auto cell = [](const std::string& t) {
            std::string v = t;
            if (!v.empty() && std::strchr("=+-@", v[0])) v = "'" + v;                            // a name that a spreadsheet would take for a formula
            if (v.find_first_of(",\"\n\r") == std::string::npos) return v;
            std::string r = "\"";
            for (const char c : v) r += c == '"' ? "\"\"" : std::string(1, c);
            return r + "\"";
        };
        std::string t = "time,model,level,client,api,requests,failed,cancelled,refused,length_limit,prompt_tokens,cached_tokens,output_tokens,reasoning_tokens,waited_seconds,prefill_seconds,output_seconds,"
                        "output_tokens_per_second,prompt_tokens_per_second,time_to_first_token\r\n";
        for (const auto& [where, x] : rows) {
            const Key& k = where.second;
            t += where.first + "," + cell(family_of(k.model)) + "," + cell(level_of(k.model)) + "," + cell(k.client) + "," + cell(k.api);
            for (const double v : {x.requests, x.failed, x.cancelled, x.refused, x.length, x.prompt, x.cached, x.output, x.reasoning}) t += "," + json_text(v, 0);
            for (const double v : {x.waited, x.prefill_seconds, x.output_seconds}) t += "," + json_text(v);
            t += "," + (x.outputs.empty() ? "" : json_text(x.outputs.at(0.5), 1)) + "," + (x.prefills.empty() ? "" : json_text(x.prefills.at(0.5), 1)) + "," + (x.firsts.empty() ? "" : json_text(x.firsts.at(0.5))) + "\r\n";
        }
        if (std::any_of(t.begin(), t.end(), [](char c) { return static_cast<unsigned char>(c) > 127; })) t = "\xEF\xBB\xBF" + t;      // else a spreadsheet takes the letters for others
        return t;
    }

    Today today() {
        look_at_zone();
        const Day d = local_of(now()).day;
        {
            const std::lock_guard<std::mutex> lock(mu);
            if (day && day->first == d) return day->second;
        }
        const std::lock_guard<std::mutex> files(file_mu);
        Today t;
        each(d, d, false, [&](const Line& l) { if (!l.mark && !l.key.test) count_today(t, l.sums); });
        const std::lock_guard<std::mutex> lock(mu);
        t.requests += meanwhile.second.requests, t.refused += meanwhile.second.refused, t.prompt += meanwhile.second.prompt, t.output += meanwhile.second.output;
        day = {d, t};
        return t;
    }

    double speed(const std::string& model) {
        constexpr Day kDays = 30;
        look_at_zone();
        const Day d = local_of(now()).day;
        const auto known = [&](double& v) {                   // mu is held
            if (!speeds || speeds->first != d) return false;
            const auto at = speeds->second.find(model);
            v = at == speeds->second.end() ? 0.0 : at->second.at(0.5);
            return true;
        };
        double v = 0.0;
        {
            const std::lock_guard<std::mutex> lock(mu);
            if (known(v)) return v;
        }
        const std::lock_guard<std::mutex> files(file_mu);
        std::map<std::string, Spread> all;
        each(d - kDays + 1, d, false, [&](const Line& l) { if (!l.mark && !l.key.test && !l.sums.outputs.empty()) all[l.key.model].add(l.sums.outputs); });
        const std::lock_guard<std::mutex> lock(mu);
        speeds = {d, std::move(all)};
        known(v);
        return v;
    }

    // ---- changing what is there ----
    bool clear(const std::string& from, const std::string& to, uint64_t& requests, std::string& err) {
        const std::lock_guard<std::mutex> files(file_mu);
        const bool everything = from.empty() && to.empty();
        const auto in = [&](const std::string& at) { return everything || (!at.empty() && (from.empty() || at.compare(0, 10, from) >= 0) && (to.empty() || at.compare(0, 10, to) <= 0)); };
        std::string gone;
        double n = 0.0;
        {
            const std::lock_guard<std::mutex> lock(mu);
            count_loaded(fresh, true);
            std::erase_if(fresh, [&](const auto& r) {
                if (!in(r.first.at)) return false;
                if (!r.first.test) n += r.second.requests;
                gone += line_of(r.first, r.second) + "\n";
                return true;
            });
            std::erase_if(fresh_marks, [&](const Mark& m) {
                if (!in(m.at)) return false;
                gone += line_of(m) + "\n";
                return true;
            });
            day.reset(), speeds.reset();
        }
        const FolderLock folder(opt.dir);
        std::vector<std::string> all = months();
        if (everything) all.push_back("undated");
        std::error_code none_there;
        for (const std::string& month : all) fs::remove(path_of(file_text(month) + ".old"), none_there);
        bool ok = true;
        for (const std::string& month : all) {
            if (!everything && ((!from.empty() && month < from.substr(0, 7)) || (!to.empty() && month > to.substr(0, 7)))) continue;
            std::string text, stays;
            if (read_whole(file_text(month), text, err) != FileRead::Yes) continue;
            std::string out;
            double here = 0.0;
            bool keeps = false;
            each_line(text, [&](std::string_view line) {
                Json j;
                Line l;
                std::string none;
                const bool known = json_parse(std::string(line), j, none) && read_line(j, l);
                if (known && in(l.mark ? l.mark->at : l.key.at)) {
                    out += std::string(line) + "\n";
                    if (!l.mark && !l.key.test) here += l.sums.requests;
                } else if (known || (!everything && j.get("version"))) {
                    keeps |= known;
                    stays += std::string(line) + "\n";
                }
                return true;
            });
            if (out.empty() && !everything) continue;
            std::error_code ec;
            if (keeps ? !replace(month, stays, err) : (!fs::remove(file(month), ec) && ec)) {
                if (!keeps) err = month + ".jsonl cannot be deleted: " + files::system_error(ec) + ".";
                ok = false;
                continue;
            }
            gone += out;
            n += here;
        }
        cleared = std::move(gone);
        cleared_at = now();
        requests = static_cast<uint64_t>(n);
        return ok;
    }
    bool put_back(const std::string& lines, std::string& err) {
        std::map<std::string, std::string> by_month;
        each_line(lines, [&](std::string_view line) {
            Json j;
            Line l;
            std::string none;
            if (json_parse(std::string(line), j, none) && read_line(j, l)) by_month[month_of(l.mark ? l.mark->at : l.key.at)] += std::string(line) + "\n";
            return true;
        });
        std::error_code ec;
        fs::create_directories(path_of(opt.dir), ec);
        const FolderLock folder(opt.dir);
        const Day today = local_of(now()).day;
        for (const auto& [month, text] : by_month)
            if (!append_lines(file(month), head_line(false, today), text, err)) { err = "The statistics could not be saved: " + err + "."; return false; }
        return true;
    }
    bool undo_clear(std::string& err) {
        const std::lock_guard<std::mutex> files(file_mu);
        if (cleared.empty()) { err = "There is nothing to bring back."; return false; }
        if (!put_back(cleared, err)) return false;
        cleared = std::string();
        const std::lock_guard<std::mutex> lock(mu);
        day.reset(), speeds.reset();
        return true;
    }

    Json give() {
        write(true);
        const std::lock_guard<std::mutex> files(file_mu);
        Json rows, names_json, all;
        rows.type = Json::Arr;
        names_json.type = all.type = Json::Obj;
        std::vector<std::string> from = months();
        from.push_back("undated");
        for (const std::string& month : from) {
            std::string text, err;
            if (read_whole(file_text(month), text, err) != FileRead::Yes) continue;
            each_line(text, [&](std::string_view line) {
                Json j;
                Line l;
                if (json_parse(std::string(line), j, err) && read_line(j, l)) rows.a.push_back(std::move(j));
                return true;
            });
        }
        const std::lock_guard<std::mutex> lock(mu);
        read_notes();
        for (const auto& [k, v] : names) names_json.o.emplace_back(k, text_json(v));
        if (rows.a.empty() && names_json.o.empty()) return {};
        all.o.emplace_back("names", std::move(names_json));
        all.o.emplace_back("sums", std::move(rows));
        return all;
    }
    bool take(const Json& data, std::string& err) {
        const std::lock_guard<std::mutex> files(file_mu);
        const Json *sums = data.get("sums"), *called = data.get("names");
        if (data.type != Json::Null && (data.type != Json::Obj || (sums && sums->type != Json::Arr) || (called && called->type != Json::Obj))) { err = "These are no statistics."; return false; }
        std::map<std::string, std::pair<Rows, std::vector<Mark>>> by_month;
        if (sums)
            for (const Json& j : sums->a) {
                Line l;
                if (!read_line(j, l)) { err = "The statistics in it are damaged."; return false; }
                auto& [rows, marks] = by_month[month_of(l.mark ? l.mark->at : l.key.at)];
                if (l.mark) marks.push_back(*l.mark);
                else rows[l.key].add(l.sums);
            }
        std::error_code ec;
        fs::create_directories(path_of(opt.dir), ec);
        const FolderLock folder(opt.dir);
        const Day today = local_of(now()).day;
        std::vector<std::string> old = months();
        old.push_back("undated");
        for (auto& [month, x] : by_month) {
            const bool by_day = std::none_of(x.first.begin(), x.first.end(), [](const auto& r) { return has_hour(r.first.at); }) && month != "undated";
            if (!replace(month, text_of(std::move(x.first), x.second, by_day, today), err)) return false;
        }
        for (const std::string& month : old)
            if (!by_month.count(month)) fs::remove(file(month), ec);
        const std::lock_guard<std::mutex> lock(mu);
        read_notes();
        fresh.clear();
        fresh_marks.clear();
        since = rule_now();
        day.reset(), speeds.reset();
        names.clear();
        if (called)
            for (const auto& [k, v] : called->o)
                if (v.is_str() && !clean_name(v.s).empty()) names[k] = clean_name(v.s);
        return write_notes(err);
    }
};

Statistics::Statistics(Timers& timers, StatisticsOptions opt) : p_(std::make_shared<Impl>(timers, std::move(opt))) {}

Statistics::~Statistics() {
    {
        const std::lock_guard<std::mutex> lock(p_->writer_mu);
        p_->ends = true;                                      // a timer that goes off now finds nothing to do
    }
    if (p_->writer.joinable()) p_->writer.join();
    p_->write(true);
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->timers.cancel(p_->due);
}

void Statistics::set_on(bool on) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    if (p_->on && !on) p_->count_loaded(p_->fresh, true);
    p_->since = rule_now();
    p_->on = on;
}
bool Statistics::on() const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    return p_->on;
}
void Statistics::add(const FinishedRequest& r) { p_->add(r); }
void Statistics::loaded(const std::string& model, double seconds) { p_->loaded(model, seconds); }
void Statistics::load_failed(const std::string& model) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    if (!p_->on) return;
    std::string at;
    const Local l = p_->time_of(p_->now(), at);
    Sums s;
    s.failed_loads = 1;
    p_->fresh[{at.empty() ? "" : day_text(l.day), model, "", "", false}].add(s);
    p_->later();
}
void Statistics::unloaded() {
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        if (p_->on) p_->count_loaded(p_->fresh, true);
        p_->model.clear();
    }
    p_->write_soon();
}
void Statistics::mark(const std::string& what, const std::string& value, const std::string& text, const std::string& model) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->note_mark(what, value, text, model);
}
void Statistics::write() { p_->write(true); }

std::string Statistics::json(const StatisticsQuestion& q) const { return p_->json(q); }
std::string Statistics::csv(const StatisticsQuestion& q) const { return p_->csv(q); }
Statistics::Today Statistics::today() const { return p_->today(); }
double Statistics::speed(const std::string& model) const { return p_->speed(model); }
Statistics::Setup Statistics::setup_of(const Json& report) {
    const auto number = [](const Json* j, const char* key) {
        const Json* const v = j ? j->get(key) : nullptr;
        return v && v->type == Json::Num ? std::max(0.0, std::strtod(v->s.c_str(), nullptr)) : 0.0;
    };
    const Json *const loaded = report.get("loaded"), *const memory = report.get("memory");
    Setup s;
    s.context = static_cast<int64_t>(number(loaded, "context")), s.parallel = static_cast<int>(number(loaded, "parallel"));
    if (const Json* cards = memory ? memory->get("cards") : nullptr)
        for (const auto& [bus, c] : cards->o) s.vram += static_cast<uint64_t>(std::max(number(&c, "process"), number(&c, "weights") + number(&c, "kv")));
    s.ram = static_cast<uint64_t>(number(memory ? memory->get("ram") : nullptr, "process"));
    return s;
}
void Statistics::runs(const std::string& model, const Setup& s) { p_->runs(model, s); }
ReportDay Statistics::report(const std::string& day) const { return p_->report(day); }

bool Statistics::rename(const std::string& client, const std::string& name, std::string& err) {
    const std::string to = clean_name(name);
    if (client.empty() || client == "-") { err = "Clients that do not say their name cannot be given one."; return false; }
    const std::lock_guard<std::mutex> files(p_->file_mu);
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->read_notes();
    const auto before = p_->names;
    std::vector<std::string> own;                             // that are shown under it now
    for (const auto& [k, v] : p_->names)
        if (v == client) own.push_back(k);
    if (own.empty() || !p_->names.count(client)) own.push_back(client);
    for (const std::string& k : own) {
        if (to.empty() || to == k) p_->names.erase(k);
        else p_->names[k] = to;
    }
    if (p_->write_notes(err)) return true;
    p_->names = before;
    return false;
}
std::string Statistics::shown(const std::string& client) const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->read_notes();
    return p_->shown(client);
}

bool Statistics::clear(const std::string& from, const std::string& to, uint64_t& requests, std::string& err) {
    if ((!from.empty() && !day_from(from)) || (!to.empty() && !day_from(to))) { err = "A day is written as YYYY-MM-DD."; return false; }
    return p_->clear(from, to, requests, err);
}
bool Statistics::undo_clear(std::string& err) { return p_->undo_clear(err); }

Json Statistics::give() const { return p_->give(); }
bool Statistics::take(const Json& data, std::string& err) { return p_->take(data, err); }
Statistics::Holds Statistics::holds(const Json& data) {
    Holds h;
    double n = 0.0;
    if (const Json* sums = data.get("sums"))
        for (const Json& j : sums->a) {
            Line l;
            if (!read_line(j, l) || l.mark || l.key.test) continue;
            n += l.sums.requests;
            const std::string d = l.key.at.substr(0, 10);
            if (d.empty()) continue;
            if (h.first.empty() || d < h.first) h.first = d;
            if (d > h.last) h.last = d;
        }
    h.requests = static_cast<uint64_t>(n);
    return h;
}

// ---------------------------------------------------------------------------------------------------------------- what comes from outside

bool read_question(std::string_view query, StatisticsQuestion& q, std::string& err) {
    using Q = StatisticsQuestion;
    const auto no = [&err](const std::string& name, const std::string& value, const char* wants) { err = "\"" + name + "\" is " + wants + ", not '" + clean_name(value) + "'."; return false; };
    for (size_t at = 0; at < query.size();) {
        const size_t end = std::min(query.find('&', at), query.size());
        const std::string_view piece = query.substr(at, end - at);
        at = end + 1;
        const size_t eq = piece.find('=');
        if (piece.empty()) continue;
        const std::string name = percent_decoded(piece.substr(0, eq)), v = eq == std::string_view::npos ? "" : percent_decoded(piece.substr(eq + 1));
        if (v.empty()) continue;
        if (name == "range") {
            if (v == "all") q.range = Q::Range::All;
            else if (v == "today") q.range = Q::Range::Days, q.days = 1;
            else if (v.size() > 1 && v.size() < 7 && v.back() == 'd' && v.find_first_not_of("0123456789") == v.size() - 1 && std::atoi(v.c_str()) > 0) q.range = Q::Range::Days, q.days = std::atoi(v.c_str());
            else return no(name, v, "today, all, or a number of days such as 30d");
        } else if (name == "from" || name == "to") {
            if (v.size() != 10 || !day_from(v)) return no(name, v, "a day, YYYY-MM-DD");
            (name == "from" ? q.from : q.to) = v;
        } else if (name == "by") {
            if (v == "hour") q.step = Q::Step::Hour;
            else if (v == "day") q.step = Q::Step::Day;
            else if (v == "week") q.step = Q::Step::Week;
            else if (v == "month") q.step = Q::Step::Month;
            else return no(name, v, "hour, day, week or month");
        } else if (name == "week") {
            if (v == "mon") q.week_begins = 1;
            else if (v == "sun") q.week_begins = 0;
            else if (v == "sat") q.week_begins = 6;
            else return no(name, v, "mon, sun or sat");
        } else if (name == "split") {
            if (v == "client") q.split = Q::Split::Client;
            else if (v == "model") q.split = Q::Split::Model;
            else return no(name, v, "client or model");
        } else if (name == "model") {
            q.model = q.model.empty() || q.model[0] != '/' ? v : v + q.model;
        } else if (name == "level") {
            q.model = q.model + "/" + v;
        } else if (name == "client") {
            q.client = v;
        } else if (name == "api") {
            q.api = v;
        }
    }
    if (!q.from.empty() && !q.to.empty() && q.from > q.to) { err = "\"from\" lies behind \"to\"."; return false; }
    if (!q.model.empty() && q.model[0] == '/') { err = "\"level\" needs \"model\"."; return false; }
    return true;
}

std::string counted_client(const std::string& title, const std::string& user_agent) {
    const std::string t = without_version(clean_name(title));
    if (t.empty()) return without_version(clean_name(client_name(user_agent)));
    const auto letters = [](const std::string& s) {
        std::string r;
        for (const char c : s)
            if (std::isalnum(static_cast<unsigned char>(c)) || static_cast<unsigned char>(c) > 127) r += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return r;
    };
    const std::string known = client_name(t);
    return letters(known) == letters(t) ? known : t;          // "openwebui" and "Open WebUI" are one
}

}  // namespace bfuzed
