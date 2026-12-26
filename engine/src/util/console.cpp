#include "util/console.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <iostream>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "platform/os.hpp"
#include "util/clean_copy.hpp"
#include "util/clean_log.hpp"
#include "util/clean_text.hpp"
#include "util/run_log.hpp"
#ifdef _WIN32
#include <io.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

namespace bfuzed::console {
namespace {
std::atomic<bool> g_behind{false}, g_server{false}, g_clock{false}, g_color{false};
std::atomic<Level> g_level{Level::Info};                      // what the terminal shows: this and what is worse
#ifdef _WIN32
UINT g_code_page = 0;                                         // of the terminal before begin(); 0: it was not changed
std::optional<DWORD> g_mode;                                  // and its mode
#endif

bool is_shown(Level level) { return level >= g_level.load(std::memory_order_relaxed); }

// The mark in front of a line for the server: a character that no text has, and the letter of the level. A capital one says that the clean copy is the line itself; else it follows behind the line, after one more
// such character. A line without either has none.
constexpr char kMark = '\x1e', kClean = runlog::inner::kCleanMark;
constexpr const char* kLetters = "diweDIWE";
constexpr const char* kMarks[] = {"\x1e" "d", "\x1e" "i", "\x1e" "w", "\x1e" "e", "\x1e" "D", "\x1e" "I", "\x1e" "W", "\x1e" "E"};

constexpr size_t kLongest = 8000;                             // of a line that is said in pieces; one that never ends goes into the log in parts

// A line without a letter or a figure (the "> " of the chat, an empty line) says nothing in a log.
bool says_something(std::string_view line) {
    return std::any_of(line.begin(), line.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || static_cast<unsigned char>(c) >= 0x80; });
}

void keep(Level level, std::string_view line, std::string_view clean) {
    if (says_something(line)) runlog::add_clean(level, line, clean, !g_server.load(std::memory_order_relaxed));
}

// The beginnings of lines whose end has not been said yet. Every thread has its own, so that lines never mix; and the details have one of their own, as they may come in the middle of what the user sees.
thread_local bool t_ended = false;                            // the thread ends: whoever still says something says it in whole pieces
struct Begun {
    struct Line {
        std::string text, clean;
        bool same = true;                                     // as long as every piece is its own clean copy, `clean` stays empty
        void add(std::string_view piece, std::string_view of_it) {
            if (same && of_it.data() != piece.data()) clean = text, same = false;
            text += piece;
            if (!same) clean += of_it;
        }
        void end(Level level) {
            if (!text.empty()) keep(level, text, same ? text : clean);
            text.clear(), clean.clear(), same = true;
        }
    } line[2];
    Level level = Level::Info;
    ~Begun() {
        t_ended = true;
        line[0].end(Level::Detail);
        line[1].end(level);
    }
};
thread_local Begun t_begun;

// When both lie in the same place they are the same. `clean` may have fewer lines than `text` (what was a name with a line's end in it is one word there): then nothing is left for the last ones.
void to_log(Level level, std::string_view text, std::string_view clean) {
    const bool shown = level != Level::Detail, same = clean.data() == text.data();
    const auto first_line = [](std::string_view& rest, size_t end) {
        const std::string_view line = rest.substr(0, end);
        rest.remove_prefix(end == std::string_view::npos ? rest.size() : end + 1);
        return line;
    };
    while (!text.empty()) {
        const size_t end = text.find('\n');
        const std::string_view piece = first_line(text, end), of_it = same ? piece : first_line(clean, clean.find('\n'));
        if (t_ended) {
            keep(level, piece, of_it);
            continue;
        }
        Begun::Line& begun = t_begun.line[shown];
        if (begun.text.empty() && end != std::string_view::npos) {
            keep(level, piece, of_it);                        // nearly always: a whole line at once
            continue;
        }
        if (shown) t_begun.level = begun.text.empty() ? level : std::max(t_begun.level, level);
        begun.add(piece, of_it);
        if (end == std::string_view::npos && begun.text.size() < kLongest) return;
        begun.end(shown ? t_begun.level : level);
    }
}

thread_local std::string* t_together = nullptr;               // Together: where the lines of this thread are gathered

// The server's own lines on their way to the terminal, on a thread of their own. A terminal may take nothing for a while (somebody has clicked into its window, or a program has started the server with a pipe that it
// does not read), and nobody who answers requests must wait for it. What has no room is left out here; the log has it.
class Aside {
public:
    static Aside& get() {
        static Aside* const one = [] {                        // never taken away: its thread may hang in the terminal for ever
            std::atexit([] { get().settle(); });
            return new Aside;
        }();
        return *one;
    }
    void say(std::string_view text) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (waiting_.size() >= kMost) return void(++left_out_);
        waiting_.emplace_back(text);
        if (!std::exchange(runs_, true)) std::thread([this] { run(); }).detach();
        news_.notify_all();
    }

private:
    static constexpr size_t kMost = 1000;                     // lines

    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            news_.wait(lock, [this] { return !waiting_.empty() || left_out_ > 0; });
            std::string text;
            for (const std::string& line : waiting_) text += line;
            if (waiting_.empty()) text = std::to_string(std::exchange(left_out_, 0)) + " lines are not shown here. The log has them.\n";
            waiting_.clear();
            writes_ = true;
            lock.unlock();
            put(text);
            lock.lock();
            writes_ = false;
            news_.notify_all();
        }
    }
    void settle() {                                           // the program ends: what was said last is seen, if anybody takes it
        std::unique_lock<std::mutex> lock(mu_);
        news_.wait_for(lock, std::chrono::seconds(1), [this] { return waiting_.empty() && !writes_; });
    }
    static void put(const std::string& text) {                // not through stdio: the end of the program would wait for its lock
#ifdef _WIN32
        std::string all;
        for (const char& c : text) all += c == '\n' ? std::string_view("\r\n") : std::string_view(&c, 1);
        const HANDLE to = GetStdHandle(STD_ERROR_HANDLE);
        DWORD n = 0;
        for (size_t at = 0; at < all.size(); at += n)
            if (!WriteFile(to, all.data() + at, static_cast<DWORD>(all.size() - at), &n, nullptr) || n == 0) return;
#else
        for (size_t at = 0; at < text.size();) {
            const ssize_t n = ::write(STDERR_FILENO, text.data() + at, text.size() - at);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return;
            at += static_cast<size_t>(n);
        }
#endif
    }

    std::mutex mu_;
    std::condition_variable news_;
    std::deque<std::string> waiting_;
    size_t left_out_ = 0;
    bool runs_ = false, writes_ = false;
};

constexpr std::string_view kBelow = "         ";              // under the time of the first line

std::string time_text() {
    const std::time_t now = std::time(nullptr);
    std::tm t{};
#ifdef _WIN32
    localtime_s(&t, &now);
#else
    localtime_r(&now, &t);
#endif
    char b[16];
    return {b, std::strftime(b, sizeof(b), "%H:%M:%S ", &t)};
}

// What others say while a server starts.
struct Held {
    std::mutex mu;
    bool on = false;
    std::thread::id but;                                      // the thread that starts it
    std::vector<std::string> texts;
};
Held& held() {
    static Held* const h = new Held;                          // never taken away: a thread may still say something at the end
    return *h;
}

// The way to the terminal. `begins`: the text begins a line, so the time may stand in front, and what belongs to the same message below it.
void put_there(std::string_view text, bool begins = true) {
    if (t_together) return void(t_together->append(text));
    Held& h = held();
    std::unique_lock<std::mutex> lock(h.mu, std::defer_lock);
    if (g_server.load(std::memory_order_relaxed)) {
        lock.lock();                                          // to the end: so the times of the lines are in their order
        if (h.on && std::this_thread::get_id() != h.but) return void(h.texts.emplace_back(text));
    }
    std::string timed;
    if (g_clock.load(std::memory_order_relaxed)) {
        if (begins) timed = time_text();
        for (size_t i = 0; i < text.size(); ++i) {
            timed += text[i];
            if (text[i] == '\n' && i + 1 < text.size()) timed += kBelow;
        }
        text = timed;
    }
    if (g_server.load(std::memory_order_relaxed)) return Aside::get().say(text);
    std::fflush(stdout);                                      // what was said before stands before this
    std::fwrite(text.data(), 1, text.size(), stderr);
    std::fflush(stderr);
}

thread_local bool t_middle = false;                           // this thread has not ended its line yet: what comes belongs to it

void show(Level level, std::string_view text) {
    if (text.empty()) return;
    // Names come along that programs give themselves: none of them moves the cursor or paints the terminal.
    const auto sign = [](char c) { return static_cast<unsigned char>(c) < 0x20 && c != '\n' && c != '\r' && c != '\t'; };
    std::string plain;
    if (std::any_of(text.begin(), text.end(), sign)) plain = text, std::replace_if(plain.begin(), plain.end(), sign, ' '), text = plain;
    const bool begins = !std::exchange(t_middle, text.back() != '\n');
    if (!begins || level < Level::Warning) return put_there(text, begins);
    std::string line = labelled(level, text);
    if (g_color.load(std::memory_order_relaxed)) line.insert(line.find(':'), "\x1b[0m"), line.insert(line.find_first_not_of('\n'), level == Level::Error ? "\x1b[31m" : "\x1b[33m");
    put_there(line);
}

void print(Level level, const char* format, va_list args, bool always = false) {
    char room[1024];
    std::string longer, clean;
    va_list again, once_more;
    va_copy(again, args);
    va_copy(once_more, args);
    const int n = std::vsnprintf(room, sizeof(room), format, args);
    std::string_view text(room, static_cast<size_t>(std::clamp(n, 0, static_cast<int>(sizeof(room)) - 1)));
    if (n >= static_cast<int>(sizeof(room))) {
        longer.resize(static_cast<size_t>(n) + 1);
        std::vsnprintf(longer.data(), longer.size(), format, again);
        text = std::string_view(longer.data(), static_cast<size_t>(n));
    }
    va_end(again);
    const bool other = clean::copy(text, format, once_more, clean);
    va_end(once_more);
    clean::forget_marks();
    if (!g_behind.load(std::memory_order_relaxed) && (always || is_shown(level))) show(level, text);
    to_log(level, text, other ? std::string_view(clean) : text);
}

}  // namespace

std::string labelled(Level level, std::string_view text) {
    if (level < Level::Warning) return std::string(text);
    const size_t lead = std::min(text.find_first_not_of('\n'), text.size());                                 // (an empty line in front of it)
    const std::string before(text.substr(0, lead));
    text.remove_prefix(lead);
    for (const std::string_view own : {"Error: ", "error: ", "Warning: ", "warning: "})
        if (text.substr(0, own.size()) == own) text.remove_prefix(own.size());
    std::string s(text);
    // Behind the label a sentence goes on, so its first word begins small; a name stays as it is, and that means every word that is not known here.
    static constexpr std::string_view kOrdinary[] = {"A", "After", "All", "An", "Another", "Any", "At", "Behind", "Before", "Between", "Both", "By", "Cannot", "Damaged", "During", "Each", "Eight", "Every", "Few", "File", "Folder",
        "For", "Free", "From", "Half", "Here", "If", "In", "Invalid", "Is", "It", "Its", "Less", "Many", "Missing", "More", "Most", "Neither", "No", "Nobody", "None", "Not", "Nothing", "Of", "On", "One", "Only", "Other", "Others", "Port",
        "Several", "So", "Some", "Somebody", "Something", "That", "The", "Their", "There", "These", "They", "This", "Those", "To", "Too", "Two", "Under", "Unknown", "Until", "What", "When", "Where", "Which", "While", "Who", "With",
        "Within", "Without", "Wrong", "You", "Your"};
    const auto begins_small = [&s](size_t at) {
        const std::string_view word = std::string_view(s).substr(at, s.find_first_of(" ,.:;\n", at) - at);
        if (std::find(std::begin(kOrdinary), std::end(kOrdinary), word) != std::end(kOrdinary)) s[at] = static_cast<char>(s[at] - 'A' + 'a');
    };
    begins_small(0);
    if (const size_t colon = s.find(": "); colon != std::string::npos && s.find_first_of("'\"\n") > colon) begins_small(colon + 2);           // "qwen4-35b:6.59 not loaded: the PLE is missing"
    // One sentence needs no full stop here.
    size_t end = s.size();
    while (end > 0 && s[end - 1] == '\n') --end;
    bool one = end > 1 && s[end - 1] == '.' && s[end - 2] != '.';
    for (size_t i = 1; one && i + 1 < end; ++i) one = !((s[i] == ' ' || s[i] == '\n') && std::strchr(".?!", s[i - 1]) && !(s[i + 1] >= 'a' && s[i + 1] <= 'z'));
    if (one) s.erase(end - 1, 1);
    return before + (level == Level::Error ? "error: " : "warning: ") + s;
}

const char* level_name(Level level) {
    switch (level) {
        case Level::Detail: return "detail";
        case Level::Info: return "info";
        case Level::Warning: return "warning";
        case Level::Error: return "error";
    }
    return "info";
}

void begin() {
    const char *const no_color = std::getenv("NO_COLOR"), *const term = std::getenv("TERM");
    const bool may = !(no_color && *no_color) && !(term && std::string_view(term) == "dumb");
#ifdef _WIN32
    const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode = 0;
    if (may && GetConsoleMode(err, &mode)) {
        const DWORD paints = mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
        g_color = paints == mode || SetConsoleMode(err, paints);
        if (g_color && paints != mode) g_mode = mode;
    }
    const UINT now = GetConsoleOutputCP();
    if (now != 0 && now != CP_UTF8 && SetConsoleOutputCP(CP_UTF8)) g_code_page = now;
    if (g_code_page || g_mode) std::atexit(end);
#else
    g_color = may && isatty(STDERR_FILENO) != 0;
#endif
}

void end() {
#ifdef _WIN32
    if (g_code_page) SetConsoleOutputCP(g_code_page);
    if (g_mode) g_color = false, SetConsoleMode(GetStdHandle(STD_ERROR_HANDLE), *g_mode);
    g_code_page = 0, g_mode.reset();
#endif
}

void say(const char* format, ...) {
    va_list args;
    va_start(args, format);
    print(Level::Info, format, args);
    va_end(args);
}

void warn(const char* format, ...) {
    va_list args;
    va_start(args, format);
    print(Level::Warning, format, args);
    va_end(args);
}

void problem(const char* format, ...) {
    va_list args;
    va_start(args, format);
    print(Level::Error, format, args);
    va_end(args);
}

void detail(const char* format, ...) {
    va_list args;
    va_start(args, format);
    print(Level::Detail, format, args);
    va_end(args);
}

void always(const char* format, ...) {
    va_list args;
    va_start(args, format);
    print(Level::Info, format, args, true);
    va_end(args);
}

Together::Together() : before_(std::exchange(t_together, &lines_)) {}
Together::~Together() {
    t_together = before_;
    if (!lines_.empty()) put_there(lines_);
}

void hint(const std::string& line) {
    if (!g_behind.load(std::memory_order_relaxed) && (is_shown(Level::Info) || (t_together && !t_together->empty()))) show(Level::Info, line + "\n");
}
void over_the_keys() {
#ifndef _WIN32
    if (!g_behind.load(std::memory_order_relaxed) && is_shown(Level::Info) && isatty(STDERR_FILENO)) put_there("\r", false);
#endif
}

void set_level(Level least) { g_level = least; }
void set_verbose(bool on) {
    if (on || g_level.load() == Level::Detail) g_level = on ? Level::Detail : Level::Info;
}
void set_clock(bool on) { g_clock = on; }
void hold_others(bool on) {
    Held& h = held();
    std::vector<std::string> texts;
    {
        const std::lock_guard<std::mutex> lock(h.mu);
        h.on = on, h.but = std::this_thread::get_id();
        texts = std::exchange(h.texts, {});
    }
    for (const std::string& text : texts) put_there(text);
}
bool detailed() { return is_shown(Level::Detail) || runlog::followed(); }

void speak_to_server() {
    g_behind = true;
    runlog::inner::send_to_server(kMarks);
}

bool behind_server() { return g_behind.load(std::memory_order_relaxed); }

void read_marked(const std::string& raw, Level& level, std::string& text, std::string& clean) {
    text = raw;
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    level = Level::Warning;
    const size_t at = text.find(kMark);
    const char* const letter = at != std::string::npos && at + 1 < text.size() ? std::strchr(kLetters, text[at + 1]) : nullptr;
    if (!letter || !*letter) return void(clean = clean_unmarked(text));
    const Level said = static_cast<Level>((letter - kLetters) % 4);
    const size_t behind = letter - kLetters < 4 ? text.find(kClean, at + 2) : std::string::npos;
    std::string own = letter - kLetters >= 4 ? text.substr(at + 2) : behind != std::string::npos ? text.substr(behind + 1) : std::string(clean::kForeign);
    if (behind != std::string::npos) text.resize(behind);
    const std::string before = at ? clean_unmarked(std::string_view(text).substr(0, at)) : std::string();
    level = at ? std::max(said, level) : said;                // a library that does not end its line stands in front of ours: both are kept, in one line
    text.replace(at, 2, at ? " " : "");
    clean = at ? before + " " + own : std::move(own);
}

void speak_as_server() {
    g_server = true;
    runlog::keep_clean(true);
}
bool is_server() { return g_server.load(std::memory_order_relaxed); }

void pass_on(Level level, const std::string& text, const std::string& clean) {
    if (!says_something(text)) return;
    if (is_shown(level)) show(level, text + "\n");
    runlog::add_clean(level, text, clean, true);
}

std::string grouped(long long n) {
    std::string s = std::to_string(n < 0 ? -n : n);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
    return n < 0 ? "-" + s : s;
}

std::string speed_text(int prompt_tokens, int known, double prompt_tps, int reply_tokens, double reply_tps) {
    std::string s = "prompt " + grouped(prompt_tokens);
    if (known > 0) s += " (" + grouped(known) + " cached)";
    if (prompt_tps > 0) s += " at " + grouped(static_cast<long long>(prompt_tps + 0.5)) + " tok/s";
    s += ", output " + grouped(reply_tokens);
    if (reply_tps > 0) {
        char b[32];
        std::snprintf(b, sizeof(b), reply_tps < 100 ? " at %.1f tok/s" : " at %.0f tok/s", reply_tps);
        s += b;
    }
    return s;
}

bool interactive() {
#ifdef _WIN32
    DWORD mode = 0;                                           // (NUL counts as a terminal for _isatty)
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode) != 0;
#else
    return isatty(STDIN_FILENO) != 0;
#endif
}

bool read_line(std::string& line) {
    line.clear();
    t_middle = false;                                         // Enter ends the line, too
#ifdef _WIN32
    // The byte functions give what a person types in the terminal's own code page; the wide one gives all of it.
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (in != INVALID_HANDLE_VALUE && GetConsoleMode(in, &mode)) {
        std::wstring wide;
        std::vector<wchar_t> part(8192);
        while (wide.empty() || wide.back() != L'\n') {
            DWORD n = 0;
            if (!ReadConsoleW(in, part.data(), static_cast<DWORD>(part.size()), &n, nullptr) || n == 0) return false;
            wide.append(part.data(), n);
        }
        while (!wide.empty() && (wide.back() == L'\n' || wide.back() == L'\r')) wide.pop_back();
        if (!wide.empty() && wide[0] == 0x1A) return false;   // Ctrl+Z ends the input
        const int n = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
        line.resize(static_cast<size_t>(n));
        if (n) WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), line.data(), n, nullptr, nullptr);
        return true;
    }
#endif
    if (!std::getline(std::cin, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

}  // namespace bfuzed::console
