#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winternl.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "util/run_log.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>

#include "product.hpp"
#include "serve/utf8.hpp"
#include "util/clean_copy.hpp"
#include "util/clean_log.hpp"
#include "util/fault.hpp"
#include "util/user_folder.hpp"

namespace bfuzed::runlog {
namespace fs = std::filesystem;
using console::Level;
using inner::Handle;
using inner::kNoFile;
using inner::Page;

namespace {
constexpr size_t kTable = 32768;                              // lines that may wait for a drive, more than the last ones that are asked for (kKept)
constexpr size_t kTextBytes = size_t{8} << 20;                // of their text
constexpr size_t kLongest = 8000;                             // characters of one line; what is longer is cut
constexpr size_t kMostNames = 1000;                           // files of one second
constexpr std::chrono::milliseconds kRound{10};               // while lines come, what is new is written so often
constexpr int kAwake = 10;                                    // rounds without a line until the thread that writes goes to sleep: only the first line after a rest has to wake it
constexpr double kPatience = 1.0;                             // seconds until a drive that took nothing is asked again

#ifdef _WIN32
constexpr std::string_view kLineEnd = "\r\n";
#else
constexpr std::string_view kLineEnd = "\n";
#endif

// ---------------------------------------------------------------------------------------------------------------------
// The lines in memory: their text in one block, which is used again from the start when it is full, and a table of the last ones. Both are there from the beginning and never move, so that a program that
// has crashed can still read them without a lock: a line counts only when its number is the one that was asked for and its text has not been written over.
// ---------------------------------------------------------------------------------------------------------------------
struct Kept {
    std::atomic<uint64_t> n{0};                               // its number; 0 while it is written
    double time = 0.0;
    uint64_t at = 0;                                          // where its text begins, counted over all rounds of the block
    int32_t ahead = 0;                                        // of the clock on the wall before the world's time, in seconds
    uint16_t bytes = 0, clean_bytes = 0;                      // of the text, and of the clean copy that lies behind it
    uint8_t level = 0;
    enum Clean : uint8_t { Same, Behind, Foreign } clean = Same;                                // the line itself; behind it; a line of another program
    bool engine = false;
};
char g_text[kTextBytes];
Kept g_kept[kTable];
std::atomic<uint64_t> g_count{0}, g_end{0};                   // the newest line; the end of its text
std::atomic<double> g_began{0.0};                             // when the first line of this run was said
uint64_t g_first = 1;                                         // the oldest line that is still there
std::mutex g_lines;                                           // held for a copy of a few hundred bytes, never while something is written or formatted

std::atomic<bool> g_crashed{false};

// ---------------------------------------------------------------------------------------------------------------------
// The time
// ---------------------------------------------------------------------------------------------------------------------
struct Wall {
    int64_t day;                                              // since the first of January 1970
    unsigned year, month, date, hour, minute, second, milli;
};

int64_t days_until(int64_t year, unsigned month, unsigned date) {   // the proleptic Gregorian calendar, in rounds of 400 years that begin in March
    year -= month <= 2;
    const int64_t era = (year >= 0 ? year : year - 399) / 400;
    const unsigned of_era = static_cast<unsigned>(year - era * 400), of_year = (153 * (month > 2 ? month - 3 : month + 9) + 2) / 5 + date - 1;
    return era * 146097 + static_cast<int64_t>(of_era * 365 + of_era / 4 - of_era / 100 + of_year) - 719468;
}

Wall wall(double time, int ahead) {
    const int64_t ms = static_cast<int64_t>(time * 1000.0 + 0.5) + int64_t{ahead} * 1000;
    Wall w{};
    w.day = ms / 86400000;
    const unsigned rest = static_cast<unsigned>(ms - w.day * 86400000);
    w.hour = rest / 3600000, w.minute = rest / 60000 % 60, w.second = rest / 1000 % 60, w.milli = rest % 1000;
    const int64_t z = w.day + 719468, era = z / 146097;
    const unsigned of_era = static_cast<unsigned>(z - era * 146097), years = (of_era - of_era / 1460 + of_era / 36524 - of_era / 146096) / 365;
    const unsigned of_year = of_era - (365 * years + years / 4 - years / 100), month = (5 * of_year + 2) / 153;
    w.date = of_year - (153 * month + 2) / 5 + 1;
    w.month = month < 10 ? month + 3 : month - 9;
    w.year = static_cast<unsigned>(static_cast<int64_t>(years) + era * 400) + (w.month <= 2 ? 1 : 0);
    return w;
}

// How far the clock on the wall is ahead of the world's time. The system is asked once in a quarter of an hour (no zone changes in between), as it takes a lock to answer; after a crash its last answer
// counts.
int zone(double time) {
    static std::atomic<int64_t> known{0};                     // the quarter, times 2^20, and the seconds above -2^19
    const int64_t second = static_cast<int64_t>(time), quarter = second / 900, last = known.load(std::memory_order_relaxed);
    if (last >> 20 == quarter || g_crashed.load(std::memory_order_relaxed)) return last ? static_cast<int>(last & 0xFFFFF) - (1 << 19) : 0;
    const std::time_t t = static_cast<std::time_t>(second);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &t);
#else
    localtime_r(&t, &local);
#endif
    const int64_t there = days_until(local.tm_year + 1900, static_cast<unsigned>(local.tm_mon + 1), static_cast<unsigned>(local.tm_mday)) * 86400 + local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec;
    const int64_t ahead = there - second;
    known.store((quarter << 20) + ahead + (1 << 19), std::memory_order_relaxed);
    return static_cast<int>(ahead);
}

void put_date(Page& to, const Wall& w) { to.number(w.year, 4).put("-").number(w.month, 2).put("-").number(w.date, 2); }
void put_clock(Page& to, const Wall& w, std::string_view between) { to.number(w.hour, 2).put(between).number(w.minute, 2).put(between).number(w.second, 2); }

// ---------------------------------------------------------------------------------------------------------------------
// The lines as the files show them: "14:05:33.120  Ready in 6.8 s", with a word in front of the text of a warning and an error
// ---------------------------------------------------------------------------------------------------------------------
void put_line(Page& to, const Wall& w, Level level, std::string_view text) {
    put_clock(to, w, ":");
    to.put(".").number(w.milli, 3).put("  ").put(inner::word_of(level)).put(inner::without_word(level, text)).end_line();
}

void put_day(Page& to, const Wall& w) { to.put("-- "), put_date(to, w), to.put(" --").end_line(); }

double since_start(double time) {
    const double began = g_began.load(std::memory_order_relaxed);
    return began > 0.0 ? time - began : 0.0;
}

// A line of the clean copy: "+426.3 s  Ready in 6.8 s"
void put_after(Page& to, double seconds) {
    const uint64_t tenths = seconds > 0 ? static_cast<uint64_t>(seconds * 10.0 + 0.5) : 0;
    to.put("+").number(tenths / 10, 1).put(".").number(tenths % 10, 1).put(" s");
}
void put_clean(Page& to, double after, Level level, std::string_view text) {
    put_after(to, after);
    to.put("  ").put(inner::word_of(level)).put(inner::without_word(level, text)).end_line();
}
std::string_view clean_of(const Kept& k) {
    const char* const text = g_text + k.at % kTextBytes;
    return k.clean == Kept::Same ? std::string_view(text, k.bytes) : k.clean == Kept::Behind ? std::string_view(text + k.bytes, k.clean_bytes) : console::clean::kForeign;
}

void put_grouped(Page& to, uint64_t n) {                      // 217,112
    if (n >= 1000) put_grouped(to, n / 1000);
    if (n >= 1000) to.put(",").number(n % 1000, 3);
    else to.number(n, 1);
}

struct Reader {                                               // how far somebody has read
    uint64_t next = 1;
    int64_t day = 0;                                          // the day that the text in front of him is of
    uint64_t lost = 0;                                        // lines he came too late for
};

enum class Form { File, Clean, Report, Server };              // Clean: the clean copy of each. Report: the same, and no word about the day. Server: each behind the mark of its level, and its clean copy behind it

// Copies the lines from `r.next` to `last`, as many as fit. The caller holds g_lines, or the program has crashed.
void take(Reader& r, uint64_t last, Page& to, Form form, const char* const* marks) {
    if (r.next + kTable <= last) r.lost += last - kTable + 1 - r.next, r.next = last - kTable + 1;
    for (; r.next <= last; ++r.next) {
        const Kept& k = g_kept[r.next % kTable];
        const bool there = k.n.load(std::memory_order_acquire) == r.next && k.at + kTextBytes >= g_end.load(std::memory_order_acquire);
        const size_t begin = static_cast<size_t>(k.at % kTextBytes), bytes = k.bytes, more = k.clean == Kept::Behind ? k.clean_bytes : 0;
        if (!there || begin + bytes + more > kTextBytes) {
            ++r.lost;
            continue;
        }
        if (to.room() < bytes + more + 250) break;            // (room for the day, the time and a word about lost lines)
        const Wall w = wall(k.time, k.ahead);
        const double after = since_start(k.time);
        const bool clean = form == Form::Clean || form == Form::Report;
        if (clean && clean_of(k).empty()) continue;           // (all of it was left out)
        if (r.lost) {
            const bool early = r.next == r.lost + 1;
            if (form == Form::Server) to.put(marks[4 + static_cast<int>(Level::Warning)]);
            else if (clean) put_after(to, after), to.put("  (");
            else to.put("(");
            put_grouped(to, r.lost);
            to.put(early ? " earlier lines were no longer in memory" : " lines are missing here: they came faster than they could be written");
            if (form == Form::Server) to.put("\n");
            else to.put(")").end_line();
            r.lost = 0;
        }
        const std::string_view text(g_text + begin, bytes);
        if (form == Form::Server) {
            to.put(marks[(k.clean == Kept::Same ? 4 : 0) + (k.level & 3)]).put(text);
            if (more) to.put({&inner::kCleanMark, 1}).put(clean_of(k));
            to.put("\n");
            continue;
        }
        if (w.day != r.day && form != Form::Report) put_day(to, w);
        r.day = w.day;
        if (clean) put_clean(to, after, static_cast<Level>(k.level & 3), clean_of(k));
        else put_line(to, w, static_cast<Level>(k.level & 3), text);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// What a line may hold
// ---------------------------------------------------------------------------------------------------------------------
constexpr std::string_view kSecrets[] = {"--api-key", "--admin-token"};                           // what stands behind them is shown to nobody

bool names_secret(std::string_view line) { return std::any_of(std::begin(kSecrets), std::end(kSecrets), [&](std::string_view o) { return line.find(o) != std::string_view::npos; }); }

// Nothing but printable ASCII? Eight characters at a time, as nearly every line is.
bool plain(std::string_view s) {
    constexpr uint64_t blanks = 0x2020202020202020u, tops = 0x8080808080808080u;
    uint64_t odd = 0, eight = blanks;
    size_t i = 0;
    for (; i + 8 <= s.size(); i += 8) {
        std::memcpy(&eight, s.data() + i, 8);
        odd |= eight | (eight - blanks);
    }
    eight = blanks;
    if (i < s.size()) std::memcpy(&eight, s.data() + i, s.size() - i);
    odd |= eight | (eight - blanks);
    return (odd & tops) == 0;
}

// `bfuzed --serve --api-key ****`. A sentence that only names the option ("--api-key asks for one") stays as it is: no program stands in front of it, and a short plain word behind it.
void mask_keys(std::string& line, std::string_view option) {
    for (size_t at = line.find(option); at != std::string::npos; at = line.find(option, at + 1)) {
        size_t from = at + option.size();
        if (from < line.size() && line[from] == '"') ++from;                                    // "--api-key" "..."
        if (from >= line.size() || (line[from] != '=' && line[from] != ' ')) continue;          // the end, or --api-key-file
        const bool given = line[from] == '=' || line.rfind(product_slug(), at) != std::string::npos;
        from = line.find_first_not_of(line[from], from);
        if (from == std::string::npos) return;
        size_t to = from + 1;
        if (line[from] == '"') {
            while (to < line.size() && line[to] != '"') to += line[to] == '\\' ? 2 : 1;
            to = std::min(to + 1, line.size());
        } else {
            to = std::min(line.find(' ', from), line.size());
        }
        const std::string_view word(line.data() + from, to - from);
        if (!given && word.size() <= 12 && word.find_first_not_of("abcdefghijklmnopqrstuvwxyz.,;:)") == std::string_view::npos) continue;
        line.replace(from, to - from, "****");
    }
}

std::string cleaned(std::string_view text) {
    std::string s(text);
    for (char& c : s)
        if ((static_cast<unsigned char>(c) < 0x20 && c != '\t') || c == 0x7F) c = ' ';
    s = sanitize_utf8(s);
    for (const std::string_view option : kSecrets) mask_keys(s, option);
    if (s.size() > kLongest) {
        const size_t all = s.size();
        s.resize(kLongest - 60);
        s.resize(utf8_complete_prefix(s));
        s += " ... (" + std::to_string(all - s.size()) + " more characters)";
    }
    return s;
}

std::string slug(std::string_view text) {                     // "Not enough VRAM" -> "not-enough-vram"
    std::string s;
    for (const char c : text) {
        const bool good = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'), big = c >= 'A' && c <= 'Z';
        if (good || big) s += big ? static_cast<char>(c - 'A' + 'a') : c;
        else if (!s.empty() && s.back() != '-') s += '-';
        if (s.size() >= 60) break;
    }
    while (!s.empty() && s.back() == '-') s.pop_back();
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// What is asked for all the time and quickly told. Never destroyed: other threads still speak while the program ends.
// ---------------------------------------------------------------------------------------------------------------------
struct Known {
    std::mutex lock;
    std::string asked;                                        // the folder that was asked for; empty: `logs` beside the program
    std::vector<std::pair<std::string, std::string>> facts;
    std::string file, clean;                                  // of this run, and of its clean copy
};
Known& known() {
    static Known* const k = new Known;
    return *k;
}

// ---------------------------------------------------------------------------------------------------------------------
// The folder, in the form that the system's own calls take
// ---------------------------------------------------------------------------------------------------------------------
#ifdef _WIN32
using Letter = wchar_t;
constexpr Letter kSlash = L'\\';
#else
using Letter = char;
constexpr Letter kSlash = '/';
#endif

struct Folder {
    Letter path[1200];
    size_t length, root;                                      // `root`: where the part begins that can be made
    char text[3600];                                          // as a person reads it
    size_t text_bytes;
};
struct Folders { Folder chosen, own; };                       // `own`: the user's own folder for such files, when the chosen one cannot be written
Folders g_folders[2];                                         // two, so that a crash finds one whole while the other changes
std::atomic<int> g_folders_now{-1};                           // -1: not known yet
std::atomic<bool> g_use_own{false};

const Folder& folder_now() {
    const Folders& f = g_folders[std::max(g_folders_now.load(), 0)];
    return g_use_own.load() ? f.own : f.chosen;
}

fs::path path_of(const std::string& text) {
    try {
        return fs::path(std::u8string(text.begin(), text.end()));
    } catch (const std::exception&) {
        return fs::path(text);                                // not UTF-8: as the system reads it
    }
}

std::string text_of(const fs::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

fs::path beside_program() {
#ifdef _WIN32
    std::wstring self(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
        if (n < self.size()) {
            self.resize(n);
            break;
        }
        self.resize(self.size() * 2);
    }
    return fs::path(self).parent_path();
#else
    std::error_code ec;
    return fs::read_symlink("/proc/self/exe", ec).parent_path();
#endif
}

// May files be made there, or the folder itself while it is missing? Nothing is made to find out.
bool can_write(const fs::path& wanted) {
    std::error_code ec;
    fs::path dir = fs::absolute(wanted, ec);
    while (!fs::exists(dir, ec)) {
        const fs::path up = dir.parent_path();
        if (up.empty() || up == dir) return false;
        dir = up;
    }
    if (!fs::is_directory(dir, ec)) return false;
#ifdef _WIN32
    const DWORD rights = FILE_ADD_SUBDIRECTORY | (fs::exists(wanted, ec) ? FILE_ADD_FILE : 0);
    const HANDLE h = CreateFileW(dir.c_str(), rights, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    CloseHandle(h);
    return true;
#else
    return ::access(dir.c_str(), W_OK | X_OK) == 0;
#endif
}

void fill(Folder& f, const fs::path& given) {
    std::error_code ec;
    fs::path dir = fs::absolute(given, ec).lexically_normal();
    if (!dir.has_filename()) dir = dir.parent_path();         // "logs/" is "logs"
    f = Folder{};
#ifdef _WIN32
    dir.make_preferred();
    std::wstring s = dir.native();
    size_t root = dir.root_path().native().size();
    if (s.rfind(LR"(\\?\)", 0) == 0) s.replace(0, 4, LR"(\??\)");
    else if (s.rfind(LR"(\\)", 0) == 0) s.replace(0, 1, LR"(\??\UNC)"), root += 6;
    else s.insert(0, LR"(\??\)"), root += 4;
#else
    const std::string& s = dir.native();
    const size_t root = dir.root_path().native().size();
#endif
    const std::string text = text_of(dir);
    if (s.size() + 300 > std::size(f.path) || text.size() > sizeof(f.text)) return;             // too long: its length stays 0, and nothing is written there
    std::copy(s.begin(), s.end(), f.path);
    std::copy(text.begin(), text.end(), f.text);
    f.length = s.size(), f.root = root, f.text_bytes = text.size();
}

#ifdef _WIN32
decltype(&NtCreateFile) g_make = nullptr;                     // (CreateFileW takes memory of the heap, which a crash may have left locked)
#endif

void choose_folders(bool again) {
    if (!again && g_folders_now.load() >= 0) return;
    Known& k = known();
    const std::lock_guard<std::mutex> lock(k.lock);
    if (!again && g_folders_now.load() >= 0) return;
#ifdef _WIN32
    if (!g_make) g_make = reinterpret_cast<decltype(&NtCreateFile)>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtCreateFile")));
#endif
    const int next = g_folders_now.load() == 0 ? 1 : 0;
    const fs::path chosen = k.asked.empty() ? beside_program() / "logs" : path_of(k.asked);
    fill(g_folders[next].chosen, chosen);
    fill(g_folders[next].own, path_of(user_folder(UserFolder::State)) / "logs");
    g_use_own = g_folders[next].chosen.length == 0 || !can_write(chosen);
    g_folders_now = next;
}

const char* name_of(Kind kind) { return kind == Kind::Runs ? "runs" : kind == Kind::Errors ? "errors" : kind == Kind::Clean ? "clean" : "clean/errors"; }

fs::path folder_of(Kind kind) {
    choose_folders(false);
    const Folder& f = folder_now();
    return path_of(std::string(f.text, f.text_bytes)) / name_of(kind);
}

// ---------------------------------------------------------------------------------------------------------------------
// Files, by plain system calls
// ---------------------------------------------------------------------------------------------------------------------
enum class Made { Yes, Taken, NoFolder, No };

// Makes the file `path`, or the folder; or opens the file that is there, to add to it.
enum class Want { NewFile, OldFile, Folder };
Made make(Letter* path, size_t length, Want want, Handle& file) {
#ifdef _WIN32
    UNICODE_STRING name{static_cast<USHORT>(length * sizeof(wchar_t)), static_cast<USHORT>(length * sizeof(wchar_t)), path};
    OBJECT_ATTRIBUTES about{};
    InitializeObjectAttributes(&about, &name, OBJ_CASE_INSENSITIVE, nullptr, nullptr);
    IO_STATUS_BLOCK state{};
    HANDLE h = nullptr;
    const bool folder = want == Want::Folder;
    if (!g_make) return Made::No;
    const NTSTATUS s = g_make(&h, (folder ? FILE_LIST_DIRECTORY : FILE_APPEND_DATA) | SYNCHRONIZE, &about, &state, nullptr, FILE_ATTRIBUTE_NORMAL,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | (folder ? FILE_SHARE_DELETE : 0), folder ? FILE_OPEN_IF : want == Want::NewFile ? FILE_CREATE : FILE_OPEN,
                              (folder ? FILE_DIRECTORY_FILE : FILE_NON_DIRECTORY_FILE | FILE_OPEN_REPARSE_POINT) | FILE_SYNCHRONOUS_IO_NONALERT, nullptr, 0);
    if (s < 0) return static_cast<uint32_t>(s) == 0xC0000035u ? Made::Taken : static_cast<uint32_t>(s) == 0xC000003Au ? Made::NoFolder : Made::No;
    if (folder) CloseHandle(h);
    else file = reinterpret_cast<Handle>(h);
#else
    const Letter behind = path[length];
    path[length] = 0;
    const int fd = want == Want::Folder ? ::mkdir(path, 0755) : ::open(path, O_WRONLY | O_APPEND | O_CLOEXEC | O_NOFOLLOW | (want == Want::NewFile ? O_CREAT | O_EXCL : 0), 0644);
    path[length] = behind;
    if (want == Want::Folder) return fd == 0 || errno == EEXIST ? Made::Yes : Made::No;
    if (fd < 0) return errno == EEXIST ? Made::Taken : errno == ENOENT ? Made::NoFolder : Made::No;
    file = fd;
#endif
    return Made::Yes;
}

Made make_in(const Folder& f, Kind kind, std::string_view name, Want want, Handle& file) {
    Letter path[1600];
    if (f.length == 0 || name.size() > 260) return Made::No;
    size_t n = 0;
    const auto add = [&](std::string_view text) { for (const char c : text) path[n++] = c == '/' ? kSlash : static_cast<Letter>(c); };
    std::memcpy(path, f.path, f.length * sizeof(Letter));
    n = f.length;
    path[n++] = kSlash, add(name_of(kind));
    const size_t folder = n;
    path[n++] = kSlash, add(name);
    Made made = make(path, n, want, file);
    if (made != Made::NoFolder || want != Want::NewFile) return made;
    for (size_t i = f.root; i <= folder; ++i)                 // the folders on the way, as far as they are missing
        if (path[i] == kSlash) make(path, i, Want::Folder, file);
    return make(path, n, want, file);
}

std::atomic<uint32_t> g_next_error{1};                        // the number that it will get; it only grows

// A new file <stem>.log, or <stem>-2.log and so on when that is taken; for an error <stem>_<its number>.log.
Handle make_file(Kind kind, std::string_view stem, Page& name) {
    if (!g_crashed.load()) choose_folders(false);
    for (const bool other : {false, true}) {                  // the folder that is used, and then the other one
        const Folders& f = g_folders[std::max(g_folders_now.load(), 0)];
        const bool own = g_use_own.load() != other;
        Made made = Made::Taken;
        for (size_t i = 1; made == Made::Taken && i < kMostNames; ++i) {
            name.clear();
            name.put(stem);
            if (kind == Kind::Errors) name.put("_").number(g_next_error.fetch_add(1));
            else if (i > 1) name.put("-").number(i);
            name.put(".log");
            Handle file = kNoFile;
            made = make_in(own ? f.own : f.chosen, kind, name.text(), Want::NewFile, file);
            if (made != Made::Yes) continue;
            g_use_own = own;
            return file;
        }
    }
    name.clear();
    return kNoFile;
}

size_t put_some(Handle to, std::string_view text) {           // how much of it went
    size_t done = 0;
    while (done < text.size()) {
#ifdef _WIN32
        DWORD n = 0;
        if (!WriteFile(reinterpret_cast<HANDLE>(to), text.data() + done, static_cast<DWORD>(std::min<size_t>(text.size() - done, 1u << 20)), &n, nullptr) || n == 0) break;
#else
        const ssize_t n = ::write(static_cast<int>(to), text.data() + done, text.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
#endif
        done += static_cast<size_t>(n);
    }
    return done;
}

// ---------------------------------------------------------------------------------------------------------------------
// Where the lines go as they come: the file of this run, or the server. One thread writes both.
// ---------------------------------------------------------------------------------------------------------------------
struct Outlet {
    const Form form;
    Handle to = kNoFile;
    const char* const* marks = nullptr;                       // for the server
    Reader reader;
    char piece[16384];                                        // what goes out next, and how much of it went already
    size_t at = 0, end = 0;
    double again = 0.0;                                       // it took nothing: not to be asked before this time
    explicit Outlet(Form f) : form(f) {}
};
Outlet g_run{Form::File}, g_clean{Form::Clean}, g_manager{Form::Server};
std::atomic<bool> g_keep_clean{false};
uint64_t g_run_bytes = 0;                                     // of the file of the run (these three with g_outlets)
std::string g_run_what;                                       // as record() was asked; empty: the file was named by the user and stays the one it is
uint64_t g_largest = 0;
std::mutex g_outlets;                                         // held while they are written; nobody who only says a line waits for it
std::atomic<bool> g_writing{false};                           // the same for a crash, which must not wait for a lock
std::atomic<bool> g_recording{false}, g_sending{false};       // to the file; to the server
std::atomic<bool> g_through{false};                           // there is no thread that writes (the program ends): whoever says a line writes it
bool g_writer = false;                                        // the thread runs
std::atomic<bool> g_asleep{false};                            // and sleeps until a line is said
struct Bed { std::mutex lock; std::condition_variable wake; };
Bed& bed() {                                                  // never destroyed: it is slept in when the program ends
    static Bed* const b = new Bed;
    return *b;
}

// Writes everything the outlet does not have yet, up to line `last`.
void feed(Outlet& o, uint64_t last, bool crashed) {
    if (o.to == kNoFile || (!crashed && o.again > 0.0 && inner::now() < o.again)) return;
    o.again = 0.0;
    while (crashed || !g_crashed.load()) {
        if (o.at < o.end) {
            const size_t put = put_some(o.to, {o.piece + o.at, o.end - o.at});
            o.at += put;
            if (&o == &g_run) g_run_bytes += put;
            if (o.at < o.end) {
                o.again = inner::now() + kPatience;           // a full drive: later perhaps, the lines stay in memory for a while
                return;
            }
        }
        Page page(o.piece, sizeof(o.piece));
        {
            std::unique_lock<std::mutex> lock(g_lines, std::defer_lock);
            if (!crashed) lock.lock();
            take(o.reader, last, page, o.form, o.marks);
        }
        o.at = 0, o.end = page.text().size();
        if (o.end == 0) return;
    }
}

struct Writing {
    Writing() { g_writing = true; }
    ~Writing() { g_writing = false; }
};

void write_out() {                                            // (g_outlets is held)
    const Writing writing;
    const uint64_t last = g_count.load();
    feed(g_run, last, false);
    feed(g_clean, last, false);
    feed(g_manager, last, false);
}

void end_run(std::string_view word) {                         // (g_outlets is held)
    if (g_run.to == kNoFile) return;
    g_run.again = g_clean.again = 0.0;
    write_out();
    const Writing writing;
    const double now = inner::now();
    const Wall w = wall(now, zone(now));
    for (Outlet* const o : {&g_run, &g_clean}) {
        if (o->to == kNoFile) continue;
        if (o->at == o->end) {
            char room[200];
            Page page(room, sizeof(room));
            if (w.day != o->reader.day) put_day(page, w);
            if (o == &g_run) put_line(page, w, Level::Info, word);
            else put_clean(page, since_start(now), Level::Info, word);
            put_some(o->to, page.text());
        }
        inner::close(o->to);
        o->to = kNoFile;
    }
    g_recording = false;
    const std::lock_guard<std::mutex> lock(known().lock);
    known().file.clear(), known().clean.clear();
}

void at_exit() {
    g_through = true;
    for (int i = 0; i < 200; ++i) {                           // a drive that does not answer must not keep the program from ending
        if (g_outlets.try_lock()) {
            end_run("The program ends here.");
            g_manager.again = 0.0;
            write_out();
            g_outlets.unlock();
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// Until somebody says a line behind number `seen`.
void sleep_until_said(uint64_t seen) {
    std::unique_lock<std::mutex> lock(bed().lock);
    g_asleep = true;                                          // whoever says a line counts it and then looks at this; here it is the other way round, so one of the two sees the other
    bed().wake.wait(lock, [&] { return !g_asleep.load() || g_count.load() != seen; });
    g_asleep = false;
}

bool begin_run(const std::string& what, std::string& err, const std::string& path, uint64_t from);

void next_file(std::string& err) {                            // when the one of the run has become too large (g_outlets is held)
    if (g_run.to == kNoFile || g_largest == 0 || g_run_bytes < g_largest || g_run_what.empty() || g_run.at < g_run.end) return;
    const std::string what = g_run_what;
    const uint64_t next = g_count.load() + 1;                 // (end_run writes what was said until now)
    end_run("This file is full; the log goes on in the next one.");
    begin_run(what, err, {}, std::max(next, g_run.reader.next));
}

void write_on() {                                             // the thread that writes
    bool told = false, stuck = false, full = false;           // `stuck`: an outlet took nothing; `full`: it is the drive of the file
    std::string trouble;
    uint64_t last = 0;
    for (int quiet = 0;;) {
        if (stuck) std::this_thread::sleep_for(std::chrono::duration<double>(kPatience));
        else if (quiet < kAwake) std::this_thread::sleep_for(kRound);
        else sleep_until_said(last);
        last = g_count.load();
        if (!trouble.empty()) console::warn("%s\n", console::reason(std::exchange(trouble, {})));
        {
            const std::lock_guard<std::mutex> lock(g_outlets);
            const auto waits = [&](const Outlet& o) { return o.to != kNoFile && (o.reader.next <= last || o.at < o.end); };
            if (!waits(g_run) && !waits(g_clean) && !waits(g_manager)) {
                quiet = std::min(quiet + 1, kAwake), stuck = false;
                continue;
            }
            write_out();
            next_file(trouble);
            full = g_run.again > 0.0, stuck = full || g_clean.again > 0.0 || g_manager.again > 0.0;
            quiet = 0;
        }
        if (full && !told) console::warn("The log of this run cannot be written any more: its drive is full or gone. It goes on as soon as there is room.\n");
        told = full;
    }
}

void start_writer() {                                         // (g_outlets is held)
    if (g_writer) return;
    g_writer = true;
    std::atexit(at_exit);
    try {
        std::thread(write_on).detach();
    } catch (const std::exception&) {
        g_through = true;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Listeners
// ---------------------------------------------------------------------------------------------------------------------
struct Ear {
    int number = 0;
    std::function<void(const Line&)> heard;
    std::atomic<int> inside{0};                               // threads that are telling it something
    std::atomic<bool> gone{false};
};
using Ears = std::vector<std::shared_ptr<Ear>>;
struct Hearing {
    std::mutex lock;                                          // for the list only. Whoever listens takes locks of its own, which the one who speaks may hold: nobody waits here while somebody is told
    std::shared_ptr<const Ears> ears = std::make_shared<const Ears>();
    int numbers = 0;
};
Hearing& hearing() {
    static Hearing* const h = new Hearing;
    return *h;
}
std::atomic<int> g_listening{0};
thread_local bool t_telling = false;

void tell(const Line& line) {
    if (t_telling) return;                                    // a listener that says something itself: without this it would never end
    std::shared_ptr<const Ears> ears;
    {
        const std::lock_guard<std::mutex> lock(hearing().lock);
        ears = hearing().ears;
    }
    for (const std::shared_ptr<Ear>& ear : *ears) {
        struct Inside {
            Ear& ear;
            explicit Inside(Ear& e) : ear(e) { t_telling = true, ++ear.inside; }
            ~Inside() { t_telling = false, --ear.inside; }
        } const inside(*ear);
        if (!ear->gone.load()) ear->heard(line);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The head of a file, and the names a web page may ask for
// ---------------------------------------------------------------------------------------------------------------------
struct Ready {                                                // for the file of a crash, in memory of its own
    char facts[12000], model[400];
    size_t facts_bytes, model_bytes;
};
Ready g_ready[2];
std::atomic<int> g_ready_now{0};

// A name of the folder and nothing else: no way out of it, no drive, no second stream of a file, no device.
bool good_name(const std::string& name) {
    if (name.size() < 5 || name.size() > 200 || name[0] == '.' || name.compare(name.size() - 4, 4, ".log") != 0) return false;
    if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != std::string::npos || name.find("..") != std::string::npos) return false;
    std::string stem = name.substr(0, name.find('.'));
    for (char& c : stem) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    for (const char* const device : {"con", "prn", "aux", "nul"})
        if (stem == device) return false;
    return !(stem.size() == 4 && (stem.compare(0, 3, "com") == 0 || stem.compare(0, 3, "lpt") == 0) && stem[3] >= '0' && stem[3] <= '9');
}

constexpr const char* kLastError = "last-error";

uint32_t number_kept(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    uint32_t n = 0;
    return f >> n ? n : 0;
}

// Of the errors that there are and that there were, in both folders. Only names are looked at.
uint32_t highest_error() {
    uint32_t most = 0;
    const Folders& all = g_folders[std::max(g_folders_now.load(), 0)];
    for (const Folder* const f : {&all.chosen, &all.own}) {
        const fs::path dir = path_of(std::string(f->text, f->text_bytes));
        if (f->length == 0) continue;
        most = std::max(most, number_kept(dir / kLastError));
        std::error_code ec;
        for (fs::directory_iterator it(dir / name_of(Kind::Errors), ec), end; !ec && it != end; it.increment(ec)) {
            try {
                most = std::max(most, error_number(text_of(it->path().filename())));
            } catch (const std::exception&) {}                // a name that is no text: not one of ours
        }
    }
    return most;
}

bool same_name(const std::string& a, const std::string& b) {
#ifdef _WIN32
    return a.size() == b.size() && _strnicmp(a.c_str(), b.c_str(), a.size()) == 0;
#else
    return a == b;
#endif
}

// Size and time of an ordinary file; false for a folder, a link and everything else.
bool look(const fs::path& path, File& f) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &d) || (d.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DEVICE))) return false;
    f.bytes = (uint64_t{d.nFileSizeHigh} << 32) | d.nFileSizeLow;
    f.time = static_cast<double>((uint64_t{d.ftLastWriteTime.dwHighDateTime} << 32) | d.ftLastWriteTime.dwLowDateTime) / 1e7 - 11644473600.0;
#else
    struct stat s{};
    if (::lstat(path.c_str(), &s) != 0 || !S_ISREG(s.st_mode)) return false;
    f.bytes = static_cast<uint64_t>(s.st_size);
    f.time = static_cast<double>(s.st_mtim.tv_sec) + static_cast<double>(s.st_mtim.tv_nsec) / 1e9;
#endif
    return true;
}

// An ordinary file for reading, never through a link.
class Source {
public:
    explicit Source(const fs::path& path) {
#ifdef _WIN32
        h_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        FILE_ATTRIBUTE_TAG_INFO about{};
        LARGE_INTEGER n{};
        good_ = h_ != INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(h_, FileAttributeTagInfo, &about, sizeof(about)) && GetFileType(h_) == FILE_TYPE_DISK &&
                !(about.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) && GetFileSizeEx(h_, &n);
        bytes_ = static_cast<uint64_t>(n.QuadPart);
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        struct stat s{};
        good_ = fd_ >= 0 && ::fstat(fd_, &s) == 0 && S_ISREG(s.st_mode);
        bytes_ = static_cast<uint64_t>(s.st_size);
#endif
    }
    ~Source() {
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;
    bool good() const { return good_; }
    uint64_t bytes() const { return bytes_; }
    std::string read(uint64_t at, uint64_t bytes) const {     // less of it when the file ends before
        std::string text(static_cast<size_t>(bytes), '\0');
        size_t done = 0;
        while (done < text.size()) {
#ifdef _WIN32
            OVERLAPPED where{};
            where.Offset = static_cast<DWORD>(at + done), where.OffsetHigh = static_cast<DWORD>((at + done) >> 32);
            DWORD n = 0;
            if (!ReadFile(h_, text.data() + done, static_cast<DWORD>(std::min<size_t>(text.size() - done, 1u << 24)), &n, &where) || n == 0) break;
#else
            const ssize_t n = ::pread(fd_, text.data() + done, text.size() - done, static_cast<off_t>(at + done));
            if (n <= 0) break;
#endif
            done += static_cast<size_t>(n);
        }
        text.resize(done);
        return text;
    }
private:
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    bool good_ = false;
    uint64_t bytes_ = 0;
};

// The head of the run's file: the program, the day, the facts.
std::string head(double now) {
    std::string room(4000, '\0');
    const auto known_facts = facts();
    for (const auto& [name, value] : known_facts) room.resize(room.size() + 40 + name.size() + value.size());
    Page page(room.data(), room.size());
    page.put(kProductName).put(" ").put(kProductVersion).end_line();
    put_date(page, wall(now, zone(now)));
    page.end_line().end_line();
    for (const auto& [name, value] : known_facts) page.row(name, value);
    if (!known_facts.empty()) page.end_line();
    return std::string(page.text());
}

// The file that was named with --log-file; what is in it stays.
Handle open_named(const fs::path& path) {
#ifdef _WIN32
    const DWORD rights = FILE_APPEND_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
    return reinterpret_cast<Handle>(CreateFileW(path.c_str(), rights, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
#else
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
#endif
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Where the files go
// ---------------------------------------------------------------------------------------------------------------------
void set_folder(const std::string& folder) {
    {
        const std::lock_guard<std::mutex> lock(known().lock);
        known().asked = folder;
    }
    choose_folders(true);
}

std::string folder() {
    choose_folders(false);
    const Folder& f = folder_now();
    return std::string(f.text, f.text_bytes);
}

void set_fact(const std::string& name, const std::string& value) {
    const std::string what = cleaned(value);
    bool changed = false;
    {
        Known& k = known();
        const std::lock_guard<std::mutex> lock(k.lock);
        const auto at = std::find_if(k.facts.begin(), k.facts.end(), [&](const auto& f) { return f.first == name; });
        changed = at == k.facts.end() ? !what.empty() : at->second != what;
        if (at == k.facts.end() && changed) k.facts.emplace_back(name, what);
        else if (at != k.facts.end() && what.empty()) k.facts.erase(at);
        else if (at != k.facts.end()) at->second = what;
        const int next = 1 - g_ready_now.load();
        Ready& r = g_ready[next];
        Page page(r.facts, sizeof(r.facts));
        r.model_bytes = 0;
        for (const auto& [n, v] : k.facts) {
            if (n != "Model") page.row(n, v);
            else r.model_bytes = v.copy(r.model, sizeof(r.model));
        }
        r.facts_bytes = page.text().size();
        g_ready_now = next;
    }
    if (changed && recording()) add_clean(Level::Detail, name + ": " + what, name + ": " + console::clean::word_for(what), !console::is_server());
}

std::vector<std::pair<std::string, std::string>> facts() {
    const std::lock_guard<std::mutex> lock(known().lock);
    return known().facts;
}

std::string masked_command_line(const std::vector<std::string>& words) {
    const auto quoted = [](const std::string& w) { return w.empty() || w.find_first_of(" \t\"") != std::string::npos ? "\"" + w + "\"" : w; };
    std::string line = product_slug();
    size_t i = 0;
    if (!words.empty() && words[0].rfind("-", 0) != 0) {      // the program itself, without its folder
        const fs::path program = path_of(words[0]).filename();
        line = quoted(text_of(program.extension() == ".exe" ? program.stem() : program));
        i = 1;
    }
    for (; i < words.size(); ++i) {
        const std::string& w = words[i];
        const size_t is = w.rfind("--", 0) == 0 ? w.find('=') : std::string::npos;
        const std::string name = w.substr(0, is);
        const char* const hidden = std::find(std::begin(kSecrets), std::end(kSecrets), name) != std::end(kSecrets) ? "****" : name == "--prompt" || name == "--system-prompt" || name == "--tokens" ? "..." : nullptr;
        line += " " + (hidden && is != std::string::npos ? name + "=" + hidden : quoted(w));
        if (hidden && is == std::string::npos && i + 1 < words.size()) line += std::string(" ") + hidden, ++i;
    }
    return line;
}

// ---------------------------------------------------------------------------------------------------------------------
// Lines
// ---------------------------------------------------------------------------------------------------------------------
void add(Level level, std::string_view line, bool engine) { add_clean(level, line, console::clean::kForeign, engine); }

void add_clean(Level level, std::string_view line, std::string_view clean, bool engine) {
    bool same = clean.data() == line.data() && clean.size() == line.size();
    const auto as_kept = [](std::string_view s, std::string& other) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.remove_suffix(1);
        if (s.size() <= kLongest && plain(s) && !names_secret(s)) return s;
        other = cleaned(s);
        return std::string_view(other);
    };
    std::string other, other_clean;
    line = as_kept(line, other);
    if (!same) clean = as_kept(clean, other_clean), same = clean == line;
    const Kept::Clean is = same ? Kept::Same : clean == console::clean::kForeign ? Kept::Foreign : Kept::Behind;
    const size_t more = is == Kept::Behind ? clean.size() : 0;
    const double time = inner::now();
    const int ahead = zone(time);
    uint64_t n = 0;
    {
        const std::lock_guard<std::mutex> lock(g_lines);
        n = g_count.load(std::memory_order_relaxed) + 1;
        uint64_t at = g_end.load(std::memory_order_relaxed);
        if (at % kTextBytes + line.size() + more > kTextBytes) at += kTextBytes - at % kTextBytes;                                  // no line goes around the end of the block
        const uint64_t end = at + line.size() + more;
        Kept& k = g_kept[n % kTable];
        k.n.store(0, std::memory_order_relaxed);
        g_end.store(end, std::memory_order_release);
        std::memcpy(g_text + at % kTextBytes, line.data(), line.size());
        if (more) std::memcpy(g_text + at % kTextBytes + line.size(), clean.data(), more);
        k.time = time, k.at = at, k.ahead = ahead, k.bytes = static_cast<uint16_t>(line.size()), k.level = static_cast<uint8_t>(level), k.engine = engine;
        k.clean_bytes = static_cast<uint16_t>(more), k.clean = is;
        if (n == 1) g_began = time;
        k.n.store(n, std::memory_order_release);
        g_count.store(n);
        while (n - g_first >= kTable || g_kept[g_first % kTable].at + kTextBytes < end) ++g_first;
    }
    if (g_asleep.load() && (g_recording.load() || g_sending.load()) && g_asleep.exchange(false)) {
        { const std::lock_guard<std::mutex> lock(bed().lock); }
        bed().wake.notify_one();
    }
    if (g_listening.load(std::memory_order_acquire) > 0) tell({n, time, level, engine, std::string(line)});
    if (g_through.load(std::memory_order_relaxed)) {
        const std::lock_guard<std::mutex> lock(g_outlets);
        write_out();
    }
}

std::vector<Line> after(uint64_t n, size_t limit) {
    std::vector<Line> lines;
    const uint64_t count = g_count.load(std::memory_order_acquire);
    if (limit == 0 || n >= count) return lines;
    limit = std::min(limit, kKept);
    uint64_t next = std::max(n > 0 ? n + 1 : 1, count > (n > 0 ? kKept : limit) ? count - (n > 0 ? kKept : limit) + 1 : 1);
    while (next <= count && lines.size() < limit) {           // a few at a time, so that nobody who speaks waits for long
        const std::lock_guard<std::mutex> lock(g_lines);
        next = std::max(next, g_first);
        for (int i = 0; i < 16 && next <= count && lines.size() < limit; ++i, ++next) {
            const Kept& k = g_kept[next % kTable];
            lines.push_back({next, k.time, static_cast<Level>(k.level), k.engine, std::string(g_text + k.at % kTextBytes, k.bytes)});
        }
    }
    return lines;
}

int listen(std::function<void(const Line&)> heard) {
    const auto ear = std::make_shared<Ear>();
    ear->heard = std::move(heard);
    Hearing& h = hearing();
    const std::lock_guard<std::mutex> lock(h.lock);
    ear->number = ++h.numbers;
    Ears ears = *h.ears;
    ears.push_back(ear);
    g_listening = static_cast<int>(ears.size());
    h.ears = std::make_shared<const Ears>(std::move(ears));
    return ear->number;
}

void forget(int number) {
    std::shared_ptr<Ear> ear;
    {
        Hearing& h = hearing();
        const std::lock_guard<std::mutex> lock(h.lock);
        Ears ears = *h.ears;
        const auto at = std::find_if(ears.begin(), ears.end(), [&](const auto& e) { return e->number == number; });
        if (at == ears.end()) return;
        ear = *at;
        ears.erase(at);
        g_listening = static_cast<int>(ears.size());
        h.ears = std::make_shared<const Ears>(std::move(ears));
    }
    ear->gone = true;
    while (ear->inside.load() > (t_telling ? 1 : 0)) std::this_thread::sleep_for(std::chrono::milliseconds(1));                    // whoever is telling it something comes to the end first
}

bool followed() { return g_recording.load(std::memory_order_relaxed) || g_sending.load(std::memory_order_relaxed) || g_listening.load(std::memory_order_relaxed) > 0; }

// ---------------------------------------------------------------------------------------------------------------------
// The file of this run
// ---------------------------------------------------------------------------------------------------------------------
namespace {
// The clean copy beside the file `name` of a run. Where it cannot be written a report has less to tell, and nothing else hangs on it.
void begin_clean(std::string_view name, const Wall& w, double now, uint64_t from) {
    Handle file = kNoFile;
    if (make_in(folder_now(), Kind::Clean, name, Want::NewFile, file) == Made::Taken) make_in(folder_now(), Kind::Clean, name, Want::OldFile, file);
    if (file == kNoFile) return;
    char room[200];
    Page page(room, sizeof(room));
    page.put(kProductName).put(" ").put(kProductVersion).put(inner::kBegunAt);
    put_after(page, since_start(now));
    page.end_line();
    put_day(page, w);
    put_some(file, page.text());
    g_clean.reader = Reader{from, w.day, 0};
    g_clean.at = g_clean.end = 0, g_clean.again = 0.0;
    g_clean.to = file;
    const std::lock_guard<std::mutex> names(known().lock);
    known().clean = name;
}

// Everything from line `from` on goes into the file. (g_outlets is held)
bool begin_run(const std::string& what, std::string& err, const std::string& path, uint64_t from) {
    const double now = inner::now();
    const Wall w = wall(now, zone(now));
    char room[300];
    Page name(room, sizeof(room));
    std::string shown;
    Handle file = kNoFile;
    bool more = false;                                        // the file has something in it already
    put_date(name, w), name.put("_"), put_clock(name, w, "-"), name.put("_").put(what.empty() ? "run" : slug(what));
    const std::string stem(name.text());
    if (path.empty()) {
        file = make_file(Kind::Runs, stem, name);
        shown = name.text();
        if (file == kNoFile) {
            err = "No log can be written: the folder '" + folder() + "' does not take a file. --logs-dir names another one.";
            return false;
        }
    } else {
        std::error_code ec;
        const fs::path full = fs::absolute(path_of(path), ec);
        File there;
        more = look(full, there) && there.bytes > 0;
        file = open_named(full);
        shown = full.parent_path() == folder_of(Kind::Runs) ? text_of(full.filename()) : text_of(full);
        if (file == kNoFile) {
            err = "--log-file: '" + path + "' cannot be written. Check that its folder exists and that you may write there.";
            return false;
        }
    }
    const std::string top = (more ? std::string(kLineEnd) : std::string()) + head(now);
    if (put_some(file, top) != top.size()) {
        inner::close(file);
        std::error_code ec;
        if (path.empty()) fs::remove(folder_of(Kind::Runs) / shown, ec);
        err = "No log can be written to '" + shown + "': its drive is full.";
        return false;
    }
    const Writing writing;
    g_run_bytes = top.size(), g_run_what = path.empty() ? (what.empty() ? "run" : what) : "";
    g_run.reader = Reader{from, w.day, 0};
    g_run.at = g_run.end = 0, g_run.again = 0.0;
    g_run.to = file;
    if (g_keep_clean.load()) begin_clean(path.empty() ? shown : stem + ".log", w, now, from);
    {
        const std::lock_guard<std::mutex> names(known().lock);
        known().file = shown;
    }
    g_recording = true;
    start_writer();
    write_out();
    return true;
}

}  // namespace

void keep_clean(bool on) {
    const std::lock_guard<std::mutex> lock(g_outlets);
    g_keep_clean = on;
    if (!on || g_run.to == kNoFile || g_clean.to != kNoFile) return;
    const double now = inner::now();                          // the run is recorded already (--log-file): everything that is still in memory goes into the copy
    const Wall w = wall(now, zone(now));
    char room[100];
    Page name(room, sizeof(room));
    put_date(name, w), name.put("_"), put_clock(name, w, "-"), name.put("_server.log");
    const std::string beside = file();
    const Writing writing;
    begin_clean(good_name(beside) ? std::string_view(beside) : name.text(), w, now, 1);
}

bool record(const std::string& what, std::string& err, const std::string& path) {
    const std::lock_guard<std::mutex> lock(g_outlets);
    return g_run.to != kNoFile || begin_run(what, err, path, 1);
}

void set_largest(uint64_t bytes) {
    const std::lock_guard<std::mutex> lock(g_outlets);
    g_largest = bytes;
}

void finish() { at_exit(); }

void stop_recording() {
    const std::lock_guard<std::mutex> lock(g_outlets);
    end_run("The recording ends here.");
}

bool recording() { return g_recording.load(std::memory_order_relaxed); }

bool report(std::string_view json) {
    std::string line;
    line.reserve(json.size() + 3);
    line.append(kReportMark).append(json).append("\n");
    const std::lock_guard<std::mutex> lock(g_outlets);
    if (g_manager.to == kNoFile || g_crashed.load()) return false;
    write_out();
    const Writing writing;
    return g_manager.at == g_manager.end && !g_crashed.load() && put_some(g_manager.to, line) == line.size();                         // (not in the middle of a line that did not go through)
}

std::string file() {
    const std::lock_guard<std::mutex> lock(known().lock);
    return known().file;
}

// ---------------------------------------------------------------------------------------------------------------------
// The files there are
// ---------------------------------------------------------------------------------------------------------------------
namespace {
std::string clean_file() {
    const std::lock_guard<std::mutex> lock(known().lock);
    return known().clean;
}

}  // namespace

bool about(Kind kind, const std::string& name, File& f) {
    const fs::path path = folder_of(kind) / name;
    if (!good_name(name) || !look(path, f)) return false;
    f.name = name;
    if (kind == Kind::Errors) f.number = error_number(name);
    if (kind == Kind::Runs || kind == Kind::Clean) {
        const std::string now = kind == Kind::Runs ? file() : clean_file();
        f.recording = !now.empty() && same_name(name, now);
    } else if (kind == Kind::Errors) {
        const Source source(path);
        if (source.good()) fault::read_head(source.read(0, std::min<uint64_t>(source.bytes(), 16384)), f.title, f.message, f.model);
    }
    return true;
}

std::vector<File> files(Kind kind) {
    std::vector<File> found;
    std::error_code ec;
    for (fs::directory_iterator it(folder_of(kind), ec), end; !ec && it != end; it.increment(ec)) {
        File f;
        try {
            if (about(kind, text_of(it->path().filename()), f)) found.push_back(std::move(f));
        } catch (const std::exception&) {}                    // a name that is no text: not one of ours
    }
    std::sort(found.begin(), found.end(), [](const File& a, const File& b) { return a.time != b.time ? a.time > b.time : a.name > b.name; });
    return found;
}

bool read(Kind kind, const std::string& name, uint64_t tail, std::string& text, std::string& err) {
    text.clear();
    if (!good_name(name)) {
        err = "'" + cleaned(name) + "' is not the name of a log file.";
        return false;
    }
    const Source source(folder_of(kind) / name);
    if (!source.good()) {
        err = "There is no log file '" + name + "'.";
        return false;
    }
    if (tail == 0 || tail >= source.bytes()) {
        text = source.read(0, source.bytes());
        return true;
    }
    text = source.read(source.bytes() - tail - 1, tail + 1);  // and the character before it, which tells whether a line begins there
    const size_t line = text.find('\n');
    size_t from = line == std::string::npos ? 1 : line + 1;
    while (from < text.size() && (static_cast<unsigned char>(text[from]) & 0xC0) == 0x80) ++from;                                  // (one endless line: at least a whole character)
    text.erase(0, from);
    return true;
}

uint32_t error_number(std::string_view name) {
    if (name.size() < 5 || name.substr(name.size() - 4) != ".log") return 0;
    name.remove_suffix(4);
    const size_t cut = name.rfind('_');
    const std::string_view digits = cut == std::string_view::npos ? std::string_view() : name.substr(cut + 1);
    if (digits.size() > 9) return 0;
    uint32_t number = 0;                                      // (a program that has crashed asks as well: no memory of the heap)
    for (const char c : digits) {
        if (c < '0' || c > '9') return 0;
        number = number * 10 + static_cast<uint32_t>(c - '0');
    }
    return number;
}

std::string error_with(uint32_t number) {
    if (number)
        for (const File& f : files(Kind::Errors))
            if (f.number == number) return f.name;
    return {};
}

int remove(Kind kind, const std::vector<std::string>& names) {
    if (kind == Kind::Errors) inner::keep_number(highest_error());
    int gone = 0;
    const Kind copies = kind == Kind::Runs ? Kind::Clean : Kind::CleanErrors;
    const fs::path dir = folder_of(kind);
    const std::lock_guard<std::mutex> lock(g_outlets);        // no file becomes the one that is written while it is removed
    const std::string now = file();
    for (const std::string& name : names) {
        File f;
        std::error_code ec;
        if (!good_name(name) || (kind == Kind::Runs && !now.empty() && same_name(name, now)) || !look(dir / name, f)) continue;
        if (kind == Kind::Runs && !now.empty() && fs::equivalent(dir / name, path_of(now), ec)) continue;                          // --log-file named it by another way
        if (!fs::remove(dir / name, ec) || ec) continue;
        ++gone;
        if (kind == Kind::Runs || kind == Kind::Errors) fs::remove(folder_of(copies) / name, ec);
    }
    if (kind == Kind::Runs || kind == Kind::Errors)           // copies of what somebody has taken away by hand, or of a run whose log lies elsewhere: a report asks for the last days only
        for (const File& f : files(copies))
            if (std::error_code ec; !f.recording && inner::now() - f.time > 8 * 86400.0 && !fs::exists(dir / f.name, ec)) fs::remove(folder_of(copies) / f.name, ec);
    return gone;
}

// ---------------------------------------------------------------------------------------------------------------------
// For console.cpp and fault.cpp
// ---------------------------------------------------------------------------------------------------------------------
namespace inner {
std::string_view word_of(Level level) { return level == Level::Warning ? "WARNING  " : level == Level::Error ? "ERROR    " : ""; }
std::string_view without_word(Level level, std::string_view text) {
    const std::string_view said = level == Level::Warning ? "Warning: " : level == Level::Error ? "Error: " : "";
    return text.substr(0, said.size()) == said ? text.substr(said.size()) : text;
}

Page& Page::put(std::string_view text) {
    const size_t n = std::min(text.size(), room_ - used_);
    std::memcpy(at_ + used_, text.data(), n);
    used_ += n;
    return *this;
}

Page& Page::number(uint64_t value, int digits) {
    char b[24];
    int n = 0;
    for (; n < 20 && (value || n < digits); value /= 10) b[23 - n++] = static_cast<char>('0' + value % 10);
    return put({b + 24 - n, static_cast<size_t>(n)});
}

Page& Page::address(uint64_t value, int digits) {
    char b[24];
    int n = 0;
    for (; n < 16 && (value || n < digits); value >>= 4) b[23 - n++] = "0123456789ABCDEF"[value & 15];
    return put("0x").put({b + 24 - n, static_cast<size_t>(n)});
}

Page& Page::end_line() { return put(kLineEnd); }

Page& Page::row(std::string_view name, std::string_view value) {
    constexpr std::string_view blanks = "                ";
    static_assert(blanks.size() == kColumn);
    put(name).put(blanks.substr(0, name.size() + 2 <= kColumn ? kColumn - name.size() : 2));
    for (;;) {
        const size_t end = value.find('\n');
        std::string_view line = value.substr(0, end);
        while (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        put(line).end_line();
        if (end == std::string_view::npos) return *this;
        value.remove_prefix(end + 1);
        put(blanks);
    }
}

std::string clean_line(std::string_view text) {
    std::string s = cleaned(text);
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}

double now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
void put_date(Page& to, double time) { runlog::put_date(to, wall(time, zone(time))); }
void put_clock(Page& to, double time, char between) { runlog::put_clock(to, wall(time, zone(time)), {&between, 1}); }

void send_to_server(const char* const* marks) {
    const std::lock_guard<std::mutex> lock(g_outlets);
#ifdef _WIN32
    const HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
    const Handle to = h ? reinterpret_cast<Handle>(h) : kNoFile;
#else
    const Handle to = STDERR_FILENO;
#endif
    if (to == kNoFile || g_manager.to != kNoFile) return;
    g_manager.reader.next = g_count.load() + 1;               // what was said before has been shown
    g_manager.marks = marks;
    g_manager.to = to;
    g_sending = true;
    start_writer();
}

Handle make_error_file(std::string_view stem, Page& name) { return make_file(Kind::Errors, stem, name); }

Handle open_error_file(const std::string& name) {
    Handle file = kNoFile;
    if (good_name(name)) make_in(folder_now(), Kind::Errors, name, Want::OldFile, file);
    return file;
}

Handle make_clean_error_file(std::string_view name) {
    Handle file = kNoFile;
    make_in(folder_now(), Kind::CleanErrors, name, Want::NewFile, file);
    return file;
}

bool put(Handle to, std::string_view text) { return put_some(to, text) == text.size(); }

void close(Handle file) {
    if (file == kNoFile) return;
#ifdef _WIN32
    CloseHandle(reinterpret_cast<HANDLE>(file));
#else
    ::close(static_cast<int>(file));
#endif
}

static bool put_last(Handle to, size_t most, int64_t day, Form form, bool crashed) {
    static char room[2][16384];                               // one for a crash, which may come while the other is in use
    const uint64_t last = g_count.load();
    Reader r{last > most ? last - most + 1 : 1, day, 0};
    for (;;) {
        Page page(room[crashed ? 1 : 0], sizeof(room[0]));
        {
            std::unique_lock<std::mutex> lock(g_lines, std::defer_lock);
            if (!crashed) lock.lock();
            take(r, last, page, form, nullptr);
        }
        if (page.text().empty()) return true;
        if (!put(to, page.text())) return false;
    }
}
bool put_last_lines(Handle to, size_t most, double when, bool crashed) { return put_last(to, most, wall(when, zone(when)).day, Form::File, crashed); }
bool put_last_clean_lines(Handle to, size_t most, bool crashed) { return put_last(to, most, 0, Form::Report, crashed); }
void put_clean_line(Page& to, Level level, std::string_view text) { put_clean(to, since_start(now()), level, text); }

CleanMemory clean_memory(double until, size_t most) {
    CleanMemory m;
    m.began = g_began.load(std::memory_order_relaxed);
    uint64_t last = g_count.load(std::memory_order_acquire), next = 1;
    {
        const std::lock_guard<std::mutex> lock(g_lines);
        while (last >= g_first && g_kept[last % kTable].time > until) --last;
        next = std::max(g_first, last > most ? last - most + 1 : 1);
        m.whole = last >= g_first && (last - next + 1 >= most || next == 1);
    }
    while (next <= last) {                                    // a few at a time, so that nobody who speaks waits for long
        const std::lock_guard<std::mutex> lock(g_lines);
        next = std::max(next, g_first);
        for (int i = 0; i < 16 && next <= last; ++i, ++next) {
            const Kept& k = g_kept[next % kTable];
            if (const std::string_view text = clean_of(k); !text.empty()) m.lines.push_back({since_start(k.time), static_cast<Level>(k.level), k.engine, std::string(text)});
        }
    }
    return m;
}

void clean_flush() {
    const std::lock_guard<std::mutex> lock(g_outlets);
    write_out();
}

std::string clean_copy(uint64_t n) {
    const std::lock_guard<std::mutex> lock(g_lines);
    return n >= g_first && n <= g_count.load(std::memory_order_relaxed) ? std::string(clean_of(g_kept[n % kTable])) : std::string();
}

void prepare() {
    choose_folders(false);
    zone(now());
    const uint32_t next = highest_error() + 1;                // (another program with this folder may have written one meanwhile)
    for (uint32_t n = g_next_error.load(); n < next && !g_next_error.compare_exchange_weak(n, next);) {}
}

void keep_number(uint32_t number) {
    const fs::path file = folder_of(Kind::Errors).parent_path() / kLastError;
    if (number <= number_kept(file)) return;
    std::ofstream(file, std::ios::binary | std::ios::trunc) << number << "\n";
}

std::string_view facts_text() { const Ready& r = g_ready[g_ready_now.load()]; return {r.facts, r.facts_bytes}; }
std::string_view model_fact() { const Ready& r = g_ready[g_ready_now.load()]; return {r.model, r.model_bytes}; }
std::string_view folder_text() { const Folder& f = folder_now(); return {f.text, f.text_bytes}; }
bool sends_to_server() { return g_sending.load(); }

void hold() {
    g_crashed = true;
    for (const double until = now() + 0.3; g_writing.load() && now() < until;) {                // what is being written now comes to its end, unless it was that which crashed
#ifdef _WIN32
        Sleep(1);
#else
        timespec ms{0, 1000000};
        ::nanosleep(&ms, nullptr);
#endif
    }
    const uint64_t last = g_count.load();
    feed(g_run, last, true);
    feed(g_clean, last, true);
    feed(g_manager, last, true);
}

void last_word(Level level, std::string_view text, std::string_view clean) {
    static char room[8192];
    Page page(room, sizeof(room));
    text = text.substr(0, 4000), clean = clean.substr(0, 4000);
    if (g_manager.to != kNoFile) {
        page.put(g_manager.marks[(clean == text ? 4 : 0) + static_cast<int>(level)]).put(text);
        if (clean != text) page.put({&kCleanMark, 1}).put(clean);
        page.put("\n");
        put(g_manager.to, page.text());
        page.clear();
    }
    const double time = now();
    const Wall w = wall(time, zone(time));
    if (g_clean.to != kNoFile) {
        if (w.day != g_clean.reader.day) put_day(page, w);
        g_clean.reader.day = w.day;
        put_clean(page, since_start(time), level, clean);
        put(g_clean.to, page.text());
        page.clear();
    }
    if (g_run.to == kNoFile) return;
    if (w.day != g_run.reader.day) put_day(page, w);
    g_run.reader.day = w.day;
    put_line(page, w, level, text);
    put(g_run.to, page.text());
}

}  // namespace inner
}  // namespace bfuzed::runlog
