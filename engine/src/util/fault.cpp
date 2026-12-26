#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winternl.h>
#else
#include <cerrno>
#include <csetjmp>
#include <cxxabi.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#include <unwind.h>
#endif

#include "util/fault.hpp"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <vector>

#include "product.hpp"
#include "util/clean_log.hpp"
#include "util/clean_text.hpp"
#include "util/console.hpp"
#include "util/run_log.hpp"

#ifdef _WIN32
extern "C" void** __cdecl __current_exception();              // of the C++ runtime: what was thrown on this thread and is being handled, and from where
extern "C" void** __cdecl __current_exception_context();
#endif

namespace bfuzed::fault {
using console::Level;
using runlog::inner::Handle;
using runlog::inner::kNoFile;
using runlog::inner::Page;
namespace log = runlog::inner;

namespace {
constexpr size_t kLastLines = 300;                            // of the log, in the file of an error
constexpr double kSameFile = 10.0;                            // seconds in which the same title goes into the same file
constexpr int kMostRepeats = 500;                             // of them in one file
#ifdef _WIN32
constexpr std::string_view kSlash = "\\";
#else
constexpr std::string_view kSlash = "/";
#endif

// ---------------------------------------------------------------------------------------------------------------------
// The file, written and read back here:
//
//   Not enough VRAM
//
//   What happened   cudaMalloc failed: out of memory
//   When            ... 14:07:02
//   Model           Qwen4-35B-A3B-BFuzed6.59
//   Program         BFuzed 1.1.0
//   Requests        Open WebUI: generating, 812 tokens   (one in a line)
//   Settings        Context length 64K                    (what was set by hand, one in a line)
//   Command line    bfuzed --serve                        (the facts of the run)
//
//   Thread 4711, the innermost call first:                (what else there is)
//     #0   nvcuda64.dll + 0x1A2B3C
//
//   The last lines of the log
//
//   14:05:33.120  Ready in 6.8 s: ...
// ---------------------------------------------------------------------------------------------------------------------
constexpr std::string_view kHappened = "What happened", kWhen = "When", kModel = "Model", kProgram = "Program", kRequests = "Requests", kSettings = "Settings", kLines = "The last lines of the log";

struct Head {
    std::string_view title, message, model, requests, settings;
    double when;
};

std::string_view next_line(std::string_view& text) {          // without its end
    const size_t end = text.find('\n');
    std::string_view line = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    return line;
}

// In memory that is there already, as a program that has crashed writes it the same way.
bool put_file(Handle file, const Head& h, std::string_view more, char* room, size_t bytes, bool crashed) {
    char small[100];
    Page part(small, sizeof(small)), page(room, bytes);
    page.put(h.title).end_line().end_line();
    page.row(kHappened, h.message);
    log::put_date(part, h.when);
    part.put(" ");
    log::put_clock(part, h.when);
    page.row(kWhen, part.text());
    if (!h.model.empty()) page.row(kModel, h.model);
    part.clear();
    page.row(kProgram, part.put(kProductName).put(" ").put(kProductVersion).text());
    if (!h.requests.empty()) page.row(kRequests, h.requests);
    if (!h.settings.empty()) page.row(kSettings, h.settings);
    page.put(log::facts_text());
    if (!more.empty()) page.end_line();
    while (!more.empty()) page.put(next_line(more)).end_line();
    page.end_line().put(kLines).end_line().end_line();
    return log::put(file, page.text()) && log::put_last_lines(file, kLastLines, h.when, crashed);
}

// Its clean copy, under the same name: the sentence, an empty line, the last clean lines, and `more` as lines of now.
void put_clean_file(std::string_view name, std::string_view sentence, std::string_view more, char* room, size_t bytes, bool crashed) {
    const Handle file = log::make_clean_error_file(name);
    if (file == kNoFile) return;
    Page page(room, bytes);
    page.put(sentence).end_line().end_line();
    if (log::put(file, page.text()) && log::put_last_clean_lines(file, runlog::kCleanBefore, crashed)) {
        page.clear();
        while (!more.empty()) log::put_clean_line(page, Level::Detail, next_line(more));
        log::put(file, page.text());
    }
    log::close(file);
}

// What the clean copy has for the first line of a message. Most of them were said a moment ago, in a line that has a clean copy already: "Error: " or "Crash: " and then the message, or a part of it. Around such a
// part, and where there is none, the rule for our own sentences counts (util/clean_text.hpp).
std::string clean_sentence(const std::string& message, bool& said) {
    const auto lines = runlog::after(0, 100);
    // The user has been told when a warning or an error stands there and the message itself does, too, be it as a detail: the server says a failure in words of its own.
    const bool told = std::any_of(lines.begin(), lines.end(), [](const runlog::Line& l) { return l.level >= Level::Warning && log::now() - l.time < 5.0; });
    said = false;
    for (auto l = lines.rbegin(); l != lines.rend() && message.size() > 1; ++l) {
        if (log::now() - l->time > 10.0) continue;
        const std::string clean = log::clean_copy(l->n);
        std::string_view text = l->text, copy = clean;
        if (const size_t at = text.find(std::string_view(message).substr(1)); at != std::string_view::npos && at > 0) {               // (its first letter may have become a capital one)
            said = said || (told && log::now() - l->time < 5.0);
            const std::string_view before = text.substr(0, at - 1), behind = text.substr(at - 1 + message.size());
            if (copy.substr(0, before.size()) != before) continue;
            copy.remove_prefix(before.size());
            if (copy.size() > behind.size() && copy.substr(copy.size() - behind.size()) == behind) copy.remove_suffix(behind.size());
            std::string sentence(copy);
            if (!sentence.empty() && sentence[0] == text[at - 1]) sentence[0] = message[0];
            return sentence;
        }
        for (const std::string_view word : {std::string_view("Error: "), std::string_view(kCrashLine)}) {
            if (text.substr(0, word.size()) != word || copy.substr(0, word.size()) != word || text.size() < word.size() + 8) continue;
            const size_t at = message.find(text.substr(word.size()));
            if (at != std::string::npos) return clean_reason(message.substr(0, at)) + std::string(copy.substr(word.size())) + clean_reason(message.substr(at + text.size() - word.size()));
        }
    }
    return clean_reason(message);
}

// <title>_<date>_<time>, the title as a file name has it
void put_stem(Page& to, std::string_view title, double when) {
    bool gap = false;
    for (const char c : title.substr(0, 60)) {
        const bool big = c >= 'A' && c <= 'Z', good = big || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (good && gap && !to.text().empty()) to.put("-");
        const char small = big ? static_cast<char>(c - 'A' + 'a') : c;
        if (good) to.put({&small, 1});
        gap = !good;
    }
    if (to.text().empty()) to.put("error");
    to.put("_");
    log::put_date(to, when);
    to.put("_");
    log::put_clock(to, when, '-');
}

std::string tidy(std::string_view text) {                     // every line as the log would have it, without empty ones at both ends
    std::string all;
    while (!text.empty()) all += log::clean_line(next_line(text)) + "\n";
    all.erase(0, std::min(all.find_first_not_of('\n'), all.size()));
    while (!all.empty() && all.back() == '\n') all.pop_back();
    return all;
}

std::string first_line(const std::string& text) { return text.substr(0, text.find('\n')); }

struct Written {                                              // the newest files, one for each title
    std::mutex lock;
    struct File { std::string title, name, message; double time = 0.0; int times = 0; };
    std::vector<File> files;
    std::function<void(const std::string&)> hears;
};
Written& written() {                                          // never destroyed: something may still fail while the program ends
    static Written* const w = new Written;
    return *w;
}

// The same thing once more, in the file that is there. False when it is gone.
bool put_again(Written::File& f, const Fault& again, double now) {
    const Handle file = log::open_error_file(f.name);
    if (file == kNoFile) return false;
    std::string room(again.message.size() + again.more.size() + 200 + static_cast<size_t>(std::count(again.more.begin(), again.more.end(), '\n')), '\0');
    Page page(room.data(), room.size());
    if (f.times++ == 0) page.end_line();
    if (f.times <= kMostRepeats) {
        page.put("Again at ");
        log::put_clock(page, now);
        if (again.message != f.message) {
            page.put(": ").put(first_line(again.message)).end_line();
            for (std::string_view more = again.more; !more.empty();) page.put(next_line(more)).end_line();
        } else {
            page.end_line();
        }
    } else if (f.times == kMostRepeats + 1) {
        page.put("And more of the same, which is only in the log of the run.").end_line();
    }
    f.message = again.message;
    const bool good = page.text().empty() || log::put(file, page.text());
    log::close(file);
    return good;
}

std::string make(const Fault& f, const std::string& clean, double now) {
    char small[200];
    Page part(small, sizeof(small));
    put_stem(part, f.title, now);
    const std::string stem(part.text());
    char room[300];
    Page name(room, sizeof(room));
    const Handle file = log::make_error_file(stem, name);
    if (file == kNoFile) return "";
    const auto lines = [](const std::string& s) { return s.size() + 20 * static_cast<size_t>(std::count(s.begin(), s.end(), '\n')); };
    std::string all(lines(f.message) + lines(f.more) + lines(f.requests) + lines(f.settings) + f.title.size() + f.model.size() + log::facts_text().size() + 1000, '\0');
    const bool good = put_file(file, {f.title, f.message, f.model, f.requests, f.settings, now}, f.more, all.data(), all.size(), false);
    log::close(file);
    log::keep_number(runlog::error_number(name.text()));
    if (good) put_clean_file(name.text(), clean, {}, all.data(), all.size(), false);
    if (good) return std::string(name.text());
    runlog::remove(runlog::Kind::Errors, {std::string(name.text())});                           // the drive is full: half a file helps nobody
    return "";
}

}  // namespace

std::string write(const Fault& given) {
    log::prepare();
    Fault f{log::clean_line(first_line(given.title)), tidy(given.message), log::clean_line(first_line(given.model)), tidy(given.more), tidy(given.requests), tidy(given.settings)};
    if (f.title.empty()) f.title = title_of(f.message);
    if (f.message.empty()) f.message = f.title;
    if (f.model.empty()) f.model = log::model_fact();
    bool said = false;                                        // whoever writes the file has often told the user a moment before
    const std::string message = first_line(f.message), clean = clean_sentence(message, said);
    std::string name;
    {
        Written& w = written();
        const std::lock_guard<std::mutex> lock(w.lock);
        const double now = log::now();
        const auto same = std::find_if(w.files.begin(), w.files.end(), [&](const Written::File& o) { return o.title == f.title; });
        if (same != w.files.end() && now >= same->time && now - same->time < kSameFile && put_again(*same, f, now)) {
            same->time = now;
            name = same->name;
        } else {
            if (same != w.files.end()) w.files.erase(same);
            if (w.files.size() >= 32) w.files.erase(w.files.begin());
            name = make(f, clean, now);
            if (!name.empty()) w.files.push_back({f.title, name, f.message, now, 0});
        }
    }
    // The log says it in its place; when the user has been told already it needs only the name. (The name has the time in it: the clean copy says the number.)
    const std::string where = name.empty() ? "no file could be written in " + runlog::folder() : "errors/" + name, clean_where = name.empty() ? "no file could be written" : "error " + std::to_string(runlog::error_number(name));
    runlog::add_clean(said ? Level::Info : Level::Error, f.title + ": " + (said ? where : message + " (" + where + ")"), f.title + ": " + (said ? clean_where : clean + " (" + clean_where + ")"), !console::is_server());
    std::function<void(const std::string&)> tell;
    {
        const std::lock_guard<std::mutex> lock(written().lock);
        tell = written().hears;
    }
    if (tell && !name.empty()) tell(name);
    return name;
}

void on_written(std::function<void(const std::string& name)> f) {
    const std::lock_guard<std::mutex> lock(written().lock);
    written().hears = std::move(f);
}

std::string find(const std::string& id) {
    if (!id.empty() && id.size() <= 9 && id.find_first_not_of("0123456789") == std::string::npos) return runlog::error_with(static_cast<uint32_t>(std::strtoul(id.c_str(), nullptr, 10)));
    runlog::File f;
    return runlog::about(runlog::Kind::Errors, id, f) ? f.name : std::string();
}

namespace {
struct Offered {
    std::mutex lock;
    std::vector<std::string> before;                          // what was offered already, without its figures: free memory is another one each time
};
Offered& offered() {
    static Offered* const o = new Offered;
    return *o;
}
constexpr const char* kReport = "report: ";
char g_offer[1000];                                           // the command, # for the number of the error; empty: nothing is offered. (There for a crash, too)

// The program fell, the GPU failed, or something went wrong inside of BFuzed: that is worth telling us.
bool is_worth_telling(const runlog::File& f) {
    static constexpr std::string_view kOurs[] = {"The engine stopped unexpectedly", "BFuzed stopped unexpectedly", "GPU error", "Engine error", "Server error", "Request failed", "Page error"};
    return std::find(std::begin(kOurs), std::end(kOurs), f.title) != std::end(kOurs) || f.message.find("nternal error") != std::string::npos;
}

}  // namespace

void offer_with(const std::string& command) {
    const std::lock_guard<std::mutex> lock(offered().lock);
    const std::string whole = command.empty() || command.find('#') != std::string::npos ? command : command + " #";
    const size_t n = whole.size() < sizeof(g_offer) ? whole.size() : 0;
    std::memcpy(g_offer, whole.data(), n);
    g_offer[n] = 0;
}

std::string offer(const std::string& name) {
    runlog::File f;
    if (!runlog::about(runlog::Kind::Errors, name, f) || !f.number || !is_worth_telling(f)) return {};
    std::string thing = f.title + "\n" + f.model + "\n" + f.message;
    std::erase_if(thing, [](char c) { return c >= '0' && c <= '9'; });
    Offered& o = offered();
    const std::lock_guard<std::mutex> lock(o.lock);
    if (!g_offer[0] || std::find(o.before.begin(), o.before.end(), thing) != o.before.end()) return {};
    if (o.before.size() >= 200) o.before.erase(o.before.begin());
    o.before.push_back(std::move(thing));
    std::string how = g_offer;
    return kReport + how.replace(how.find('#'), 1, std::to_string(f.number));
}

std::string offered(const std::string& name) {
    if (const std::string how = offer(name); !how.empty()) console::hint(how);
    return name;
}

bool read_head(std::string_view text, std::string& title, std::string& message, std::string& model) {
    title = next_line(text);
    message.clear(), model.clear();
    if (title.empty() || text.empty() || !next_line(text).empty()) return false;
    bool good = false;
    std::string* value = nullptr;
    while (!text.empty()) {
        std::string_view line = next_line(text);
        if (line.empty()) break;                              // the end of the head
        if (line[0] == ' ') {                                 // a further line of the last value
            if (value) (*value += '\n') += line.substr(std::min({line.find_first_not_of(' '), log::kColumn, line.size()}));
            continue;
        }
        const size_t gap = std::min(line.find("  "), line.size());
        const std::string_view name = line.substr(0, gap);
        line.remove_prefix(std::min(line.find_first_not_of(' ', gap), line.size()));
        value = name == kHappened ? &message : name == kModel ? &model : nullptr;
        if (value) *value = line;
        good = good || name == kHappened;
    }
    return good;
}

std::string title_of(const std::string& message) {
    std::string m = message;
    for (char& c : m) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    const auto has = [&](std::initializer_list<const char*> pieces) { return std::any_of(pieces.begin(), pieces.end(), [&](const char* p) { return m.find(p) != std::string::npos; }); };
    if (has({"damaged weight", "memory corruption"})) return "Damaged weights in memory";
    if (has({"is damaged", "are damaged", "damaged header", "checksum", "is not complete", "is not a bfuzed model file", "is not the ple table", "truncated"})) return "Damaged model file";
    if (has({"free ram", "enough ram", "no ram ", "page-lock", "pagelock", "hostalloc", "bad_alloc", "bad allocation", "ram pool", "ram slot", "range reader: out of memory", "ffmpeg is out of memory", "bounce slots", "read buffers"}))
        return "Not enough RAM";
    if (has({"gpu memory", "out of memory", "cudamalloc", "allocation failed", "cannot allocate", "device memory", "fit on the card", "fit in vram", "no vram", "gb of vram", "vram for ", "card memory", "not enough memory"})) return "Not enough VRAM";
    if (has({"os error", "directfile", "reader: ", "read failed", "reading failed", "short read", "did not deliver", "no read completed", "the drive"})) return "Drive error";
    if (has({" is taken, probably", "does not let this program listen"})) return "Port is taken";
    if (has({"access violation", "ended unexpectedly", "stopped unexpectedly", "killed by signal", "stack overflow", "0xc0000"})) return "The engine stopped unexpectedly";
    if (has({"timed out", "device status", "launch failure", "illegal address", "illegal memory access", "ecc error", "cuda error", "cudamemcpy", "gpu is lost", "device-side", "no cuda-capable", "driver"}))
        return "GPU error";
    if (has({"there is no file", "there is no model", "not found", "no model file", "no model of that name"})) return "Model file not found";
    return "Engine error";
}

// ---------------------------------------------------------------------------------------------------------------------
// Crashes: their names
// ---------------------------------------------------------------------------------------------------------------------
namespace {
struct Code { uint32_t code; const char* words; };
constexpr Code kWindows[] = {
    {0xC0000005u, "access violation"},
    {0xC00000FDu, "stack overflow"},
    {0xC0000374u, "heap corruption"},
    {0xC0000409u, "abort, or a failed safety check"},
    {0xC0000006u, "a file in memory could not be read"},
    {0xC0000094u, "integer division by zero"},
    {0xC0000095u, "integer overflow"},
    {0xC000008Eu, "floating-point division by zero"},
    {0xC000001Du, "illegal instruction"},
    {0xC0000096u, "privileged instruction"},
    {0xC0000025u, "exception that cannot be continued"},
    {0xC0000017u, "out of RAM"},
    {0xC000012Du, "out of RAM and page file"},
    {0xC0000417u, "invalid parameter to the C library"},
    {0xC0000135u, "a DLL is missing"},
    {0xC0000139u, "a DLL has the wrong version"},
    {0xC0000142u, "a DLL did not start"},
    {0xC000007Bu, "a DLL is of the wrong kind"},
    {0xC000013Au, "ended with Ctrl+C or by closing its window"},
    {0x80000003u, "breakpoint"},
    {0x80000002u, "misaligned data"},
    {0xE06D7363u, "uncaught exception"},
};
#ifndef _WIN32
constexpr Code kSignals[] = {{SIGSEGV, "access violation"}, {SIGBUS, "a file in memory could not be read"}, {SIGILL, "illegal instruction"}, {SIGFPE, "division by zero"}, {SIGABRT, "abort"}};
#endif

template <size_t N>
const char* words_of(const Code (&table)[N], uint32_t code) {
    for (const Code& c : table)
        if (c.code == code) return c.words;
    return nullptr;
}

}  // namespace

std::string exit_words(long long code) {
    char room[100];
    Page page(room, sizeof(room));
    const uint32_t low = static_cast<uint32_t>(code);         // (the same number may come as a negative one)
    const char* const words = words_of(kWindows, low);
    if (words || low >> 28 == 0xC) {                          // the state in which Windows ended it
        page.put(words ? words : "ended by the system").put(" (").address(low, 8).put(")");
        return std::string(page.text());
    }
#ifndef _WIN32
    if ((code > 128 && code <= 128 + 64) || code < 0) {       // as a shell counts them, and as some libraries do
        const uint32_t signal = static_cast<uint32_t>(code < 0 ? -code : code - 128);
        if (const char* const name = words_of(kSignals, signal)) page.put(name).put(" (signal ").number(signal).put(")");
        else page.put("killed by signal ").number(signal);
        return std::string(page.text());
    }
#endif
    return "exit code " + std::to_string(code > 0x7FFFFFFF ? static_cast<long long>(static_cast<int32_t>(low)) : code);
}

// ---------------------------------------------------------------------------------------------------------------------
// Crashes: the report. From here on the program is broken: no lock, no memory of the heap, nothing of the C library that might take one.
// ---------------------------------------------------------------------------------------------------------------------
namespace {
constexpr int kFrames = 32;                                   // calls of the stack that are named
constexpr unsigned kMostSeconds = 20;                         // for a report; a program that hangs is worse than one without it

char g_what[700], g_more[6000], g_page[32768], g_clean[800], g_clean_more[6000];               // the texts of the report, there from the start
size_t g_thrown = 0;                                          // where in g_what the text begins that was thrown, of which nobody knows what is in it; 0: there is none
Handle g_terminal = kNoFile;

// The modules that every computer has on which this program runs: ours, and those of the card's driver and of the system. In the clean copy they are called so, without the rest of their name.
constexpr std::string_view kModules[] = {"bfuzed-engine", "bfuzed", "nvcuda", "nvapi", "nvml", "nvwgf2um", "nvoglv", "nvgpucomp", "libcuda", "libnvidia", "ntdll", "kernelbase", "kernel32", "ucrtbase", "vcruntime140", "msvcp140", "combase",
                                         "rpcrt4", "ws2_32", "mswsock", "winhttp", "bcrypt", "advapi32", "sechost", "user32", "win32u", "gdi32", "libstdc++", "libgcc_s", "libpthread", "libcurl", "libc", "libm", "ld-linux"};

// A line of the walk, as the clean copy has it: "  #0   nvcuda64.dll + 0x1A2B3C" -> "  #0   nvcuda + 0x1A2B3C"; the name that a thread has goes.
void put_clean_call(Page& to, std::string_view line) {
    constexpr size_t kName = 7;                               // where the module stands (put_frame)
    const size_t plus = line.rfind(" + 0x"), open = line.find(" ("), close = line.rfind(')');
    if (plus != std::string_view::npos && plus >= kName && line.substr(0, 3) == "  #") {
        const std::string_view name = line.substr(kName, plus - kName);
        const auto small = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
        std::string_view known = "<file>";
        for (const std::string_view m : kModules)
            if (known[0] == '<' && name.size() >= m.size() && std::equal(m.begin(), m.end(), name.begin(), [&](char a, char b) { return a == small(b); })) known = m;
        to.put(line.substr(0, kName)).put(known).put(line.substr(plus));
    } else if (open != std::string_view::npos && close != std::string_view::npos && close > open) {
        to.put(line.substr(0, open)).put(line.substr(close + 1));
    } else {
        to.put(line);
    }
}

// Everything a crash leaves: the rest of the log, the file, a line in the log and a word on the terminal. `walk` says where it was.
void report(std::string_view what, void (*walk)(Page& to)) {
    log::hold();
    Page more(g_more, sizeof(g_more)), clean_what(g_clean, sizeof(g_clean));
    walk(more);
    clean_what.put(what.substr(0, g_thrown ? g_thrown : what.size())).put(g_thrown ? "<text>" : "");
    char small[300], line[1200], clean_line[1200];
    Page word(line, sizeof(line)), clean(clean_line, sizeof(clean_line));
    if (log::sends_to_server()) {
        log::last_word(Level::Error, word.put(kCrashLine).put(what).text(), clean.put(kCrashLine).put(clean_what.text()).text());
        for (std::string_view rest = more.text(); !rest.empty();) {
            const std::string_view call = next_line(rest);
            clean.clear();
            put_clean_call(clean, call);
            log::last_word(Level::Detail, call, clean.text());
        }
        return;
    }
    const bool server = console::is_server();
    const std::string_view title = server ? "BFuzed stopped unexpectedly" : "The engine stopped unexpectedly", who = server ? "The server ended unexpectedly: " : "The engine ended unexpectedly: ";
    const double now = log::now();
    Page stem(small, 140), name(small + 140, sizeof(small) - 140);
    put_stem(stem, title, now);
    const std::string_view message = word.put(who).put(what).put(".").text();
    if (const Handle file = log::make_error_file(stem.text(), name); file != kNoFile) {
        put_file(file, {title, message, log::model_fact(), {}, {}, now}, more.text(), g_page, sizeof(g_page), true);
        log::close(file);
        Page calls(g_clean_more, sizeof(g_clean_more));
        for (std::string_view rest = more.text(); !rest.empty();) put_clean_call(calls, next_line(rest)), calls.put("\n");
        put_clean_file(name.text(), clean.put(who).put(clean_what.text()).put(".").text(), calls.text(), g_page, sizeof(g_page), true);
    }
    Page terminal(g_page, sizeof(g_page));
    terminal.put("\n").put(message).put("\n");
    if (!name.text().empty()) terminal.put("The report is in ").put(log::folder_text()).put(kSlash).put("errors").put(kSlash).put(name.text()).put("\n");
    if (!name.text().empty() && g_offer[0]) {
        const std::string_view how = g_offer, before = how.substr(0, how.find('#'));
        terminal.put(kReport).put(before).number(runlog::error_number(name.text())).put(how.substr(before.size() + 1)).put("\n");
    }
    if (g_terminal != kNoFile) log::put(g_terminal, terminal.text());
    word.clear(), clean.clear();
    word.put(title).put(": ").put(what);
    clean.put(title).put(": ").put(clean_what.text());
    if (!name.text().empty()) word.put(" (errors/").put(name.text()).put(")"), clean.put(" (error ").number(runlog::error_number(name.text())).put(")");
    log::last_word(Level::Error, word.text(), clean.text());
}

void put_frame(Page& to, int n) { to.put("  #").number(static_cast<uint64_t>(n)).put(n < 10 ? "   " : "  "); }

#ifdef _WIN32
// ---- Windows. A thread that waits since the start writes the report; the one that crashed only wakes it, as its stack may be full and its locks may be held. ----

constexpr DWORD kThrown = 0xE06D7363;                         // an exception of C++

struct Broken {
    const EXCEPTION_RECORD* record;
    const CONTEXT* context;
    const char* what;                                         // instead of a record
};
Broken g_broken{};
std::atomic<DWORD> g_broken_thread{0};
DWORD g_reporter = 0;
HANDLE g_ask = nullptr, g_ends[2] = {}, g_there = nullptr;    // a report is wanted; the report is done, or the thread that writes it is gone; that thread has begun
LONG(NTAPI* g_query)(HANDLE, void*, int, void*, SIZE_T, SIZE_T*) = nullptr;                       // NtQueryVirtualMemory

// A type as the compiler names it: ".?AVruntime_error@std@@" -> std::runtime_error, ".H" -> int. Templates stay as they are.
void put_type(Page& to, std::string_view name) {
    if (name == ".H") name = "int";
    if (name.substr(0, 3) != ".?A" || name.size() < 7 || name.find('$') != std::string_view::npos) {
        to.put(name);
        return;
    }
    std::string_view rest = name.substr(4, name.size() - 6);  // the innermost name stands first
    while (!rest.empty()) {
        const size_t gap = rest.rfind('@');
        const std::string_view part = rest.substr(gap + 1);   // (the whole rest when there is no gap)
        to.put(part.substr(0, 2) == "?A" ? "(anonymous namespace)" : part);
        if (gap == std::string_view::npos) break;
        to.put("::");
        rest = rest.substr(0, gap);
    }
}

// What was thrown, from the tables that the compiler makes for it: the class, and the text when it is a std::exception.
void describe_thrown(Page& to, const EXCEPTION_RECORD& r) {
    struct Type { const void* table; void* spare; char name[1]; };                              // std::type_info as it lies in memory
    struct Catchable { uint32_t properties; int32_t type, member, base, inside; int32_t bytes, copy; };
    struct Catchables { int32_t count; int32_t types[1]; };
    struct Throw { uint32_t attributes; int32_t destroy, forward, types; };
    to.put("uncaught exception");
    if (r.NumberParameters < 4 || !r.ExceptionInformation[2] || !r.ExceptionInformation[3]) return;
    const auto at = [&](int32_t offset) { return reinterpret_cast<const void*>(r.ExceptionInformation[3] + static_cast<uint32_t>(offset)); };
    const auto* const list = static_cast<const Catchables*>(at(reinterpret_cast<const Throw*>(r.ExceptionInformation[2])->types));
    for (int i = 0; i < list->count && i < 32; ++i) {
        const auto* const c = static_cast<const Catchable*>(at(list->types[i]));
        const std::string_view name = static_cast<const Type*>(at(c->type))->name;
        const bool word = name == ".PEBD" || name == ".PEAD";
        if (i == 0) put_type(to.put(" "), word ? "text" : name);
        const char* const object = reinterpret_cast<const char*>(r.ExceptionInformation[1]);
        const char* text = nullptr;
        if (name == ".?AVexception@std@@" && c->base < 0) text = reinterpret_cast<const std::exception*>(object + c->member)->what();
        if (word) text = *reinterpret_cast<const char* const*>(object);
        if (!text) continue;
        const std::string_view said(text, strnlen(text, 400));
        g_thrown = to.put(": ").text().size();
        to.put(said);
        return;
    }
}

void describe(Page& to, const EXCEPTION_RECORD& r) {
    if (r.ExceptionCode == kThrown) return describe_thrown(to, r);
    const char* const words = words_of(kWindows, r.ExceptionCode);
    to.put(words ? words : "exception").put(" (").address(r.ExceptionCode, 8).put(")");
    if ((r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION || r.ExceptionCode == EXCEPTION_IN_PAGE_ERROR) && r.NumberParameters >= 2)
        to.put(r.ExceptionInformation[0] == 0 ? " reading address " : r.ExceptionInformation[0] == 1 ? " writing address " : " executing address ").address(r.ExceptionInformation[1], 16);
}

// "nvcuda64.dll + 0x1A2B3C". The names come from the system itself: the functions that list the modules take a lock of the loader.
void put_place(Page& to, uint64_t address) {
    static union { UNICODE_STRING name; wchar_t room[1200]; } u;
    MEMORY_BASIC_INFORMATION m{};
    SIZE_T n = 0;
    constexpr int kMappedFile = 2;
    void* const at = reinterpret_cast<void*>(address);
    if (VirtualQuery(at, &m, sizeof(m)) && m.Type == MEM_IMAGE && g_query && g_query(GetCurrentProcess(), at, kMappedFile, &u, sizeof(u), &n) >= 0) {
        const std::wstring_view path(u.name.Buffer, u.name.Length / sizeof(wchar_t));
        for (const wchar_t c : path.substr(path.rfind(L'\\') + 1)) {
            const char small = c < 0x80 ? static_cast<char>(c) : '?';
            to.put({&small, 1});
        }
        to.put(" + ").address(address - reinterpret_cast<uint64_t>(m.AllocationBase));
    } else {
        to.address(address, 16);
    }
    to.put("\n");
}

void walk(Page& to) {
    static CONTEXT c;
    to.put("Thread ").number(g_broken_thread.load()).put(", the innermost call first:\n");
    __try {
        c = *g_broken.context;
        for (int n = 0; n < kFrames && (c.Rip || n == 0); ++n) {
            put_frame(to, n);
            put_place(to, c.Rip);
            DWORD64 base = 0, frame = 0;
            void* data = nullptr;
            if (RUNTIME_FUNCTION* const f = RtlLookupFunctionEntry(c.Rip, &base, nullptr)) {
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c.Rip, f, &c, &data, &frame, nullptr);
            } else {                                          // a small function without a frame, or a jump into nowhere: the caller is on top of the stack
                c.Rip = *reinterpret_cast<const DWORD64*>(c.Rsp);
                c.Rsp += 8;
            }
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {                  // the stack is damaged from here on
    }
}

void report_broken() {
    Page what(g_what, sizeof(g_what));
    __try {
        if (g_broken.what) what.put(g_broken.what);
        else describe(what, *g_broken.record);
    } __except (EXCEPTION_EXECUTE_HANDLER) {                  // (the object that was thrown is damaged itself)
    }
    report(what.text(), walk);
    console::end();                                           // the terminal as it was: no normal exit comes any more
}

DWORD WINAPI report_on(void*) {
    SetEvent(g_there);
    WaitForSingleObject(g_ask, INFINITE);
    report_broken();
    SetEvent(g_ends[0]);
    Sleep(INFINITE);                                          // (a thread that ends asks for the lock of the loader)
    return 0;
}

void hand_over(const EXCEPTION_RECORD* record, const CONTEXT* context, const char* what = nullptr) {
    const DWORD me = GetCurrentThreadId();
    if (me == g_reporter) return;                             // the report itself crashed: the process ends with that
    DWORD first = 0;
    if (g_broken_thread.compare_exchange_strong(first, me)) {
        g_broken = {record, context, what};
        if (WaitForSingleObject(g_ends[1], 0) == WAIT_OBJECT_0) return report_broken();         // the program is at its very end, and this is its last thread
        SetEvent(g_ask);
    } else if (first == me) {
        return;                                               // the same crash on its way out: exception, terminate, abort
    }
    const DWORD end = WaitForMultipleObjects(2, g_ends, FALSE, kMostSeconds * 1000);
    if (end == WAIT_OBJECT_0 + 1 && first == 0) report_broken();                                            // the end of the program has taken the other thread away in this very moment
}

LPTOP_LEVEL_EXCEPTION_FILTER g_filter = nullptr;              // what was there before
_invalid_parameter_handler g_invalid = nullptr;
_purecall_handler g_pure = nullptr;
void(__cdecl* g_abort)(int) = nullptr;

LONG WINAPI on_exception(EXCEPTION_POINTERS* e) {
    const EXCEPTION_RECORD* record = e->ExceptionRecord;
    if (record->ExceptionCode == kThrown && record->NumberParameters > 2 && !record->ExceptionInformation[2])                      // `throw;` says nothing itself: it means the one that is being handled
        if (const void* const thrown = *__current_exception()) record = static_cast<const EXCEPTION_RECORD*>(thrown);
    hand_over(record, e->ContextRecord);
    return g_filter ? g_filter(e) : EXCEPTION_CONTINUE_SEARCH;
}

// A damaged heap ends the program without asking the filter above; only a vectored handler sees it.
LONG WINAPI on_heap(EXCEPTION_POINTERS* e) {
    if (e->ExceptionRecord->ExceptionCode == 0xC0000374) hand_over(e->ExceptionRecord, e->ContextRecord);
    return EXCEPTION_CONTINUE_SEARCH;
}

// abort, and std::terminate, which ends there on every thread (a handler of set_terminate would be good for one thread only).
void __cdecl on_abort(int number) {
    std::signal(SIGABRT, on_abort);                           // the C library has taken it away: without it, another thread that gives up would end the program in the middle of the report
    CONTEXT here{};
    RtlCaptureContext(&here);
    const auto* const thrown = static_cast<const EXCEPTION_RECORD*>(*__current_exception());
    const auto* const place = static_cast<const CONTEXT*>(*__current_exception_context());
    if (thrown && place && thrown->ExceptionCode == kThrown) hand_over(thrown, place);
    else hand_over(nullptr, &here, "the program gave up (abort)");
    if (g_abort && g_abort != SIG_DFL && g_abort != SIG_IGN) g_abort(number);
}

void __cdecl on_pure_call() {
    CONTEXT here{};
    RtlCaptureContext(&here);
    hand_over(nullptr, &here, "a pure virtual function was called");
    if (g_pure) g_pure();
}

void __cdecl on_invalid(const wchar_t* expression, const wchar_t* function, const wchar_t* file, unsigned line, uintptr_t more) {
    CONTEXT here{};
    RtlCaptureContext(&here);
    hand_over(nullptr, &here, "invalid parameter to the C library");
    if (g_invalid) g_invalid(expression, function, file, line, more);
    else _invoke_watson(expression, function, file, line, more);                                // as without a handler: the program ends
}

void catch_all() {
    g_query = reinterpret_cast<decltype(g_query)>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryVirtualMemory")));
    const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    g_terminal = err ? reinterpret_cast<Handle>(err) : kNoFile;
    g_ask = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_ends[0] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    g_there = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (g_ask && g_ends[0] && g_there) g_ends[1] = CreateThread(nullptr, 256 * 1024, report_on, nullptr, STACK_SIZE_PARAM_IS_A_RESERVATION, &g_reporter);
    if (!g_ends[1]) return;                                   // no report, but the program runs
    WaitForSingleObject(g_there, 2000);                       // a thread that begins takes memory: one that had not got so far when the heap breaks would wait for it for ever
    g_filter = SetUnhandledExceptionFilter(on_exception);
    AddVectoredExceptionHandler(1, on_heap);
    g_abort = std::signal(SIGABRT, on_abort);
    g_pure = _set_purecall_handler(on_pure_call);
    g_invalid = _set_invalid_parameter_handler(on_invalid);
}

void guard() {
    ULONG room = 64 * 1024;                                   // of the stack stays free for the moment when the rest is used up
    SetThreadStackGuarantee(&room);
}

#else
// ---- Linux. The thread that crashed writes the report in the signal handler, on a stack of its own when there is one. ----

constexpr int kCaught[] = {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT};
struct sigaction g_before[std::size(kCaught)];                // what was there before
std::terminate_handler g_terminate = nullptr;
std::atomic<pid_t> g_broken_thread{0};
std::atomic<bool> g_done{false};
ucontext_t* g_context = nullptr;                              // of the crash; none when the program gave up by itself:
uint64_t g_caller = 0;                                        // then the call that led there

sigjmp_buf g_back;                                            // out of a stack that turns out to be damaged
volatile sig_atomic_t g_walking = 0;

pid_t this_thread() { return static_cast<pid_t>(::syscall(SYS_gettid)); }

struct Place { uint64_t address, offset; char module[80]; };
Place g_places[kFrames];

// Which module each address belongs to: the system's own list of what lies where. (The functions that know it take a lock of the loader.)
void find_modules(int count) {
    static char text[16384];
    static char last[80];                                     // the module of the line before, and where it begins
    uint64_t base = 0;
    const int fd = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    size_t held = 0;
    for (;;) {
        const ssize_t got = ::read(fd, text + held, sizeof(text) - held);
        if (got <= 0) break;
        std::string_view rest(text, held + static_cast<size_t>(got));
        while (rest.find('\n') != std::string_view::npos) {
            const std::string_view line = next_line(rest);
            uint64_t ends[2] = {};
            size_t i = 0;
            for (uint64_t& end : ends) {
                for (; i < line.size() && line[i] != '-' && line[i] != ' '; ++i) end = end * 16 + static_cast<uint64_t>(line[i] <= '9' ? line[i] - '0' : line[i] - 'a' + 10);
                ++i;
            }
            const size_t slash = line.rfind('/');
            const std::string_view name = slash == std::string_view::npos ? std::string_view() : line.substr(slash + 1, sizeof(last) - 1);
            if (name != std::string_view(last)) {
                last[name.copy(last, sizeof(last) - 1)] = 0;
                base = ends[0];
            }
            for (int n = 0; n < count; ++n) {
                Place& p = g_places[n];
                if (name.empty() || p.address < ends[0] || p.address >= ends[1]) continue;
                p.offset = p.address - base;
                p.module[name.copy(p.module, sizeof(p.module) - 1)] = 0;
            }
        }
        held = rest.size();
        if (held == sizeof(text)) held = 0;                   // (no line is that long)
        std::memmove(text, rest.data(), held);
    }
    ::close(fd);
}

struct Calls { uint64_t at[kFrames + 16]; int count = 0; };
_Unwind_Reason_Code one_call(_Unwind_Context* c, void* to) {
    Calls& calls = *static_cast<Calls*>(to);
    calls.at[calls.count++] = _Unwind_GetIP(c);
    return calls.count < static_cast<int>(std::size(calls.at)) ? _URC_NO_REASON : _URC_END_OF_STACK;
}

void walk(Page& to) {
    static Calls calls;
    static int count;                                         // (static: a jump back out of a damaged stack must find it as it was)
    count = 0;
    char name[17] = {};
    ::prctl(PR_GET_NAME, name);
    to.put("Thread ").number(static_cast<uint64_t>(g_broken_thread.load())).put(" (").put(name).put("), the innermost call first:\n");
    greg_t* const r = g_context ? g_context->uc_mcontext.gregs : nullptr;
    const greg_t rip = r ? r[REG_RIP] : 0, rsp = r ? r[REG_RSP] : 0;
    static sigset_t crashes, before;
    sigemptyset(&crashes);
    for (const int s : kCaught) sigaddset(&crashes, s);
    if (sigsetjmp(g_back, 1) == 0) {
        ::pthread_sigmask(SIG_UNBLOCK, &crashes, &before);
        g_walking = 1;
        g_places[count++].address = r ? static_cast<uint64_t>(rip) : g_caller;
        if (r && (r[REG_ERR] & 16) && static_cast<uint64_t>(r[REG_CR2]) == static_cast<uint64_t>(rip)) {       // a jump into nowhere: the way goes on from its caller, who is on top of the stack
            r[REG_RIP] = *reinterpret_cast<const greg_t*>(rsp);
            r[REG_RSP] = rsp + 8;
            g_places[count++].address = static_cast<uint64_t>(r[REG_RIP]);
        }
        _Unwind_Backtrace(one_call, &calls);
    }
    g_walking = 0;
    ::pthread_sigmask(SIG_SETMASK, &before, nullptr);
    if (r) r[REG_RIP] = rip, r[REG_RSP] = rsp;
    int from = 0;                                             // the calls of this report itself come first: they are left out
    while (from < calls.count && calls.at[from] != g_places[count - 1].address) ++from;
    for (++from; from < calls.count && count < kFrames; ++from)
        if (calls.at[from]) g_places[count++].address = calls.at[from];
    find_modules(count);
    for (int n = 0; n < count; ++n) {
        put_frame(to, n);
        const Place& p = g_places[n];
        if (p.module[0]) to.put(p.module).put(" + ").address(p.offset);
        else to.address(p.address, 16);
        to.put("\n");
    }
}

void describe(Page& to, int number, const siginfo_t& info) {
    const greg_t* const r = g_context->uc_mcontext.gregs;
    const uint64_t address = reinterpret_cast<uint64_t>(info.si_addr), stack = static_cast<uint64_t>(r[REG_RSP]);
    const bool memory = (number == SIGSEGV || number == SIGBUS) && info.si_code > 0;
    if (number == SIGSEGV && memory && stack > 65536 && address + 65536 > stack && address < stack + 65536) to.put("stack overflow");                    // nothing else lies so near to where the stack ends
    else to.put(words_of(kSignals, static_cast<uint32_t>(number)));
    to.put(" (signal ").number(static_cast<uint64_t>(number)).put(")");
    if (memory && info.si_code != SI_KERNEL) to.put(r[REG_ERR] & 16 ? " executing address " : r[REG_ERR] & 2 ? " writing address " : " reading address ").address(address, 16);
    if (info.si_code == SI_USER) to.put(", sent by process ").number(static_cast<uint64_t>(info.si_pid));
}

// Only the first thread that crashes reports; another one waits, or the process would end in the middle of the report. True: this one is the first.
bool first_crash() {
    pid_t first = 0;
    const pid_t me = this_thread();
    if (g_broken_thread.compare_exchange_strong(first, me)) {
        struct sigaction plain {};
        plain.sa_handler = SIG_DFL;
        ::sigaction(SIGALRM, &plain, nullptr);                // the end of a report that hangs
        ::alarm(kMostSeconds);
        return true;
    }
    timespec moment{0, 10000000};
    for (unsigned i = 0; first != me && !g_done.load() && i < kMostSeconds * 100; ++i) ::nanosleep(&moment, nullptr);
    return false;
}

void done() {
    g_done = true;
    ::alarm(0);
}

void on_signal(int number, siginfo_t* info, void* context) {
    if (g_walking && g_broken_thread.load() == this_thread()) siglongjmp(g_back, 1);
    const int error = errno;
    if (first_crash()) {
        g_context = static_cast<ucontext_t*>(context);
        Page what(g_what, sizeof(g_what));
        if (number == SIGABRT && info->si_code != SI_USER) what.put("the program gave up (abort)");
        else describe(what, number, *info);
        report(what.text(), walk);
        done();
    }
    // The handler that was there comes back and the instruction runs again: what the system does then, it does with the crash itself. What was sent to the thread has to be sent once more.
    for (size_t i = 0; i < std::size(kCaught); ++i)
        if (kCaught[i] == number) ::sigaction(number, &g_before[i], nullptr);
    if (info->si_code <= 0) ::syscall(SYS_tgkill, ::getpid(), this_thread(), number);
    errno = error;
}

// An exception that nobody caught, a pure virtual call: the program is well enough here for ordinary functions.
[[noreturn]] void on_terminate() {
    char room[sizeof(g_what)];
    Page what(room, sizeof(room));
    if (const std::type_info* const type = abi::__cxa_current_exception_type()) {
        int bad = 0;
        char* const name = abi::__cxa_demangle(type->name(), nullptr, nullptr, &bad);
        what.put("uncaught exception ").put(name ? name : type->name());
        std::free(name);
        try {
            throw;
        } catch (const std::exception& e) {
            const std::string_view said = e.what();
            g_thrown = what.put(": ").text().size();
            what.put(said.substr(0, 400));
        } catch (const char* text) {
            g_thrown = what.put(": ").text().size();
            what.put(std::string_view(text).substr(0, 400));
        } catch (...) {
        }
    } else {
        what.put("std::terminate without an exception (a pure virtual function was called, or a thread was not joined)");
    }
    if (first_crash()) {
        g_caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
        report(what.text(), walk);
        done();
    }
    if (g_terminate) g_terminate();
    std::abort();
}

// A second stack for this thread, on which the signal handler runs; it goes with the thread.
void guard() {
    static constexpr size_t kBytes = 128 * 1024;
    struct Second {
        void* at = MAP_FAILED;
        Second() {
            stack_t s{};
            if (::sigaltstack(nullptr, &s) != 0 || !(s.ss_flags & SS_DISABLE)) return;          // somebody has given it one
            at = ::mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK, -1, 0);
            if (at == MAP_FAILED) return;
            s.ss_sp = at, s.ss_size = kBytes, s.ss_flags = 0;
            ::sigaltstack(&s, nullptr);
        }
        ~Second() {
            if (at == MAP_FAILED) return;
            stack_t none{};
            none.ss_flags = SS_DISABLE;
            ::sigaltstack(&none, nullptr);
            ::munmap(at, kBytes);
        }
    };
    static thread_local Second second;
}

void catch_all() {
    g_terminal = STDERR_FILENO;
    static Calls warm;                                        // the first walk may load a library: now, not in a crash
    _Unwind_Backtrace(one_call, &warm);
    struct sigaction mine {};
    mine.sa_sigaction = on_signal;
    mine.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&mine.sa_mask);
    for (const int s : kCaught) sigaddset(&mine.sa_mask, s);
    for (size_t i = 0; i < std::size(kCaught); ++i) ::sigaction(kCaught[i], &mine, &g_before[i]);
    g_terminate = std::set_terminate(on_terminate);
}
#endif

}  // namespace

void catch_crashes() {
    static std::atomic<bool> done{false};
    if (done.exchange(true)) return;
    log::prepare();
    guard();
    catch_all();
}

void guard_thread() { guard(); }

}  // namespace bfuzed::fault
