#pragma once
// The log of a run: the last lines in memory, for whoever wants to read them, and in a file of their own while somebody records.
//
// The folder `logs` (beside the program, or where --logs-dir says) holds
//   runs/    2026-12-25_14-05-33_server.log               a run that is recorded: when --log-file was given, or from the moment it was asked for on the page
//   errors/  the-engine-stopped-unexpectedly_2026-12-25_14-07-02_12.log      one file for every failure (util/fault.hpp), whether the run is recorded or not; 12 is its number, which stays
//   last-error                                            the highest number there ever was, for the time when its file has gone
//   clean/   2026-12-25_14-05-33_server.log               the clean copy of a run of the server (util/clean_log.hpp); it goes with its run, as those in clean/errors/ go with their errors
// What people ask and what the model answers is in none of them, and keys are masked.
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "util/console.hpp"

namespace bfuzed::runlog {
struct Line {
    uint64_t n = 0;                                           // counts up from 1 without gaps
    double time = 0.0;                                        // seconds since 1970
    console::Level level = console::Level::Info;
    bool engine = true;                                       // said by an engine; false: by the server in front of it
    std::string text;                                         // one line, without its end
};

inline constexpr size_t kKept = 5000;                         // lines in memory

// ---- where the files go ----
void set_folder(const std::string& folder);                   // `logs`; made when the first file is written
std::string folder();                                         // the full path; where the first choice cannot be written, the user's own folder for such files
// What stands at the head of every file: ("Command line", "bfuzed --serve"), ("Card 0", "RTX 4090, 25.8 GB"), ... in this order. A fact given again replaces the old one, an empty one goes.
// The fact "Model" also names the model in the file of a crash. A fact that comes while a file is written stands in it as a line.
void set_fact(const std::string& name, const std::string& value);
std::vector<std::pair<std::string, std::string>> facts();
// The command line of this program as a file may show it: what follows --api-key is masked, and what a person asks (--prompt, --system-prompt) is left out.
std::string masked_command_line(const std::vector<std::string>& words);

// ---- lines ----
void add(console::Level level, std::string_view line, bool engine = true);                    // one whole line of which nobody has said what is ours: in the clean copy it is one of another program
void add_clean(console::Level level, std::string_view line, std::string_view clean, bool engine);                 // and with its clean copy; both in the same place: they are the same (console.cpp)
std::vector<Line> after(uint64_t n, size_t limit = kKept);                                    // the lines behind number `n`, oldest first; the newest `limit` of them when n is 0
// Every new line, on the thread that said it: `heard` must be quick and must not say anything itself. No lock is held meanwhile, so two threads may tell their lines at once and in either order (Line::n
// is the order). The number ends it (forget): after that it is not called any more.
int listen(std::function<void(const Line&)> heard);
void forget(int number);
bool followed();                                              // somebody reads the lines as they come: a file, a listener, a server

// ---- an engine behind the server ----
// What the server shall know and what is no line for a person: one JSON object, behind a mark of its own (serve/reporter.hpp). It goes out at once, behind everything that was said before it, on the thread that calls:
// that one waits when the server does not read. False: there is no server, or it has gone.
bool report(std::string_view json);
inline constexpr std::string_view kReportMark = "\x1e" "j";

// ---- the file of this run ----
// Begins a file: runs/<date>_<time>_<what>.log (`what`: "server", "chat", "reply"), or exactly `path` when one is given. Everything that is still in memory goes into it first, so a recording that begins
// in the middle of a run holds its beginning too. True as well when it records already.
bool record(const std::string& what, std::string& err, const std::string& path = {});
void stop_recording();                                        // says so in the file and closes it (a normal exit does it by itself)
void finish();                                                // what a normal exit does by itself: the last lines go out, the file is closed. For a program that ends with _Exit
void set_largest(uint64_t bytes);                             // a file in runs/ that has grown beyond it is closed, and the run goes on in a new one; 0: there is no largest
bool recording();
std::string file();                                           // the name of the file (without the folder when it lies in runs/); empty: nothing is recorded

// ---- the files there are ----
struct File {
    std::string name;
    double time = 0.0;                                        // of the last change
    uint64_t bytes = 0;
    bool recording = false;
    std::string title, message, model;                        // errors only: from the head of the file
    uint32_t number = 0;                                      // errors only: the last part of the name; 0: an old file without one
};
enum class Kind { Runs, Errors, Clean, CleanErrors };         // the last two: the clean copies, by the names of their runs and errors
std::vector<File> files(Kind kind);                           // newest first
bool about(Kind kind, const std::string& name, File& f);      // one of them; false: there is none of that name
// The text of a file, or its last `tail` bytes from a line's beginning on. `name` is a bare file name of the folder: anything else is refused.
bool read(Kind kind, const std::string& name, uint64_t tail, std::string& text, std::string& err);
int remove(Kind kind, const std::vector<std::string>& names); // how many went, each with its clean copy; never the file that is being written, never anything outside the folder
uint32_t error_number(std::string_view name);                 // "not-enough-vram_2026-12-25_14-07-02_12.log" -> 12; 0: there is none in it
std::string error_with(uint32_t number);                      // the name of its file, the newest one should there be two; empty: there is none

// ---- only for console.cpp and fault.cpp ----
namespace inner {
// An engine behind the server: from now on every line goes to stderr, behind the mark of its level (console.cpp knows the marks: four for the levels, and four for lines that are their own clean copy). The clean
// copy of any other line stands behind it, after kCleanMark.
void send_to_server(const char* const* marks);
inline constexpr char kCleanMark = '\x1f';
inline constexpr std::string_view kBegunAt = ", begun at ";    // in the first line of a clean copy: how long the run had gone on when the file was begun

inline constexpr size_t kColumn = 16;                         // where the values stand at the head of a file
std::string_view word_of(console::Level level);               // in front of the text of a line in a file: "WARNING  ", "ERROR    ", nothing
std::string_view without_word(console::Level level, std::string_view text);                   // "Error: ..." of an error: the word stands there already
std::string clean_line(std::string_view text);                // as the log takes it: no control characters, whole UTF-8, no key

// Text in a place of a fixed size; what does not fit is left out. It takes no memory and asks no function of the C library that might: a program that has crashed can still write with it.
class Page {
public:
    Page(char* at, size_t room) : at_(at), room_(room) {}
    Page& put(std::string_view text);
    Page& number(uint64_t value, int digits = 1);             // with zeros in front, up to so many digits
    Page& address(uint64_t value, int digits = 1);            // 0x1A2B
    Page& end_line();                                         // as the files of this system have it
    // A name in the first column and its value behind it; the further lines of the value stand below its first.
    Page& row(std::string_view name, std::string_view value);
    std::string_view text() const { return {at_, used_}; }
    size_t room() const { return room_ - used_; }
    void clear() { used_ = 0; }
private:
    char* at_;
    size_t room_, used_ = 0;
};

double now();                                                 // seconds since 1970
void put_date(Page& to, double time);                         // year-month-day, by the clock on the wall
void put_clock(Page& to, double time, char between = ':');    // 14:07:02

// The files are made and written with plain system calls, in a healthy program and in one that has crashed: no lock, no memory of the heap.
using Handle = intptr_t;
inline constexpr Handle kNoFile = -1;
// A new file errors/<stem>_<number>.log. `name` gets its name.
Handle make_error_file(std::string_view stem, Page& name);
void keep_number(uint32_t number);                            // it was given out: it is not given to another error, also when its file has gone
Handle open_error_file(const std::string& name);              // one that is there, to add to it
Handle make_clean_error_file(std::string_view name);          // beside the one of this name
bool put(Handle to, std::string_view text);
void close(Handle file);
bool put_last_lines(Handle to, size_t most, double when, bool crashed);                       // of the log; `when` is the date that stands in front of them
bool put_last_clean_lines(Handle to, size_t most, bool crashed);                              // the same of the clean copy
void put_clean_line(Page& to, console::Level level, std::string_view text);                   // one more, said now

// ---- after a crash: other threads may hold any lock, the memory of the heap may be damaged ----
void prepare();                                               // what the rest needs, while the program is well: the folder, the facts, the number of the next error
std::string_view facts_text();                                // as rows
std::string_view model_fact();
void hold();                                                  // nobody else writes from here on; the file of the run, or the server, gets what it does not have yet
void last_word(console::Level level, std::string_view text, std::string_view clean);          // one more line for it
bool sends_to_server();
std::string_view folder_text();

}  // namespace inner
}  // namespace bfuzed::runlog
