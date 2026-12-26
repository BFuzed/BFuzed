#pragma once
// What the program shows. A reply goes to stdout and everything else to stderr, so that a reply can be sent to a file on its own. Every line that is not a reply is also a line of the run's log (util/run_log.hpp).
#include <string>
#include <string_view>

#if defined(__GNUC__)
#define BFUZED_PRINTF_LIKE __attribute__((format(printf, 1, 2)))
#else
#define BFUZED_PRINTF_LIKE
#endif

namespace bfuzed::console {
enum class Level { Detail, Info, Warning, Error };
const char* level_name(Level level);                          // "detail" | "info" | "warning" | "error"

void begin();                                                 // the terminal in UTF-8, on Windows as well; once, before anything is printed
void end();                                                   // and as it was (a normal exit does it by itself)

// All take what printf takes, the end of the line included. On the terminal a warning has "warning: " in front and what has failed "error: ": the text needs neither, and is a sentence as everywhere else.
void say(const char* format, ...) BFUZED_PRINTF_LIKE;         // for the user: the start, the speed of a reply
void warn(const char* format, ...) BFUZED_PRINTF_LIKE;        // the same, for what is not as it should be, and what can be done about it
void problem(const char* format, ...) BFUZED_PRINTF_LIKE;     // the same, for what has failed
void detail(const char* format, ...) BFUZED_PRINTF_LIKE;      // how the engine planned and what it measured: shown with --verbose, always in the log
void always(const char* format, ...) BFUZED_PRINTF_LIKE;      // as say(), shown whatever set_level() says: the address of a server

// Around a text that is put into a sentence, where the program has made it itself out of its own words and figures (a plan, a reason, the name of a level or of a card): it stays in the clean copy of the line, the one
// a user may send. Never around a folder, a file's name, an address, what somebody has written, or what the system says: without a mark those become "<folder>", "<file>", "<address>", "<text>" there.
// It stands in the call, around the whole argument: console::detail("  plan: %s\n", console::ours(plan)). A literal of the program needs none: it is known by the place it lies in. In doubt there is no mark.
const char* ours(const char* text);
const char* ours(const std::string& text);
const char* ours(std::string_view text);                      // for "%.*s"
// Around the text of a failure that the program has put together: our sentence, in which what is not ours stands in quotes or behind the number of the system's error. Only that is taken out of the clean copy.
const char* reason(const char* text);
const char* reason(const std::string& text);
// Around a text that the clean copy does without: nothing stands in its place there (the name of a client in the line of a request).
const char* left_out(const char* text);
const char* left_out(const std::string& text);
// Around a sentence that was put together before it is said, together with its clean copy: "Loaded Qwen 4 35B BFuzed6.59 for Open WebUI in 6.8 s." and "Loaded Qwen 4 35B BFuzed6.59 in 6.8 s."
const char* instead(const std::string& text, const std::string& clean);

// What this thread says while one of these lives stands together on the terminal: it is shown when it goes, and no line of another thread comes in between. The log gets each line at once.
class Together {
public:
    Together();
    ~Together();
    Together(const Together&) = delete;
    Together& operator=(const Together&) = delete;

private:
    std::string lines_;
    std::string* const before_;
};
void hint(const std::string& line);                           // for whoever sits at the terminal, and nothing for the log: what he can type next. Without its end
void over_the_keys();                                         // Linux: the terminal has written "^C" where the next line begins; that line takes its place. Nothing for the log

void set_level(Level least);                                  // what the terminal shows: this and what is worse. The log keeps all
void set_verbose(bool on);                                    // the details, too: set_level(Level::Detail)
void set_clock(bool on);                                      // the time in front of every line: a server, as long as it listens
void hold_others(bool on);                                    // a server that starts: what other threads than this one say is shown when it is turned off, behind the lines of the start
// "warning: the folder cannot be read" out of "The folder cannot be read.": how the terminal shows such a line, without its colour
std::string labelled(Level level, std::string_view text);
bool detailed();                                              // somebody reads the details (for those that cost something to make)

// An engine that a server has started: nothing is shown as it is any more, every line goes to stderr whole, with a mark in front that tells its level, details included. The server shows and keeps them.
void speak_to_server();
bool behind_server();
// A line of such an engine: its level, its text and its clean copy. A line without a mark (a library, the operating system) is a warning, and in the clean copy "<line of another program>".
void read_marked(const std::string& raw, Level& level, std::string& text, std::string& clean);
// The server itself: what it says on its own is its word in the log, what it passes on the engine's. Nobody waits for the terminal any more: a thread of its own writes there.
void speak_as_server();
bool is_server();
// A line that an engine said, in the server: shown as if this program had said it (details with --verbose), and added to the log.
void pass_on(Level level, const std::string& text, const std::string& clean);

std::string grouped(long long n);                             // 217112 -> "217,112"
// How fast a prompt was read and its reply was written: "prompt 420 (320 cached) at 2,437 tok/s, output 159 at 431 tok/s". A speed of 0 is left out.
std::string speed_text(int prompt_tokens, int known, double prompt_tps, int reply_tokens, double reply_tps);

bool interactive();                                           // a person types: stdin is a terminal
bool read_line(std::string& line);                            // a line from stdin, in UTF-8; false at its end

}  // namespace bfuzed::console
