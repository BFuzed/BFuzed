#pragma once
// What went wrong, as a file: logs/errors/<title>_<date>_<time>_<number>.log, written by itself for a crash of the program and for every failure while it runs. The file is made to be sent along with a report: what
// happened, when, with which model and which program, the facts of the run (util/run_log.hpp), and the last lines of the log, details included. The log of the run says the same in its place and names the file.
// Beside it, as logs/clean/errors/<the same name>, lies what a user may send to us with one press: what happened and the last lines, both as the clean copy of the log has them (util/clean_log.hpp).
#include <functional>
#include <string>
#include <string_view>

namespace bfuzed::fault {
struct Fault {
    std::string title;                                        // short, the same for the same kind: "Not enough VRAM" -> not-enough-vram_2026-12-25_14-07-02_12.log
    std::string message;                                      // what happened, for the user
    std::string model;                                        // which model it was about; may be empty
    std::string more;                                         // anything else worth keeping (an exit code, addresses of the stack); may hold several lines
    std::string requests, settings;                           // what ran then, and what was set by hand: a few words in a line each
};

// Writes the file and returns its name; empty when it could not be written. The same title within ten seconds goes into the same file: a program that asks again and again must not fill the folder.
// The log gets a line that says it and names the file (without the message when one of its last lines has said it already); the terminal gets nothing.
std::string write(const Fault& f);
// `f` hears of every file that was written or added to, by its name, on the thread that wrote it and with no lock held. One at a time; empty: nobody any more.
void on_written(std::function<void(const std::string& name)> f);
// The title for a message of the engine: "Not enough VRAM", "Not enough RAM", "Damaged model file", ..., "Engine error" when nothing fits better.
std::string title_of(const std::string& message);
// The file that is meant by the number of an error ("12", which stays with it) or by its name; empty: there is none.
std::string find(const std::string& id);
// An error that somebody sees in the terminal has the way to report it behind it: offer_with("bfuzed report #") makes offer() say "report: bfuzed report 12" for the file of an error. It is empty when nothing is
// offered (offer_with("")), when it was said already for the same thing, and for all that the user can mend and we cannot: too little memory, a drive, a file that is damaged or not there, a port, a download.
void offer_with(const std::string& command);
std::string offer(const std::string& name);
std::string offered(const std::string& name);              // says that in the terminal, right behind what was said of the error, and gives the name back
// The other way: what stands at the head of such a file. False when `text` is none.
bool read_head(std::string_view text, std::string& title, std::string& message, std::string& model);

// The program's own crashes (a wild pointer, an exception nobody caught, abort): from now on they leave a file, or, in an engine behind the server (console::speak_to_server), marked lines on stderr from which
// the server makes one. What the operating system does with the crash afterwards stays as it was.
void catch_crashes();
// The first of those lines, an error: this and then what happened. The thread and the addresses of the stack follow as details.
inline constexpr const char* kCrashLine = "Crash: ";
// A stack that has run over can only be reported when there is room beside it. catch_crashes() sees to that for the thread that calls it; one that reads what others send, nested as deep as they like,
// asks for it here.
void guard_thread();
// What an exit code of a process that was not asked to end means, in words: "access violation (0xC0000005)", "killed by signal 9", "exit code 3".
std::string exit_words(long long code);

}  // namespace bfuzed::fault
