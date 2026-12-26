#pragma once
// The texts of the reports that a user may send of his own will (server/reports.hpp): facts go in, a text comes out. No file, no network and no clock in here. The text that is shown is the one that is sent, byte for
// byte: UTF-8, lines end with \n, readable without knowing anything about it.
//
// A text has a first line, then lines "key: value" (the head), an empty line, and the body. Every key of the head stands in a table together with the form of its value (report_forms), and the receiver refuses anything
// else. A fact that does not have its form is left out or said as "other": a report never holds what this table does not know. The body has our own sentences, figures with their units, and nothing else: no question,
// no answer, no name of a file, folder, person, computer, program, preset or network, no address, no time of the day.
//
// The clean log comes in as it is (util/console.hpp: the clean copy of a line); whoever made it answers for its lines.
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "chat_format.hpp"
#include "config/option_table.hpp"

namespace bfuzed {
// ---- the head ----

struct ReportCard {
    std::string name;                                         // "RTX 5090", as the driver calls it or without its maker
    uint64_t vram = 0;                                        // bytes
    std::string driver;                                       // its number, as the driver says it
    std::string link;                                         // "PCIe 5.0 x16"; empty: not known
};
struct ReportHead {
    std::string number;                                       // 12 hexadecimal digits by chance, new every month
    std::string version;                                      // "1.1.0"
    std::string edition;                                      // "windows" | "windows-studio" | "linux"
    std::string system;                                       // "Windows 11 26100" | "Linux 6.8, glibc 2.39"
    std::vector<ReportCard> cards;                            // the fastest first; none: there is no card that this program runs on
    int cores = 0;                                            // of the processor; 0: not known
    std::string vectors;                                      // "AVX2" | "AVX-512"; empty: not known
    uint64_t ram = 0;                                         // bytes; 0: not known
    double drive = 0.0;                                       // bytes a second of the drive with the models; 0: not measured
    std::string day;                                          // "2026-12-26"
};

// ---- one setting that is not Auto ----

struct ReportSetting { std::string name, value; };            // "Context length", "64K"; "System prompt", "set"
// How a value may be told: one of the option's own words, a number with its unit, On or Off. A text, a file, a folder, an address, a list, a key is only "set". Without a name, so left out: an
// unknown key, and settings of the program itself (its port, its look), which say nothing about how a model runs.
ReportSetting report_setting(std::string_view key, config::Family f, const Json& value);
// Of a model's level: {"temp": 0.5, "kv": "int8", ...}, only what is not Auto.
std::vector<ReportSetting> report_settings(config::Family f, const Json& values);

// "qwen4-35b/BFuzed6.59" as reports name it: "qwen4-35b:6.59". "other": a level that does not have a name of this kind.
std::string report_level(const std::string& id);

// ---- summary: one day ----

struct ReportRange { uint64_t n = 0; double low = 0.0, middle = 0.0, high = 0.0, most = 0.0; };                       // n: of so many; low: one in ten is below; high: one in ten is above; most: the largest

struct ReportLevel {
    std::string level;                                        // report_level()
    uint64_t loads = 0, failed_loads = 0;
    double load_quickest = 0.0, load_middle = 0.0, load_slowest = 0.0;                         // seconds
    int64_t context = 0;                                      // tokens; as it ran last on that day, like the next three
    int parallel = 0;
    uint64_t vram = 0, ram = 0;                               // bytes that it took; 0: not known
    std::vector<ReportSetting> settings;
    // how requests ended
    uint64_t done = 0, tool = 0, length = 0, context_full = 0, cancelled = 0, gone = 0, failed = 0, refused = 0;
    ReportRange prompt;                                       // tokens of a prompt
    double cached = -1.0;                                     // 0 to 1: how much of all prompts was in the prompt cache; < 0: there were none
    ReportRange prefill;                                      // tokens a second, of the prompts that are long enough to tell
    ReportRange first;                                        // seconds from the coming of a request to its first token
    std::array<ReportRange, 4> output;                        // tokens a second of one reply, when it was alone, with 2 to 4, 5 to 8 and more at once
    double accepted = -1.0;                                   // 0 to 1: how many of the drafted tokens were kept; < 0: nothing was drafted
};
struct ReportSaid { bool error = false; std::string sentence; uint64_t times = 1; };           // a clean sentence of the log
struct ReportDay {
    double hours = 0.0;                                       // in which at least one request was worked on
    std::vector<ReportLevel> levels;                          // the one with the most requests first
    std::vector<ReportSaid> said;                             // the most frequent first
};
// The warnings and errors in the clean lines of a day ("+426.3 s  WARNING  The drive is slow."), errors first: one sentence with other figures is the same one, and stands there as it was said last.
std::vector<ReportSaid> report_said(std::string_view lines);
std::string summary_text(const ReportHead& head, const ReportDay& day);                        // 2 to 3 KB, kSummaryMost at the most
inline constexpr size_t kSummaryMost = 8 * 1024;

// ---- log: the clean log of a day ----

// `lines`: whole lines. With more than `most` bytes of them: the beginning and the end, and between them a line that says how much is missing. Packed it has 1 MB at the most: whoever sends it takes half of `most`
// when it does not fit. `levels`: those that ran on this day, report_level().
inline constexpr size_t kLogMost = 6 * 1024 * 1024;
std::string log_text(const ReportHead& head, const std::vector<std::string>& levels, std::string_view lines, size_t most = kLogMost);

// ---- fault ----

// What has gone wrong, by names of ours: a fixed list, so that reports can be counted.
enum class ReportFaultKind { LoadFailed, EngineEnded, OutOfVram, OutOfRam, Drive, DamagedFile, RequestFailed, Server, Page, Studio };
const char* report_fault_name(ReportFaultKind k);             // "load failed"
// "loading" | "working" | "ready" | "unloading" | "server": what the program was doing
struct ReportFault {
    ReportFaultKind kind = ReportFaultKind::Server;
    std::string level;                                        // report_level(); empty: none was loaded
    std::string state = "server";
    std::vector<ReportSetting> settings;
    std::string sentence;                                     // clean
    std::vector<std::string> before;                          // the clean lines before it, the oldest first; the last kFaultLines of them are taken
};
inline constexpr size_t kFaultLines = 200;
std::string fault_text(const ReportHead& head, const ReportFault& fault);

// ---- the forms ----

struct ReportForm {
    const char* key;                                          // "gpu"
    const char* form;                                         // a regular expression that the whole value has to match: ECMAScript, the same for C++ and for the receiver
    const char* kinds;                                        // in which reports it stands: "slf", first letters
    int least, most;                                          // lines of this key in one report
    const char* what;                                         // for a person
};
const std::vector<ReportForm>& report_forms();                // in the order in which the lines stand
const std::vector<ReportForm>& report_lines();                // the lines that the body of a summary may hold, whole; without keys
// The last net, behind the clean log: whether a line looks as if it held a folder, an address of a network or of a person, a key or a time of the clock. Such a line is written as "<line left out>", whatever it was.
bool report_leaks(std::string_view line);
// Whether a text is a report: its first line, the keys, their order, number and forms, what the body may hold, its size. False with `why`: a sentence.
bool is_report(std::string_view text, std::string& why);

}  // namespace bfuzed
