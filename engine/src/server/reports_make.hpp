#pragma once
// The texts of the reports (server/reports_text.hpp) out of what this program knows of its computer, and the way to the receiver. No board and no module: the server uses it, and so does the terminal when there is no
// server (`bfuzed --send-report`).
//
// Of the log only its clean copy is read (util/clean_log.hpp). An error that has none is told by its title, which is a word of ours, and without lines.
#include <functional>
#include <stop_token>
#include <string>
#include <vector>

#include "chat_format.hpp"
#include "server/reports.hpp"
#include "server/reports_text.hpp"

namespace bfuzed {
struct ReportFacts {
    std::string edition;                                      // "windows" | "windows-studio" | "linux"
    std::vector<ReportCard> cards;
    double drive = 0.0;                                       // bytes a second that the drive with the models was read at; 0: nobody has measured it
    std::string logs;                                         // the folder of the log
    std::function<std::string(const std::string& model)> level_of;                             // "Qwen 4 35B BFuzed6.59", as an error's file has it -> "qwen4-35b/BFuzed6.59"; empty: there is none of that name
    std::function<Json(const std::string& family)> set;       // what is not Auto for this model: {"temp": 0.5, "kv": "int8"}
};
// The settings of a model that are not on Auto, out of their topic ("settings:<family>"): {"temp": 0.5, "kv": "int8"}.
Json not_auto(const std::string& topic);
// The computer as every report names it. `number`, `day`: twelve hexadecimal digits, "YYYY-MM-DD".
ReportHead report_head(const std::string& number, const std::string& day, const ReportFacts& facts);

struct MadeReport {
    std::string text;                                         // whole, as it goes; empty: there is nothing to tell
    std::string about;                                        // of an error: its sentence. Two with the same are the same thing
};
std::string error_day(const std::string& error);              // "2026-12-26": when it was, out of the name of its file; empty: that says no day
MadeReport make_fault(const std::string& number, const std::string& day, const std::string& error, const ReportFacts& facts);                                           // `error`: the name of its file
// How one looks here, as long as there is none: as it would go if the engine ended now. `level`: "qwen4-35b/BFuzed6.59", or empty; `state`: ReportFault::state.
std::string make_example(const std::string& number, const std::string& day, const std::string& level, const std::string& state, const ReportFacts& facts);
// `figures`: Statistics::report(day); what was said on that day is added out of the clean log. Empty: nothing ran on it.
std::string make_summary(const std::string& number, const std::string& day, ReportDay figures, const ReportFacts& facts);
std::string make_log(const std::string& number, const std::string& day, const std::vector<std::string>& levels, const ReportFacts& facts);                             // of this day; packed it has kLogPacked at the most

inline constexpr size_t kLogPacked = 1000 * 1000;

// ---- the receiver ----

struct ReportAnswer {
    int status = 0;                                           // of HTTP; 0: nobody answered,
    std::string body, trouble;                                // and why, for a sentence: "there is no connection"
};
// Sends `body` to this path of the receiver and waits for the answer, ten seconds at the most; `stop` ends that at once. `packed`: with gzip.
ReportAnswer post_report(const std::string& path, const std::string& body, bool packed, std::stop_token stop);
// What it means for the report. `trouble`: when it waits, the end of a sentence ("there is no connection"); when it was refused, a whole one.
struct ReportOutcome { SentReport::State state = SentReport::Waiting; std::string trouble; bool wants_log = false; };
ReportOutcome outcome_of(const ReportAnswer& a);

// ---- in the terminal ----

// What somebody types to report an error, with # for its number: "bfuzed report #"; with the folder when that is not the usual one.
std::string report_command();
// Somebody can read what is said: it goes to a terminal, not into a file or to another program.
bool seen_in_terminal();

}  // namespace bfuzed
