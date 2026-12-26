#pragma once
// Reads back what the log has written: the file of a run (util/run_log.hpp) and the file of an error (util/fault.hpp), taken apart for whoever wants to show them; and what can be done about an error.
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "server/notes.hpp"
#include "util/run_log.hpp"

namespace bfuzed {
// The lines of a run: at most `limit` of them in front of line `before` (0: the last ones). They are counted from the beginning of the file, so a number means the same line however often one asks.
struct RunPage {
    std::vector<runlog::Line> lines;
    uint64_t count = 0;                                       // lines in the file
};
RunPage read_run(std::string_view text, uint64_t before, size_t limit);

// "2026-12-25_14-05-33_server.log": when it began, in seconds since 1970. 0: the name does not say it.
double begun(const std::string& name);

struct ErrorFile {
    std::string title, message, model;
    double time = 0.0;                                        // seconds since 1970
    int times = 1;                                            // so often it happened, one after the other
    std::vector<std::string> requests, settings;              // what ran, and what was set by hand, a few words each
    std::vector<runlog::Line> lines;                          // the last ones of the log
};
bool read_error(std::string_view text, ErrorFile& f);         // false: this is no such file

// What to do about it, for the user: words and keys. By its title, which is the same for the same kind of thing. `level`: the id of the level it happened with; empty: none, or one that is not here any more.
struct WayOut {
    std::string advice;
    std::vector<Note::Key> keys;
};
WayOut way_out(const ErrorFile& f, const std::string& level);

// The file as somebody may send it to others: the name of the user, which stands in paths, is left out.
std::string for_a_report(std::string_view text);

}  // namespace bfuzed
