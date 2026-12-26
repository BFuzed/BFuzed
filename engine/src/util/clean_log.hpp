#pragma once
// The clean copy of the log: the sentences of this program with their figures and with words of its own. Folders, files, addresses and the texts of anybody else stand in it only as what they are (console.hpp, ours()).
// It is what a report holds that a user sends. The server keeps it beside the log of every run, in logs/clean/<name of the run>.log, as long as that log; each line says how many seconds after the start of the run
// it came, and no line says what time it was. Beside the file of an error lies logs/clean/errors/<name of the error>.log (util/fault.cpp): the clean sentence, an empty line, and the last kCleanBefore clean lines.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "util/console.hpp"

namespace bfuzed::runlog {
inline constexpr size_t kCleanBefore = 200;                   // lines that tell what came before a failure

struct CleanLine {
    double after = 0.0;                                       // seconds since the run began
    console::Level level = console::Level::Info;
    bool engine = false;                                      // said by the engine; false: by the server, or not known (out of a file)
    std::string text;                                         // without its end
};

void keep_clean(bool on);                                     // from now on the clean copy of a run lies beside its log, also of one that is being written (console::speak_as_server says so)

// The last `most` clean lines up to the moment `time` (seconds since 1970), the oldest first: of this run out of memory, of an earlier one out of its file.
std::vector<CleanLine> clean_before(double time, size_t most = kCleanBefore);
std::string clean_text(const CleanLine& line);                // "+426.3 s  WARNING  The drive is slow."

// The clean lines of a day ("2026-12-26"), of all its runs, one behind the other, as clean_text() writes them, and between two runs "-- started again --". In a run that began on an earlier day the seconds count
// from its first line of this day, so that nobody can work out when midnight was, and with it what time it was. `most` bytes: of more there are the beginning and the end, and between them a line that says so.
std::string clean_day(const std::string& day, size_t most = size_t{8} << 20);
std::vector<std::string> clean_days();                        // that something is kept of, the newest first

namespace inner {
struct CleanMemory {
    std::vector<CleanLine> lines;                             // the last ones up to the moment that was asked for
    double began = 0.0;                                       // when the first line of this run was said; 0: there is none yet
    bool whole = false;                                       // there are as many as were asked for, or all since the start
};
CleanMemory clean_memory(double until, size_t most);
void clean_flush();                                           // what the file of this run does not have yet goes into it
std::string clean_copy(uint64_t n);                           // of the line with this number (Line::n); empty: it is no longer in memory

}  // namespace inner

}  // namespace bfuzed::runlog
