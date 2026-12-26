#pragma once
// The topic "log": the last lines, and each new one as it comes, while somebody reads them.
#include "server/board.hpp"
#include "util/run_log.hpp"

namespace bfuzed {
class LogTopic {
public:
    explicit LogTopic(Board& board);
    ~LogTopic();
    LogTopic(const LogTopic&) = delete;
    LogTopic& operator=(const LogTopic&) = delete;

private:
    Board& board_;
    int heard_ = 0;                                           // of runlog::listen; 0: nobody reads
};
std::string to_json(const runlog::Line& line);

}  // namespace bfuzed
