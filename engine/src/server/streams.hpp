#pragma once
// GET /v1/events: the topics of the board as one stream of events, for as long as somebody reads it; GET /v1/monitor: the same once, for scripts.
#include <functional>
#include <string>

#include "server/board.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class Streams : public Module {
public:
    // `own`: what stands in the topic "server" for this reader alone. `files`: which files the program came with, as a number of their list, taken once at the start; "": it was built from the source. A page that is open
    // while another build takes the place of this one sees another number then, and loads itself anew. Files that somebody edits do not change it.
    Streams(Board& board, std::function<std::string(const Asked&)> own, std::string files = {}) : board_(board), own_(std::move(own)), files_(std::move(files)) {}
    std::vector<Route> routes() override;

private:
    Board::Reading reading(const Asked& a, std::vector<std::string>& refused) const;
    void stream(Asked& a);
    void once(Asked& a);

    Board& board_;
    const std::function<std::string(const Asked&)> own_;
    const std::string files_;
};

}  // namespace bfuzed
