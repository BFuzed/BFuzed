#pragma once
// What the interface remembers for the user: the theme, folded parts, the last client in the recipes. It lies with the server, because a browser forgets everything when the port changes, and Studio, the browser
// and the phone show the same.
#include <mutex>
#include <string>

#include "server/board.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class Remembered : public Module {
public:
    Remembered(Board& board, Timers& timers, std::string file) : board_(board), timers_(timers), file_(std::move(file)) {}
    std::vector<Route> routes() override;                     // POST /v1/page {"set": {"theme": "dark", "old": null}}
    void start() override;
    void stop() override { save(); }
    std::string text(const std::string& key) const;           // a text of it; empty: none

private:
    void save();

    Board& board_;
    Timers& timers_;
    const std::string file_;
    std::mutex one_;                                          // one change after the other, and what is told of them in the same order
    mutable std::mutex mu_;                                   // never held while the board tells: whoever hears of a change may ask text()
    Json all_;
    bool saved_ = true;
    Timers::Id later_ = 0;
};

}  // namespace bfuzed
