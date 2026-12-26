#pragma once
// BFuzed Studio, the application for Windows, as the server knows it: whether it runs, and what only it can tell of this computer: whether Windows starts it, whether its shortcut is free, which games and programs
// it has found. The topic "studio"; null where there is no Studio.
//
// Studio sends all of it when it starts and whenever something has changed. Its process is watched by the system, so one that has crashed is not said to run.
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "chat_format.hpp"
#include "platform/process_watch.hpp"
#include "server/board.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class StudioModule : public Module {
public:
    StudioModule(Board& board, bool here) : board_(board), here_(here) {}                                  // here: a Studio belongs to this folder
    std::function<std::string()> settings;                    // JSON: the settings of Studio that differ from their defaults
    void touched();                                           // they have changed

    std::vector<Route> routes() override;                     // POST /v1/studio/status
    void start() override;
    void stop() override;

private:
    void said(Asked& a);
    void ended(long long pid);
    void put() const;                                         // with the lock

    Board& board_;
    const bool here_;
    std::mutex mu_;
    Json said_;                                               // what it said last; null: nothing yet
    long long pid_ = 0;
    bool runs_ = false, over_ = false;
    bool rung_ = false;                                       // the watch has told of its end
    std::shared_ptr<ProcessWatch> watch_;
};

}  // namespace bfuzed
