#pragma once
// The end of the server: at once, or when no request runs any more. And when it is to begin anew (server/start_again.hpp), what the next one takes over from this one: the port, the model that is loaded, a pause.
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "server/board.hpp"
#include "server/facts.hpp"
#include "server/keeper.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class Life : public Module {
public:
    enum class End { Stop, Restart, Update };

    // `file`: UserData/again.json. What the server before this one has left there a moment ago is read and taken away.
    Life(Board& board, Facts& facts, Keeper& keeper, std::string file);

    int port_before() const { return before_.port; }          // 0: this is a start like any other
    std::function<int()> port;                                // of the API, now. Set while the server is put together

    // As Keeper::unload: When::Ask while requests run changes nothing and says how many.
    Keeper::Result end(End what, When when);
    void not_yet();                                           // the end that waits for running requests is called off
    void listens();                                           // the server can be reached: what was loaded is loaded again, what was paused stays so

    int code() const { return code_; }                        // of the process
    const char* why() const { return word(what_); }           // "stop", "restart", "update"

    std::vector<Route> routes() override;                     // /v1/server/stop, /v1/server/restart

private:
    struct Pause { std::string by, name; std::optional<double> until; };
    struct Left {
        int port = 0;
        std::string load;                                     // the id of a level
        bool update = false;
        std::vector<Pause> pauses;
    };
    static const char* word(End what);
    void read();
    void look();                                              // the engine has changed: is it time?
    void go();

    Board& board_;
    Facts& facts_;
    Keeper& keeper_;
    const std::string file_;
    Left before_;
    std::mutex mu_;                                           // of the two below
    Left next_;
    bool asked_ = false;                                      // the keeper unloads the model for this
    std::atomic<bool> waits_{false};
    std::atomic<End> what_{End::Stop};
    std::atomic<int> code_{0};
};

}  // namespace bfuzed
