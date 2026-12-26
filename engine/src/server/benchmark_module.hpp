#pragma once
// The benchmark (server/benchmark.hpp) as a part of the server: the topic "benchmark" with the runs of the loaded level, and the calls that begin and stop one.
//
// Its three requests go the way of every other request, so what is measured is what a program gets: the same line, the same engine, the settings of now. Each of them waits until no other request runs, and no other
// one is let in beside it; between two of them others may have their turn.
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "server/benchmark.hpp"
#include "server/board.hpp"
#include "server/levels.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class BenchmarkModule : public Module {
public:
    BenchmarkModule(Board& board, Notes& notes, const std::string& file);                                  // UserData/benchmark.json
    ~BenchmarkModule() override { stop(); }

    // ---- what others know and do. Set while the server is put together ----
    struct Engine {
        std::optional<Level> level;                           // the one that is loaded, or was last
        bool loaded = false;
        int requests = 0;                                     // that run or wait
    };
    std::function<Engine()> engine;
    std::function<void(Asked&)> chat;                         // the server's own POST /v1/chat/completions
    std::function<std::vector<std::string>()> clients;        // whose requests run
    std::function<void()> cancel_all;                         // ends those requests ("when": "now")
    std::function<std::optional<double>()> others;            // percent of the GPU that other programs use; may take half a second. Empty: that cannot be said now
    std::function<void()> measured;                           // there is a new figure of a level: speed()

    // ---- what others tell ----
    void loaded(const std::string& level, double seconds);    // it is ready, and that took so long
    void engine_says(const Json& report);                     // where its weights lie

    double speed(const std::string& level) const { return runs_.speed(level); }                             // tokens a second of a chat; 0: nobody has measured it

    std::vector<Route> routes() override;                     // POST /v1/benchmark, /v1/benchmark/cancel; GET /v1/benchmark
    void start() override;
    void stop() override;

private:
    class Ear;
    struct Now { std::string step; int left = 0; std::map<std::string, BenchmarkRow> rows; };

    void begin(Asked& a);
    void run(const Level level, int context);                 // the thread
    bool ask(const Level& level, const std::string& prompt, int most, BenchmarkRow& row, std::string& err);                             // most: tokens of the reply; 1: only the prompt is measured
    void put(bool only_new_level = false);
    std::string json(const std::string& level) const;         // mu_ is held

    Board& board_;
    Notes& notes_;
    BenchmarkRuns runs_;
    std::mutex put_mu_;
    mutable std::mutex mu_;                                   // the rest
    std::optional<Now> now_;                                  // one is under way
    std::string shown_;                                       // the level that the topic is about
    std::map<std::string, double> loads_;                     // seconds of the last load, by level
    double in_vram_ = 1.0;                                    // share of the weights, as the engine has told it
    std::shared_ptr<Ear> ear_;                                // of the request that runs
    bool cancelled_ = false, over_ = false;
    std::thread thread_;
};

}  // namespace bfuzed
