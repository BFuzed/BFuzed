#pragma once
// What is in this computer, for whoever looks at its hardware: the topic "hardware", made only while somebody wants it, with what changed since the program ran last. And a test of the ways between its parts on
// request: PCI Express to each GPU, RAM, the disks that the models lie on. The engine program does it (`bfuzed-engine --check-computer`), in some seconds; what it found is kept.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "server/board.hpp"
#include "server/cards_module.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class HardwareModule : public Module {
public:
    // `file`: UserData/hardware.json; `patience`: seconds after which a test is given up: a drive that does not answer any more.
    HardwareModule(Board& board, Notes& notes, Timers& timers, std::string engine_program, std::string file, double patience = 90.0);
    ~HardwareModule() override { stop(); }

    // ---- what others know. Set while the server is put together ----
    std::function<std::optional<Cards>()> cards;              // all there are, by the engine program's word; empty: it has not told yet
    std::function<bool(const std::string& bus)> in_use;       // the engine that runs works on this card
    std::function<std::string()> gpus;                        // the setting, when it is not Auto: "0,1"
    struct Place { std::string path, use, holds; };           // a folder or a file; "models", "ple" or "prompt_cache"; and what it is to the user: "Models folder", "PLE", "Prompt cache"
    std::function<std::vector<Place>()> places;
    struct Best { std::string family, name, level; };         // "qwen4-35b", "Qwen 4 35B", "BFuzed6.59"
    std::function<std::vector<Best>()> recommended;
    std::function<std::vector<std::string>()> words;          // for the test: --models-dir <folder> --ple <file> --prompt-cache-dir <folder>
    std::function<int()> requests;                            // that run or wait; -1: a model is being loaded
    std::function<void(const std::string& path, double bytes_per_second)> drive_measured;                               // how fast the drive of `path` is read

    // ---- what others tell ----
    void touched();                                           // cards, folders, the engine: something of the topic may be different now
    double drive_speed(const std::string& path) const;        // bytes a second at which the last test has read the drive of this path; 0: it was not tested

    std::vector<Route> routes() override;                     // POST /v1/hardware/test, /v1/hardware/test/cancel
    void start() override;
    void stop() override;

private:
    struct Shared;                                            // what a thread that waits for a drive may still touch
    void look();                                              // at the drives, on a thread of its own: one that sleeps or is far away takes its time; the lock is held
    void put();                                               // the topic; the lock is held
    void compare();                                           // with what was there when the program ran last; the lock is held
    void test(Asked& a);
    void heard(const std::string& line);                      // a word of the test
    void ended(uint64_t number, bool in_time);
    void save();                                              // the lock is held

    Board& board_;
    Notes& notes_;
    Timers& timers_;
    const std::string program_, file_;
    const double patience_;
    std::shared_ptr<Shared> s_;
};

}  // namespace bfuzed
