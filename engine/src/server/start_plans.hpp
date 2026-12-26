#pragma once
// What a start would take, before it is one: the engine program works it out from the head of the model file and from what is free now (`bfuzed-engine --plan`, a fraction of a second, no card is woken up).
// Asked for in the background, one at a time; a newer question takes the place of one that has not been asked yet.
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "chat_format.hpp"

namespace bfuzed {
struct StartPlan {
    bool known = false;                                       // false: the engine did not say
    bool fits = true;
    std::string why;                                          // it does not fit: a finished sentence
    std::string by, of;                                       // the option that asks for too much; empty: the model itself. Of what: "vram", "ram"
    double vram = 0, ram = 0;                                 // bytes that it takes of the cards together, and of the RAM
    double outside = 0;                                       // the share of the weights that lies outside of the cards
    double longest = 0;                                       // the longest context that starts, with everything else as it is
    double vram_least = 0, vram_most = 0, ram_most = 0;       // what --vram and --ram may say
    Json autos;                                               // what Auto comes to: {"max-seq": 131072, "parallel": 8}

    std::string text() const;                                 // "18 % of the model then lies in RAM."
};
StartPlan read_plan(const std::string& json);                 // a line of the engine

class StartPlans {
public:
    explicit StartPlans(std::string program) : program_(std::move(program)) {}
    ~StartPlans();
    StartPlans(const StartPlans&) = delete;
    StartPlans& operator=(const StartPlans&) = delete;

    // `words`: as for a start; `instead_of`: the engine that would have ended by then, 0: none. Waits, some seconds at the most.
    StartPlan ask(const std::vector<std::string>& words, long long instead_of) const;
    void later(std::function<void()> f);                      // `f` asks and does something with the answers, on the thread of this one

private:
    void run();

    const std::string program_;
    std::mutex mu_;
    std::condition_variable wake_;
    std::function<void()> next_;
    bool over_ = false;
    std::thread thread_;
};

}  // namespace bfuzed
