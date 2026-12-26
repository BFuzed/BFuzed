#pragma once
// What an engine tells the server in front of it, by itself and only when there is something to tell. Each report is a JSON object on a line of its own (runlog::report):
//
//   {"listens": 50123, "loaded": {...}, "memory": {...}}     the model is loaded, requests can come
//   {"begun": {...}}, {"ended": {...}}                       every request that comes with a number gets one of the second kind, whatever becomes of it
//   {"work": {...}}                                          while somebody looks: twice a second as long as requests run, at once when one of them does something else, and once when the last one has ended
//   {"pulse": [...]}                                         the seconds of work, each of them once: those that are over when somebody begins to look, the next ones as they pass, what nobody saw before the end
//   {"memory": {...}}, {"health": {...}}                     while somebody looks and they have changed; what the check of the weights has found is always told
//   {"ends": true}                                           it has begun to end
//
// While nothing happens nothing is said, and the thread that says it sleeps.
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "platform/computer.hpp"
#include "serve/api.hpp"
#include "serve/metrics.hpp"
#include "serve/request_book.hpp"

namespace bfuzed {
class Reporter {
public:
    using Say = std::function<void(const std::string& json)>;
    // `options`: as they are now. All of it outlives the reporter; no request may have come yet.
    Reporter(RequestBook& book, Metrics& metrics, std::function<ServerOptions()> options, Say say = {});
    ~Reporter();                                              // tells what has not been told yet
    Reporter(const Reporter&) = delete;
    Reporter& operator=(const Reporter&) = delete;

    void listens(int port);                                   // the port's first picture stands in the metrics
    void look(bool on);                                       // somebody wants the figures that change all the time, or nobody does any more
    void ends();                                              // it has begun to end

private:
    using Clock = std::chrono::steady_clock;
    void run();
    void wake();
    void tell(bool look, bool begins);                        // on the thread of the reporter
    void tell_news();
    void tell_work(Clock::time_point now);
    void tell_seconds();
    void tell_memory(bool exact);
    void tell_health(bool look);
    std::string loaded_json() const;
    std::string memory_json();

    RequestBook& book_;
    Metrics& metrics_;
    const std::function<ServerOptions()> options_;
    const Say say_;

    std::mutex m_;
    std::condition_variable wake_;
    bool news_ = false, look_ = false, begins_ = false, stop_ = false;

    // ---- only the thread of the reporter ----
    bool live_ = false;                                       // it looks again by itself: requests run, or their last second is not over yet
    Clock::time_point next_{}, told_{}, over_{};              // when it does; the last picture of the work; when that second is
    uint64_t moves_ = 0;                                      // of the book, in that picture
    bool busy_ = false;                                       // in that picture there were requests
    struct Sample { Clock::time_point at; RequestBook::Sums sums; };
    std::deque<Sample> samples_;                              // of the last two seconds
    struct Written { Clock::time_point at; int output; };
    std::map<uint64_t, std::deque<Written>> written_;         // the same for each request that writes
    double output_ = 0.0, prefill_ = 0.0;                     // tokens a second, as told last; 0: not known
    uint64_t seconds_told_ = 0;
    std::mutex memory_m_;                                     // (listens() tells of the memory on its own thread)
    std::vector<double> memory_told_;
    HealthRow health_told_;
    Clock::time_point detailed_{};
    std::unique_ptr<Computer> computer_;                      // the driver's own figures; opened when the first request runs before somebody's eyes

    std::thread thread_;
};

}  // namespace bfuzed
