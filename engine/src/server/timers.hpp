#pragma once
// Clocks and what happens later.
//
// A rule is a time that the user knows: "unload after an hour", "after each request" (10 s), "look for updates every day". Rules count the time in which the computer slept, too: what was due meanwhile happens
// when it wakes up. Technical waits (a socket, a retry of a file) have nothing to do with this.
#include <cstdint>
#include <functional>
#include <memory>

namespace bfuzed {
double wall_now();                                            // seconds since 1970, by the clock on the wall
double rule_now();                                            // seconds that only grow, whatever is done to that clock; the time asleep is in them
// How long a rule lasts: its argument.
double rule_time(double seconds);

// One thread, asleep until the next one is due, and for good while there is none.
class Timers {
public:
    using Id = uint64_t;                                      // 0: none

    Timers();
    ~Timers();                                                // stop()
    Timers(const Timers&) = delete;
    Timers& operator=(const Timers&) = delete;

    // `f` is called once, so many seconds from now, on the thread of the timers and without a lock: it has to be quick.
    Id after(double seconds, std::function<void()> f);
    // `id` is 0 afterwards. It does not wait: `f` may be running at this moment, so whoever minds looks at his own state in it.
    void cancel(Id& id);
    void stop();                                              // nothing happens any more when it returns

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed
