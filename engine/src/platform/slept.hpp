#pragma once
// Whether the computer has slept (or was hibernated). The system tells when it wakes; and of two of its clocks one goes on meanwhile and the other stands still, so that nobody who asks later misses it. No thread runs
// for it and nothing is asked again and again.
#include <functional>
#include <memory>

namespace bfuzed {
double slept_so_far();                                        // seconds, since the computer was started

class SleepWatch {
public:
    // `woke`: the computer has woken up; on a thread of the system or of this class.
    explicit SleepWatch(std::function<void()> woke = {});
    ~SleepWatch();
    SleepWatch(const SleepWatch&) = delete;
    SleepWatch& operator=(const SleepWatch&) = delete;

    double since_last();                                      // seconds that it has slept since the last call, or since this began; 0: it was awake. One thread at a time

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed
