#pragma once
// Whether the engine has something to do. Whoever looks after it (the check of the weights, the watchers of RAM and of the card, the thread that serves the second card) works while requests run and sleeps here
// while none does, without a clock: an engine that nobody uses takes no processor time and leaves its cards alone.
//
// Who runs the requests says so: work() before the first thing that a request needs, rest() when nothing runs any more, on the cards neither. It begins at work, so a program that never says rest() (a test, one reply
// in the terminal) keeps everything awake.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace bfuzed {
class Activity {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kForever = -1;

    bool working() const { return working_.load(std::memory_order_acquire); }
    uint64_t begun() const { return begun_.load(std::memory_order_acquire); }     // how often work has begun: whoever sleeps through a short one sees that there was one

    void work() {
        if (working()) return;
        {
            const std::lock_guard<std::mutex> lock(m_);
            working_ = true;
            ++begun_;
        }
        cv_.notify_all();
    }
    void rest() {
        if (!working()) return;
        {
            const std::lock_guard<std::mutex> lock(m_);
            working_ = false;
        }
        cv_.notify_all();
    }
    void wake() {                                             // everybody who sleeps here looks again: behind a change of what he waits for, such as the word that he shall end
        { const std::lock_guard<std::mutex> lock(m_); }
        cv_.notify_all();
    }

    // Sleeps until `ready()`, which is asked again when work begins or ends and behind wake(), or for so many seconds. What it returned last.
    template <class Ready>
    bool wait(Ready&& ready, double seconds = kForever) {
        std::unique_lock<std::mutex> lock(m_);
        if (seconds < 0) { cv_.wait(lock, ready); return true; }
        return cv_.wait_for(lock, std::chrono::duration<double>(std::min(seconds, 1e6)), ready);
    }

    // Between two looks of somebody who has to look now and then: so many seconds while requests run, `at_rest` while none does (kForever: not at all), but no longer than until they run again. True: `stop()`.
    template <class Stop>
    bool pause(Stop&& stop, double seconds, double at_rest) {
        const bool rests = !working();
        wait([&] { return stop() || (rests && working()); }, rests ? at_rest : seconds);
        return stop();
    }
    // When to look again, at rest, at memory that other programs take: `spare` bytes above the line where something has to be done cannot be gone before that at `speed` bytes a second.
    static double look_again(double spare, double speed) { return std::clamp(spare / speed, 5.0, 60.0); }
    static constexpr double kRamSpeed = 2e9, kCardSpeed = 0.5e9;

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<bool> working_{true};
    std::atomic<uint64_t> begun_{1};
};

}  // namespace bfuzed
