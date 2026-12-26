#pragma once
// Counters and the last picture of the port, shared by the engine thread (writer) and the connection threads (readers).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>

#include "serve/engine_port.hpp"

namespace bfuzed {
class Metrics {
public:
    std::atomic<uint64_t> cancelled{0}, prompt_tokens{0}, cached_tokens{0}, generated_tokens{0}, grammar_requests{0}, failed{0};
    std::atomic<int> queue_depth{0};
    std::atomic<int> queue_blocked{0};                       // AdmitBlock of the request at the head of the queue (0: none)
    std::atomic<uint64_t> admit_overtakes{0}, admit_requeued{0};   // requests admitted past a waiting one; requests sent back to the queue for lack of memory

    void count_request(const std::string& route, int code) {
        std::lock_guard<std::mutex> lk(m_);
        ++requests_[route + "|" + std::to_string(code)];
    }
    std::map<std::string, uint64_t> requests() {
        std::lock_guard<std::mutex> lk(m_);
        return requests_;
    }

    // ---- how the port is. The engine thread publishes it between its steps, and once when it comes to rest ----
    void set_port(const PortInfo& p) {
        {
            std::lock_guard<std::mutex> lk(m_);
            port_ = p;
            ++published_;
        }
        news_.notify_all();
    }
    PortInfo port() {
        std::lock_guard<std::mutex> lk(m_);
        return port_;
    }
    void rests(bool yes) {                                   // the engine thread goes to sleep, or is awake again
        std::lock_guard<std::mutex> lk(m_);
        rests_ = yes;
    }
    // While the engine thread sleeps nobody publishes, although things go on (conversations that reach the drive): whoever asks how it is then has it woken. Returns when the new picture is there. While requests run
    // the last one is young enough.
    template <class Wake>
    void refresh(Wake&& wake) {
        std::unique_lock<std::mutex> lk(m_);
        if (!rests_) return;
        const uint64_t before = published_;
        lk.unlock();
        wake();
        lk.lock();
        news_.wait_for(lk, std::chrono::milliseconds(200), [&] { return published_ != before; });
    }

    // ---- figures that cost something to make: while requests run the engine thread makes them when somebody has asked since the last time, at rest always ----
    void want_details() { wanted_ = true; }
    bool details_wanted() { return wanted_.exchange(false); }
    std::function<void()> on_details;                        // called on the engine thread when there are new ones: quick. Set before the loop runs
    void set_details(MemoryRow m, const HealthRow& h) {
        {
            std::lock_guard<std::mutex> lk(m_);
            memory_ = std::move(m);
            health_ = h;
        }
        if (on_details) on_details();
    }
    void details(MemoryRow& m, HealthRow& h) {
        std::lock_guard<std::mutex> lk(m_);
        m = memory_;
        h = health_;
    }

    // ---- conversations that wait for their next message give their slots back, so that they can be forgotten with those in the prompt cache ----
    // The engine thread does it as soon as nothing runs. False: something ran for so many seconds, and its conversation stays.
    template <class Wake>
    bool let_go(double patience, Wake&& wake) {
        std::unique_lock<std::mutex> lk(m_);
        let_go_ = LetGo::Asked;
        lk.unlock();
        wake();
        lk.lock();
        news_.wait_for(lk, std::chrono::duration<double>(patience), [&] { return let_go_ != LetGo::Asked; });
        if (let_go_ == LetGo::Asked) {
            let_go_ = LetGo::No;
            return false;
        }
        news_.wait(lk, [&] { return let_go_ == LetGo::No; });
        return true;
    }
    bool takes_let_go() {                                    // the engine thread: was it asked to? Then it does it now, and says when it is done
        std::lock_guard<std::mutex> lk(m_);
        if (let_go_ != LetGo::Asked) return false;
        let_go_ = LetGo::Doing;
        return true;
    }
    void let_go_done() {
        {
            std::lock_guard<std::mutex> lk(m_);
            let_go_ = LetGo::No;
        }
        news_.notify_all();
    }

private:
    enum class LetGo { No, Asked, Doing };

    std::mutex m_;
    std::condition_variable news_;
    std::map<std::string, uint64_t> requests_;
    PortInfo port_;
    uint64_t published_ = 0;
    bool rests_ = false;
    std::atomic<bool> wanted_{true};
    MemoryRow memory_;
    HealthRow health_;
    LetGo let_go_ = LetGo::No;
};

}  // namespace bfuzed
