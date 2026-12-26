#pragma once
// A request on its way through the engine: created by a connection thread, run by the engine thread, answered through its event channel.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

#include "serve/engine_port.hpp"
#include "serve/budget_guard.hpp"
#include "serve/events.hpp"
#include "serve/response_assembler.hpp"
#include "serve/token_guard.hpp"

namespace bfuzed {
// An embeddings request: every input is one token sequence, embedded on its own (prefill only).
struct EmbedWork {
    std::vector<std::vector<int32_t>> inputs;
    EmbedPooling pooling = EmbedPooling::Last;
    std::shared_ptr<RequestBook::Card> card;
};

struct Job {
    GenJob gen;
    std::unique_ptr<EmbedWork> embed;                // set: an embeddings request (no generation, no assembler)
    std::vector<int32_t> stop_ids;                   // owned storage of gen.stop_ids
    std::unique_ptr<ResponseAssembler> assembler;
    std::unique_ptr<TokenGuard> guard;               // the request's constraint: the thinking budget / answer-now guard around its grammar, or the grammar alone
    std::shared_ptr<ThinkControl> think;             // answer-now flag and phase of a request that thinks (the guard reads them)
    std::shared_ptr<EventChannel> events;
    std::atomic<bool> cancel{false};
    bool grammar = false;
    bool numbered = false;                           // the server in front has given it a number, and says itself what becomes of it
    std::chrono::steady_clock::time_point t_submit = std::chrono::steady_clock::now();
    // admission (engine thread only): how often later requests were admitted past it, and since when it waits for memory
    int admit_passed = 0;
    bool memory_blocked = false;
    std::chrono::steady_clock::time_point blocked_since{};
};

// Bounded FIFO of jobs between the connection threads and the engine thread.
class JobQueue {
public:
    explicit JobQueue(size_t max) : max_(max) {}
    void set_max(size_t max) {
        std::lock_guard<std::mutex> lk(m_);
        max_ = max;
    }
    // Queues the jobs of one request together (the choices of `n > 1`), or none of them when they do not all fit.
    bool try_push_all(const std::vector<std::shared_ptr<Job>>& jobs) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (closed_ || q_.size() + jobs.size() > max_) return false;
            for (const auto& j : jobs) q_.push_back(j);
        }
        cv_.notify_one();
        return true;
    }
    bool try_push(std::shared_ptr<Job> j) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (closed_ || q_.size() >= max_) return false;
            q_.push_back(std::move(j));
        }
        cv_.notify_one();
        return true;
    }
    // The engine thread will not look again: from now on nobody can queue a job.
    void close() {
        std::lock_guard<std::mutex> lk(m_);
        closed_ = true;
    }
    std::shared_ptr<Job> front() {
        std::lock_guard<std::mutex> lk(m_);
        return q_.empty() ? nullptr : q_.front();
    }
    void pop_front() {
        std::lock_guard<std::mutex> lk(m_);
        if (!q_.empty()) q_.pop_front();
    }
    // The engine thread is the only one that takes jobs out, so a place it has looked at stays the same job until it removes it (the connection
    // threads only add at the back).
    std::shared_ptr<Job> at(size_t i) {
        std::lock_guard<std::mutex> lk(m_);
        return i < q_.size() ? q_[i] : nullptr;
    }
    void erase_at(size_t i) {
        std::lock_guard<std::mutex> lk(m_);
        if (i < q_.size()) q_.erase(q_.begin() + static_cast<std::ptrdiff_t>(i));
    }
    // A request that was taken and could not be started goes back to the head of the queue (it was counted when it was queued).
    void push_front(std::shared_ptr<Job> j) {
        {
            std::lock_guard<std::mutex> lk(m_);
            q_.push_front(std::move(j));
        }
        cv_.notify_one();
    }
    size_t size() {
        std::lock_guard<std::mutex> lk(m_);
        return q_.size();
    }
    // The engine's thread sleeps here until more than `seen` jobs are queued (what it has seen waits for memory: a new one may fit), somebody wakes it, or so many seconds are over; fewer than 0: there is no clock.
    void wait(double seconds, size_t seen = 0) {
        std::unique_lock<std::mutex> lk(m_);
        const auto something = [&] { return q_.size() > seen || wake_; };
        if (seconds < 0.0) cv_.wait(lk, something);
        else cv_.wait_for(lk, std::chrono::duration<double>(std::min(seconds, 1e6)), something);
        wake_ = false;
    }
    // Whoever has something for the engine's thread besides a request: from any thread. It is not lost when that one is busy.
    void wake() {
        { std::lock_guard<std::mutex> lk(m_); wake_ = true; }
        cv_.notify_all();
    }
private:
    size_t max_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> q_;
    bool wake_ = false, closed_ = false;
};

}  // namespace bfuzed
