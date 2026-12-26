#pragma once
// The writer of a reply: the loop that makes the tokens only appends text and never waits for the terminal; one thread writes it, at the end of a line or
// every 25 ms. Text for stdout and stderr keeps its order.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace bfuzed::outw {
class Writer {
public:
    static Writer& get() { static Writer w; return w; }
    void write(std::FILE* to, const std::string& s) {
        if (s.empty()) return;
        const bool line_end = s.find('\n') != std::string::npos;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (!started_) start_locked();
            if (parts_.empty() || parts_.back().first != to) parts_.emplace_back(to, s);
            else parts_.back().second += s;
            appended_ += s.size();
            if (line_end) has_line_ = true;
        }
        if (line_end) cv_.notify_one();
    }
    // Returns when everything appended so far is written.
    void drain() {
        std::unique_lock<std::mutex> lk(m_);
        if (!started_) return;
        force_ = true;
        cv_.notify_one();
        done_cv_.wait(lk, [&] { return written_ >= appended_; });
    }
    void shutdown() {
        drain();
        {
            std::lock_guard<std::mutex> lk(m_);
            if (!started_ || stop_) return;
            stop_ = true;
        }
        cv_.notify_one();
        if (th_.joinable()) th_.join();
    }
    ~Writer() { shutdown(); }
private:
    void start_locked() { started_ = true; th_ = std::thread([this] { run(); }); }
    void run() {
        std::vector<std::pair<std::FILE*, std::string>> now;
        std::unique_lock<std::mutex> lk(m_);
        while (true) {
            cv_.wait_for(lk, std::chrono::milliseconds(25), [&] { return stop_ || force_ || has_line_; });
            now.swap(parts_);
            force_ = false;
            has_line_ = false;
            if (now.empty()) { if (stop_) break; continue; }
            lk.unlock();
            size_t n = 0;
            for (const auto& [to, text] : now) {
                std::fwrite(text.data(), 1, text.size(), to);
                std::fflush(to);
                n += text.size();
            }
            now.clear();
            lk.lock();
            written_ += n;
            done_cv_.notify_all();
        }
    }
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    std::vector<std::pair<std::FILE*, std::string>> parts_;
    std::thread th_;
    size_t appended_ = 0, written_ = 0;
    bool started_ = false, stop_ = false, force_ = false, has_line_ = false;
};

inline void write(const std::string& s) { Writer::get().write(stdout, s); }
inline void write_err(const std::string& s) { Writer::get().write(stderr, s); }
inline void drain() { Writer::get().drain(); }

// Drains when the scope ends, on every way out of it.
struct DrainGuard { ~DrainGuard() { Writer::get().shutdown(); } };

}  // namespace bfuzed::outw
