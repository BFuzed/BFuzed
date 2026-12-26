// The SSD tier's reader (cache/file_reader.hpp).
#include "cache/file_reader.hpp"

#include <algorithm>
#include <atomic>
#include <vector>

namespace bfuzed {
bool ModelFileReader::open(const std::string& path, int depth, std::string& err, bool cached) {
    close();
    // preferred mode first (cached: through the file cache; else around it); a file system that refuses it is read the other way, same alignment rules.
    // Opened now, not at the first read, so a missing or refused file is reported at start-up.
    file_ = std::make_unique<DirectFile>();
    std::string why;
    if (!file_->open(path, why, 0, cached, true) && !file_->open(path, why, 0, !cached, true)) {
        err = why;
        file_.reset();
        return false;
    }
    unbuffered_ = file_->bypasses_cache();
    depth_ = std::clamp(depth, 1, 64);
    {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.clear();
        stop_ = false;
    }
    waiting_.store(false);
    file_alive_ = true;
    submitted_ = 0;
    completed_ = 0;
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        failed_ = false;
        err_.clear();
        stats_ = FileReaderStats{};
    }
    open_ = true;
    worker_ = std::thread([this] { run(); });
    return true;
}

void ModelFileReader::close() {
    if (!open_) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        if (file_alive_) file_->wake();   // a worker waiting for a completion returns at once
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    file_.reset();
    open_ = false;
}

void ModelFileReader::submit(const FileRead* reqs, int n) {
    if (n <= 0) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) queue_.push_back(reqs[i]);
        submitted_.fetch_add(static_cast<uint64_t>(n), std::memory_order_release);
        // the worker may be waiting for a completion of the reads in flight: woken, it starts these as soon as the depth allows (under the
        // lock: the worker marks the file gone under it before closing it)
        if (waiting_.load() && file_alive_) file_->wake();
    }
    cv_.notify_one();
}

bool ModelFileReader::failed(std::string* why) const {
    std::lock_guard<std::mutex> lk(err_mu_);
    if (why) *why = err_;
    return failed_;
}

FileReaderStats ModelFileReader::stats() const {
    std::lock_guard<std::mutex> lk(err_mu_);
    return stats_;
}

void ModelFileReader::fail(const std::string& why) {
    std::lock_guard<std::mutex> lk(err_mu_);
    failed_ = true;
    err_ = why;
}

void ModelFileReader::run() {
    struct InFlight {
        FileRead r;
        double t0 = 0;
        bool landed = false;
    };
    std::deque<InFlight> fly;   // started reads in submission order; fly[i] carries the tag `base + i`
    uint64_t base = 0, next_tag = 0;
    double busy_from = 0, progress_at = now_us();
    std::vector<FileRead> start;
    Completion c[64];
    for (;;) {
        start.clear();
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (fly.empty()) cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) break;
            while (fly.size() + start.size() < static_cast<size_t>(depth_) && !queue_.empty()) {
                const FileRead r = queue_.front();
                queue_.pop_front();
                start.push_back(r);
            }
        }
        bool broken = false;
        for (const FileRead& r : start) {
            const double t = now_us();
            if (fly.empty()) busy_from = progress_at = t;
            std::string why;
            if (!file_->submit(r.offset & ~4095ull, r.dst, file_read_span(r.offset, r.bytes), next_tag, why)) {
                fail("model-file reader: a read at " + std::to_string(r.offset) + " could not be started: " + why);
                broken = true;
                break;
            }
            fly.push_back(InFlight{r, t, false});
            ++next_tag;
        }
        if (broken) break;
        if (!start.empty()) {
            std::lock_guard<std::mutex> lk(err_mu_);
            stats_.max_in_flight = std::max(stats_.max_in_flight, static_cast<int>(fly.size()));
        }
        if (fly.empty()) continue;
        // Wait for a completion. The flag is up before the queue is looked at, so a request submitted after the look wakes the wait.
        waiting_.store(true);
        bool start_more;
        {
            std::lock_guard<std::mutex> lk(mu_);
            start_more = stop_ || (!queue_.empty() && fly.size() < static_cast<size_t>(depth_));
        }
        const int got = file_->wait(c, 64, start_more ? 0 : 100);
        waiting_.store(false);
        if (got < 0) {
            fail("model-file reader: a read could not be waited for");
            break;
        }
        const double t = now_us();
        bool landed_any = false;
        for (int k = 0; k < got && !broken; ++k) {
            if (c[k].tag == DirectFile::WAKE_TAG) continue;
            const uint64_t tag = c[k].tag;
            if (tag < base || tag - base >= fly.size() || fly[static_cast<size_t>(tag - base)].landed) {
                fail("model-file reader: an unexpected completion");
                broken = true;
                break;
            }
            InFlight& f = fly[static_cast<size_t>(tag - base)];
            if (!c[k].ok || c[k].bytes < (f.r.offset & 4095) + f.r.bytes) {
                fail("model-file reader: the read at " + std::to_string(f.r.offset) + " returned " + std::to_string(c[k].bytes) + " of " +
                     std::to_string((f.r.offset & 4095) + f.r.bytes) + " bytes, OS error " + std::to_string(c[k].os_error));
                broken = true;
                break;
            }
            f.landed = true;
            landed_any = true;
            std::lock_guard<std::mutex> lk(err_mu_);
            stats_.max_read_us = std::max(stats_.max_read_us, t - f.t0);
        }
        if (broken) break;
        // the landed prefix is published in submission order, right away (a read is never held back by the ones posted after it)
        uint64_t n_done = 0, bytes_done = 0;
        while (!fly.empty() && fly.front().landed) {
            bytes_done += file_read_span(fly.front().r.offset, fly.front().r.bytes);
            fly.pop_front();
            ++base;
            ++n_done;
        }
        if (landed_any) progress_at = t;
        if (n_done > 0) {
            {
                std::lock_guard<std::mutex> lk(err_mu_);
                stats_.reads += n_done;
                stats_.bytes += bytes_done;
                if (fly.empty()) stats_.busy_us += t - busy_from;
            }
            const uint64_t done = completed_.fetch_add(n_done, std::memory_order_release) + n_done;
            if (done_word_) {
                std::atomic_thread_fence(std::memory_order_release);
                *done_word_ = static_cast<uint32_t>(done);
            }
        } else if (!fly.empty() && t - progress_at > 120e6) {
            fail("model-file reader: no read completed for 120 s: " + file_->pending_report());
            break;
        }
    }
    // nothing may land in a caller's buffer once the worker has ended: closing the file drains the reads in flight
    {
        std::lock_guard<std::mutex> lk(mu_);
        file_alive_ = false;
    }
    file_->close();
}

}  // namespace bfuzed
