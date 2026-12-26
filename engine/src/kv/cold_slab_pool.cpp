// The cold-KV slab pool (kv/cold_slab_pool.hpp).
#include "kv/cold_slab_pool.hpp"

#include <algorithm>
#include <chrono>

namespace bfuzed {
namespace {
using Clock = std::chrono::steady_clock;
uint64_t ms_since(Clock::time_point t0) { return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()); }
}  // namespace

void ColdSlabPool::start() {
    std::lock_guard<std::mutex> lk(mu_);
    if (started_) return;
    stop_ = false;
    alloc_err_.clear();
    worker_ = std::thread([this] { worker_main(); });
    started_ = true;
}

void ColdSlabPool::destroy() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) {
            stop_ = true;
            cv_.notify_all();
        }
    }
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lk(mu_);
    started_ = false;
    for (ColdSlab& sl : slabs_) {
        if (sl.h_ptr && source_) source_->give(sl);
    }
    slabs_.clear();
    cur_slab_ = 0;
    target_slabs_ = 0;
    hold_ = 0;
    total_used_ = 0;
    alloc_err_.clear();
}

void ColdSlabPool::reset_usage() {
    bool revive = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (ColdSlab& sl : slabs_) sl.used = 0;
        cur_slab_ = 0;
        total_used_ = 0;
        revive = !alloc_err_.empty();
    }
    if (revive) {   // a slab could not be allocated (the machine had no pinned RAM left) and that ended the worker: the next sequence starts it again,
        if (worker_.joinable()) worker_.join();   // else every later sequence that spills would fail with the same message
        std::lock_guard<std::mutex> lk(mu_);
        alloc_err_.clear();
        started_ = false;
        target_slabs_ = std::min(target_slabs_, slabs_.size());
    }
}

void ColdSlabPool::trim(size_t keep) {
    std::lock_guard<std::mutex> lk(mu_);
    keep = std::max(keep, hold_);
    while (slabs_.size() > keep && slabs_.back().used == 0) {
        if (slabs_.back().h_ptr && source_) source_->give(slabs_.back());
        slabs_.pop_back();
    }
    if (cur_slab_ > slabs_.size()) cur_slab_ = slabs_.size();
    target_slabs_ = std::min(target_slabs_, slabs_.size());
}

void ColdSlabPool::set_hold(size_t slabs) {
    std::lock_guard<std::mutex> lk(mu_);
    hold_ = slabs;
}

bool ColdSlabPool::adopt(ColdSlabPool& src) {
    if (&src == this) return false;
    std::scoped_lock lk(mu_, src.mu_);
    if (src.source_ != source_ || src.slab_bytes_ != slab_bytes_ || total_used_ != 0) return false;
    std::vector<ColdSlab> merged;
    merged.reserve(src.slabs_.size() + slabs_.size());
    merged.insert(merged.end(), src.slabs_.begin(), src.slabs_.end());
    merged.insert(merged.end(), slabs_.begin(), slabs_.end());
    slabs_.swap(merged);
    cur_slab_ = src.cur_slab_;
    total_used_ = src.total_used_;
    target_slabs_ = std::max(target_slabs_, slabs_.size());   // no slab more than there is: the pages ask for the next one as they always do
    // src keeps nothing (a slab its worker is taking right now still arrives there and goes back with it)
    src.slabs_.clear();
    src.cur_slab_ = 0;
    src.total_used_ = 0;
    src.target_slabs_ = 0;
    src.hold_ = 0;
    cv_ready_.notify_all();
    return true;
}

void ColdSlabPool::request_prealloc(size_t want_slabs) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!started_) return;
    if (want_slabs > target_slabs_) {
        target_slabs_ = want_slabs;
        cv_.notify_one();
    }
}

bool ColdSlabPool::alloc_page(size_t page_bytes, uint8_t*& out_dev_ptr, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!started_) {
        lk.unlock();
        start();
        lk.lock();
    }
    for (;;) {
        if (!alloc_err_.empty()) {
            err = alloc_err_;
            return false;
        }
        if (cur_slab_ < slabs_.size()) {
            ColdSlab& sl = slabs_[cur_slab_];
            if (sl.used + page_bytes <= slab_bytes_) {
                out_dev_ptr = sl.d_ptr + sl.used;
                sl.used += page_bytes;
                total_used_ += page_bytes;
                // Trigger background preallocation of slab k+1 once slab k crosses half full.
                if (sl.used >= slab_bytes_ / 2 && target_slabs_ <= cur_slab_ + 1) {
                    target_slabs_ = cur_slab_ + 2;
                    cv_.notify_one();
                }
                return true;
            }
            ++cur_slab_;
            if (target_slabs_ <= cur_slab_ + 1) {
                target_slabs_ = cur_slab_ + 2;
                cv_.notify_one();
            }
            continue;
        }
        if (target_slabs_ <= cur_slab_) {
            target_slabs_ = cur_slab_ + 2;
            cv_.notify_one();
        }
        cv_ready_.wait(lk, [&] { return slabs_.size() > cur_slab_ || !alloc_err_.empty() || stop_; });
        if (stop_) {
            err = "ColdSlabPool: stopped during allocation";
            return false;
        }
    }
}

ColdSlabPool::Mark ColdSlabPool::mark() const {
    std::lock_guard<std::mutex> lk(mu_);
    Mark m;
    m.slab = cur_slab_;
    m.used = cur_slab_ < slabs_.size() ? slabs_[cur_slab_].used : 0;
    m.total = total_used_;
    return m;
}

// The hand-out only moves forward (a slab after the current one has no page in use), so going back to a mark is: the slabs reached since hold
// nothing again, the marked slab its bytes of then.
void ColdSlabPool::rewind(const Mark& m) {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = m.slab + 1; i < slabs_.size() && i <= cur_slab_; ++i) slabs_[i].used = 0;
    if (m.slab < slabs_.size()) slabs_[m.slab].used = m.used;
    cur_slab_ = m.slab;
    total_used_ = m.total;
}

void ColdSlabPool::revive() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (alloc_err_.empty()) return;
    }
    if (worker_.joinable()) worker_.join();   // (it ended with the error)
    std::lock_guard<std::mutex> lk(mu_);
    alloc_err_.clear();
    started_ = false;
    target_slabs_ = std::min(target_slabs_, slabs_.size());
}

// The worker ended with an error (the source had no slab to give): it is started again, with the same target.
void ColdSlabPool::restart_worker(size_t want_slabs) {
    if (worker_.joinable()) worker_.join();
    {
        std::lock_guard<std::mutex> lk(mu_);
        alloc_err_.clear();
        started_ = false;
        target_slabs_ = std::max(target_slabs_, want_slabs);
    }
    start();
    cv_.notify_one();
}

bool ColdSlabPool::reserve(size_t want_slabs, const std::function<void()>& service, const ColdReserveOptions& opt, std::string& err) {
    start();   // (no-op when it runs)
    bool stale = false;   // an earlier request ended the worker with a refusal: this one asks the source afresh
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (want_slabs > target_slabs_) target_slabs_ = want_slabs;
        if (opt.hold) hold_ = want_slabs;
        stale = !alloc_err_.empty() && slabs_.size() < want_slabs;
    }
    if (stale) restart_worker(want_slabs);
    cv_.notify_one();
    const auto t0 = Clock::now();
    for (;;) {
        std::string refusal;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (slabs_.size() >= want_slabs) return true;
            if (stop_) {
                err = "ColdSlabPool: stopped during allocation";
                return false;
            }
            if (!alloc_err_.empty()) refusal = alloc_err_;
            else cv_ready_.wait_for(lk, std::chrono::milliseconds(20));
        }
        if (refusal.empty()) {
            if (service) service();
            continue;
        }
        const uint64_t waited = ms_since(t0);
        if (waited >= opt.wait_ms) {
            err = refusal;
            if (opt.wait_ms > 0) {
                std::lock_guard<std::mutex> lk(mu_);
                err += " (no page-lockable RAM for the cold KV of this request after waiting " + std::to_string(waited / 1000) + " s: " + std::to_string(slabs_.size()) +
                       " of " + std::to_string(want_slabs) + " slabs of " + std::to_string(slab_bytes_ >> 20) + " MiB are locked)";
            }
            if (opt.hold) set_hold(0);   // the request is refused: nothing is kept for it
            return false;
        }
        // The machine has no page-lockable RAM now: the engine gives some back at its quiescent points (the caller's `service`) and other programs may free
        // theirs. Pause (serving the engine meanwhile), then ask the source again.
        for (uint64_t paused = 0; paused < kRetryGapMs; paused += 20) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (service) service();
        }
        restart_worker(want_slabs);
    }
}

int ColdSlabPool::slab_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int>(slabs_.size());
}

size_t ColdSlabPool::used_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_used_;
}

void ColdSlabPool::worker_main() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || slabs_.size() < target_slabs_; });
            if (stop_) return;
        }
        // Allocate outside the lock so the main thread can keep serving from the current slab concurrently.
        ColdSlab slab;
        std::string err;
        const bool ok = source_ && source_->take(slab_bytes_, slab, err, [this] {
            std::lock_guard<std::mutex> lk(mu_);
            return stop_;
        });
        std::lock_guard<std::mutex> lk(mu_);
        if (!ok) {
            alloc_err_ = source_ ? err : std::string("ColdSlabPool: no slab source");
            cv_ready_.notify_all();
            return;
        }
        if (stop_) {
            source_->give(slab);
            return;
        }
        slabs_.push_back(slab);
        cv_ready_.notify_all();
    }
}

}  // namespace bfuzed
