// Host reads of expert records into bounce slots, posted ahead of their use (cache/file_stager.hpp).
#include "cache/file_stager.hpp"

#include <thread>
#include <utility>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define BFUZED_STAGER_PAUSE() _mm_pause()
#else
#define BFUZED_STAGER_PAUSE() ((void) 0)
#endif

namespace bfuzed {
bool FileStager::open(const std::string& path, int depth, bool cached, std::vector<uint8_t*> slots, size_t slot_bytes,
                      std::function<bool(int)> reusable, std::string& err) {
    close();
    if (slots.empty() || slot_bytes == 0 || slot_bytes % 4096 != 0) {
        err = "file stager: no slots, or a slot size that is not whole pages";
        return false;
    }
    for (const uint8_t* s : slots)
        if (s == nullptr || (reinterpret_cast<uintptr_t>(s) & 4095) != 0) {
            err = "file stager: a slot does not start on a page";
            return false;
        }
    if (!reader_.open(path, depth, err, cached)) return false;
    slots_ = std::move(slots);
    slot_bytes_ = slot_bytes;
    reusable_ = std::move(reusable);
    use_.assign(slots_.size(), Use::Free);
    slot_seq_.assign(slots_.size(), 0);
    free_.clear();
    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) free_.push_back(s);
    released_.clear();
    dropped_.clear();
    pending_.clear();
    started_.clear();
    next_seq_ = 0;
    st_ = FileStagerStats{};
    return true;
}

void FileStager::close() {
    reader_.close();   // reads in flight are drained: nothing lands in a slot after this
    slots_.clear();
    use_.clear();
    slot_seq_.clear();
    free_.clear();
    released_.clear();
    dropped_.clear();
    pending_.clear();
    started_.clear();
    reusable_ = nullptr;
}

void FileStager::refresh() {
    if (!dropped_.empty()) {
        const uint64_t done = reader_.completed();
        for (size_t i = 0; i < dropped_.size();) {
            const int s = dropped_[i];
            if (done > slot_seq_[static_cast<size_t>(s)]) {   // its read has landed: nothing writes the slot any more
                use_[static_cast<size_t>(s)] = Use::Free;
                free_.push_back(s);
                dropped_[i] = dropped_.back();
                dropped_.pop_back();
            } else {
                ++i;
            }
        }
    }
    while (!released_.empty() && (!reusable_ || reusable_(released_.front()))) {
        const int s = released_.front();
        released_.pop_front();
        use_[static_cast<size_t>(s)] = Use::Free;
        free_.push_back(s);
    }
}

void FileStager::start_into(int slot, const StageRecord& r) {
    use_[static_cast<size_t>(slot)] = Use::Reading;
    slot_seq_[static_cast<size_t>(slot)] = next_seq_++;
    const FileRead fr{r.offset, r.bytes, slots_[static_cast<size_t>(slot)]};
    reader_.submit(&fr, 1);
}

void FileStager::pump() {
    if (pending_.empty()) return;
    refresh();
    while (!pending_.empty() && !free_.empty()) {
        const int s = free_.front();
        free_.pop_front();
        const StageRecord r = pending_.front();
        pending_.pop_front();
        start_into(s, r);
        started_.push_back(Started{r, s, slot_seq_[static_cast<size_t>(s)]});
    }
}

void FileStager::post(const StageRecord* recs, int n) {
    if (!is_open() || recs == nullptr) return;
    for (int i = 0; i < n; ++i) {
        if (file_read_span(recs[i].offset, recs[i].bytes) > slot_bytes_) continue;   // cannot be staged: its take reports it
        pending_.push_back(recs[i]);
        ++st_.posted;
    }
    pump();
}

void FileStager::drop_started(size_t i) {
    const int s = started_[i].slot;
    use_[static_cast<size_t>(s)] = Use::Dropped;
    dropped_.push_back(s);
    ++st_.dropped;
}

bool FileStager::wait_landed(uint64_t seq, double t_begin, double timeout_s, std::string& err) {
    uint64_t seen = reader_.completed();
    double since = t_begin;
    for (unsigned spin = 1; reader_.completed() <= seq; ++spin) {
        std::string why;
        if (reader_.failed(&why)) {
            err = why;
            return false;
        }
        if ((spin & 15) == 0) pump();   // the drive keeps working on the posted reads while this one is waited for
        const uint64_t d = reader_.completed();
        const double now = now_us();
        if (d != seen) {
            seen = d;
            since = now;
        } else if (now - since > timeout_s * 1e6) {
            err = "no read of the model file completed for " + std::to_string(static_cast<int>(timeout_s)) + " s";
            return false;
        }
        if ((spin & 63) == 0) std::this_thread::yield();
        else BFUZED_STAGER_PAUSE();
    }
    return true;
}

const uint8_t* FileStager::take(const StageRecord& rec, int& slot, std::string& err, double timeout_s) {
    slot = -1;
    if (!is_open()) {
        err = "file stager: not open";
        return nullptr;
    }
    if (file_read_span(rec.offset, rec.bytes) > slot_bytes_) {
        err = "file stager: a record of " + std::to_string(rec.bytes) + " bytes does not fit in a slot";
        return nullptr;
    }
    const double t0 = now_us();
    size_t i = 0;
    while (i < started_.size() && !same(started_[i].rec, rec)) ++i;
    if (i == started_.size()) {
        size_t j = 0;
        while (j < pending_.size() && !same(pending_[j], rec)) ++j;
        if (j < pending_.size()) {   // posted but not started yet: everything posted before it was passed over
            for (size_t k = 0; k < started_.size(); ++k) drop_started(k);
            started_.clear();
            st_.dropped += j;
            pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(j));
            // it is the first record of the queue now: it starts as soon as a slot is free
            double since = t0;
            for (unsigned spin = 1; started_.empty(); ++spin) {
                pump();
                if (!started_.empty()) break;
                std::string why;
                if (reader_.failed(&why)) {
                    err = why;
                    return nullptr;
                }
                if (now_us() - since > timeout_s * 1e6) {
                    err = "file stager: no slot came free for " + std::to_string(static_cast<int>(timeout_s)) + " s";
                    return nullptr;
                }
                if ((spin & 63) == 0) std::this_thread::yield();
                else BFUZED_STAGER_PAUSE();
            }
            i = 0;
        }
    }
    if (i < started_.size()) {   // a posted read: the ones posted before it were passed over
        for (size_t k = 0; k < i; ++k) drop_started(k);
        started_.erase(started_.begin(), started_.begin() + static_cast<std::ptrdiff_t>(i));
        const Started s = started_.front();
        started_.pop_front();
        if (!wait_landed(s.seq, t0, timeout_s, err)) {
            use_[static_cast<size_t>(s.slot)] = Use::Dropped;
            dropped_.push_back(s.slot);
            return nullptr;
        }
        use_[static_cast<size_t>(s.slot)] = Use::Taken;
        ++st_.taken_posted;
        st_.wait_us += now_us() - t0;
        slot = s.slot;
        return slots_[static_cast<size_t>(s.slot)] + (rec.offset & 4095);
    }
    // not posted: read now, into a slot of its own
    int s = -1;
    double since = t0;
    bool gave_up_one = false;
    for (unsigned spin = 1; s < 0; ++spin) {
        refresh();
        if (!free_.empty()) {
            s = free_.front();
            free_.pop_front();
            break;
        }
        if (!gave_up_one && dropped_.empty() && !started_.empty()) {
            // every slot is held and none is on its way back: the newest posted read gives its slot up (once its read has landed) and is
            // queued again, first, since it is still wanted
            const Started b = started_.back();
            started_.pop_back();
            use_[static_cast<size_t>(b.slot)] = Use::Dropped;
            dropped_.push_back(b.slot);
            pending_.push_front(b.rec);
            gave_up_one = true;
            continue;
        }
        std::string why;
        if (reader_.failed(&why)) {
            err = why;
            return nullptr;
        }
        if (now_us() - since > timeout_s * 1e6) {
            err = "file stager: no slot came free for " + std::to_string(static_cast<int>(timeout_s)) + " s";
            return nullptr;
        }
        if ((spin & 63) == 0) std::this_thread::yield();
        else BFUZED_STAGER_PAUSE();
    }
    start_into(s, rec);
    if (!wait_landed(slot_seq_[static_cast<size_t>(s)], t0, timeout_s, err)) {
        use_[static_cast<size_t>(s)] = Use::Dropped;
        dropped_.push_back(s);
        return nullptr;
    }
    use_[static_cast<size_t>(s)] = Use::Taken;
    ++st_.taken_direct;
    st_.wait_us += now_us() - t0;
    slot = s;
    return slots_[static_cast<size_t>(s)] + (rec.offset & 4095);
}

void FileStager::release(int slot) {
    if (slot < 0 || slot >= static_cast<int>(use_.size()) || use_[static_cast<size_t>(slot)] != Use::Taken) return;
    use_[static_cast<size_t>(slot)] = Use::Released;
    released_.push_back(slot);
}

void FileStager::clear() {
    for (size_t k = 0; k < started_.size(); ++k) drop_started(k);
    started_.clear();
    st_.dropped += pending_.size();
    pending_.clear();
}

}  // namespace bfuzed
