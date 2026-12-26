#pragma once
// The pieces of a large file, one after the other, around the cache of the system: while one is worked on the next ones come from the drive.
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include "platform/file_facts.hpp"

namespace bfuzed {
class ReadAhead {
public:
    static constexpr size_t kPiece = files::RawFile::kPiece;
    struct Piece {
        uint8_t* data = nullptr;                              // on a page of its own, with room up to a multiple of 4,096
        uint64_t at = 0;
        size_t bytes = 0;
        bool unreadable = false;                              // the drive does not give it: `data` is zeros
        std::string words;                                    // of the system
    };

    // `f` stays open and belongs to nobody else until this is gone. `from` is a multiple of kPiece.
    ReadAhead(files::RawFile& f, uint64_t from, uint64_t bytes) : f_(f), from_(from), bytes_(bytes) {
        for (Slot& s : slot_) s.p.data = files::RawFile::memory(kPiece);
        ok_ = std::all_of(std::begin(slot_), std::end(slot_), [](const Slot& s) { return s.p.data != nullptr; });
        if (ok_) reader_ = std::thread([this] { run(); });
    }
    ~ReadAhead() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            over_ = true;
        }
        cv_.notify_all();
        if (reader_.joinable()) reader_.join();
        for (Slot& s : slot_) files::RawFile::give_back(s.p.data);
    }
    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

    bool ok() const { return ok_; }                           // false: no memory
    const Piece& next() {                                     // waits for it. As many calls as there are pieces, each followed by done()
        std::unique_lock<std::mutex> lock(mu_);
        Slot& s = slot_[taken_ % kSlots];
        cv_.wait(lock, [&] { return s.full; });
        return s.p;
    }
    void done() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            slot_[taken_++ % kSlots].full = false;
        }
        cv_.notify_all();
    }

private:
    static constexpr size_t kSlots = 3;
    struct Slot { Piece p; bool full = false; };

    void run() {
        size_t n = 0;
        for (uint64_t at = from_; at < bytes_; at += kPiece, ++n) {
            Slot& s = slot_[n % kSlots];
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return over_ || !s.full; });
                if (over_) return;
            }
            Piece& p = s.p;
            p.at = at;
            p.bytes = static_cast<size_t>(std::min<uint64_t>(kPiece, bytes_ - at));
            size_t got = 0;
            p.unreadable = !f_.read(at, p.data, p.bytes, got) || got != p.bytes;
            if (p.unreadable) p.words = files::last_words(), std::memset(p.data, 0, p.bytes);
            {
                const std::lock_guard<std::mutex> lock(mu_);
                s.full = true;
            }
            cv_.notify_all();
        }
    }

    files::RawFile& f_;
    const uint64_t from_, bytes_;
    Slot slot_[kSlots];
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread reader_;
    size_t taken_ = 0;
    bool over_ = false, ok_ = false;
};

}  // namespace bfuzed
