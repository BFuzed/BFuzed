#pragma once
// The SSD expert tier's reader: a worker thread that takes read requests (an expert blob of the model file into a page-aligned
// destination, normally a page-locked RAM slot), keeps up to `depth` of them in flight as unbuffered overlapped reads, and publishes how
// many requests are done as soon as a read lands. The GPU side waits on that count (a word in mapped host memory) with a bounded wait;
// this class knows nothing about the GPU.
//
// The worker streams: a request starts as soon as fewer than `depth` reads are in flight, whenever it was submitted, and the completed
// count moves with every read that lands (in submission order), so a reader of the count never waits for reads that were posted after
// the ones it needs.
//
// Thread safety: `submit` may be called from any thread; every other member is for the owning thread, except the counters.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "cache/direct_file.hpp"

namespace bfuzed {
struct FileRead {
    uint64_t offset = 0;      // of the record's first byte in the file (4 KiB aligned for the model file)
    uint32_t bytes = 0;       // record length
    uint8_t* dst = nullptr;   // page-aligned, file_read_span(offset, bytes) bytes of room
};

// The pages that hold `bytes` bytes at `offset`: what a read of the record transfers, so the room its destination needs. The record's
// first byte lands `offset % 4096` bytes into the destination.
inline uint32_t file_read_span(uint64_t offset, uint32_t bytes) {
    return static_cast<uint32_t>(((offset & 4095) + bytes + 4095) / 4096 * 4096);
}

struct FileReaderStats {
    uint64_t reads = 0, bytes = 0;
    double busy_us = 0;       // wall time with at least one read in flight
    double max_read_us = 0;   // the slowest read, from its start to its landing
    int max_in_flight = 0;    // the most reads that were in flight at once
};

class ModelFileReader {
public:
    ModelFileReader() = default;
    ~ModelFileReader() { close(); }
    ModelFileReader(const ModelFileReader&) = delete;
    ModelFileReader& operator=(const ModelFileReader&) = delete;

    // `depth`: reads in flight (the NVMe drive saturates at 4; 8 is the default). `cached`: read through the OS file cache (recently read
    // experts then stay in the system's standby memory and repeat reads come from RAM) instead of around it. A file system that refuses
    // the preferred mode is read the other way.
    bool open(const std::string& path, int depth, std::string& err, bool cached = false);
    void close();   // stops the worker; requests still queued are dropped, reads in flight are drained
    bool is_open() const { return open_; }

    void submit(const FileRead* reqs, int n);

    // Requests handed in and requests finished (in submission order; a finished request has landed in its destination).
    uint64_t submitted() const { return submitted_.load(std::memory_order_acquire); }
    uint64_t completed() const { return completed_.load(std::memory_order_acquire); }

    // When set, the worker stores the low 32 bits of the running completed count here every time it moves, with release ordering
    // (this is the word the device waits on). Set before the first submit.
    void set_done_word(volatile uint32_t* word) { done_word_ = word; }

    // A failed read stops the worker for good: every later request stays pending. `why` receives the message.
    bool failed(std::string* why = nullptr) const;

    FileReaderStats stats() const;
    bool unbuffered() const { return unbuffered_; }

private:
    void run();
    void fail(const std::string& why);

    bool open_ = false;
    bool unbuffered_ = false;
    int depth_ = 8;
    std::unique_ptr<DirectFile> file_;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<FileRead> queue_;
    bool stop_ = false;
    bool file_alive_ = false;            // (guarded by mu_) the worker has not closed the file yet: a wake may still be posted to it
    std::atomic<bool> waiting_{false};   // the worker waits for a completion (a new request wakes it so it can start)
    std::atomic<uint64_t> submitted_{0}, completed_{0};
    volatile uint32_t* done_word_ = nullptr;
    mutable std::mutex err_mu_;
    std::string err_;
    bool failed_ = false;
    FileReaderStats stats_;
};

}  // namespace bfuzed
