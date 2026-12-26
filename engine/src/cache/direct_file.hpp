#pragma once
// Unbuffered asynchronous reads of a file: the SSD expert tier reads expert records straight into page-aligned memory, around the OS file cache.
//
// A DirectFile is one open file plus a queue of reads. submit() only queues; issuing threads start the reads so many are in flight at once;
// wait() collects completions.
// Contract of every read: file offset, length and buffer address are multiples of alignment() (4096), the length is not zero and fits in 32 bits.
// A read at or past the end of the file is legal: it completes with ok = true and fewer bytes than asked (none when the offset is at or beyond the end).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed {
double now_us();   // monotonic time in microseconds

struct Completion {
    uint64_t tag = 0;        // as given to submit()
    uint32_t bytes = 0;      // transferred; short only at the end of the file
    bool ok = false;
    uint16_t os_error = 0;   // Win32 error / errno of a failed read (clamped to 65535); 0 when none
};

// The files of this process that every DirectFile reads through the OS file cache, whatever its caller asked (none: around it). Windows: NTFS drops the
// cached pages of a file when it is opened around the cache with no cached handle open, so the model file of a start that keeps every expert on
// the card is opened through the cache from the first read on, and the next start of it reads from RAM. Any other plan sets none before its first
// read around the cache (the pages are then dropped, and the SSD tier's unbuffered reads are never completed one at a time).
void set_cached_reads(const std::vector<std::string>& paths);
void set_cached_reads(const std::string& path);   // one, or "": none
bool cached_reads_for(const std::string& path);

class DirectFile {
public:
    DirectFile();
    ~DirectFile();   // closes
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    // `workers` 0 = default, else 1..256 (private issuing threads). `mapped_elsewhere`: the file is also mapped / cached elsewhere, so it is read
    // through the file cache (the alignment contract stays). `shared_issuers`: the reads are started by a process-wide pool instead of private threads.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false, bool shared_issuers = false);
    // Idempotent. After it returns no read lands in a caller's buffer any more.
    void close();
    bool is_open() const;
    bool bypasses_cache() const;   // open and read without the file cache
    uint64_t size() const;         // of the file; 0 when closed

    static constexpr uint32_t alignment() { return 4096; }

    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);
    // Up to `max` completions into `out`. timeout_ms < 0 waits without bound, 0 polls. Returns at the first completion (never waits to fill `max`).
    int wait(Completion* out, int max, int timeout_ms);
    std::string pending_report() const;   // one line of counters for a "nothing completed" message

    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();   // a thread blocked in wait() returns with a completion tagged WAKE_TAG

    static void* alloc_aligned(size_t bytes);   // page-aligned memory the file cache has never held; null on failure
    static void free_aligned(void* p);

    struct Impl;   // implementation record (direct_file.cpp)

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed
