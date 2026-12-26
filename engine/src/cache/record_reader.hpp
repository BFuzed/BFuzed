// Record reads straight into page-aligned memory (around the OS file cache, or through it: see RecordReader's `cached`).
//
//
// A record is the bytes of one unit (an expert) at some offset of a file.  Its place in memory is a whole number of
// pages starting on a page, and the record's first byte sits `offset % 4096` bytes into it: so the read is the file's own
// aligned span (the pages that hold the record), issued as one unbuffered read with no copy through a staging buffer.
// A family that uses this places each record at `inner = offset % 4096` and sizes the place `span(offset, bytes)`.
//
// One reader serves one thread at a time.  Reads of one call go out together (up to `depth` in flight); the call
// returns when every one has landed and the bytes are all there.  On any failure nothing is left in flight.
#pragma once

#include "cache/direct_file.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed {
class RecordReader {
public:
    struct Job {
        int file = 0;               ///< index into the paths given to the constructor
        uint64_t offset = 0;        ///< of the record's first byte in the file
        uint32_t bytes = 0;         ///< of the record
        uint8_t* dst = nullptr;     ///< page-aligned, span(offset, bytes) bytes of room
    };
    struct Stats {
        uint64_t reads = 0, bytes = 0;   ///< jobs and span bytes read
        double us = 0;                   ///< wall time inside read()
    };

    // `cached`: the files are read through the OS file cache (same alignment rules, the pages stay in the system's standby list, which Windows reclaims
    // at once under memory pressure); false: around it. A file system that refuses the preferred mode is read the other way.
    explicit RecordReader(std::vector<std::string> paths, int depth = 12, bool cached = false);
    ~RecordReader();
    RecordReader(const RecordReader&) = delete;
    RecordReader& operator=(const RecordReader&) = delete;

    /// The pages that hold `bytes` bytes at `offset`: the size of a record's place.
    static uint32_t span(uint64_t offset, uint32_t bytes) {
        return (uint32_t) (((offset & 4095) + bytes + 4095) / 4096 * 4096);
    }
    /// Reads every job; `stop` (optional) turns true: gives up, nothing in flight, false with err "stopped".
    bool read(const Job* jobs, size_t n, const std::atomic<bool>* stop, std::string& err);
    /// Whether file `i` is read around the file cache (false: through it, because the file system refused).
    bool unbuffered(int i) const;
    Stats stats() const { return stats_; }

private:
    bool ensure(int file, std::string& err);

    std::vector<std::string> paths_;
    std::vector<std::unique_ptr<DirectFile>> files_;
    int depth_;
    bool cached_ = false;
    Stats stats_;
};

}  // namespace bfuzed
