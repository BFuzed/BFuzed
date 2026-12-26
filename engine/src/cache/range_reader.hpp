#pragma once
// Reads of any byte range of a file around the OS file cache: the pages that hold the range are read unbuffered into page-aligned memory
// and the asked bytes are copied out, so no page of the file stays in the system's standby list (where it would also make NTFS complete
// the unbuffered reads of the SSD tier one at a time).
//
// Reads at rising offsets (a load that walks the file) are served from a window of large chunks read ahead and kept in flight, so the
// drive works while the caller uses the bytes, as the cache's own read-ahead does for a sequential handle. A small read elsewhere costs only
// its own pages; read_many() reads many small scattered ranges together. A file system that refuses unbuffered reads is read through the
// cache instead (same bytes).
//
// One thread uses a reader at a time.
#include "cache/direct_file.hpp"
#include "cache/record_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed {
class RangeReader {
public:
    struct Piece {
        uint64_t offset = 0;
        void* dst = nullptr;
        uint32_t len = 0;
    };
    struct Stats {
        uint64_t streamed_bytes = 0;   // bytes the read-ahead window read from the file
        uint64_t single_reads = 0;     // reads of a range's own pages (outside the window)
        uint64_t resets = 0;           // times the window started again elsewhere (a read before it, or far after it)
    };

    // `chunk_bytes` x `chunks`: the read-ahead window (16 x 4 MiB by default). A walk starts with one chunk in flight and doubles the
    // read-ahead with every chunk it uses up, so a short walk reads little beyond what it asks for.
    explicit RangeReader(uint32_t chunk_bytes = 4u << 20, int chunks = 16);
    ~RangeReader();
    RangeReader(const RangeReader&) = delete;
    RangeReader& operator=(const RangeReader&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();   // drains the reads in flight
    bool is_open() const { return file_ != nullptr; }
    bool unbuffered() const { return unbuffered_; }
    uint64_t size() const { return size_; }

    // `len` bytes at `offset` into `dst` (any alignment); false + err on a failed or short read.
    bool read(uint64_t offset, void* dst, size_t len, std::string& err);
    // Several small ranges at scattered offsets: their pages are read together, many in flight.
    bool read_many(const Piece* pieces, size_t n, std::string& err);

    Stats stats() const { return st_; }

private:
    struct Chunk {
        uint64_t at = 0;     // file offset of the chunk's first byte (a multiple of the chunk size)
        uint32_t got = 0;    // bytes that landed (short only at the end of the file)
        int buf = -1;        // window buffer
        bool landed = false;
    };
    bool read_single(uint64_t offset, void* dst, size_t len, std::string& err);
    bool stream(uint64_t offset, void* dst, size_t len, std::string& err);
    bool reset(uint64_t at, std::string& err);         // drains the window and starts it at `at`
    bool fill(std::string& err);                       // issues chunks until the window is full or the file ends
    bool wait_chunk(size_t i, std::string& err);       // chunk i of the window has landed
    bool drain(std::string& err);

    uint32_t chunk_bytes_;
    int n_chunks_;
    std::string path_;
    std::unique_ptr<DirectFile> file_;     // the window's reads
    std::unique_ptr<RecordReader> single_; // reads outside the window
    bool unbuffered_ = false;
    uint64_t size_ = 0;
    uint8_t* window_ = nullptr;            // n_chunks_ x chunk_bytes_, page-aligned (allocated at the first streamed read)
    std::vector<int> free_bufs_;
    std::deque<Chunk> chunks_;             // contiguous, in file order
    uint64_t next_at_ = 0;                 // where the next chunk starts
    int ahead_ = 1;                        // chunks the window keeps issued now (grows with the walk, up to n_chunks_)
    uint64_t last_end_ = ~0ull;            // the end of the previous read (a read that starts right after it is part of a walk)
    uint64_t gen_ = 0;                     // tags of the window's reads: (generation << 8) | buffer, so a drained window's late completion is not taken for a new one
    uint8_t* scratch_ = nullptr;           // pages of the single reads
    size_t scratch_bytes_ = 0;
    Stats st_;
};

}  // namespace bfuzed
