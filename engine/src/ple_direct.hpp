// Direct (unbuffered, overlapped) reader for the PLE row table.
//
// Rows are 256-byte BF16 vectors in a 4 KiB aligned table. A request names a list of rows and a destination FP32
// buffer; the reader fetches the rows' sectors with FILE_FLAG_NO_BUFFERING reads (many in flight on one completion
// port), converts BF16 -> FP32 straight from the read buffer into the destination, and marks the ticket ready.
// issue() returns immediately; finish() blocks until the ticket is ready. A ticket may also carry a host-visible flag
// that the I/O thread stores (release) the moment the last row is in place, so the caller need not wait at all.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace bfuzed {
struct DirectPleStats {
    uint64_t requests = 0;    // rows asked for
    uint64_t cache_hits = 0;  // rows served from the RAM cache
    uint64_t reads = 0;       // sector reads sent to the drive
    uint64_t bytes = 0;       // bytes those reads returned
    uint64_t dedup_rows = 0;  // rows that shared a read with another row of the same request
    double wait_us = 0;       // time callers spent blocked in finish()
    double read_us_sum = 0;   // sum of per-read submit -> completion times
    // Where the time of a request goes, summed over the requests that needed >= 1 read (n_read_tickets of them); microseconds
    uint64_t n_read_tickets = 0, n_zero_tickets = 0;   // requests with reads / requests served from the cache alone
    double t_issue_call = 0;  // inside issue(): cache lookups, sort, job build, queue push
    double t_wake = 0;        // pushed -> first read taken by an issuer thread
    double t_spread = 0;      // first -> last read taken by an issuer (serial submission)
    double t_device = 0;      // last read taken -> its completion dequeued by the reaper (SSD + OS + wake)
    double t_post = 0;        // dequeued -> ticket ready, flag stored (widen, cache put, lock)
};

class DirectPle {
public:
    DirectPle();
    ~DirectPle();
    DirectPle(const DirectPle&) = delete;
    DirectPle& operator=(const DirectPle&) = delete;

    // table_offset must be 4 KiB aligned. max_inflight = number of reads outstanding at once (1..1024).
    bool open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
              uint64_t cache_rows, std::string& err);
    void close();
    bool is_open() const;

    // Start fetching `n` rows; row i lands, converted to FP32, in out_f32[128*i .. 128*i+127] (rows past the end of the
    // table read as zeros). If `flag` is non-null the I/O thread stores `flag_val` there (release) once every row of
    // the request is in place. Returns a ticket id (never 0); every ticket must be passed to finish().
    uint32_t issue(const uint32_t* rows, size_t n, float* out_f32, volatile int32_t* flag, int32_t flag_val);

    // Wait for a ticket and release it. false = I/O error (err filled). latency_us (optional) = issue() until the last
    // read of the ticket was processed.
    bool finish(uint32_t ticket, std::string& err, double* latency_us = nullptr);

    DirectPleStats stats() const;
    uint32_t read_bytes() const;             // bytes per read (one sector unless overridden)

    // Integrity scrub (memory/integrity_scrub.hpp, PleCacheView): the RAM row cache keeps a CRC32C of every row taken when it
    // entered the cache. cache_check() verifies one slot under the cache lock: 0 empty, 1 ok, 2 damaged (and dropped, so the next
    // lookup re-reads the row from the file).
    size_t cache_capacity() const;
    // On 2 the CRC the row should have had and its 256 damaged bytes are copied out (either pointer may be null).
    int cache_check(size_t slot, uint32_t* row, uint32_t* crc_expected = nullptr, uint8_t* damaged256 = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace bfuzed
