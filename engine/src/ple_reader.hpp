#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "ple_direct.hpp"

namespace bfuzed {
class DirectPle;

inline constexpr int kPleNgramSize = 3;
inline constexpr int kPleHeadsPerNgram = 8;
inline constexpr int kPleNumHeads = 16;   // (ngram_size - 1) * heads_per_ngram
inline constexpr int kPleHeadDim = 128;
inline constexpr int kPleRowBytes = 256;  // 128 * BF16
inline constexpr int kPleEmbedDim = 2048; // 16 * 128
inline constexpr int32_t kPleEosTokenId = 248044;

struct PleConsts {
    std::array<uint64_t, kPleNgramSize> mult{};
    std::array<uint64_t, kPleNumHeads> vocab{};
    std::array<uint64_t, kPleNumHeads> offset{};
};

enum class PleIo { Mmap, Direct, Auto };

// Process-wide reader options (set from main.cpp before the engine opens the reader).
struct PleOptions {
    PleIo io = PleIo::Auto;        // --ple-io mmap|direct|auto   (auto = direct, falling back to mmap if unbuffered open fails)
    uint32_t inflight = 256;       // --ple-inflight: outstanding SSD reads (direct)
};
PleOptions& ple_options();

// Runtime knobs of the direct reader. They change how a request is SUBMITTED and REAPED, never which rows are read or how
// they are converted.
struct PleTuning {
    std::atomic<int> assist{1};          // 1: the thread that issues a request submits its share of the reads itself (no wake-up)
    std::atomic<int> wake{8};            // issuer threads woken per request (1..kPleMaxIssuers); the others stay parked
    std::atomic<int> reaper_spin_us{150};  // > 0: the completion thread polls the port instead of sleeping while reads are in flight
    std::atomic<int> batch_flag{1};      // 1: windows of T > 1 are issued with the I/O-thread flag (the feeder does not wake up to publish)
    std::atomic<int> blocking{0};        // Linux, read when the table is opened: 1 = a thread waits for each read, as where the kernel has no asynchronous reads
};
PleTuning& ple_tuning();
inline constexpr int kPleMaxIssuers = 16;   // threads created; `wake` selects how many take part

struct PleStats {
    uint64_t total_rows_requested = 0;
    uint64_t cache_hits = 0;
    uint64_t disk_reads = 0;
};

// Async direct-IO reader for standalone ple.bfuzed (4KB-aligned table_offset, 256 B/row BF16)
// with bounded RAM row cache and background prefetch thread so SSD reads overlap with Layer 0.
class PleReader {
public:
    PleReader();
    ~PleReader();
    PleReader(const PleReader&) = delete;
    PleReader& operator=(const PleReader&) = delete;

    bool open(const std::string& ple_path, const PleConsts& consts, size_t cache_rows, std::string& err);
    void close();
    bool is_open() const;

    // Compute 16 row indices for `token` given previous 2 tokens (prev0 = oldest, prev1 = newest, -1 if none)
    void compute_rows(int32_t token, int32_t prev0, int32_t prev1, uint32_t out_rows[kPleNumHeads]) const;

    // Issue/finish split (decode pipeline). issue_rows starts fetching the 16 rows of `token` as soon as the token id
    // is known and returns a ticket. In direct mode the I/O worker converts BF16 -> FP32 into out_f32 and stores
    // `flag_val` into `*flag` (release) itself when the rows landed; in mmap mode the fetch is synchronous and the
    // flag is stored before return. finish_rows(ticket) blocks until complete (also required to reclaim the ticket)
    // and reports I/O errors. Ticket 0 = already complete.
    uint32_t issue_rows(int32_t token, int32_t prev0, int32_t prev1, float* out_f32, volatile int32_t* flag,
                        int32_t flag_val, std::string& err);
    bool finish_rows(uint32_t ticket, std::string& err, double* latency_us = nullptr);
    // The same for a window of n_tokens > 1 rows (token t's 16 rows land at out_f32[t * 2048 ..]); the I/O worker stores flag_val itself.
    uint32_t issue_batch(const int32_t* tokens, int n_tokens, int32_t init_prev0, int32_t init_prev1, float* out_f32,
                         volatile int32_t* flag, int32_t flag_val, std::string& err);
    // n independent rows (rows of different sequences): row t is token[t] with its own two previous tokens; ONE flag store when all landed.
    uint32_t issue_rows_n(const int32_t* tokens, const int32_t* prev0, const int32_t* prev1, int n, float* out_f32, volatile int32_t* flag,
                          int32_t flag_val, std::string& err);
    bool is_direct() const { return direct_ != nullptr; }

    // Synchronous batch fetch for Chunked Prefill (prefetches all n_tokens*16 rows in one OS batch!)
    bool fetch_batch_sync(const int32_t* tokens, int n_tokens, int32_t init_prev0, int32_t init_prev1,
                          float* out_f32, std::string& err);

    // Synchronous single-token fetch
    bool fetch_sync(int32_t token, int32_t prev0, int32_t prev1, float* out_f32, std::string& err);

    PleStats stats() const;

    // Integrity scrub (memory/integrity_scrub.hpp PleCacheView): direct mode only (the mmap fallback cache is not scrubbed).
    // cache_check(): 0 empty slot, 1 row verified against the CRC taken when it was read, 2 damaged and dropped from the cache.
    size_t cache_capacity() const;
    int cache_check(size_t slot, uint32_t* row, uint32_t* crc_expected = nullptr, uint8_t* damaged256 = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    DirectPle* direct_ = nullptr;   // null in mmap mode
    std::string ple_path_;
    uint64_t n_rows_ = 0;
};

}  // namespace bfuzed
