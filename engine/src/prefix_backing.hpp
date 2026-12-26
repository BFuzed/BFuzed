#pragma once
// A persistent store behind the engine's per-sequence prefix cache: resumable points of earlier prompts (the prefill-produced state at a multiple
// of BFuzedEngine::kPrefixBoundary plus the KV pages below it) that survive a restart and an eviction from memory.
//
// A point is captured lazily: a sequence that keeps its request slot is not stored; its latest point is handed over (store) when the slot is taken by
// another conversation, when the server goes idle and gives the slot's memory back, and when the server shuts down.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed {
// The recurrent / convolution / indexer-tail / PLE state of a sequence at a resumable position (what BFuzedEngine::PrefixState keeps).
struct StateImage {
    std::vector<float> gdn, conv, idxtail, ple;
    // A point that is stored takes the place of the shorter ones of its conversation, to which nobody comes back; but not of those at position `keep` and after it (0: of all),
    int keep = 0;
    bool shared = false;   // and never of such a one: other conversations begin like it, too
    int older_than(int pos) const { return keep > 0 && keep < pos ? keep : pos; }
};

// What the stores report (/v1/status, /metrics). Every field is read without a lock: a snapshot, not a transaction.
struct PrefixBackingStats {
    bool ram_on = false, disk_on = false;
    uint64_t ram_hits = 0, ram_bytes = 0, ram_entries = 0, ram_budget = 0;   // restores from the RAM tier; its bytes, resumable points and byte budget
    uint64_t disk_hits = 0, disk_bytes = 0, disk_entries = 0, disk_budget = 0;   // the same for the disk tier
    uint64_t disk_written_bytes = 0;                                         // every byte written to the disk tier's files since the server started
    uint64_t points_captured = 0;                                            // points newly handed to a tier (a point already held counts nothing)
    uint64_t points_demoted = 0;                                             // points the RAM tier gave to the disk tier instead of dropping them
    uint64_t points_superseded = 0;                                          // older points of a conversation dropped because a longer one was captured (nothing written)
    uint64_t points_flushed = 0;                                             // RAM points written to disk at shutdown
    uint64_t points_dropped = 0;                                             // points that left the cache without being kept anywhere
};

class PrefixBacking {
public:
    virtual ~PrefixBacking() = default;
    virtual PrefixBackingStats stats() const { return PrefixBackingStats{}; }
    // Prompts shorter than this are neither stored nor looked up (a short prefill is as fast as a restore).
    virtual int min_tokens() const = 0;
    // The longest stored resumable position P of a prefix of tokens[0, n): a multiple of the prefix boundary, P < n; 0 when there is none.
    virtual int find(const int32_t* tokens, size_t n) = 0;
    // Hands the state of position `pos` and its KV pages, in order, to `put(page0, page1, images)` (64-token pages [page0, page1) in the KV page image
    // layout, KvTierManager::page_image_bytes() each). False with `err` when anything is missing or fails its checksums: nothing may be used then.
    using PutPages = std::function<bool(int page0, int page1, const uint8_t* images, std::string& err)>;
    virtual bool load(const int32_t* tokens, int pos, StateImage& state, const PutPages& put, std::string& err) = 0;
    // Captures the resumable point `pos` of a prompt. `get(page0, page1, dst)` reads the sequence's KV pages [page0, page1) into dst. Only what is not stored
    // yet is read; everything is copied before this returns (disk writes happen in the background).
    using GetPages = std::function<bool(int page0, int page1, uint8_t* dst, std::string& err)>;
    virtual void store(const int32_t* tokens, int pos, const StateImage& state, const GetPages& get) = 0;
    // The server is stopping and everything must be done by `deadline`: from now on no store or demotion waits for a disk writer past it.
    virtual void stopping(std::chrono::steady_clock::time_point deadline) { (void)deadline; }
    // The server is stopping: moves what only memory holds to the persistent tier, for at most `budget`. Best effort; false when it ran out of time.
    virtual bool flush(std::chrono::milliseconds budget) { (void)budget; return true; }

    // ---- Swap images (runtime/batch_port.cpp): a request swapped out of the batch whose image RAM cannot hold waits on the drive of the disk tier
    // (GPU -> host -> disk) until it comes back. The image is written and read in order and in pieces, so no
    // buffer holds all of it. A file lives only while its request is out (the files of an earlier run are removed when the tier opens).
    class SwapWriter {
    public:
        virtual ~SwapWriter() = default;
        virtual bool write(const uint8_t* p, size_t n, std::string& err) = 0;
        virtual bool finish(std::string& err) = 0;   // the file is complete and on the drive; a writer destroyed before this removes it
    };
    class SwapReader {
    public:
        virtual ~SwapReader() = default;
        virtual bool read(uint8_t* p, size_t n, std::string& err) = 0;   // the next n bytes, checked against the file's checksums
    };
    // A file for an image of `bytes` bytes of request `id`. Null with `err` when the tier cannot take it (no disk tier, its budget, the drive's free
    // space: the least recently used prompt-cache points give their room first).
    virtual std::unique_ptr<SwapWriter> swap_create(uint64_t id, uint64_t bytes, std::string& err) {
        (void)id;
        (void)bytes;
        err = "the prompt cache has no disk tier";
        return nullptr;
    }
    virtual std::unique_ptr<SwapReader> swap_open(uint64_t id, std::string& err) {
        (void)id;
        err = "the prompt cache has no disk tier";
        return nullptr;
    }
    virtual void swap_drop(uint64_t id) { (void)id; }
};

}  // namespace bfuzed
