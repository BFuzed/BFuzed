#pragma once
// The disk store behind the prefix cache (prefix_backing.hpp).
//
// Layout under <dir>/<tag>/:
//   kv/<key>.seg   the KV page images of one token range [s, e) of up to 4096 tokens, named by the 128-bit hash of the whole prefix tokens[0, e):
//                  the KV of a position depends only on the tokens up to it, so conversations that share a prefix share these files;
//   st/<key>.state the prefill-produced snapshot at a resumable position P (a multiple of 512), named by the hash of tokens[0, P), with the keys of the
//                  segments that cover [0, P);
//   swap/<name>/   the requests that this server has moved out for a while (swap_create). Every running server has a folder of its own here; kv/ and st/ are shared.
// Every file carries its tag, the token ids it covers and a CRC32C per MiB of payload; a file that does not verify is a miss and is deleted.
// <tag> identifies everything the stored bytes depend on (model, KV format, page layout, engine format): another tag is another directory.
//
// Writes happen only when a point is handed over (the tiers above decide when: a sequence loses its request slot, the RAM tier gives a point up, the
// server stops), on one background thread. Every byte written is counted (bytes_written()). A point is refused, not written, when it is larger than the
// budget or when the drive would be left with less than min_free_bytes.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "prefix_backing.hpp"

namespace bfuzed {
struct PrefixHash {
    uint64_t a = 0, b = 0;
    bool operator<(const PrefixHash& o) const { return a != o.a ? a < o.a : b < o.b; }
    bool operator==(const PrefixHash& o) const { return a == o.a && b == o.b; }
    std::string hex() const;
};

// hashes[i] = the hash of tokens[0, i * step) for i = 0 .. n / step.
std::vector<PrefixHash> prefix_hashes(const int32_t* tokens, size_t n, size_t step);

// A 128-bit tag over arbitrary bytes (what the stored bytes depend on).
PrefixHash make_prefix_tag(const void* data, size_t n);

struct PrefixStoreOptions {
    std::string dir;
    uint64_t budget_bytes = 20ull << 30;
    uint64_t min_free_bytes = 4ull << 30;     // never write when less than this stays free on the drive
    int min_tokens = 8192;
    size_t page_image_bytes = 0;              // KvTierManager::page_image_bytes()
    PrefixHash tag;                           // what the stored bytes depend on
    int segment_tokens = 4096;                // multiple of 64
    int boundary = 512;                       // resumable positions are multiples of this (BFuzedEngine::kPrefixBoundary)
    uint64_t max_copy_bytes = 1ull << 30;     // segment copies waiting for the writer: a store waits when more would be queued (one segment is always taken)
};

class PrefixStore : public PrefixBacking {
public:
    // The bytes of the pages [page0, page1) of one whole segment, as another holder keeps them (a RAM copy being demoted); null when it has none.
    using Buf = std::shared_ptr<const uint8_t[]>;
    using ViewPages = std::function<Buf(int page0, int page1)>;

    explicit PrefixStore(const PrefixStoreOptions& o);
    ~PrefixStore() override;
    bool open(std::string& err);              // creates the directories, indexes what is there, starts the writer
    void flush();                             // waits until everything queued is on disk
    bool flush(std::chrono::milliseconds budget) override;   // the same, for at most `budget`; false when something is still queued
    void stop_writing();                      // drops what is still queued (after a flush that ran out of time) so the destructor does not wait for it
    uint64_t forget();                        // deletes every point it holds; returns the bytes
    // Deletes the points of all stores in `dir`, those of other models too, but for the one named `keep` (a tag; empty: none is kept). Swap images of a server that runs stay.
    static uint64_t forget_folder(const std::string& dir, const std::string& keep);

    int min_tokens() const override { return o_.min_tokens; }
    int find(const int32_t* tokens, size_t n) override;
    bool load(const int32_t* tokens, int pos, StateImage& state, const PutPages& put, std::string& err) override;
    void store(const int32_t* tokens, int pos, const StateImage& state, const GetPages& get) override { store_impl(tokens, pos, state, &get, nullptr, std::chrono::seconds(180)); }
    // As store(), for a holder that keeps the segments in memory buffers already: those buffers are written as they are (no copy) and stay alive until
    // they are on disk. `get` (may be empty) serves what `view` does not have. True when the point is held now or queued to be. `wait`: how long the call may
    // block while the writer holds more than max_copy_bytes of buffers (zero: never; the point is refused instead).
    bool store_views(const int32_t* tokens, int pos, const StateImage& state, const ViewPages& view, std::chrono::milliseconds wait, const GetPages* get = nullptr) {
        return store_impl(tokens, pos, state, get, &view, wait);
    }
    bool has_point(const int32_t* tokens, int pos) const;
    // Swap images (prefix_backing.hpp): <dir>/<tag>/swap/<this store's name>/<id>.swap, the store's file format (kind 3: header, payload, then the payload's CRC32C per
    // MiB). They count against the budget while they exist; the least recently used points make room for one.
    std::unique_ptr<SwapWriter> swap_create(uint64_t id, uint64_t bytes, std::string& err) override;
    std::unique_ptr<SwapReader> swap_open(uint64_t id, std::string& err) override;
    void swap_drop(uint64_t id) override;

    uint64_t disk_bytes() const;
    uint64_t budget() const { return o_.budget_bytes; }
    uint64_t hits() const { return hits_; }
    uint64_t stored_points() const;
    uint64_t bytes_written() const { return written_; }
    uint64_t superseded() const { return superseded_; }

private:
    struct SegInfo { std::string path; uint64_t bytes = 0; };
    struct StateInfo { int pos = 0; std::string path; uint64_t bytes = 0; uint64_t used = 0; std::vector<PrefixHash> segs; bool shared = false; };
    struct Job {
        bool is_state = false;
        std::string path;
        PrefixHash key;
        uint64_t queued_bytes = 0;               // what this job adds to the files (the free-space check counts it until it is written)
        uint64_t copy_bytes = 0;                 // the buffer was copied for this job (counts against max_copy_bytes until it is written)
        // segment
        int from = 0, to = 0;
        std::vector<int32_t> tokens;
        Buf buf;
        uint64_t payload = 0;
        // state
        std::vector<PrefixHash> segs;
        std::vector<PrefixHash> older;           // shorter points of the same conversation: dropped when this one is on disk
        StateImage state;
        int pos = 0;
    };
    bool store_impl(const int32_t* tokens, int pos, const StateImage& state, const GetPages* get, const ViewPages* view, std::chrono::milliseconds wait);
    std::string seg_path(const PrefixHash& k) const;
    std::string state_path(const PrefixHash& k) const;
    void writer_main();
    bool write_job(const Job& j, bool& skipped);   // skipped: a point whose segments left the disk budget is not stored (not an error)
    void gc();
    void gc_locked();
    void drop_state(const PrefixHash& k);
    void scan();
    bool reserve_copy(uint64_t bytes, std::chrono::milliseconds wait);   // waits (at most `wait`) for room in the writer's queue, then counts the buffer; false when there is none
    void release_copy(uint64_t bytes);

    PrefixStoreOptions o_;
    std::string root_;
    mutable std::mutex mu_;
    std::map<PrefixHash, SegInfo> segs_;
    std::map<PrefixHash, StateInfo> states_;
    std::map<PrefixHash, bool> pending_;      // keys queued for writing (segments and states)
    uint64_t tick_ = 0;
    std::atomic<uint64_t> hits_{0}, written_{0}, superseded_{0};
    std::atomic<uint64_t> pub_bytes_{0}, pub_entries_{0};   // disk_bytes() / stored_points(): published whenever the maps change, so the status reads are O(1)
    std::atomic<uint64_t> swap_bytes_{0};     // the swap files on the drive now
    struct SwapHome;
    std::unique_ptr<SwapHome> swap_home_;     // this store's folder in swap/ (from open() on)
    std::string swap_path(uint64_t id) const;
    void publish_locked();
    std::mutex qmu_;
    std::condition_variable qcv_, idle_cv_, room_cv_;
    std::deque<Job> queue_;
    uint64_t pending_bytes_ = 0;              // queued_bytes of the jobs not yet written (qmu_)
    uint64_t copy_inflight_ = 0;              // copy_bytes of the jobs not yet written (qmu_)
    bool busy_ = false, stop_ = false;
    std::thread writer_;
};

}  // namespace bfuzed
