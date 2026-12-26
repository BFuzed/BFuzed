#pragma once
// The RAM tier of the prefix cache (prefix_backing.hpp): the in-memory twin of the disk store (prefix_store.hpp), with the same keying.
//
//   segment  the KV page images of one token range [s, e) of up to 4096 tokens, keyed by the 128-bit hash of the whole prefix tokens[0, e):
//            the KV of a position depends only on the tokens up to it, so conversations that share a prefix share these buffers;
//   state    the prefill-produced snapshot at a resumable position P (a multiple of 512), keyed by the hash of tokens[0, P), with the keys of the
//            segments that cover [0, P). A segment lives as long as one state refers to it.
// The bytes are plain pageable heap memory (never page-locked: the OS limit on locked memory is the experts' and the KV's). The budget is in bytes;
// when a new point does not fit, the points that were used least recently leave first, and when a lower tier is attached (PrefixRamOptions::demote)
// they are handed to it instead of being dropped. A restore copies back exactly the bytes a prefill left, so a resumed prompt is bit-identical to a
// cold one (the same argument as for the disk tier).
//
// A longer point of a conversation replaces the shorter points of the same conversation (supersede): they are dropped, never demoted.
//
// Memory pressure: shrink_to() lets the engine's RAM watcher take the memory back before it retires expert chunks, and the grow guard
// (PrefixRamOptions::may_grow) keeps a new point from being stored while the machine is short of RAM.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "prefix_backing.hpp"
#include "serve/prefix_store.hpp"   // PrefixHash, prefix_hashes
#include "util/activity.hpp"

namespace bfuzed {
struct PrefixRamOptions {
    uint64_t budget_bytes = 8ull << 30;
    int min_tokens = 2048;
    size_t page_image_bytes = 0;              // KvTierManager::page_image_bytes()
    int segment_tokens = 4096;                // multiple of 64
    int boundary = 512;                       // resumable positions are multiples of this (BFuzedEngine::kPrefixBoundary)
    // Called with the bytes a new point would add; false = do not store it now (the machine is short of RAM). Null: always.
    std::function<bool(uint64_t extra_bytes)> may_grow;
    // The tier below: a point that leaves RAM for want of room (or at a memory shortage) is offered to it first, its segments as buffers it may keep, so
    // nothing is copied. Returns 0 = refused (the point is dropped), 1 = taken, 2 = it already held the point. `wait`: how long the call may block on the
    // lower tier's writer (zero on the memory-pressure path, which must not wait). Null: points are dropped.
    using Demote = std::function<int(const int32_t* tokens, int pos, const StateImage& state, const PrefixStore::ViewPages& view, std::chrono::milliseconds wait)>;
    Demote demote;
};

class PrefixRamStore : public PrefixBacking {
public:
    explicit PrefixRamStore(const PrefixRamOptions& o) : o_(o), has_demote_(static_cast<bool>(o.demote)) {}
    // Attaches (or, with null, detaches) the tier below; call it while nothing else uses the store (PrefixTiered does, when it is built and destroyed).
    void set_demote(PrefixRamOptions::Demote d) {
        std::lock_guard<std::mutex> lk(demote_mu_);
        o_.demote = std::move(d);
        has_demote_ = static_cast<bool>(o_.demote);
    }
    // The server is stopping: a demotion made to make room does not wait for the lower tier's writer past `deadline`.
    void set_deadline(std::chrono::steady_clock::time_point deadline) { deadline_ticks_ = deadline.time_since_epoch().count(); }

    int min_tokens() const override { return o_.min_tokens; }
    int boundary() const { return o_.boundary; }
    int find(const int32_t* tokens, size_t n) override;
    bool load(const int32_t* tokens, int pos, StateImage& state, const PutPages& put, std::string& err) override;
    void store(const int32_t* tokens, int pos, const StateImage& state, const GetPages& get) override { store_point(tokens, pos, state, get); }
    PrefixBackingStats stats() const override;

    // store() that says whether the point is held now (stored, or held before). False: refused (too small, larger than the tier, the machine is short
    // of RAM, or the pages could not be read); the caller may keep the point elsewhere. The shorter points of the same conversation are dropped
    // (supersede) once the new one is admitted; the least recently used points of other conversations are demoted to make room.
    bool store_point(const int32_t* tokens, int pos, const StateImage& state, const GetPages& get);
    // True when the resumable point `pos` of this prompt is held (no use is recorded).
    bool has_point(const int32_t* tokens, int pos) const;
    // Drops the held points that are shorter prefixes of this one (hs = prefix_hashes of the longer point, step = boundary). Nothing is demoted.
    uint64_t drop_older(const std::vector<PrefixHash>& hs, int pos);
    // Drops the least recently used points until at most `bytes` are held (each is offered to the tier below first); returns the bytes released from the
    // budget. A point on its way to the lower tier keeps its buffers until the lower tier has written them. `wait`: see PrefixRamOptions::Demote.
    uint64_t shrink_to(uint64_t bytes, std::chrono::milliseconds wait = std::chrono::milliseconds(0));
    // Offers the held points to the tier below, most recently used first, until `deadline` or until the points offered hold `byte_limit` bytes (their whole
    // footprint, shared segments counted per point). Nothing is removed. Returns the points the lower tier took that it did not hold; `complete` says whether
    // every point inside the limit was offered before the deadline.
    uint64_t offer_all(std::chrono::steady_clock::time_point deadline, uint64_t byte_limit, bool& complete);

    uint64_t forget();                        // drops everything it holds; nothing is demoted. Returns the bytes
    uint64_t budget() const { return o_.budget_bytes; }
    uint64_t bytes() const { return bytes_; }
    uint64_t entries() const { return entries_; }
    uint64_t hits() const { return hits_; }
    uint64_t superseded() const { return superseded_; }
    uint64_t dropped() const { return dropped_; }

private:
    struct Seg {
        int page0 = 0, page1 = 0;
        uint64_t bytes = 0;
        int refs = 0;                         // states that list this segment
        std::shared_ptr<uint8_t[]> data;      // shared with the lower tier's writer while a demoted point is being written
        std::vector<int32_t> tokens;          // the segment's token ids: compared on a restore, handed down on a demotion
    };
    struct State {
        int pos = 0;
        StateImage img;
        uint64_t bytes = 0;
        uint64_t used = 0;
        std::vector<PrefixHash> segs;
    };
    // A point taken out of the tier on its way down: its buffers are shared with the segments that stay.
    struct SegRef { int page0 = 0, page1 = 0; std::shared_ptr<uint8_t[]> data; };
    struct Victim {
        std::vector<int32_t> tokens;
        int pos = 0;
        StateImage img;
        std::vector<SegRef> segs;
    };
    static uint64_t state_bytes(const StateImage& s) { return (s.gdn.size() + s.conv.size() + s.idxtail.size() + s.ple.size()) * 4ull; }
    // Removes the least recently used point; its Victim goes to `out` when a lower tier exists and `out` is not null.
    void evict_lru_locked(const std::vector<PrefixHash>* keep, std::vector<Victim>* out);
    void gather_locked(const State& st, std::vector<int32_t>& tokens, std::vector<SegRef>& segs) const;   // the token ids and buffers of a point's segments, in order
    int offer(const std::vector<int32_t>& tokens, int pos, const StateImage& img, const std::vector<SegRef>& segs, std::chrono::milliseconds wait);   // 0 refused, 1 taken, 2 held before
    void demote_all(std::vector<Victim>& victims, std::chrono::milliseconds wait);
    void drop_state_locked(std::map<PrefixHash, State>::iterator it, const std::vector<PrefixHash>* keep);
    uint64_t drop_older_locked(const std::vector<PrefixHash>& hs, int pos, const std::vector<PrefixHash>* keep);
    void gc_unreferenced_locked();
    void publish_locked();

    PrefixRamOptions o_;
    mutable std::mutex demote_mu_;            // guards o_.demote (the memory-pressure thread may call it while PrefixTiered detaches it)
    std::atomic<bool> has_demote_{false};     // o_.demote is set (readable without the mutex)
    mutable std::mutex mu_;
    std::map<PrefixHash, Seg> segs_;
    std::map<PrefixHash, State> states_;
    uint64_t tick_ = 0;
    uint64_t held_ = 0;                       // bytes of segs_ and states_ (mu_)
    std::atomic<uint64_t> bytes_{0}, entries_{0}, hits_{0}, demoted_{0}, superseded_{0}, dropped_{0};
    std::atomic<std::chrono::steady_clock::rep> deadline_ticks_{std::chrono::steady_clock::time_point::max().time_since_epoch().count()};
    std::chrono::milliseconds wait_left(std::chrono::milliseconds most) const;   // `most`, or less when the stop deadline is near
};

// Gives the tier's memory back when the PC runs short of RAM, in the process that has no engine RAM watcher (--dynamic-ram off, or no expert chunks
// to give back): the same decisions as the engine's watcher (memory/ram_watch.hpp), applied to this tier alone.
class PrefixRamPressure {
public:
    // `available` reads the memory the machine can hand out now; `reserve_bytes` is what it should keep. Starts the thread that looks: every second while requests run, now and then while none does (`activity`; null:
    // they always do).
    PrefixRamPressure(PrefixRamStore& store, std::function<uint64_t()> available, uint64_t reserve_bytes, Activity* activity = nullptr);
    ~PrefixRamPressure();

private:
    PrefixRamStore& store_;
    std::atomic<bool> stop_{false};
    Activity always_;
    Activity* activity_;
    std::thread thread_;
};

}  // namespace bfuzed
