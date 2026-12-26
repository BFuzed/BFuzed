#pragma once
// The cold-KV slabs: 64 MiB of page-locked host RAM each, handed out page by page to a sequence whose KV no longer fits in the Hot-KV tier.
// The pool is host logic over a ColdSlabSource (the engine's source page-locks memory with CUDA and asks the engine to give RAM back when the
// page-lock room is full).
//
// Slabs normally come one slab ahead of the pages, on a background thread, so a decode cycle never waits for a page-lock. A request can also lock
// the slabs of its whole planned length before it starts (reserve): the refusal then comes before any token is produced, not in the middle of the
// reply, and it can wait for RAM that other programs are about to free instead of failing at the first refusal.
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "kv/paged_kv.hpp"

namespace bfuzed {
struct ColdSlab {
    void* h_ptr = nullptr;      // what the source frees
    uint8_t* d_ptr = nullptr;   // the address the device reads and writes
    size_t used = 0;
};

class ColdSlabSource {
public:
    virtual ~ColdSlabSource() = default;
    // One slab of `bytes`, locked in RAM. False with `err` when the machine has none to give now. `stopping()` turns true while the pool is being destroyed:
    // a source that waits or retries gives up then. Called from the pool's background thread, never with the pool's lock held.
    virtual bool take(size_t bytes, ColdSlab& out, std::string& err, const std::function<bool()>& stopping) = 0;
    virtual void give(ColdSlab& slab) = 0;
};

// The source of the engine: cudaHostAlloc, and the engine's give-back hook when the page-lock room is full (kv_tiers.hpp: kv_set_pin_yield_hook).
ColdSlabSource* default_cold_slab_source();

struct ColdReserveOptions {
    uint64_t wait_ms = 0;   // a request for slabs that cannot be locked retries for this long before it fails (0: it fails at the first refusal)
    bool hold = false;      // the slabs stay out of reach of trim() while the request lives: until the next reservation replaces the hold, or release
};

class ColdSlabPool {
public:
    ColdSlabPool() : ColdSlabPool(default_cold_slab_source()) {}
    explicit ColdSlabPool(ColdSlabSource* source, size_t slab_bytes = kKvColdSlabBytes) : source_(source), slab_bytes_(slab_bytes) {}
    ~ColdSlabPool() { destroy(); }
    ColdSlabPool(const ColdSlabPool&) = delete;
    ColdSlabPool& operator=(const ColdSlabPool&) = delete;

    void start();
    void destroy();
    void reset_usage();
    // Frees the slabs at the end that no page of the current sequence uses, keeping at least `keep` slabs and the slabs a request holds (reserve). Call after reset_usage().
    void trim(size_t keep);
    void request_prealloc(size_t want_slabs);
    bool alloc_page(size_t page_bytes, uint8_t*& out_dev_ptr, std::string& err);
    // A point of the page hand-out to go back to: a step that takes several pages and cannot have them all gives the ones it took back (rewind),
    // so its refusal changes nothing. Only pages handed out after the mark may be rewound.
    struct Mark {
        size_t slab = 0;    // the slab pages were taken from
        size_t used = 0;    // its bytes in use then
        size_t total = 0;   // every slab's bytes in use then
    };
    Mark mark() const;
    void rewind(const Mark& m);
    // After a refusal (the source had no slab and that ended the worker): the next alloc_page asks the source again instead of failing at once
    // with the same message (the source then gives RAM back first, kv_set_pin_yield_hook). A pool whose worker still runs is left as it is.
    void revive();

    // Waits until at least `want_slabs` slabs are locked (the worker allocates them). The calling thread runs `service` between the waits: the caller
    // is at a quiescent point of the engine, and a full page-lock room is answered by RAM chunks that go back, which the engine does at such a point
    // (the worker asks for it and waits). Without this a request that locks its slabs while it prefills would wait for a point that cannot come.
    // When the source refuses, `opt.wait_ms` says how long to keep trying (the worker is started again every retry_gap_ms: the source gives back more
    // RAM or other programs free some); the error that ends the wait names the pool ("ColdSlabPool: ...", which the server counts as a capacity refusal).
    bool reserve(size_t want_slabs, const std::function<void()>& service, const ColdReserveOptions& opt, std::string& err);
    // The slabs the current request holds (0: none); trim() keeps them.
    void set_hold(size_t slabs);
    // Takes over every slab of `src` with the pages handed out of it (another KV manager hands its sequence over: the pages stay where they are). They
    // come first, in their order, so the next page is taken where `src` would have taken it; this pool's own slabs follow, unused. This pool must have no
    // page in use (reset_usage), and both pools must use the same source and slab size. `src` is left with no slab. False: nothing moved.
    bool adopt(ColdSlabPool& src);

    int slab_count() const;
    size_t used_bytes() const;
    size_t slab_bytes() const { return slab_bytes_; }

    static constexpr uint64_t kRetryGapMs = 250;   // pause between two attempts of a reserve that is waiting for RAM

private:
    void worker_main();
    void restart_worker(size_t want_slabs);

    ColdSlabSource* source_ = nullptr;
    size_t slab_bytes_ = kKvColdSlabBytes;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_ready_;
    std::thread worker_;
    bool started_ = false;
    bool stop_ = false;
    std::vector<ColdSlab> slabs_;
    size_t cur_slab_ = 0;
    size_t target_slabs_ = 0;
    size_t hold_ = 0;
    size_t total_used_ = 0;
    std::string alloc_err_;
};

}  // namespace bfuzed
