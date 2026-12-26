#pragma once
// Tiered KV slot provider.
// One VRAM pool of equal pages (page = expert slot stride). A page is either an expert slot or a KV/indexer slot.
// When a KvTierManager is attached, ensure_kv / release_kv delegate to it so callers like WindowEngine
// transparently grow the 100%-VRAM IndexerPool and bounded Hot-KV / Cold-KV tiers with zero graph recapture.
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "kv/paged_kv.hpp"
#include "memory/pool_owner.hpp"

namespace bfuzed {
class ExpertCache;
class KvTierManager;

class VramPool {
public:
    VramPool();
    ~VramPool();
    VramPool(const VramPool&) = delete;
    VramPool& operator=(const VramPool&) = delete;

    // Wraps the existing expert slot pool (ExpertCache owns the memory; this class owns the expert/KV split).
    // n_layers = layers in a page: kQsaLayers, or kKvLayersWithMtp when an MTP drafter keeps its layer in the pool.
    bool init(ExpertCache& cache, int kv_dtype, std::string& err, int n_layers = kQsaLayers);
    uint64_t page_bytes() const;

    // Attach the KvTierManager of the primary sequence, whose slots are `owner`'s. When attached, ensure_kv/release_kv delegate to it.
    void attach_tier_manager(KvTierManager* mgr, OwnerId owner = 0);

    // ---- Owners of tail slots ----
    // Every holder of tail slots (a sequence's KV manager, its per-sequence state) is an owner. A Movable owner publishes its addresses
    // through device tables and implements PoolRelocatable (a resize may move its slots); a Fixed owner's slots never change address.
    OwnerId create_owner(const std::string& tag, Placement placement, PoolRelocatable* holder = nullptr);
    // Forgets the owner. Slots it still holds are only released in the bookkeeping (no device work): for tear-down.
    void destroy_owner(OwnerId owner);

    // Slot-granular allocation from the expert tail (indexer, hot KV, LRU slots, per-sequence state): a free hole inside the taken
    // region is reused first, the region grows (taking slots from the experts) only when there is none. Host, between windows only.
    bool acquire_slots(OwnerId owner, int count, std::vector<uint8_t*>& out_ptrs, cudaStream_t s, std::string& err);
    // Frees only this owner's slots. Free slots at the end of the region go back to the experts (all of them once nobody holds any,
    // else in blocks of 16 or more); holes below the region's end stay reserved for reuse. Stream-ordered.
    void release_owner(OwnerId owner, cudaStream_t s);
    // Frees some of this owner's slots, named by their addresses (as acquire_slots handed them out), with the same rules as release_owner: a KV
    // manager whose hot budget shrank gives the slots its demoted pages left. Returns how many were freed (addresses the owner does not hold are
    // ignored). Host, between windows only.
    int release_slots(OwnerId owner, const std::vector<uint8_t*>& slot_ptrs, cudaStream_t s);
    // Moves all slots of `from` to `to` (same placement); no copy.
    bool merge_owner(OwnerId from, OwnerId to);
    // The KV side made contiguous again: sequences that ended leave holes, which stay reserved for the KV side (the experts use a prefix of the
    // pool), so the slots of the Movable owners past them move into them (whole-slot device copies, the owners rewrite their tables through
    // PoolRelocatable, as a lend moves them), and then every trailing free slot goes back to the experts. Owners that cannot move (Fixed, or no
    // holder) stay where they are. Host, between windows. `moved`: slots copied; `returned`: slots that went back to the experts.
    bool compact(cudaStream_t s, int& moved, int& returned, std::string& err);
    int holes() const;                      // free slots inside the KV side's region
    int free_slots() const;                 // slots that can still be granted
    // free_slots() as far as the RAM side can take the experts their expert slots hold NOW (the ledger counts the reclaimable RAM slots of the
    // load; experts moving, a prefill lease, copies that went back change them): what acquire_slots grants at this moment. Reads the device (host,
    // between windows).
    int grantable_slots() const;
    int slots_of(OwnerId owner) const;
    int max_slots() const;
    int taken_slots() const;

    // ---- Dynamic VRAM (a segmented pool): give the top segments back to the driver, or map them again ----
    // A Fixed owner's slots (their addresses are baked into device tables) are not tail slots of the pool in this mode: they are pieces of a
    // separate address range (`FixedArena`) backed by whole segments lent by the pool, so no resize ever moves or unmaps them. A lend
    // frees the idle arena segments first (no data moves for that).
    // Host, between windows, with the device idle. A lend moves everything that lives in the top slots (experts, KV and the slots of
    // every Movable owner) below the new top first; nothing changes for the math. Both return false with nothing changed when they
    // cannot (a prefill workspace is lent out, the pool would fall under its floor, an owner cannot be moved, the RAM side cannot take
    // the evicted experts).
    struct ResizeResult {
        int slots = 0;        // expert-pool slots that left / came back
        int segments = 0;
        double ms = 0.0;
    };
    bool lend_segments(int count, cudaStream_t s, ResizeResult& out, std::string& err);
    bool unlend_segments(int count, cudaStream_t s, ResizeResult& out, std::string& err);
    void set_floor_slots(int n);      // a lend never leaves fewer slots than this in total
    // Reclaimable RAM slots the KV side never takes: the experts a prefill workspace lease sends to RAM need them while the running requests'
    // KV holds its own (several sequences: a request that joins them prefills beside their KV). Host, between windows.
    void set_lease_reserve(int slots);
    int segments_mapped() const;
    int segments_total() const;

    // Host, between windows only (no hot-path sync): make sure positions [0, need_tokens) have KV storage.
    bool ensure_kv(int need_tokens, cudaStream_t s, std::string& err);
    // Gives the primary sequence's KV slots back to the expert side (new sequence / reset).
    void release_kv(cudaStream_t s);
    int kv_pages() const;

private:
    // The bodies of a resize and of a Fixed owner's allocation; the caller holds the resize hooks and the layout write.
    bool lend_core(int count, cudaStream_t s, ResizeResult& out, std::string& err, std::vector<unsigned long long>* keep);
    bool unlend_core(int count, cudaStream_t s, ResizeResult& out, std::string& err, std::vector<unsigned long long>* reuse);
    bool acquire_fixed(OwnerId owner, int count, std::vector<uint8_t*>& out_ptrs, cudaStream_t s, std::string& err);

    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace bfuzed
