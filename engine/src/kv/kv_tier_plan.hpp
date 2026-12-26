#pragma once
// The arithmetic of a tiered KV manager, as pure host code: how a configuration splits into indexer slots, Hot-KV slots, Selection-LRU slots and
// 64-token pages, and how many pool slots / pinned-RAM bytes a sequence of a given length takes. KvTierManager::init_common builds its tables from
// this geometry and the server's admission control prices a request with the same functions, so the two cannot drift apart.
#include <cstdint>
#include <vector>

#include "kv/kv_tiers.hpp"

namespace bfuzed {
struct KvTierGeometry {
    int n_layers = kQsaLayers;
    int max_seq = 0;                // the configured length (the manager clamps every request to it)
    uint64_t slot_bytes = 0;        // bytes of one pool slot
    int block_bytes = 0;            // one 4-token block of one layer
    int page64_bytes = 0;           // one 64-token page of one layer
    int pages_per_slot = 1;         // 64-token layer pages in one pool slot
    int idx_bps = 1;                // 4-token indexer blocks in one pool slot
    int max_blocks = 0, max_pg64 = 0, max_idx_slots = 0;
    int lru_bps = 1;                // 4-token blocks of the Selection-LRU in one pool slot
    int b_ring_slots = 0;           // pool slots of the Hot-KV ring (sinks + recency ring)
    int b_lru_slots = 0;            // pool slots of the Selection-LRU (0: policy 1, or a configuration that does not spill)
    int lru_cap = 0;                // LRU blocks per layer
    int hot_pg64_cap = 0;           // 64-token pages per layer that live in VRAM (sinks + ring)
    int sink_pg64 = 0, ring_pg64 = 0;
    bool can_spill = false;         // a sequence can exceed the Hot-KV pages (cold slabs, staging buffers exist)
};

KvTierGeometry kv_tier_geometry(uint64_t slot_bytes, const KvTierConfig& c);

// What one sequence of `need_tokens` tokens takes while it lives: pool slots (the indexer pool, the Hot-KV pages, the Selection-LRU, which is
// taken in full when the sequence first exceeds the Hot-KV capacity) and the pinned RAM of the cold slabs (pages beyond the Hot-KV capacity).
struct KvTierDemand {
    int idx_slots = 0;
    int hot_slots = 0;
    int lru_slots = 0;
    int cold_pages = 0;             // 64-token pages per layer that live in cold slabs
    uint64_t cold_bytes = 0;        // cold_pages x layers x the page size, rounded up to whole slabs, plus the slab the pool preallocates ahead
    int pool_slots() const { return idx_slots + hot_slots + lru_slots; }
};

KvTierDemand kv_tier_demand(const KvTierGeometry& g, int need_tokens);

// ---- One hot (VRAM) budget shared by the request slots that run at once ----
// Every running request's slot has a hot cap: the pool slots its Hot-KV pages (sinks + ring) and its Selection-LRU may hold. A request alone keeps
// the whole budget. With several, each slot gets its need while the needs fit; when they do not, the budget is water-filled: a slot that needs less
// than the common level gets its need, the others get the level, and the pool slots the integer level leaves over go one each to the capped slots in
// slot order. A slot whose cap cannot change now keeps it and takes it from the budget first. No slot gets less than its floor; when the floors do
// not fit, there is no division (the request that asked waits). Which pages live in VRAM changes no result (tiered KV == all-VRAM KV, bitwise).
struct KvHotAsk {
    int need = 0;    // pool slots that hold its whole reservation hot: nothing spills
    int floor = 0;   // the smallest cap it can run with (min(floor, need) is what it is sure to get)
    int fixed = -1;  // >= 0: its cap cannot change now and stays this value
};

// Caps (one per ask, the same order) within `budget` pool slots. False (caps empty) when the floors and the fixed caps do not fit.
bool kv_hot_division(const std::vector<KvHotAsk>& asks, int budget, std::vector<int>& caps);

// The smallest hot cap of a slot: sinks and a ring that holds the decode window's look-ahead (a few pages per layer), as the planner's floor.
inline constexpr int kKvMinHotSlots = 8;

// The hot pool slots a request of `tokens` takes when nothing of it spills, with the geometry of the configuration it would run with alone (`base`:
// the engine's own). A configuration that spills by design (a tiered plan) needs its whole hot budget once the request goes beyond the Hot-KV pages.
int kv_hot_need(uint64_t slot_bytes, const KvTierConfig& base, int tokens);

// The configuration of a KV manager whose hot budget is `cap` pool slots: `base` itself when the cap holds the slot's whole need (`need`), else the
// same configuration with that hot budget that spills what does not fit to cold KV (the split of the policy, as in a tiered plan).
KvTierConfig kv_config_for_cap(const KvTierConfig& base, int cap, int need);

// The division of the pool among the request slots that run at once (and one that asks to start): what each takes whatever its cap (its indexer and
// its sequence state), its hot cap, its cold KV, and the books admission compares with the pool (serve/admission.hpp).
// The books count what a slot must back NOW when `now_tokens` is given (admission by pages): a running request's
// context and its next windows, a new request's prompt and its first windows, under its cap; the reply's KV is taken as it grows, and a running
// request whose next window the pool cannot back sits out (when every one does, the newest is swapped out). The hot shares are still divided by `tokens` (the whole
// requests): how much of a reply may stay in VRAM as it grows.
struct KvShareSlot {
    int tokens = 0;          // the positions its KV is reserved for (prompt + reply + the decode look-ahead)
    int now_tokens = -1;     // >= 0: the positions it must back now (its context or prompt + the decode look-ahead): the books count these
    int state_slots = 0;     // pool slots of its sequence state (0 on the primary slot: the engine's own buffers)
    int held = 0;            // pool slots its slot holds now
    bool divisible = true;   // false: it keeps its whole need (the primary slot, whose KV the solo path reads, or no staging set for it)
};
struct KvShare {
    bool ok = false;                 // false: even the smallest shares do not fit
    std::vector<int> need, fixed, cap;
    std::vector<int> reserved;       // pool slots the books count for each: fixed + cap, or what it must back now (now_tokens)
    std::vector<uint64_t> cold;      // cold KV bytes of each under its cap (of its now_tokens when given)
    int promised = 0;                // what the slots will still take: sum of max(0, reserved - held)
    int yield = 0;                   // what they give back (pages that go to cold KV): sum of max(0, held - reserved)
    uint64_t cold_total = 0;
};
// `room`: the pool slots free now that the slots may take (with the parked conversations' slots when an admission takes them back), the margin
// already deducted; the slots' own holdings are added. `limit` > 0: the divisible slots share at most that many pool slots.
KvShare kv_share_hot(uint64_t slot_bytes, const KvTierConfig& base, const std::vector<KvShareSlot>& slots, int64_t room, int limit = 0);

}  // namespace bfuzed
