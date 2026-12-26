#pragma once
// Admission of requests into the engine: the decision rules as pure host code (no CUDA), so the numbers and the order are tested on the CPU.
//
// A request is priced when it arrives (what its slot takes from the pool while it lives: state, indexer, Hot-KV pages, Selection-LRU, and the
// pinned RAM of the cold slabs), and admitted when that price fits next to the promises already made to the requests that run. The whole
// request is reserved at admission (prompt + the tokens it may produce), so a running request never asks for pages and fails mid-stream: a request
// that does not fit waits in the queue (the status says for what) and the engine keeps serving the others. The hot (VRAM) part of every price is
// the slot's share of one hot budget (kv/kv_tier_plan.hpp kv_hot_division): when a new request makes the shares smaller, the running requests'
// pages beyond their new share go to cold KV, and the pool slots they leave are room for it.
// The queue is served in order, except that a request that fits may pass one that does not, a few places deep; a request that has been passed
// too often, or that waits for memory too long, is not passed again (nothing smaller starves it).
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "serve/engine_port.hpp"

namespace bfuzed {
// ---- the price of one request, and what the port knows when it is asked ----
struct AdmitNeed {
    int vram_slots = 0;          // pool slots of its sequence slot while it lives (state + indexer + Hot-KV + Selection-LRU)
    uint64_t cold_bytes = 0;     // pinned RAM of its cold KV slabs
};

struct AdmitBooks {
    bool idle = false;                  // nothing runs: the first request is always admitted (it takes the primary slot, as the solo path does)
    bool slot_available = true;         // a sequence slot can take it: a free one, or a parked conversation that is evicted
    int pool_free_slots = 0;            // pool slots that can be granted now
    int promised_slots = 0;             // what the running requests will still take: the sum of max(0, reserved - held)
    int yield_slots = 0;                // what the running requests give back when their hot shares shrink: the sum of max(0, held - reserved)
    int reclaimable_slots = 0;          // slots of parked conversations other than the one the request resumes: given back when needed
    int target_held_slots = 0;          // slots the sequence slot of this request holds already (a parked conversation it resumes, the primary's resident KV)
    int margin_slots = 4;               // rounding between the promises
    uint64_t cold_budget_bytes = 0;     // pinned RAM the plan reserves for cold KV; 0: nothing to check
    uint64_t cold_yield_bytes = 0;      // RAM the engine gives back from its optional copies when a cold slab needs room (on top of the plan's reserve)
    uint64_t cold_promised_bytes = 0;   // cold KV of the running requests
};

inline AdmitBlock admit_decision(const AdmitBooks& b, const AdmitNeed& n) {
    if (b.idle) return AdmitBlock::None;
    if (!b.slot_available) return AdmitBlock::Slots;
    const int64_t extra = std::max<int64_t>(0, static_cast<int64_t>(n.vram_slots) - b.target_held_slots);
    const int64_t avail = static_cast<int64_t>(b.pool_free_slots) + b.reclaimable_slots + b.yield_slots - b.promised_slots - b.margin_slots;
    if (extra > avail) return AdmitBlock::Vram;
    if (b.cold_budget_bytes > 0 && n.cold_bytes + b.cold_promised_bytes > b.cold_budget_bytes + b.cold_yield_bytes) return AdmitBlock::Ram;
    return AdmitBlock::None;
}

// The first words of the error a request gets when the RAM it needs did not come within the wait (the machine's other programs hold it): a refusal
// for lack of memory, not a failure of the engine.
inline constexpr const char* kInsufficientMemory = "insufficient memory";

// The engine could not give a request its memory (as opposed to a request that cannot run at all): the text of the pool's and the cold slabs' refusals.
inline bool is_capacity_error(const std::string& e) {
    static const char* const kMarks[] = {"VramPool::acquire_slots", "VramPool: ", "ColdSlabPool", "the pool cannot give", "reclaimable RAM spares"};
    for (const char* m : kMarks)
        if (e.find(m) != std::string::npos) return true;
    return false;
}

// ---- the order ----
struct AdmissionPolicy {
    int lookahead = 8;          // places of the queue looked at
    int max_passed = 4;         // a request that others have passed this many times is not passed again
    double max_wait_s = 30.0;   // ... nor one that has waited this long for memory
};

struct AdmissionEntry {
    AdmitBlock verdict = AdmitBlock::None;
    bool barrier = false;       // an embeddings request: it needs an idle engine, nothing passes it
    int passed = 0;             // admissions that went past it
    double blocked_s = 0.0;     // time it has waited for memory (Vram / Ram), not for a slot
};

// The place of the request to admit among the first entries of the queue, or -1. `head_block`: why the first request waits (None when it is admitted
// or the queue is empty).
inline int select_admission(const std::vector<AdmissionEntry>& q, const AdmissionPolicy& p, AdmitBlock& head_block) {
    head_block = AdmitBlock::None;
    const size_t n = std::min<size_t>(q.size(), static_cast<size_t>(std::max(1, p.lookahead)));
    for (size_t i = 0; i < n; ++i) {
        const AdmissionEntry& e = q[i];
        if (e.verdict == AdmitBlock::None) return static_cast<int>(i);
        if (i == 0) head_block = e.verdict;
        if (e.barrier || e.verdict == AdmitBlock::Slots) return -1;   // no slot is free for anyone, or the request in front needs the engine to itself
        if (e.passed >= p.max_passed || e.blocked_s >= p.max_wait_s) return -1;   // it has waited enough: nothing passes it
    }
    return -1;
}

}  // namespace bfuzed
