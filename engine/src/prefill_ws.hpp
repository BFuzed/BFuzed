#pragma once
// Prefill workspace size: ONE description of the leased layout (built in prefill_v2.cpp, pf_workspace_bytes), used by the lease
// itself (pfv2_workspace_acquire) and by the VRAM planner (kv_pf_workspace_slots). The planner derives the spare RAM slots from
// it; a hand-copied estimate that falls short makes borrow_tail refuse the lease and the chunk silently halves.
// Host-only, no CUDA types.
#include <cstddef>

namespace bfuzed {
struct PfWsShape {
    int tmax = 0;             // prompt tokens of the prefill (planner: max_seq)
    int chunk_cap = 0;        // the chunk cap pf_chunk_ the lease starts from (planner: the candidate chunk)
    int max_seq = 0;          // sizes the indexer score scratch
    bool dflash = false;      // DFlash2 aux taps are part of the lease
    bool dflash_tap1 = false; // tap mode 1 also keeps an FP32 copy of the mixed stream
    size_t stage_stride = 0;  // bytes of one expert slot in the staging ring (model_.max_expert_slot_bytes)
    int read_ahead = 8;       // decode groups (16 experts) of the staging ring: 8 = half a layer, 16 = a layer (PrefillV2::kStageRing at most)
};

// Bytes of the lease when it runs with chunk C (the same value pfv2_workspace_acquire tries for its candidate chunk C).
size_t pf_workspace_bytes(const PfWsShape& s, int C);

}  // namespace bfuzed
