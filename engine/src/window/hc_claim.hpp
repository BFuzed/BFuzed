#pragma once
// The hyper-connection kernels (window/hc_claim.cuh). Their launchers are win_hc_read / win_hc_write_read of window_ops.hpp.
#include <cstdint>
#include <cuda_runtime.h>
#include "window/window_ops.hpp"

namespace bfuzed {
// Per-instance exchange state of the HC kernels (of every tile of 8 rows of the widest window, 330 KB a tile). One per WindowEngine; the engine passes it to every launch (win_hc_*_pf). Defined in hc_claim.cuh (namespace hcc).
// A window of T rows (1..64) runs its whole tiles of 8 rows side by side in one launch chain, then the rest: each row bitwise what it is alone.
namespace hcc { struct HcSync; }
using HcSync = hcc::HcSync;
bool hc_sync_create(HcSync** out, int max_rows = 8);   // cudaMalloc + zero (host call, init time); windows of up to max_rows rows
void hc_sync_destroy(HcSync* hs);
size_t hc_sync_bytes_for_rows(int max_rows);            // its device bytes (the VRAM plan)

// Engine status word code of a timed-out HC wait (WindowEngine::check reports it; the hcc::kStatusHcWait of hc_claim.cuh is asserted equal in hc_claim.cu).
inline constexpr int kHcStatusWait = 4;

// win_hc_read / win_hc_write_read with the NEXT HC op of the graph: its weights are prefetched into L2 when this op is done (null = none).
// `hs` = the instance's exchange state (null: a shared one, allocated on first use) and `status` = the engine's (mapped) status word, which a wait that gave up sets
// to kStatusHcWait (4).
void win_hc_read_pf(const float* R, const HcWM& hc, const WeightMatrix& next_norm, const HcWM* next_hc, float* mixed, float* inject, int T, float eps,
                    cudaStream_t s, HcSync* hs = nullptr, int32_t* status = nullptr);
void win_hc_write_read_pf(float* R, const float* block_out, const HcWM& mlp_hc, const WeightMatrix& next_norm, const HcWM* next_hc, float* mixed,
                          float* inject, int T, float eps, cudaStream_t s, HcSync* hs = nullptr, int32_t* status = nullptr);
}  // namespace bfuzed
