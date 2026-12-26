#pragma once
// The four kernels at the two ends of the ring (peer_ring.hpp describes the protocol) and the structs the peer card's kernels read.
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

#include "cache/expert_pool.hpp"   // ExpertGroup
#include "peer/peer_ring.hpp"
#include "window/window_ops.hpp"   // kWinMaxT, kHidden (through model_loader.hpp)

namespace bfuzed::peer {
static_assert(kPeerRowFloats == kHidden && kPeerMaxRows == kWinMaxT && kPeerSlotsPerRow == kTopK, "ring sizes follow the window module");

// The peer card's device memory: what its ingest / scatter kernels keep between the two.
struct PeerCurrent {
    uint32_t ring;        // ring being served
    uint32_t T;
    uint32_t bad_slots;   // groups whose slot index was outside the arena
    uint32_t done_ring;   // last ring the scatter raised
    uint32_t diag[4];     // last scatter arrival: arrived, participants, entries, ring
    uint8_t peer_mask[8];
};

// Everything the peer card's kernels need (all pointers are device pointers of the peer card).
struct PeerExec {
    PeerLink link;                  // the ring block as the peer card sees it
    const uint8_t* arena = nullptr;
    uint64_t stride = 0;
    int n_slots = 0;
    const uint32_t* slot_gu_off = nullptr;   // n_slots entries
    const uint32_t* slot_dn_off = nullptr;   // n_slots entries
    float* x = nullptr;                      // [8][2048] rows ingested
    ExpertGroup* groups = nullptr;           // [64] built by the ingest kernel
    int32_t* n_groups = nullptr;             // [2]
    float* parts = nullptr;                  // [64][2048] expert outputs, index t * 8 + k
    PeerCurrent* cur = nullptr;
    unsigned int* arrive = nullptr;          // scatter arrival counter (self-resetting)
    uint8_t codec = 0;
};

// Main card. T rows of `mixed` (T x 2048 floats) and the planner's descriptors go into the block; the doorbell is stored last.
// With no groups (n_groups[0] <= 0) nothing is published and layer_ring[layer] becomes 0 (the layer's combine never waits).
void launch_peer_publish(const PeerLink& link, PeerCtl* ctl, int layer, const float* mixed, int T, const PeerGroupDesc* groups,
                         const int32_t* n_groups, const uint8_t* peer_mask, cudaStream_t stream);

// Peer card.
void launch_peer_ingest(const PeerExec& exec, int T, cudaStream_t stream);
void launch_peer_scatter(const PeerExec& exec, cudaStream_t stream);

// Main card. R[t] += combine(...), bit for bit what win_combine (window_ops.hpp) computes, except that the slots named in peer_mask[t] come from
// the ring block after the wait for the layer's ring. A wait that gives up counts in ctl->timeouts and leaves that row's R untouched.
void win_combine_peer(const float* parts, const float* top_w, const float* sh_out, const float* sh_router, const float* inject, float* R, int T,
                      const PeerLink& link, PeerCtl* ctl, int layer, const uint8_t* peer_mask, unsigned long long wait_ns, cudaStream_t stream);

// Queries the attributes of the four kernels, which makes their code load now (a lazy first launch would queue behind a running kernel).
bool preload_peer_kernels(std::string& err);

}  // namespace bfuzed::peer
