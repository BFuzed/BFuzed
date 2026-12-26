#pragma once
// The engine side of the adaptive placement: every `every` cycles, at the quiescent point at the top of a cycle, the experts' decayed use counts
// are read, the planner (peer_swap.hpp) picks which experts neither card holds should replace the peer's least used ones, the experts are moved
// and the tables are updated. Outputs do not change (an expert gives the same rows on either card).
//
// The peer's experts have no RAM copy: the leaving expert is written into the RAM pool slot the incoming one leaves, and the cache's tables
// (RAM index, location, holder) are switched, so every expert is in exactly one place.
#include <cstdint>
#include <string>
#include <vector>

#include "expert_cache.hpp"
#include "model_loader.hpp"
#include "peer/peer_scrub.hpp"
#include "peer/peer_swap.hpp"
#include "peer/peer_tier.hpp"

namespace bfuzed::peer {
struct PeerAdaptOptions {
    int every = 128;      // cycles between rounds; 0 = off
    int max_swaps = 8;    // per round
};

class PeerAdapt : public SwapIo {
public:
    // d_peer_slot: the planner's device table (gid -> peer slot, -1 = none) that is kept in step with the placement. `scrub` may be null.
    void init(PeerTier& peer, ExpertCache& cache, const LoadedModel& model, PeerPlacement placement, int32_t* d_peer_slot, PeerScrub* scrub,
              const PeerAdaptOptions& options);
    // The experts that no round moves (hold[gid] != 0): those the second card has a copy of while their home is the main card or RAM.
    void set_hold(std::vector<uint8_t> hold) { hold_ = std::move(hold); }
    bool due(int32_t cycle) const { return opt_.every > 0 && cycle >= next_ && peer_ != nullptr; }
    // PRECONDITION: the device is idle. Returns the number of swaps made, or -1 with `err` (swaps made before the failure stay applied).
    int round(int32_t cycle, std::string& err);

    uint64_t rounds() const { return rounds_; }
    uint64_t swaps() const { return swaps_; }
    const PeerPlacement& placement() const { return placement_; }

    // SwapIo
    bool read_incoming(int gid, std::vector<uint8_t>& blob, uint32_t& gu_off, uint32_t& dn_off, std::string& err) override;
    bool take_outgoing(int gid, const void* blob, uint32_t bytes, std::string& err) override;
    uint32_t blob_bytes(int gid) const override;

private:
    PeerTier* peer_ = nullptr;
    ExpertCache* cache_ = nullptr;
    const LoadedModel* model_ = nullptr;
    PeerPlacement placement_;
    int32_t* d_peer_slot_ = nullptr;
    PeerScrub* scrub_ = nullptr;
    std::vector<uint8_t> hold_;
    PeerAdaptOptions opt_;
    int32_t next_ = 0;
    uint64_t rounds_ = 0, swaps_ = 0;
    ExpertCache::TierSnapshot snap_;
    int in_gid_ = -1;   // the swap in progress: the incoming expert and the RAM pool slot it leaves
    int in_ram_ = -1;
};

}  // namespace bfuzed::peer
