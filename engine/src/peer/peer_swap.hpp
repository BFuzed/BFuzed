#pragma once
// Adaptive placement of the second card's experts: which experts the peer should give up for hotter ones, the gid -> slot tables, and the
// move itself. An expert gives the same rows on either card, so a swap changes speed only, never results.
#include <cstdint>
#include <string>
#include <vector>

#include "peer/peer_tier.hpp"

namespace bfuzed::peer {
// gid = layer * 256 + expert.
struct PeerSwap {
    int gid_in = -1;    // comes to the peer
    int gid_out = -1;   // leaves it
    int slot = -1;      // the peer slot of gid_out (gid_in takes it over)
    float gain = 0;     // usage(in) - usage(out)
};

struct SwapInput {
    int n_gid = 41 * 256;
    const float* usage = nullptr;            // decayed use count per gid
    const int32_t* main_slot = nullptr;      // the main card's VRAM slot per gid, -1 = it does not hold the expert
    const int32_t* peer_slot = nullptr;      // the peer's slot per gid, -1 = none
    const uint8_t* hold = nullptr;           // optional: 1 = must not move (a copy is in flight)
    const uint8_t* cand_slot_cls = nullptr;  // optional size classes (class 0 = largest, 255 = ineligible): class of the slot a candidate would leave behind
    const uint8_t* exp_cls = nullptr;        //   ... and of every expert; the victim fits when cand_slot_cls[in] <= exp_cls[out]
    int movable_gids = 40 * 256;             // gids from here up (the drafter's layer) never move
    int max_swaps = 96;
    float min_gain = 1.5f;                   // a swap must gain at least this much usage
    float min_count = 2.0f;                  // a candidate must have been used at least this much
};

// Best swaps first. All comparisons are in binary32.
std::vector<PeerSwap> plan_peer_swaps(const SwapInput& in);

// The gid -> peer slot table and its inverse.
class PeerPlacement {
public:
    void init(int n_gid, int n_slots);                 // everything unplaced
    bool fill(const std::vector<int>& gids);           // gid i goes to slot i; false when too many, out of range or placed twice (the table is then abandoned)
    int slot_of(int gid) const { return slot_of_[static_cast<size_t>(gid)]; }   // -1 = not on the peer
    int gid_of(int slot) const { return gid_of_[static_cast<size_t>(slot)]; }   // -1 = empty
    const std::vector<int32_t>& slots() const { return slot_of_; }
    int held() const { return held_; }                 // experts placed by fill()
    void apply(const PeerSwap& s);                     // no validation

private:
    std::vector<int32_t> slot_of_;
    std::vector<int32_t> gid_of_;
    int held_ = 0;
};

// Where the bytes of a swap come from and go to (the engine keeps the leaving expert in the RAM pool slot the incoming one leaves).
class SwapIo {
public:
    virtual ~SwapIo() = default;
    virtual bool read_incoming(int gid, std::vector<uint8_t>& blob, uint32_t& gu_off, uint32_t& dn_off, std::string& err) = 0;
    virtual bool take_outgoing(int gid, const void* blob, uint32_t bytes, std::string& err) = 0;   // keep the leaving expert's bytes safe
    virtual uint32_t blob_bytes(int gid) const = 0;                                                       // size of the expert's blob
};

// Performs the swaps in order on a quiescent peer (waits for it first). Stops at the first failure; earlier swaps stay applied.
bool execute_peer_swaps(PeerTier& peer, PeerPlacement& placement, const std::vector<PeerSwap>& swaps, SwapIo& io, std::string& err);

}  // namespace bfuzed::peer
