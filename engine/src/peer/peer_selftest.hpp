#pragma once
// The start-up bit-compare of the second card against the main card, and the check of the bounded wait.
#include <cstdint>
#include <string>
#include <vector>

#include "peer/peer_tier.hpp"

namespace bfuzed::peer {
// Where the experts of the check come from: the model file.
class ExpertBlobSource {
public:
    virtual ~ExpertBlobSource() = default;
    virtual int count() const = 0;
    virtual bool read(int index, std::vector<uint8_t>& blob, uint32_t& gu_off, uint32_t& dn_off, std::string& err) = 0;
};

struct PeerCheckOptions {
    int n_experts = 12;       // experts under test, at least 8 (a row routes to 8 distinct experts)
    int windows = 6;
    uint64_t seed = 1;
    uint32_t ring_base = 0;   // first ring number is next_ring(ring_base)
    int main_device = 0;
};

// Every window is computed twice from the same inputs on the main card: with all experts on the main card, and with a random share of them
// computed by the peer through the real ring path. The outputs must agree bit for bit, and so must the peer's raw result rows against the
// reference. The peer's slots [0, n_experts) are used and overwritten (the caller refills them afterwards). `report` gets one line per problem and a
// summary line, each ending in '\n'.
bool peer_check(PeerTier& peer, ExpertBlobSource& src, const PeerCheckOptions& opt, std::string& report);

}  // namespace bfuzed::peer
