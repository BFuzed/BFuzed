// Executing planned swaps on the peer card (peer_swap.hpp).
#include "peer/peer_swap.hpp"

namespace bfuzed::peer {
bool execute_peer_swaps(PeerTier& peer, PeerPlacement& placement, const std::vector<PeerSwap>& swaps, SwapIo& io, std::string& err) {
    if (!peer.wait_idle(err)) return false;
    std::vector<uint8_t> incoming, outgoing;
    for (const PeerSwap& s : swaps) {
        if (placement.gid_of(s.slot) != s.gid_out || placement.slot_of(s.gid_in) >= 0) {
            err = "peer swap: the placement changed under the plan";
            return false;
        }
        const uint32_t out_bytes = io.blob_bytes(s.gid_out);
        uint32_t gu = 0, dn = 0;
        // the incoming expert first: if it is unavailable nothing has moved yet
        if (!io.read_incoming(s.gid_in, incoming, gu, dn, err)) return false;
        // the leaving expert is made safe before its slot is overwritten
        outgoing.resize(out_bytes);
        if (!peer.read_expert(s.slot, outgoing.data(), out_bytes, err)) return false;
        if (!io.take_outgoing(s.gid_out, outgoing.data(), out_bytes, err)) return false;
        if (!peer.put_expert(s.slot, incoming.data(), incoming.size(), gu, dn, err)) return false;
        placement.apply(s);
    }
    return true;
}

}  // namespace bfuzed::peer
