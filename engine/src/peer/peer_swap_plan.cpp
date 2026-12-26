// Swap planner and placement tables (peer_swap.hpp). No GPU calls.
#include <algorithm>

#include "peer/peer_swap.hpp"

namespace bfuzed::peer {
namespace {
struct Ranked {
    int gid;
    float usage;
};
}  // namespace

std::vector<PeerSwap> plan_peer_swaps(const SwapInput& in) {
    std::vector<PeerSwap> out;
    if (in.max_swaps <= 0 || in.usage == nullptr || in.main_slot == nullptr || in.peer_slot == nullptr) return out;

    std::vector<Ranked> cand, vict;
    const int n = std::min(in.n_gid, in.movable_gids);
    for (int g = 0; g < n; ++g) {
        const bool held = in.hold != nullptr && in.hold[g] != 0;
        if (in.peer_slot[g] >= 0) {
            if (!held) vict.push_back({g, in.usage[g]});
        } else if (in.main_slot[g] < 0 && !held && in.usage[g] >= in.min_count) {
            cand.push_back({g, in.usage[g]});
        }
    }
    // hottest candidates first, coldest victims first; ties keep ascending gid order
    std::stable_sort(cand.begin(), cand.end(), [](const Ranked& a, const Ranked& b) { return a.usage > b.usage; });
    std::stable_sort(vict.begin(), vict.end(), [](const Ranked& a, const Ranked& b) { return a.usage < b.usage; });

    if (in.cand_slot_cls == nullptr || in.exp_cls == nullptr) {
        const size_t m = std::min({cand.size(), vict.size(), static_cast<size_t>(in.max_swaps)});
        for (size_t i = 0; i < m; ++i) {
            const float limit = vict[i].usage + in.min_gain;
            if (cand[i].usage < limit) break;
            out.push_back({cand[i].gid, vict[i].gid, in.peer_slot[vict[i].gid], cand[i].usage - vict[i].usage});
        }
        return out;
    }

    // with size classes: a candidate takes the coldest victim that is big enough
    std::vector<char> used(vict.size(), 0);
    for (const Ranked& c : cand) {
        if (static_cast<int>(out.size()) >= in.max_swaps) break;
        const uint8_t need = in.cand_slot_cls[c.gid];
        if (need == 255) continue;
        for (size_t v = 0; v < vict.size(); ++v) {
            if (used[v]) continue;
            const float limit = vict[v].usage + in.min_gain;
            if (c.usage < limit) break;   // later victims are warmer: none can qualify
            if (in.exp_cls[vict[v].gid] < need) continue;
            used[v] = 1;
            out.push_back({c.gid, vict[v].gid, in.peer_slot[vict[v].gid], c.usage - vict[v].usage});
            break;
        }
    }
    return out;
}

void PeerPlacement::init(int n_gid, int n_slots) {
    slot_of_.assign(static_cast<size_t>(std::max(n_gid, 0)), -1);
    gid_of_.assign(static_cast<size_t>(std::max(n_slots, 0)), -1);
    held_ = 0;
}

bool PeerPlacement::fill(const std::vector<int>& gids) {
    if (gids.size() > gid_of_.size()) return false;
    for (size_t i = 0; i < gids.size(); ++i) {
        const int g = gids[i];
        if (g < 0 || static_cast<size_t>(g) >= slot_of_.size() || slot_of_[static_cast<size_t>(g)] >= 0) return false;
        slot_of_[static_cast<size_t>(g)] = static_cast<int32_t>(i);
        gid_of_[i] = g;
    }
    held_ = static_cast<int>(gids.size());
    return true;
}

void PeerPlacement::apply(const PeerSwap& s) {
    slot_of_[static_cast<size_t>(s.gid_out)] = -1;
    slot_of_[static_cast<size_t>(s.gid_in)] = s.slot;
    gid_of_[static_cast<size_t>(s.slot)] = s.gid_in;
}

}  // namespace bfuzed::peer
