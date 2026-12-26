// Card-table pricing of the second card (peer_plan.hpp).
#include "peer/peer_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bfuzed::peer {
namespace {
constexpr int kReplaySlots[3] = {2000, 3500, 5729};
// RAM misses per step at the replay points, per kind
constexpr double kReplayMisses[3][3] = {{46.6, 17.2, 4.9}, {321.0, 124.9, 32.5}, {704.0, 277.8, 71.4}};
constexpr double kRows[3] = {1, 8, 8};
constexpr double kBaseStepAt5729[3] = {4.9, 12.7, 15.6};   // ms
constexpr double kMissUs = 90.0;                           // cost of one RAM miss
constexpr int kPlainSlots = 5729;

// Share of the misses of the card that the peer's experts take away, for a cover c (peer experts / experts outside the main card).
double removed_fraction(double c) {
    if (c <= 0) return 0;
    if (c < 0.4) return 2 * c;
    if (c < 0.8) return 0.8 + 0.35 * (c - 0.4);
    return std::min(1.0, 0.94 + 0.3 * (c - 0.8));
}

struct Gain {
    double lo, hi;
};

Gain price(const PeerPlanInput& in, double cover, int kind) {
    const double m = expected_misses(in.main_slots, kind);
    const double m_ref = expected_misses(kPlainSlots, kind);
    const double removed = m * removed_fraction(cover);
    const double sel = 320 * kRows[kind];   // selections per step
    const double stat = 0.19 * sel * (1 + 0.4 * std::max(0, kPlainSlots - in.main_slots) / 1000.0);   // static placement
    const double entries = in.adaptive ? std::min(sel, 1.3 * removed) : std::min(sel, stat * std::min(1.0, cover + 0.3));
    const double rings = 40 * (1 - std::exp(-entries / 50));
    const double per_ring = rings > 0 ? entries / rings : 0;
    const double bw = in.peer.mem_gbps > 0 ? in.peer.mem_gbps : 448;
    const double rtt = in.ping_base_us + in.ping_per_entry_us * per_ring;          // us
    const double peer_work = 3 + per_ring * 4.48e6 / (0.75 * bw * 1e3);            // us: one expert is 4.48 MB, read at 75 % of the peak
    const double own = kind == 0 ? 20 : 60;   // us of the main card's own work that hides a ring
    const double floor_us = 4.5;               // the least a ring exposes
    const double exposed_ring = floor_us + std::max(0.0, rtt + peer_work - own - floor_us);
    const double exposed_ms = rings * exposed_ring / 1000;
    const auto gain = [&](double ov) {   // ov: how much of a miss is exposed (half / all)
        const double base = kBaseStepAt5729[kind] * (in.base_step_ms / 4.9) + (m - m_ref) * kMissUs / 1000 * ov;
        const double saved = removed * kMissUs / 1000 * ov;
        return 100 * (base / std::max(0.1 * base, base - saved + exposed_ms) - 1);
    };
    const double a = gain(0.5), b = gain(1.0);
    return {std::min(a, b), std::max(a, b)};
}

}  // namespace

CardsPrediction predict_cards(const CardsInput& in) {
    CardsPrediction r;
    const double total = std::max(1, in.total_experts);
    r.fits_one = in.main_experts >= total;
    const int kind = in.rows <= 1 ? 0 : 1;
    const double bw_main = in.main_gbps > 0 ? in.main_gbps : 1792;
    // the step without misses: about half of it follows the main card's memory bandwidth
    const double step_base = kBaseStepAt5729[kind] * (0.45 + 0.55 * 1792.0 / bw_main);
    // A miss costs the expert's transfer over the main card's host link, a share of it again for the write-back of the slot it evicts and for the
    // stall of the step that waits for it.
    const double pay_us = in.link_gbps > 0 ? in.avg_expert_bytes / (in.link_gbps * 1e3) : kMissUs;
    const double miss_us = 1.3 * pay_us + 80.0;
    const double exposed = 1.0;
    if (r.fits_one) {
        r.ms_one = r.ms_two = step_base;
        return r;
    }
    // the replay table is in slots of a 10240-expert model
    const double equiv_slots = std::min(total, in.main_experts) / total * 10240.0;
    // the replay table is of a short prompt; a longer one misses more, so the table is scaled up (a miss costs far more than a ring, so little depends on it)
    r.misses_one = 1.4 * expected_misses(static_cast<int>(equiv_slots), kind);
    r.ms_one = step_base + r.misses_one * miss_us / 1000.0 * exposed;

    const double outside = std::max(1.0, total - in.main_experts);
    const double c = std::min(in.peer_experts, outside);
    const double cover = c / outside;
    r.misses_two = r.misses_one * (1.0 - removed_fraction(cover));
    // the share of the routed selections the second card serves: the experts ranked right after the main card's, hot to cold (H(x) = x^0.465
    // fits "the coldest 43 % of the experts take 14.6 % .. 37 % of the selections")
    const double x0 = std::min(1.0, in.main_experts / total), x1 = std::min(1.0, (in.main_experts + c) / total);
    const double share = std::max(0.0, std::pow(x1, 0.465) - std::pow(x0, 0.465));
    const double sel = 8.0 * std::pow(static_cast<double>(std::max(1, in.rows)), 0.64);   // distinct experts one layer asks for
    const double p_ring = 1.0 - std::pow(1.0 - share, sel);
    const double k = p_ring > 1e-9 ? sel * share / p_ring : 0;
    // One ring: the main card publishes, the second card runs ingest -> gu -> dn -> scatter and the
    // main card's combine sees the result. The main card waits only for what its own expert work does not cover.
    const double bw_peer = in.peer_gbps > 0 ? in.peer_gbps : 1792;
    const double read_us = in.avg_expert_bytes / (0.75 * bw_peer * 1e3);                          // one expert on the second card
    const double extra_rows = static_cast<double>(std::max(1, in.rows) - 1);
    const double path_us = 10.5 + 8.2 + k * read_us + 5.2 + 1.67 * extra_rows;                    // publish -> combine sees the rows
    const double own_us = (13.1 + 2.2 * extra_rows) * (1792.0 / bw_main);                         // the main card's own last expert kernel ends
    r.rings = 40.0 * p_ring;
    r.per_ring_us = std::max(4.0, path_us - own_us);
    r.ms_two = step_base + r.misses_two * miss_us / 1000.0 * exposed + r.rings * r.per_ring_us / 1000.0;
    r.use_two = r.ms_two < 0.97 * r.ms_one;
    return r;
}

int peer_room_slots(const PeerPlanInput& in) {
    if (in.slot_bytes == 0 || in.peer.vram_free <= in.reserve_bytes + in.buffers_bytes) return 0;
    return static_cast<int>((in.peer.vram_free - in.reserve_bytes - in.buffers_bytes) / in.slot_bytes);
}

double expected_misses(int main_slots, int kind) {
    kind = std::max(0, std::min(kind, 2));
    const double s = static_cast<double>(std::max(1, main_slots));
    const int i = s < 3500 ? 0 : 1;   // segment 0 also extrapolates below 2000, segment 1 above 5729
    const double t = (s - kReplaySlots[i]) / static_cast<double>(kReplaySlots[i + 1] - kReplaySlots[i]);
    const double lo = std::log(kReplayMisses[kind][i]), hi = std::log(kReplayMisses[kind][i + 1]);
    return std::max(0.1, std::exp(lo + (hi - lo) * t));
}

}  // namespace bfuzed::peer
