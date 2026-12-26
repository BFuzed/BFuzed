#pragma once
// What the second card is worth, decided at start-up: pure functions over a price model. Good for a yes / no decision, not for forecasting a rate.
#include <cstdint>
#include <string>

namespace bfuzed::peer {
struct PeerCardInfo {
    std::string name;
    double mem_gbps = 0;      // peak memory bandwidth; 0 = unknown
    uint64_t vram_free = 0;   // bytes free at planning time
};

struct PeerPlanInput {
    PeerCardInfo peer;
    uint64_t slot_bytes = 4513792;            // one expert slot of the peer's arena
    uint64_t reserve_bytes = 600ull << 20;    // left free on the peer card
    uint64_t buffers_bytes = 700ull << 20;    // the tier's own buffers
    int pairs = 40 * 256;                     // (layer, expert) pairs the peer may own
    int main_slots = 5729;                    // expert slots of the main card
    double base_step_ms = 4.9;                // decode step of a plain 5729-slot card
    double ping_base_us = 10.0;               // ring round trip = base + per_entry * rows back
    double ping_per_entry_us = 0.5;
    bool host_driven = true;                  // the driver thread rings the peer (not a kernel on the peer card)
    double peer_d2h_gbps = 25.0;              // peer card -> pinned host
    double base_prompt_gbps = 48.0;           // host -> main card, prompt path of a plain card
    double host_mem_gbps = 100.0;
    bool adaptive = true;                     // the placement follows the use counts
    bool prompt_share = false;                // the peer's experts reach the main card for prompts without a host detour
};

// One card or two for the decode of this machine: the per-step time of both set-ups from the card table and the planner's own numbers.
//   one card:  the experts the card cannot hold are RAM misses; a miss costs the expert's bytes over the host link of the main card
//   two cards: the second card holds the hottest of the experts outside the main card (no RAM misses for them); every layer that has an
//              expert on the second card is a ring, and a ring exposes ~9.7 us + (1 + expert read time on that card) us per expert of the layer
struct CardsInput {
    int total_experts = 10240;       // (layer, expert) pairs
    double main_experts = 0;         // experts the main card can hold at the requested context (fractions allowed)
    double peer_experts = 0;         // experts the second card can hold (its free memory over the expert slot)
    double avg_expert_bytes = 4.48e6;
    double main_gbps = 0, peer_gbps = 0;   // memory bandwidth of the cards, 0 = unknown
    double link_gbps = 0;            // effective host -> main card rate, 0 = unknown (the planner's own miss cost is used)
    int rows = 1;                    // rows of one decode step: 1 plain, the draft window otherwise
};

struct CardsPrediction {
    bool fits_one = false;           // the main card holds every expert: no RAM tier, no second card
    double misses_one = 0, misses_two = 0;   // RAM misses per step
    double rings = 0, per_ring_us = 0;       // ring layers per step and the exposed wait of one
    double ms_one = 0, ms_two = 0;           // predicted step time
    bool use_two = false;
    std::string line;                // the numbers, for the start line
};

CardsPrediction predict_cards(const CardsInput& in);

int peer_room_slots(const PeerPlanInput& in);                 // experts that fit in the peer card's free memory
double expected_misses(int main_slots, int kind);             // RAM misses per step; kind 0 = one row, 1 = 8-row window, 2 = 8 sequences

}  // namespace bfuzed::peer
