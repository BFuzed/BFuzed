#pragma once
// Which cards the engine uses. The text of --gpu is parsed, checked against the cards that are visible, and the process is narrowed to the chosen
// cards through CUDA_VISIBLE_DEVICES before the first CUDA call, so the main card is device 0 and the expert-tier card device 1.
//
//   (empty) = auto   the main card is the supported card with the highest memory bandwidth (then the newer one, then the most VRAM); the next supported
//                    card is kept as a candidate expert tier and the engine decides at start-up whether to use it (the model does not fit the main
//                    card AND two cards are predicted to be faster); unsupported cards are skipped silently
//   N                that card alone
//   A,B              exactly these cards: the first is the main card, the second holds experts (further ones stay idle)
// Card numbers are those of nvidia-smi, taken inside CUDA_VISIBLE_DEVICES when that is set.
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::gpu {
struct GpuCard {
    std::string token;        // its CUDA_VISIBLE_DEVICES spelling: an nvidia-smi number or a UUID
    int smi = -1;             // nvidia-smi number, -1 unknown
    std::string name;
    int cc_major = 0, cc_minor = 0;   // 0 = unknown
    double mem_gbps = 0;      // 0 = unknown
    double sm_ghz = 0;        // its SMs times the clock they keep under load, 0 = unknown
    uint64_t vram = 0;
    uint64_t vram_free = 0;   // at the time of the snapshot, 0 = unknown
    int pcie_gen = 0, pcie_width = 0;   // the best link the card and the slot allow (not the idle, powered-down one), 0 = unknown
};

struct GpuSpec {
    enum class Kind { Unset, List, Auto };
    Kind kind = Kind::Unset;
    std::vector<int> list;
};

struct GpuChoice {
    std::vector<int> cards;   // indices into the visible table, main card first
    bool auto_decide = false; // cards[1] is only a candidate: the engine decides whether it is used
    std::vector<std::string> notes;
    std::string warning;
    std::string error;        // non-empty: the choice failed (cards is then empty)
};

// "" -> Unset, "auto" -> Auto, "A,B,..." -> List of 1..3 digit numbers. A card listed twice is an error. On a failure `out` keeps the numbers parsed so far.
bool parse_gpu_spec(const std::string& text, GpuSpec& out, std::string& err);

bool gpu_supported(const GpuCard& c);   // sm_86, sm_89 or sm_120 (an unknown card is let through)

// `known` = false: neither the NVIDIA management library nor CUDA_VISIBLE_DEVICES could list the cards (the table is empty and unreliable).
GpuChoice choose_gpus(const GpuSpec& spec, const std::vector<GpuCard>& visible, bool known = true);

// Whether the second card shares the work although the main one could do without it: both are of one generation, their speeds for the model are within a tenth of each other, and no
// other program holds more than an eighth of the second one.
bool share_alike(const GpuCard& main, const GpuCard& second, double speed_main, double speed_second);

std::string visible_devices_for(const GpuChoice& c, const std::vector<GpuCard>& visible);   // tokens of the chosen cards, main first, each once; "" if a card is not in the table
std::string gpus_line(const GpuChoice& c, const std::vector<GpuCard>& visible);              // "RTX 4090 (nvidia-smi 1) main, ..." (explicit lists)
std::string card_label(const GpuCard& c, int index);                                         // "RTX 4090 (1)": name and nvidia-smi number
// PCIe payload rate of a link in GB/s (about 80 % of the raw rate); 0 when unknown
double pcie_effective_gbps(int gen, int width);

// The visible cards, from the management library and / or CUDA_VISIBLE_DEVICES. `known` tells whether the list can be trusted.
std::vector<GpuCard> read_visible_cards(bool& known);
// Sets CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES to the chosen cards. Before the first CUDA call. Does nothing when the list is empty.
void apply_gpu_choice(const GpuChoice& c, const std::vector<GpuCard>& visible);

}  // namespace bfuzed::gpu
