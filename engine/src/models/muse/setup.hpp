#pragma once
// From the words of a start to what the model and its port are made with: which cards, how many requests, how long a conversation, and so how much has to fit beside the weights. Byte counts alone, no card is
// asked for anything: a start (run.cpp) and the plan that says what a start would take (plan.cpp) go by the same rules.
#include "config/engine_config.hpp"
#include "config/gpu_select.hpp"
#include "memory/memory_contract.hpp"
#include "memory/memory_now.hpp"
#include "models/muse/batch_port.hpp"
#include "models/muse/port.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::muse {
// The cards of --gpu. A second card that nobody named is used when the main one cannot hold the model, or when it is the main one's equal and free (`extra`): prompts are then read in little more than half the time,
// several requests get more, and one reply loses nothing. A slower card beside one that holds the model would slow every reply.
struct ChosenCards {
    std::vector<gpu::GpuCard> visible;                        // read when it is empty
    bool known = false;                                       // whether that list can be trusted
    gpu::GpuChoice choice;                                    // to be applied before the first CUDA call: the process then sees these cards alone, the main one as device 0
    SplitConfig split;                                        // by those numbers
    bool extra = false;
};
bool choose_cards(const std::string& text, const std::string& file, ChosenCards& out, std::string& err);

struct OnMainCard {                                           // bytes
    uint64_t free = 0;                                        // at first, by the runtime's count
    uint64_t limit = 0;                                       // the most that the engine may take; 0: all
    uint64_t spare = 0;                                       // borrowed for a while now and then
    uint64_t drafter = 0;                                     // its weights, which are there already; 0: there is none
    bool pages = false;                                       // CardFree::pages
};
struct Setup {
    int asked = 0;                                            // requests at once, by --parallel; 0: nobody said
    bool several = false;                                     // `batch`, if the weights allow it (several_at_once); else `one`
    PortConfig one;
    BatchPortConfig batch;
    ModelConfig model;                                        // with what has to fit beside the weights; where its checksums are is not in it
};
// `context`: tokens; 0: what fits on the card.
Setup setup(const config::EngineConfig& c, const SplitConfig& split, int64_t context, const OnMainCard& card);

// The server answers several requests at once, as many as fit: a slot without a conversation takes no memory. But a lossless file with parts in RAM comes over the bus in every window, and one request with the two
// clocks gets more out of that than several without them: there several run only if somebody asks for them.
inline bool several_at_once(const Setup& s, const ModelInfo& m, bool drafter) { return s.several && (s.asked || !drafter || m.level != kLevelLossless || !m.ram_bytes); }

// --fast-prefill for a file of this level. By itself only where nobody can measure what it costs: the compression to fewer than 5 bits a weight moves the replies a hundred times as far.
bool fast_prompt(config::FastMode asked, uint32_t level);
// --fast-decode. By itself only where it brings much, too: on cards whose integer units, which unpack the weights, hold a window back and not the memory (compute capability 8.0 to 8.8). `compute`: ten times the major
// number and the minor one of every card that has layers.
bool fast_replies(config::FastMode asked, uint32_t level, const std::vector<int>& compute);

uint64_t ram_floor(const config::EngineConfig& c, uint64_t total = host_total_now());            // what of so much RAM stays free (--ram-reserve)

// RAM. A card reads the word table (in BF16) and the drafter's codebooks there, like the weights that find no room on it, so all of these are locked; `other` is what the program takes besides.
inline constexpr uint64_t kWordTable = static_cast<uint64_t>(kVocab) * kWidth * sizeof(uint16_t), kCodebooks = 208ull << 20;
struct RamLack {
    uint64_t bytes = 0;                                       // 0: it is enough
    bool locked = false;                                      // there is RAM, but the system lets one program lock less of it
};
RamLack ram_lack(const config::EngineConfig& c, const HostProbe& host, uint64_t read_by_cards, uint64_t other);

}  // namespace bfuzed::muse
