#pragma once
// What a start of the mixture-of-experts model comes to by byte counts alone: what has to lie on the card, how many experts fit beside it, how many of the others RAM takes, and what stays in the model file.
// The engine's start goes by the rules of the first part with what it measures on the way. plan_start() goes by the same ones with what the model file says of its sizes, so it can tell in a moment what a start
// would come to (--plan, the automatic context). Nothing here asks a card for anything.
#include "engine.hpp"
#include "memory/card_free.hpp"
#include "memory/memory_contract.hpp"
#include "memory/vram_budget.hpp"
#include "model_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
// ---- the rules ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

// What the driver takes beside the engine's own allocations:
//  - kFullCardReserveGiB, what the display driver keeps back once a card is nearly full: Windows (WDDM) does so as soon as less than about a quarter of a
//    large card stays free, at the first use of the memory that crosses that level, so it is not in the free memory the plan reads. Linux keeps nothing back.
//  - kWindowGraphsGiB, the device blob, the CUDA graphs, the window engine and the kernels they load; more with experts in RAM, whose windows have a miss path.
//  - kPinnedVramPerGiB, the page tables of the page-locked RAM on the card: none on Windows, 2 MiB for each GiB on Linux.
#ifdef _WIN32
inline constexpr double kFullCardReserveGiB = 0.75, kWindowGraphsGiB = 0.18, kPinnedVramPerGiB = 0.0;
#else
inline constexpr double kFullCardReserveGiB = 0.0, kWindowGraphsGiB = 0.27, kPinnedVramPerGiB = 2.0 / 1024.0;
#endif

// VRAM that goes away after the cache's slot pool is sized, GiB: the parts above, and the drafters.
double post_cache_reserve_gib(const EngineConfig& cfg);
// Rows of the widest batch window.
int engine_batch_rows(const EngineConfig& cfg, bool all_resident);
// The VRAM that the rows past 8 of that window take after the cache is sized, GiB.
double batch_rows_extra_gib(const EngineConfig& cfg, int rows, bool with_logits, bool exl3);
// The rows a plan gives that window: all of them when every expert stays in VRAM beside it and a full KV cache (`whole`), kBatchRoomyRows when that holds beside a conversation of kBatchRoomyTokens, else the fewest.
// `in`: without the rows past 8, and with the margin that stays free.
int plan_batch_rows(const EngineConfig& cfg, VramInputs in, bool exl3, int second_card, bool& whole);

struct ExpertClassBudget {                                    // the experts of a file in slots of a few sizes
    int n_classes = 1;
    uint64_t max_stride = 0;                                  // of the largest slot
    uint64_t total_cls_bytes = 0;                             // of all experts in their slots
    uint64_t avg_bytes = 0;
};
ExpertClassBudget expert_class_budget_from_sizes(const std::vector<uint64_t>& bytes, uint64_t max_stride);           // max_stride 0: the largest of them
bool read_expert_class_budget(const std::string& model_path, bool want_mtp, ExpertClassBudget& out);                 // from the file's table
bool read_expert_table(const std::string& model_path, bool want_mtp, std::vector<BFuzedExpertEntry>& out);

// What plan_vram() is asked once the weights that have to be there are on the card and `free_gib` is left; `pinned_gib`: the RAM that will at most be page-locked, `second_card`: experts that another card holds.
struct CardInputs {
    VramInputs in;
    double stage_gib = 0, tables_gib = 0;                     // of in.post_cache_gib: the staging of the KV cache, the page tables of locked RAM
    int acc_groups = 64;                                      // of the prompt's part of that staging
    int batch_rows = 8;                                       // of the widest batch window (choose_batch_rows)
    bool resident = false;                                    // it is the whole one
};
CardInputs card_inputs(const EngineConfig& cfg, const ExpertClassBudget& experts, double free_gib, double pinned_gib, int prefill_chunk, bool exl3, int second_card);
// The widest batch window, once it is known what the engine may take (card.in.desktop_margin_gib: --vram can leave it less than the card has free). From then on its rows past 8 are counted in card.in.
void choose_batch_rows(CardInputs& card, const EngineConfig& cfg, bool exl3, int second_card);

// Whether `cap` bytes of the card are enough for what this plan cannot do without. `held`: what the engine has there already, for the words.
MustsResult vram_musts(const VramInputs& in, uint64_t free, uint64_t held, uint64_t cap);

struct RamNeeds {                                             // bytes that a start cannot do without
    uint64_t experts = 0;                                     // the spare places; experts that do not fit in RAM can stay in the model file
    uint64_t cold = 0;                                        // the KV cache that does not fit on the card
    uint64_t other = 0;                                       // the word table, caches, what comes later
};
uint64_t spare_experts_ram(const ExpertClassBudget& experts, uint64_t stride, uint64_t pool_bytes, int spare_slots);
MustsResult ram_musts(const RamNeeds& n, uint64_t cap, uint64_t pinned);

// Experts that a pool of `pool_bytes` on the card (16 slots of it are scratch) and a second card leave outside.
uint64_t experts_outside(const ExpertClassBudget& experts, uint64_t total, uint64_t pool_bytes, uint64_t second_card);
// How many of `outside` RAM takes beside the spare places, the cold KV and `other`; the coldest of the rest stay in the model file.
uint64_t experts_in_ram(const ExpertClassBudget& experts, uint64_t outside, uint64_t pool_bytes, int spare_slots, uint64_t cold, uint64_t other, const RamBudget& ram);

// ---- a start without the start ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

struct StartSizes {                                           // what the model file says
    bool mtp = false;                                         // with the layer of the MTP head
    RamNeedBase base;
    ExpertClassBudget experts;
    DenseRawProbe dense;
    uint64_t expert_bytes = 0;                                // of all experts by themselves, without what their slots are larger
    bool exl3 = false;                                        // how the experts are stored
};
bool read_start_sizes(const std::string& model_path, bool mtp, StartSizes& out);

struct StartFacts {                                           // of the computer, before anything of this engine is there
    CardFree card, second;                                    // second.total 0: there is none
    HostProbe host;
    bool sm86 = false;                                        // the main card is one of compute capability 8.6
};
StartFacts start_facts(const EngineConfig& cfg);              // of this process' cards (the runtime answers)

struct PlannedStart {
    enum class Short { None, Vram, Ram };
    bool fits = false;
    std::string why;                                          // when it does not: the words of the refusal
    Short of = Short::None;
    uint64_t short_bytes = 0;                                 // so much more would do, as far as it is known
    bool locked = false;                                      // Forecast::locked
    SpecMode draft = SpecMode::NONE;                          // the drafter that finds room
    bool draft_reads_file = false;                            // there is none, though there is room for it: every row of drafts would wait for experts in the model file (config/spec_auto.hpp)
    VramPlan vram;
    uint64_t held = 0;                                        // on the card beside the pool: the dense weights, buffers, the encoder of pictures
    uint64_t dense = 0;                                       // of that, weights
    uint64_t behind = 0;                                      // what comes there behind the plan: kernels, graphs, the drafter, the staging of the KV cache; without what the driver keeps back
    uint64_t pool = 0;                                        // on the card, for experts and conversations
    uint64_t second_held = 0;                                 // on the second card: places that each take the largest expert, and its buffers
    uint64_t free = 0;                                        // of the card at first, by the count that the plan goes by
    uint64_t on_card = 0, on_second = 0, in_ram = 0, in_file = 0;                      // experts
    uint64_t ram_other = 0, ram_cold = 0, ram_spare = 0;      // bytes of RAM beside the experts there
    RamBudget ram;
};
PlannedStart plan_start(const EngineConfig& cfg, const StartSizes& s, const StartFacts& f);

// The context of a start for which nobody has named one: the longest of these with which the drafter stays and no more experts have to be read from the model file than with the shortest. An unused length costs
// no room on the card (the KV cache is taken as a conversation grows), only the RAM that is kept ready for the experts it would push out.
inline constexpr int kAutoContexts[] = {131072, 65536, 32768};
int auto_context(const EngineConfig& cfg, const StartSizes& s, const StartFacts& f);

}  // namespace bfuzed
