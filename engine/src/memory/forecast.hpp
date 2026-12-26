#pragma once
// What a start would come to, for --plan (memory/reports.hpp). Each family of models answers by the rules of its own start (models/qwen/plan.cpp, models/muse/plan.cpp). What is found by asking the same question
// again with other words, such as the longest context that fits, is the same for both and lies in memory/reports.cpp.
#include "config/engine_config.hpp"
#include "memory/plan_facts.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
struct Forecast {                                             // sizes in bytes
    enum class Short { None, Vram, Ram };
    bool fits = false;
    std::string why;                                          // when it does not: finished sentences
    Short of = Short::None;                                   // what there is too little of
    uint64_t short_bytes = 0;                                 // and how much; 0: not known
    bool locked = false;                                      // RAM is there, but the system lets one program lock less of it
    int64_t context = 0;                                      // of one request, the reply included
    int parallel = 0;                                         // requests at once, at most
    std::string spec = "none";                                // the drafter: "dflash2", "mtp", "none"
    std::string no_draft;                                     // why there is none although it would be wished for
    bool fast_prefill = false, fast_decode = false;
    bool whole = false;                                       // every weight lies on a card, also while a conversation of the whole context is there
    uint64_t conversation_fixed = 0, conversation_full = 0;   // of one request: whatever its length, and all of it when the context is full
    struct Card {
        int index = 0;                                        // as nvidia-smi numbers it
        std::string name;
        uint64_t total = 0, free = 0, weights = 0, conversations = 0, buffers = 0, left = 0;                             // conversations: the room for them
    };
    std::vector<Card> card;                                   // the main one first
    uint64_t ram_free = 0, ram_weights = 0, ram_engine = 0;   // engine: beside the weights
    uint64_t disk_weights = 0;                                // that stay in the model file and are read when they are needed
    uint64_t vision_vram = 0, vision_ram = 0, vision_picture = 0;                      // what pictures take: always; of the card while one is read
};

class Forecaster {
public:
    virtual ~Forecaster() = default;
    virtual Forecast with(const config::EngineConfig& c) = 0; // milliseconds
    virtual bool fits(const config::EngineConfig& c) { return with(c).fits; }                                             // the same, where nothing else is asked
    virtual uint64_t token_bytes(const KvForms& kv) const = 0;                         // of one more token of a conversation
    uint64_t weights = 0;                                     // of the model
};

}  // namespace bfuzed
