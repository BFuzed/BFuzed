#pragma once
// The computer as a start would find it, without the runtime and without a word to a card: what a process that has just started could take of each card, and of RAM.
#include "config/gpu_select.hpp"
#include "memory/card_free.hpp"
#include "memory/memory_contract.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
struct PlanCard {
    int index = 0;                                            // as nvidia-smi numbers it
    std::string name;
    CardFree free;                                            // as card_free() says it right behind the first call of the runtime
};
struct PlanFacts {
    std::vector<PlanCard> card;
    HostProbe host;                                           // of the main card: the RAM that can be page-locked depends on it
    const PlanCard* of(int index) const {
        for (const PlanCard& c : card) if (c.index == index) return &c;
        return nullptr;
    }
};
// An address on the PCI bus as the system's own list of cards has it, whoever wrote it: "0000:01:00.0" (the driver writes the domain with eight digits).
std::string bus_address(const std::string& any);
// `main_card`: by its index, < 0: the first one. `instead_of`: a process whose memory counts as free, because it will have ended by then; 0: none.
PlanFacts plan_facts(int main_card, uint32_t instead_of);

}  // namespace bfuzed
