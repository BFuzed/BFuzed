#pragma once
// What is free on a card, for a plan that wants to stay on it.
//
// On Windows (and WSL2) the driver lets every program take more than the card has and moves memory to RAM and back when it is full; a window then takes up to ten times as long. Two numbers say how much is free,
// and neither is enough alone:
//   own    what the runtime lets this process take (cudaMemGetInfo). A program that has just started gets the same number whatever others hold.
//   card   what nobody holds, by the driver's own count (NVML).
// With models that fill the card, replies are as fast as they can be while more than about 1.1 GiB of `card` stays free, and many times slower below.
// Elsewhere an allocation fails when the card is full, and both numbers are the runtime's.
//
// The smaller of both.
#include <algorithm>
#include <cstdint>
#include <string>

namespace bfuzed {
struct CardFree {
    uint64_t own = 0, card = 0, total = 0;
    bool pages = false;                                       // the driver moves the memory of a full card
};
bool driver_pages();                                          // whether the driver moves the memory of a full card: on Windows, and under WSL2, whose driver is the one of Windows
bool card_free(CardFree& f);                                  // of the current card; false: the runtime does not answer. About 20 microseconds
// What this process holds of a card, as the system counts it: everything, the runtime's own memory included. 0: it does not say.
uint64_t card_held(int device);
std::string card_address(int device);                         // on the PCI bus: "0000:01:00.0"

inline constexpr uint64_t kCardKeeps = 1280ull << 20;         // `card` that stays free while the engine works
inline constexpr uint64_t kOwnKeeps = 1536ull << 20;          // `own` that stays free

// One number for rules that are written for `own` and leave kOwnKeeps of it. `reserve`: of `own` the driver keeps some back once the card is nearly full, which `card` never shows; a plan that counts it says how much.
inline uint64_t free_by_both(const CardFree& f, uint64_t reserve = 0) { return f.pages ? std::min(f.own, f.card + (kOwnKeeps - kCardKeeps) + reserve) : f.own; }

// What comes behind a plan and that it does not count: kernels and their working memory, graphs. The two counts see it differently: `card` from its first use on, `own` as soon as the runtime has set it aside.
struct ByCount { uint64_t own = 0, card = 0; };

// What a plan may still take. `less`: so much less than wished stays free.
inline uint64_t room_on_card(const CardFree& f, ByCount later = {}, ByCount less = {}) {
    const auto left = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
    const uint64_t own = left(f.own, kOwnKeeps - less.own + later.own), card = left(f.card, kCardKeeps - less.card + later.card);
    return f.pages ? std::min(own, card) : own;
}

}  // namespace bfuzed
