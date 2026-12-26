#pragma once
// Which layers of a dense model run on which card. A card takes one run of consecutive layers with their caches, and the rows of a window cross from card to card (dense/link.hpp).
// The main card, the first one named, also holds what belongs to no layer: the head, the drafter, the sampling. Pure host code, a function of byte counts.
//
// A window passes through all layers one after the other, so its time is the sum of the cards' times. Hence:
//   1. the least time of one window: of cards with different speed the faster one takes the layers it can hold, and a card that nothing needs stays out; what no card can hold streams
//      from RAM, over the bus of the card whose layers they are;
//   2. of all cuts that take a window at most 3 % longer than that, the one with the shortest longest stage: it lets two windows (of two requests, or of a prompt) overlap best. On equal
//      cards every cut gives one request the same speed, so there it is the even one.
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::dense {
inline constexpr size_t kMaxCards = 8;

// GB/s at which a card goes through the weights in a window of 16 rows. Its memory reads them while its cores unpack and multiply them, about six weights a cycle in an SM and eight and a half from
// compute capability 12 on, and neither is free while the other works: the two times add up as the sides of a right angle do. Right to a tenth.
// `sm_ghz`: its SMs times their clock, 0: unknown, then the memory counts alone; `major`: its compute capability; `bytes`: of a weight in the file.
double window_speed(double memory_gbps, double sm_ghz, int major, double bytes);

struct SplitCard {
    int device = 0;
    uint64_t room = 0;                                        // bytes for layers and their caches: what is free, less a margin and what the card holds beside them
    double speed = 0;                                         // of a window there, GB/s; 0: unknown, as the fastest one named
    double bus = 0;                                           // of its link to RAM, GB/s; 0: nothing streams
    uint64_t beside = 0;                                      // bytes a window reads on this card beside the layers (the head, the drafter)
};
struct SplitLayer {
    uint64_t weights = 0, movable = 0;                        // of the weights, what may lie in RAM (dense/place.hpp)
    uint64_t cache = 0;                                       // for the context asked for
};
struct Stage {
    int device = 0;
    int first = 0, last = 0;                                  // layers [first, last)
    uint64_t weights = 0, cache = 0;
    uint64_t in_ram = 0;                                      // bytes of the weights that have to stream
    uint64_t spare = 0;                                       // room left on the card
};
struct Split {
    std::vector<Stage> stage;                                 // in the order of the cards: the main one first, then those that got a layer
    double ms = 0;                                            // of a window by the cards' speeds
    std::string error;
};

Split split_layers(const std::vector<SplitLayer>& layers, const std::vector<SplitCard>& cards);

// For two sizes of the caches. The fast card would be filled to the brim, and then it is its room that bounds the conversations, however much is left on the others: so `wished`, the layers with larger
// caches (empty: none), counts where nothing has to stream for them and a window takes at most a tenth longer; else `least`. `alone`: the main card by itself where it holds everything with `least`.
Split split_layers(const std::vector<SplitLayer>& least, const std::vector<SplitLayer>& wished, const std::vector<SplitCard>& cards, bool alone);

}  // namespace bfuzed::dense
