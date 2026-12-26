#pragma once
// Where the parts of a dense model lie: on the card, or in pinned RAM, from where two slots on the card take them in turn in every window (dense/ring.hpp). Pure host code,
// a function of byte counts.
//
// A window reads every part once and in the same order, so a byte in RAM costs a window bytes / bus speed whichever byte it is. Three things are left to choose well: few bytes
// in RAM, small slots (they take room from the parts), and units spread evenly over the window, so that the bus works all the time the card computes.
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::dense {
struct Part {                                                 // listed in the order a window reads them
    int step = 0;                                             // the call of the window that reads it; parts of one step are read together
    uint64_t bytes = 0;
    bool movable = false;                                     // may lie in RAM
    bool own = false;                                         // on the card it has memory of its own, not a place in the model's block, so that it can leave while the engine runs
};

struct Place {
    int unit = -1;                                            // -1: on the card, `at` bytes from the start of the model's block, or in memory of its own; else in RAM, `at` bytes into this unit
    uint64_t at = 0;
};
struct Unit {                                                 // what one slot holds at a time
    int first = 0, last = 0;                                  // the steps that read it
    uint64_t bytes = 0;
    uint64_t at = 0;                                          // of its first byte in the RAM block; the units lie end to end in window order
};
struct Placement {
    std::vector<Place> part;                                  // as the list given
    std::vector<Unit> unit;                                   // unit k uses slot k mod kSlots
    uint64_t card_bytes = 0;                                  // the block on the card, without the slots
    uint64_t own_bytes = 0;                                   // beside it: the parts there that have memory of their own
    uint64_t slot_bytes = 0;                                  // of one slot (0: nothing in RAM)
    uint64_t ram_bytes = 0;
    std::string error;                                        // set: the parts do not fit, whatever lies in RAM
};

inline constexpr int kSlots = 2;
inline constexpr uint64_t kPartAlign = 4096;
inline constexpr uint64_t part_span(uint64_t bytes) { return (bytes + kPartAlign - 1) / kPartAlign * kPartAlign; }
inline constexpr uint64_t kOwnPiece = 2u << 20;               // the driver hands card memory out in pieces of so many bytes
inline constexpr uint64_t own_span(uint64_t bytes) { return (bytes + kOwnPiece - 1) / kOwnPiece * kOwnPiece; }

// `room`: what the parts and the slots may take on the card.
Placement place(const std::vector<Part>& parts, uint64_t room);

// The card gets fuller while the engine runs, or emptier: parts with memory of their own go to RAM, or come back (all flags by part).
// Which of them can go: those on the card, as far as a slot has room for them beside what their step has in RAM (`ram`) already.
std::vector<char> can_leave(const std::vector<Part>& parts, const std::vector<char>& ram, uint64_t slot_bytes);
// Of the parts in `from`, about `bytes` of card memory, spread evenly over the window: as few as make so many, or, not `at_least`, as many as make no more. If all of them are fewer, all.
std::vector<char> spread(const std::vector<Part>& parts, const std::vector<char>& from, uint64_t bytes, bool at_least);
// And what follows, with the slots that are there already.
Placement lay_out(const std::vector<Part>& parts, const std::vector<char>& ram, uint64_t slot_bytes);

}  // namespace bfuzed::dense
