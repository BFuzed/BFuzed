#pragma once
// Where the weights of a level would lie in this computer, before it is loaded or even fetched: on the card, on a second one, in RAM, or on the drive, and what that means. An estimate by the engine's own rules
// from the memory that is there; nothing is measured, and no card is asked.
//
// A level is chosen for months. So it is judged by the computer and not by this minute, in which a game or another model may hold the card: by what is free when nothing else runs than a desktop, or by what is
// free now, whichever is more. That other programs are in the way at the moment is said beside it (in_the_way).
#include <cstdint>
#include <string>
#include <vector>

#include "server/model_files.hpp"

namespace bfuzed {
struct CatalogFamily;

// The memory that a model would find now. Whoever knows the cards hands it in: what is free, and what the engine that runs now would give back.
struct Room {
    struct Card {
        std::string name;                                     // "RTX 5090"
        uint64_t free = 0, total = 0;                         // bytes
    };
    std::vector<Card> cards;                                  // those that the engine would use, the main one first; empty: no card is known, and nothing is said
    uint64_t ram = 0, ram_total = 0;                          // free, all
    uint64_t lock = 0;                                        // of it, what a program may lock for a card (Windows: "shared GPU memory"); 0: the system has no such limit, or it is not known
};

struct Fit {
    bool known = false;                                       // false: there is no card to speak of
    uint64_t card = 0, second = 0, ram = 0, drive = 0;        // bytes of the weights that would lie there
    int percent = 0;                                          // of them, on the cards
    std::string word;                                         // "vram": all on the cards; "ram": the rest in RAM; "drive": a part is read from the drive all the time; "too_large"
    std::string text;                                         // "Fits in VRAM", "87 % in VRAM, rest in RAM: still fast"
    bool runs() const { return word != "too_large"; }
};
Fit fit(const Weights& w, const Room& room);
uint64_t card_room(const Room& room);                         // bytes of weights that find room on the cards together: the line at which a level begins to lie in RAM
Room calm(const Room& now);                                   // the same computer with nothing else running; whole steps of memory, so that not every breath of it is another answer
// "Other programs hold 29 GB of VRAM now. The figures are for a free GPU."; empty when none of these levels would lie otherwise now.
std::string in_the_way(const Room& now, const std::vector<Weights>& levels);

// Which level of a model suits this computer best, and why. `fits`: of its levels, in their order. -1: none runs here.
struct Recommended { int level = -1; std::string text; };
Recommended recommend(const CatalogFamily& family, const std::vector<Fit>& fits, const Room& room);

}  // namespace bfuzed
