#pragma once
// The cards' memory for conversations, counted in pieces of KvCache::kPiece. Pure host code. Every card holds the cells of its own layers, so a conversation needs room on all of
// them; the numbers of one card never help on another.
//
// A conversation holds what its cells take and is promised a little more: room for the next tokens of its reply. A new one enters when its prompt and its promise fit beside the
// promises of the running ones, first come first served; so the card is used for what is there, not for the longest reply every request might ask for. When the running ones
// have grown beyond their promises and nothing is left, conversations that only wait for a next turn go first, then the newest running one goes to RAM and comes back when
// there is room.
#include "dense/split.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace bfuzed::muse {
struct Pieces : std::array<int64_t, dense::kMaxCards> {       // on each card; those that are not there: 0
    template <class F>
    Pieces with(const Pieces& b, F&& f) const {
        Pieces r{};
        for (size_t i = 0; i < size(); ++i) r[i] = f((*this)[i], b[i]);
        return r;
    }
    Pieces operator-(const Pieces& b) const { return with(b, [](int64_t x, int64_t y) { return x - y; }); }
    bool within(const Pieces& room) const { return std::equal(begin(), end(), room.begin(), [](int64_t x, int64_t y) { return x <= y; }); }
};
inline Pieces least(const Pieces& a, const Pieces& b) { return a.with(b, [](int64_t x, int64_t y) { return std::min(x, y); }); }
inline Pieces most(const Pieces& a, const Pieces& b) { return a.with(b, [](int64_t x, int64_t y) { return std::max(x, y); }); }

struct Book {                                                 // of a slot
    Pieces held{};
    Pieces promised{};                                        // at least `held` of what a running conversation may count on
    bool running = false;                                     // false: its reply has ended, its memory can be taken back
};

// What a new conversation can be promised: everything but the promises of the running ones.
inline Pieces room_to_promise(const std::vector<Book>& slot, Pieces total) {
    for (const Book& b : slot)
        if (b.running) total = total - most(b.held, b.promised);
    return total;
}
// What can be taken now without taking anything back.
inline Pieces room_now(const std::vector<Book>& slot, Pieces total) {
    for (const Book& b : slot) total = total - b.held;
    return total;
}

}  // namespace bfuzed::muse
