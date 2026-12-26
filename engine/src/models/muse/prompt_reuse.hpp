#pragma once
// From where a prompt goes on when a cache holds the beginning of it already, so that a reply never depends on what OTHER requests have left there, nor on whether its own conversation has
// waited in its slot, in RAM or on the drive.
//
// A prompt is read in two ways that round differently: long chunks (prompt.hpp), and windows, which also compute the replies. So the way a position is read has to follow from the prompt alone:
// its last kPromptTail tokens by windows (pictures, which only chunks can take, end the part for chunks no earlier than they do), everything before them in chunks. A prompt goes on
//   * at the end of a conversation if it contains all of it, the cells of the reply as the windows have left them (a short reply is read again with what is new);
//   * else where it would have read the same tokens the same way. A client that leaves out the thinking of a reply sends a prompt that parts from the conversation as that reply begins: it goes on
//     where the prompt before ended, and gets the cells of a fresh start.
// Both only at multiples of kPlace positions, kPromptTail tokens or more before the end: places that the prompt cache has too.
//
// The global layers' cells hold all positions. A window layer has a ring of the last ones written, so it can go back by a few hundred positions only, or to a point whose cells were copied to
// RAM (parked.hpp).
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace bfuzed::muse {
inline constexpr int64_t kPromptTail = 32, kPlace = 64;

constexpr int64_t place_at(int64_t n) { return n / kPlace * kPlace; }                         // the last place up to position n

struct PromptShape {                                          // how a prompt is read: [0, chunks) in chunks, [chunks, n) by windows
    int64_t n = 0, chunks = 0;
    PromptShape() = default;
    // `pictures_end`: past the last picture's last token (0: none); no picture ends a prompt.
    explicit PromptShape(int64_t tokens, int64_t pictures_end = 0) : n(tokens), chunks(std::max({int64_t{0}, tokens - kPromptTail, pictures_end})) {}
};

struct RingCells;                                             // the window layers' cells before a place, in RAM

// The conversation whose cells a cache holds.
struct Held {
    struct Point { int64_t at = 0; std::shared_ptr<RingCells> cells; };
    std::vector<int32_t> tokens;                              // whose rows are computed; a picture's tokens stand for its content
    int64_t from = 0, chunks = 0;                             // the last stretch of rows that chunks have read, up to `chunks`: the end of the last prompt, and what was read in chunks before it
    int64_t n = 0;                                            // tokens of the last prompt
    int64_t reached = 0;                                      // past the last position written: drafts that were not kept, too
    int64_t brought = 0;                                      // the rings were brought back to this place: they hold what a row there sees, nothing for one before it
    std::vector<Point> points;                                // the rings can be brought back to these, the lowest first
    bool drops = false;                                       // its client has left out a reply that it had

    // Where a prompt goes on that begins with the last one, but not with its reply; and one that has the reply too, however little is new: 0 if that one is short. (The first tokens of what a
    // client sends in place of the reply may be the reply's own.)
    int64_t prompt_end() const { return place_at(std::min(chunks, static_cast<int64_t>(tokens.size()))); }
    int64_t end() const { const int64_t e = place_at(static_cast<int64_t>(tokens.size()) - kPromptTail); return e < n + kPromptTail ? 0 : e; }

    struct Start {
        int64_t from = 0;
        int point = -1;                                       // the rings have to be brought back to this one first; -1: they are right as they are
        int64_t common = 0;                                   // tokens the prompt shares with the conversation
    };
    // Where a prompt goes on; from 0: nowhere. `spare`: cells of a ring beyond the window.
    Start start(const std::vector<int32_t>& prompt, const PromptShape& p, int64_t spare) const {
        Start s;
        s.common = std::mismatch(tokens.begin(), tokens.end(), prompt.begin(), prompt.end()).first - tokens.begin();
        const int64_t most = std::min(s.common, p.chunks), live = std::max(end() <= most ? end() : 0, place_at(std::min(most, chunks)));
        if (live >= std::max(from, brought) && live + spare >= reached) s.from = live;
        for (size_t i = 0; i < points.size(); ++i)
            if (points[i].at <= most && points[i].at > s.from) s.from = points[i].at, s.point = static_cast<int>(i);
        return s;
    }
    // The prompt is of another conversation, or of a changed one: it does not begin with this one's last prompt.
    bool parted(const Start& s) const { return s.common < n; }
    // Where every prompt can go on that has the first `common` tokens, however little it has besides.
    static int64_t beginning(int64_t common) { return place_at(std::max<int64_t>(0, common - kPromptTail)); }
    // The prompt goes on from there; its rows and its reply's follow.
    void go_on(const Start& s, const PromptShape& p) {
        if (parted(s)) drops = false;                         // another one, of which nothing is known yet
        else if (end()) drops = s.from < end();
        tokens.resize(static_cast<size_t>(s.from));
        while (!points.empty() && points.back().at > s.from) points.pop_back();
        if (s.point >= 0 || !s.from) reached = brought = s.from;
        from = s.from <= chunks ? std::min(from, s.from) : s.from;                 // it parts from the last prompt within its chunks: theirs and its own are one stretch
        chunks = p.chunks;
        n = p.n;
    }
};

}  // namespace bfuzed::muse
