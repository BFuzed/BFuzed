#include "util/gzip.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include "util/checksums.hpp"

namespace bfuzed {
namespace {
constexpr size_t kWindow = 32768, kLeast = 3, kMost = 258;    // how far back, and how long, a repetition can be
constexpr int kTries = 256;                                   // earlier places that are looked at for one
constexpr size_t kGoodEnough = 128;                           // so long: taken without a look at the next byte
constexpr size_t kFar = 4096;                                 // the shortest ones cost more than their bytes from here on
constexpr size_t kStretch = 32768;                            // literals and repetitions with codes of their own
constexpr int kLiterals = 286, kDistances = 30, kEnd = 256;

struct Range { uint16_t base; uint8_t extra; };               // a code that stands for several values: the first of them, and how many bits tell which
constexpr Range kLengths[29] = {{3, 0},  {4, 0},  {5, 0},  {6, 0},  {7, 0},  {8, 0},  {9, 0},  {10, 0}, {11, 1},  {13, 1},  {15, 1},  {17, 1},  {19, 2},  {23, 2}, {27, 2},
                                {31, 2}, {35, 3}, {43, 3}, {51, 3}, {59, 3}, {67, 4}, {83, 4}, {99, 4}, {115, 4}, {131, 5}, {163, 5}, {195, 5}, {227, 5}, {258, 0}};
constexpr Range kFars[30] = {{1, 0},   {2, 0},   {3, 0},   {4, 0},   {5, 1},   {7, 1},    {9, 2},    {13, 2},   {17, 3},   {25, 3},   {33, 4},   {49, 4},   {65, 5},    {97, 5},    {129, 6},
                             {193, 6}, {257, 7}, {385, 7}, {513, 8}, {769, 8}, {1025, 9}, {1537, 9}, {2049, 10}, {3073, 10}, {4097, 11}, {6145, 11}, {8193, 12}, {12289, 12}, {16385, 13}, {24577, 13}};
constexpr uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};                 // in which the lengths of the codes for the lengths are written

template <size_t N>
int code_of(const Range (&table)[N], size_t value) {          // the last one that begins at or before it
    return static_cast<int>(std::upper_bound(std::begin(table), std::end(table), value, [](size_t v, const Range& r) { return v < r.base; }) - std::begin(table)) - 1;
}

class Bits {
public:
    explicit Bits(std::string& out) : out_(out) {}
    void put(uint32_t value, int n) {                         // the lowest bit first
        held_ |= static_cast<uint64_t>(value) << count_;
        for (count_ += n; count_ >= 8; count_ -= 8, held_ >>= 8) out_ += static_cast<char>(held_);
    }
    void to_byte() {
        if (count_) put(0, 8 - count_);
    }

private:
    std::string& out_;
    uint64_t held_ = 0;
    int count_ = 0;
};

// The codes of one alphabet: how long each is, and its bits in the order in which they are written.
struct Codes {
    std::vector<uint8_t> length;
    std::vector<uint16_t> bits;

    void number() {                                           // the bits follow from the lengths
        std::array<uint16_t, 17> next{};
        for (const uint8_t n : length)
            if (n) ++next[n + 1u];
        for (size_t n = 1; n < next.size(); ++n) next[n] = static_cast<uint16_t>((next[n - 1] + next[n]) << 1);
        bits.assign(length.size(), 0);
        for (size_t s = 0; s < length.size(); ++s) {
            if (!length[s]) continue;
            uint16_t code = static_cast<uint16_t>(next[length[s]]++), turned = 0;
            for (int i = 0; i < length[s]; ++i, code >>= 1) turned = static_cast<uint16_t>(turned << 1 | (code & 1));
            bits[s] = turned;
        }
    }
    void put(Bits& to, int symbol) const { to.put(bits[static_cast<size_t>(symbol)], length[static_cast<size_t>(symbol)]); }
    uint64_t cost(const std::vector<uint32_t>& count) const {
        uint64_t n = 0;
        for (size_t s = 0; s < count.size(); ++s) n += static_cast<uint64_t>(count[s]) * length[s];
        return n;
    }
};

// Huffman's codes for symbols that occur so often, none longer than `most` bits. Two symbols at least have one: some unpackers want it so.
Codes codes_for(std::vector<uint32_t> count, int most) {
    for (size_t s = 0, used = static_cast<size_t>(std::count_if(count.begin(), count.end(), [](uint32_t n) { return n > 0; })); used < 2; ++s)
        if (!count[s]) count[s] = 1, ++used;
    Codes c;
    for (;;) {
        struct Node { uint64_t count; int left, right; };
        std::vector<Node> nodes;
        using Entry = std::pair<uint64_t, int>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
        for (size_t s = 0; s < count.size(); ++s) {
            nodes.push_back({count[s], -1, -1});
            if (count[s]) open.push({count[s], static_cast<int>(s)});
        }
        while (open.size() > 1) {
            const Entry a = open.top();
            open.pop();
            const Entry b = open.top();
            open.pop();
            nodes.push_back({a.first + b.first, a.second, b.second});
            open.push({a.first + b.first, static_cast<int>(nodes.size()) - 1});
        }
        std::vector<int> depth(nodes.size(), 0);
        for (size_t i = nodes.size(); i-- > count.size();)
            for (const int child : {nodes[i].left, nodes[i].right}) depth[static_cast<size_t>(child)] = depth[i] + 1;
        if (*std::max_element(depth.begin(), depth.end()) <= most) {
            for (size_t s = 0; s < count.size(); ++s) c.length.push_back(static_cast<uint8_t>(count[s] ? depth[s] : 0));
            c.number();
            return c;
        }
        for (uint32_t& n : count) n = (n + 1) / 2;            // the rare ones come closer to the others: a little longer all in all, but no code is too long
    }
}

const Codes& usual_literals() {                               // those that the format brings along
    static const Codes c = [] {
        Codes k;
        for (int s = 0; s < 288; ++s) k.length.push_back(s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8);
        k.number();
        return k;
    }();
    return c;
}
const Codes& usual_distances() {
    static const Codes c = [] {
        Codes k;
        k.length.assign(30, 5);
        k.number();
        return k;
    }();
    return c;
}

struct Token { uint16_t length, value; };                     // length 0: the byte `value`; else that many bytes from `value` bytes back (32768 is 0 there, and nothing else is)

// One stretch of the text, in the way that is the shortest for it.
void write_stretch(Bits& to, std::string& out, std::string_view raw, const std::vector<Token>& tokens, bool last) {
    std::vector<uint32_t> literals(kLiterals, 0), distances(kDistances, 0);
    const auto back = [](const Token& t) { return t.value ? static_cast<size_t>(t.value) : kWindow; };
    uint64_t extra = 0;
    literals[kEnd] = 1;
    for (const Token& t : tokens) {
        if (!t.length) {
            ++literals[t.value];
            continue;
        }
        const int l = code_of(kLengths, t.length), d = code_of(kFars, back(t));
        ++literals[static_cast<size_t>(257 + l)], ++distances[static_cast<size_t>(d)];
        extra += kLengths[l].extra + kFars[d].extra;
    }
    const Codes own_literals = codes_for(literals, 15), own_distances = codes_for(distances, 15);

    // the lengths of the own codes, written as runs: 16 repeats the last one 3 to 6 times, 17 and 18 are 3 to 10 and 11 to 138 zeros
    struct Run { uint8_t symbol, extra, bits; };
    std::vector<uint8_t> lengths(own_literals.length);
    while (lengths.size() > 257 && !lengths.back()) lengths.pop_back();
    const size_t n_literals = lengths.size();
    size_t n_distances = own_distances.length.size();
    while (n_distances > 1 && !own_distances.length[n_distances - 1]) --n_distances;
    lengths.insert(lengths.end(), own_distances.length.begin(), own_distances.length.begin() + static_cast<std::ptrdiff_t>(n_distances));
    std::vector<Run> runs;
    std::vector<uint32_t> run_count(19, 0);
    uint64_t run_extra = 0;
    for (size_t i = 0; i < lengths.size();) {
        size_t n = 1;
        while (i + n < lengths.size() && lengths[i + n] == lengths[i]) ++n;
        Run r{lengths[i], 0, 0};
        if (!lengths[i] && n >= 3) {
            n = std::min<size_t>(n, 138);
            r = n < 11 ? Run{17, static_cast<uint8_t>(n - 3), 3} : Run{18, static_cast<uint8_t>(n - 11), 7};
        } else if (i && lengths[i] == lengths[i - 1] && n >= 3) {
            n = std::min<size_t>(n, 6);
            r = {16, static_cast<uint8_t>(n - 3), 2};
        } else {
            n = 1;
        }
        runs.push_back(r);
        ++run_count[r.symbol];
        run_extra += r.bits;
        i += n;
    }
    const Codes run_codes = codes_for(run_count, 7);
    size_t n_runs = 19;
    while (n_runs > 4 && !run_codes.length[kOrder[n_runs - 1]]) --n_runs;

    std::vector<uint32_t> all(literals);
    all.resize(288, 0);
    const uint64_t own = 14 + 3 * n_runs + run_codes.cost(run_count) + run_extra + own_literals.cost(literals) + own_distances.cost(distances) + extra;
    const uint64_t usual = usual_literals().cost(all) + usual_distances().cost(distances) + extra;
    const uint64_t plain = raw.size() <= 65535 ? 32 + 7 + 8 * static_cast<uint64_t>(raw.size()) : ~0ull;

    to.put(last, 1);
    if (plain < own && plain < usual) {
        to.put(0, 2);
        to.to_byte();
        const uint32_t n = static_cast<uint32_t>(raw.size());
        to.put(n, 16), to.put(~n & 0xFFFF, 16);
        out += raw;
        return;
    }
    const bool mine = own < usual;
    const Codes &l_codes = mine ? own_literals : usual_literals(), &d_codes = mine ? own_distances : usual_distances();
    to.put(mine ? 2 : 1, 2);
    if (mine) {
        to.put(static_cast<uint32_t>(n_literals - 257), 5), to.put(static_cast<uint32_t>(n_distances - 1), 5), to.put(static_cast<uint32_t>(n_runs - 4), 4);
        for (size_t i = 0; i < n_runs; ++i) to.put(run_codes.length[kOrder[i]], 3);
        for (const Run& r : runs) run_codes.put(to, r.symbol), to.put(r.extra, r.bits);
    }
    for (const Token& t : tokens) {
        if (!t.length) {
            l_codes.put(to, t.value);
            continue;
        }
        const int l = code_of(kLengths, t.length), d = code_of(kFars, back(t));
        l_codes.put(to, 257 + l), to.put(static_cast<uint32_t>(t.length - kLengths[l].base), kLengths[l].extra);
        d_codes.put(to, d), to.put(static_cast<uint32_t>(back(t) - kFars[d].base), kFars[d].extra);
    }
    l_codes.put(to, kEnd);
}

// Finds what was there before: for every three bytes the places where they stood, the latest first.
class Places {
public:
    explicit Places(std::string_view text) : text_(text), first_(1u << 15, kNone), before_(kWindow, kNone) {}
    void add(size_t at) {
        if (at + kLeast > text_.size()) return;
        uint32_t& first = first_[hash(at)];
        before_[at % kWindow] = first;
        first = static_cast<uint32_t>(at);
    }
    size_t longest(size_t at, size_t& back) const {           // its length, 0: there is none
        const size_t most = std::min(kMost, text_.size() - at);
        size_t best = kLeast - 1;
        if (most < kLeast) return 0;
        uint32_t place = first_[hash(at)];
        for (int tries = kTries; tries && place != kNone && at - place <= kWindow; --tries) {
            if (text_[place + best] == text_[at + best]) {     // only then it can be longer
                size_t n = 0;
                while (n < most && text_[place + n] == text_[at + n]) ++n;
                if (n > best) best = n, back = at - place;
                if (n == most) break;
            }
            const uint32_t next = before_[place % kWindow];
            if (next == kNone || next >= place) break;        // that place is used by a later one already
            place = next;
        }
        return best < kLeast || (best == kLeast && back > kFar) ? 0 : best;
    }

private:
    static constexpr uint32_t kNone = ~0u;
    size_t hash(size_t at) const {
        const auto b = [&](size_t i) { return static_cast<uint32_t>(static_cast<uint8_t>(text_[at + i])); };
        return ((b(0) | b(1) << 8 | b(2) << 16) * 2654435761u) >> 17;
    }
    std::string_view text_;
    std::vector<uint32_t> first_, before_;
};

}  // namespace

std::string gzip(std::string_view text) {
    std::string out("\x1f\x8b\x08\0\0\0\0\0\0\xff", 10);      // deflate; no name, no time, system: not told
    Bits to(out);
    Places places(text);
    std::vector<Token> tokens;
    size_t begun = 0;                                         // of the stretch
    for (size_t at = 0; at < text.size();) {
        size_t back = 0, n = places.longest(at, back);
        places.add(at);
        if (n && n < kGoodEnough && at + 1 < text.size()) {   // a longer one may begin one byte later: then this byte goes alone
            size_t other = 0;
            if (places.longest(at + 1, other) > n) n = 0;
        }
        if (n) tokens.push_back({static_cast<uint16_t>(n), static_cast<uint16_t>(back % kWindow)});
        else tokens.push_back({0, static_cast<uint8_t>(text[at])});
        for (size_t i = 1; i < n; ++i) places.add(at + i);
        at += std::max<size_t>(n, 1);
        if (tokens.size() == kStretch && at < text.size()) {
            write_stretch(to, out, text.substr(begun, at - begun), tokens, false);
            tokens.clear();
            begun = at;
        }
    }
    write_stretch(to, out, text.substr(begun), tokens, true);
    to.to_byte();
    const uint32_t ends[2] = {bz::checksum::crc32(reinterpret_cast<const uint8_t*>(text.data()), text.size()), static_cast<uint32_t>(text.size())};
    for (const uint32_t v : ends)
        for (int i = 0; i < 4; ++i) out += static_cast<char>(v >> (8 * i));
    return out;
}

}  // namespace bfuzed
