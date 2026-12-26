#include "models/muse/tokenizer_split.hpp"

#include <cstdint>
#include <cstring>
#include <memory>

namespace bfuzed::muse {
const char kSplitPattern[] =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

namespace {
#include "models/muse/tokenizer_classes.inc"
#include "unicode_tables.inc"

// The class of a character; everything the expression does not name is 0, bytes that are no UTF-8 too.
enum : uint8_t { kUp = 1, kLow = 2, kOther = 4, kMark = 8, kNum = 16, kSpace = 32, kLineEnd = 64 };
constexpr uint8_t kLetter = kUp | kLow | kOther;
constexpr uint8_t kHead = kUp | kOther | kMark;      // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
constexpr uint8_t kTail = kLow | kOther | kMark;     // [\p{Ll}\p{Lm}\p{Lo}\p{M}]

const uint8_t* classes() {                           // one byte per code point
    static const std::unique_ptr<uint8_t[]> table = [] {
        auto t = std::make_unique<uint8_t[]>(0x110000);
        const auto put = [&](const auto& ranges, uint8_t c) { for (const auto& r : ranges) for (uint32_t x = r[0]; x <= r[1]; ++x) t[x] = c; };
        put(kL, kOther);
        put(kLower, kLow);
        put(kUpper, kUp);
        put(kM, kMark);
        put(kN, kNum);
        put(kWS, kSpace);
        t['\r'] = t['\n'] = kSpace | kLineEnd;
        return t;
    }();
    return table.get();
}

struct Char { uint8_t cls = 0; uint8_t len = 0; };   // len 0: the end of the text

struct Text {
    const unsigned char* s;
    size_t e;
    const uint8_t* cls;
    Char at(size_t i) const {
        if (i >= e) return {};
        const unsigned c = s[i];
        if (c < 0x80) return {cls[c], 1};
        const size_t n = c >= 0xF0 && c < 0xF5 ? 4 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xC2 && c < 0xE0 ? 2 : 0;
        if (n == 0 || i + n > e) return {0, 1};
        uint32_t cp = c & (0x7Fu >> n);
        for (size_t k = 1; k < n; ++k) {
            if ((s[i + k] & 0xC0) != 0x80) return {0, 1};
            cp = cp << 6 | (s[i + k] & 0x3Fu);
        }
        if ((n == 3 && (cp < 0x800 || (cp >= 0xD800 && cp < 0xE000))) || (n == 4 && (cp < 0x10000 || cp > 0x10FFFF))) return {0, 1};
        return {cls[cp], static_cast<uint8_t>(n)};
    }
    size_t run(size_t i, uint8_t of) const {         // the end of the characters of these classes from i on
        for (Char c = at(i); c.cls & of; c = at(i)) i += c.len;
        return i;
    }
};

// `[Head]*[Tail]+` from i, its end or 0. The head takes all it can; a small letter behind it goes on with the tail, otherwise the head gives back until its last character is one the
// tail takes too (a letter without case, a mark), and capitals behind that one are left over.
size_t cased_word(const Text& t, size_t i) {
    size_t last = 0;
    for (Char c = t.at(i);; c = t.at(i)) {
        if (c.cls & kLow) return t.run(i, kTail);
        if (!(c.cls & kHead)) return last;
        i += c.len;
        if (c.cls & kTail) last = i;
    }
}

// The end of an English contraction ('s 't 're 've 'm 'll 'd in any case) behind a word that ends at i. The long s (U+017F) is an s in any case.
size_t contraction(const Text& t, size_t i) {
    if (i + 1 >= t.e || t.s[i] != '\'') return i;
    const auto low = [&](size_t k) { return k < t.e ? (t.s[k] >= 'A' && t.s[k] <= 'Z' ? t.s[k] + 32 : t.s[k]) : 0; };
    const int a = low(i + 1), b = low(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    return a == 0xC5 && b == 0xBF ? i + 3 : i;
}

size_t space_piece(const Text& t, size_t i) {
    size_t w = i, line = 0, last = i;                // the run's end, the end of its last line end, the start of its last character
    for (Char c = t.at(w); c.cls & kSpace; c = t.at(w)) {
        last = w;
        w += c.len;
        if (c.cls & kLineEnd) line = w;
    }
    if (line) return line;                           // \s*[\r\n]+
    return w == t.e || last == i ? w : last;         // \s+(?!\S): the last one goes with what follows; \s+
}

}  // namespace

void split_text(const std::string& s, size_t b, size_t e, std::vector<std::pair<size_t, size_t>>& out) {
    const Text t{reinterpret_cast<const unsigned char*>(s.data()), e, classes()};
    for (size_t i = b; i < e;) {
        const Char c = t.at(i);
        size_t end = 0;
        // a word, one character that is no letter, digit or line end may stand in front of it
        const size_t k = c.cls & (kLetter | kNum | kLineEnd) ? i : i + c.len;
        end = cased_word(t, k);
        if (!end && k != i) end = cased_word(t, i);
        if (!end && t.at(k).cls & kHead) end = t.run(k, kHead);
        if (end) {
            end = contraction(t, end);
        } else if (c.cls & kNum) {                   // up to three digits
            end = i;
            for (int n = 0; n < 3; ++n) {
                const Char d = t.at(end);
                if (!(d.cls & kNum)) break;
                end += d.len;
            }
        } else {                                     // signs, a space may stand in front of them, line ends and slashes behind
            size_t p = s[i] == ' ' ? i + 1 : i;
            const size_t from = p;
            for (Char d = t.at(p); d.len && !(d.cls & (kSpace | kLetter | kNum)); d = t.at(p)) p += d.len;
            if (p > from) {
                while (p < e && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
                end = p;
            } else {
                end = space_piece(t, i);
            }
        }
        out.emplace_back(i, end);
        i = end;
    }
}

}  // namespace bfuzed::muse
