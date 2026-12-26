#include "tokenizer.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <functional>
#include <queue>
#include <set>
#include <tuple>
#include <fstream>
#include <sstream>

#include "chat_format.hpp"

namespace bfuzed {
namespace {
std::string base64_decode(const std::string& in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = T[c];
        if (d < 0) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

}  // namespace

bool BpeTokenizer::load(const std::string& tiktoken_path, std::string& err) {
    std::ifstream in(tiktoken_path);
    if (!in) {
        err = "cannot open '" + tiktoken_path + "'";
        return false;
    }

    id_to_bytes_.clear();
    bytes_to_id_.clear();
    special_to_id_.clear();
    id_to_special_.clear();

    std::string line;
    int32_t max_id = 0;
    std::vector<std::pair<int32_t, std::string>> entries;
    entries.reserve(250000);

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string tok = base64_decode(line.substr(0, sp));
        int32_t id = std::stoi(line.substr(sp + 1));
        if (id > max_id) max_id = id;
        entries.emplace_back(id, std::move(tok));
    }

    id_to_bytes_.resize(static_cast<size_t>(max_id) + 1);
    bytes_to_id_.reserve(entries.size() * 2);
    for (auto& kv : entries) {
        bytes_to_id_[kv.second] = kv.first;
        id_to_bytes_[kv.first] = std::move(kv.second);
    }

    // Qwen4 added/special tokens (tokenizer-compat/tokenizer.json "added_tokens", ids 248044..248076).
    static const struct { const char* s; int32_t id; } kSpecials[] = {
        {"<|endoftext|>", 248044}, {"<|im_start|>", 248045}, {"<|im_end|>", 248046},
        {"<|object_ref_start|>", 248047}, {"<|object_ref_end|>", 248048}, {"<|box_start|>", 248049},
        {"<|box_end|>", 248050}, {"<|quad_start|>", 248051}, {"<|quad_end|>", 248052},
        {"<|vision_start|>", 248053}, {"<|vision_end|>", 248054}, {"<|vision_pad|>", 248055},
        {"<|image_pad|>", 248056}, {"<|video_pad|>", 248057}, {"<tool_call>", 248058},
        {"</tool_call>", 248059}, {"<|fim_prefix|>", 248060}, {"<|fim_middle|>", 248061},
        {"<|fim_suffix|>", 248062}, {"<|fim_pad|>", 248063}, {"<|repo_name|>", 248064},
        {"<|file_sep|>", 248065}, {"<tool_response>", 248066}, {"</tool_response>", 248067},
        {"<think>", 248068}, {"</think>", 248069}, {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071}, {"<tts_pad>", 248072}, {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074}, {"<tts_text_bos_single>", 248075}, {"<|audio_pad|>", 248076},
    };
    for (const auto& e : kSpecials) {
        special_to_id_[e.s] = e.id;
        id_to_special_[e.id] = e.s;
    }
    end_ids_ = {248044, 248046};
    index_specials();
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- tokenizer.json

namespace {
// Walks a JSON text value by value without building it (a tokenizer file holds more than a million of them).
class JsonWalk {
public:
    explicit JsonWalk(const std::string& text) : s_(text) {}
    size_t at() const { return i_; }
    bool ok() const { return ok_; }
    bool is(char c) { space(); return i_ < s_.size() && s_[i_] == c; }
    bool take(char c) { if (is(c)) { ++i_; return true; } return false; }
    bool need(char c) { return take(c) || fail(); }
    bool fail() { ok_ = false; return false; }

    // The members of an object: field(key) reads the value behind each key.
    template <class F>
    bool object(F&& field) {
        if (!need('{')) return false;
        if (take('}')) return true;
        std::string key;
        do {
            if (!string(key) || !need(':') || !field(key) || !ok_) return fail();
        } while (take(','));
        return need('}');
    }
    template <class F>
    bool array(F&& item) {
        if (!need('[')) return false;
        if (take(']')) return true;
        do {
            if (!item() || !ok_) return fail();
        } while (take(','));
        return need(']');
    }
    bool string(std::string& out) {
        if (!need('"')) return false;
        const size_t b = i_;
        while (i_ < s_.size() && s_[i_] != '"' && s_[i_] != '\\') ++i_;
        if (i_ >= s_.size()) return fail();
        if (s_[i_] == '"') { out.assign(s_, b, i_++ - b); return true; }
        while (i_ < s_.size() && s_[i_] != '"') i_ += s_[i_] == '\\' ? 2 : 1;   // with escapes: the DOM parser reads it
        if (i_ >= s_.size()) return fail();
        ++i_;
        Json v;
        std::string e;
        if (!json_parse(s_.substr(b - 1, i_ - b + 1), v, e)) return fail();
        out = std::move(v.s);
        return true;
    }
    bool integer(int32_t& out) {
        space();
        char* end = nullptr;
        const long v = std::strtol(s_.c_str() + i_, &end, 10);
        const size_t n = static_cast<size_t>(end - (s_.c_str() + i_));
        if (n == 0) return fail();
        i_ += n;
        out = static_cast<int32_t>(v);
        return true;
    }
    // Any value, small enough to be built.
    bool value(Json& out) {
        space();
        const size_t b = i_;
        if (!skip()) return false;
        std::string e;
        return json_parse(s_.substr(b, i_ - b), out, e) || fail();
    }
    bool skip() {
        if (is('{')) return object([&](const std::string&) { return skip(); });
        if (is('[')) return array([&] { return skip(); });
        if (is('"')) { std::string t; return string(t); }
        const size_t b = i_;
        while (i_ < s_.size() && !std::strchr(",]} \t\r\n", s_[i_])) ++i_;
        return i_ > b || fail();
    }

private:
    void space() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_; }
    const std::string& s_;
    size_t i_ = 0;
    bool ok_ = true;
};

// Byte-level vocabularies spell a token with one character per byte: the printable bytes stand for themselves, the others for U+0100, U+0101, ... in order. The bytes of such a
// spelling; false when a character is none of the 256.
bool spelled_bytes(const std::string& spelling, std::string& bytes) {
    static const std::vector<int> byte_of = [] {
        std::vector<int> t(0x144, -1);
        int next = 0x100;
        for (int b = 0; b < 256; ++b) t[static_cast<size_t>((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : next++)] = b;
        return t;
    }();
    bytes.clear();
    for (size_t i = 0; i < spelling.size();) {
        const unsigned char c = static_cast<unsigned char>(spelling[i]);
        size_t cp = c, n = 1;
        if (c >= 0x80) {
            if (i + 1 >= spelling.size() || (c & 0xE0) != 0xC0) return false;
            cp = static_cast<size_t>((c & 0x1F) << 6 | (static_cast<unsigned char>(spelling[i + 1]) & 0x3F));
            n = 2;
        }
        if (cp >= byte_of.size() || byte_of[cp] < 0) return false;
        bytes += static_cast<char>(byte_of[cp]);
        i += n;
    }
    return true;
}

}  // namespace

bool BpeTokenizer::load_json(const std::string& path, const std::string& pattern, SplitFn split, const std::vector<int32_t>& end_ids, std::string& err) {
    const auto bad = [&](const std::string& what) { err = "tokenizer '" + path + "': " + what; return false; };
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { err = "cannot open the tokenizer '" + path + "'"; return false; }
    std::string text(static_cast<size_t>(in.tellg()), '\0');
    in.seekg(0);
    if (!in.read(text.data(), static_cast<std::streamsize>(text.size()))) return bad("cannot be read");

    *this = BpeTokenizer();
    split_ = split;
    end_ids_ = end_ids;
    ByteMap by_spelling;                                             // the merges are given by the spelling of their tokens
    std::vector<std::pair<std::string, std::string>> merges;
    Json splitter;
    std::string kind, why;
    bool whole_first = false;
    JsonWalk w(text);
    const auto vocab = [&] {
        by_spelling.reserve(400000);
        return w.object([&](const std::string& spelling) {
            int32_t id = 0;
            if (!w.integer(id)) return false;
            if (id < 0 || id > (1 << 24)) { why = "a token id out of range"; return false; }
            if (static_cast<size_t>(id) >= id_to_bytes_.size()) id_to_bytes_.resize(static_cast<size_t>(id) + 1);
            if (!spelled_bytes(spelling, id_to_bytes_[static_cast<size_t>(id)])) { why = "not a byte-level vocabulary"; return false; }
            by_spelling.emplace(spelling, id);
            return true;
        });
    };
    const auto merge_list = [&] {
        merges.reserve(500000);
        return w.array([&] {
            merges.emplace_back();
            return w.need('[') && w.string(merges.back().first) && w.need(',') && w.string(merges.back().second) && w.need(']');
        });
    };
    const bool walked = w.object([&](const std::string& key) {
        if (key == "added_tokens")
            return w.array([&] {
                Json t;
                if (!w.value(t)) return false;
                const Json *id = t.get("id"), *content = t.get("content");
                if (!id || !content || content->s.empty()) { why = "a special token without id or text"; return false; }
                const int32_t v = static_cast<int32_t>(std::strtol(id->s.c_str(), nullptr, 10));
                special_to_id_[content->s] = v;
                id_to_special_[v] = content->s;
                return true;
            });
        if (key == "pre_tokenizer") return w.value(splitter);
        if (key != "model") return w.skip();
        return w.object([&](const std::string& part) {
            if (part == "vocab") return vocab();
            if (part == "merges") return merge_list();
            if (part == "type") return w.string(kind);
            if (part == "ignore_merges") { Json v; if (!w.value(v)) return false; whole_first = v.b; return true; }
            return w.skip();
        });
    });
    if (!walked) return bad(why.empty() ? "damaged JSON near byte " + std::to_string(w.at()) : why);
    if (kind != "BPE" || !whole_first || merges.empty()) return bad("not the kind of tokenizer this program reads (byte-level BPE, whole pieces first)");
    const Json* steps = splitter.get("pretokenizers");
    const Json* expression = steps && !steps->a.empty() && steps->a[0].get("pattern") ? steps->a[0].get("pattern")->get("Regex") : nullptr;
    if (!expression || expression->s != pattern) return bad("it cuts texts by an expression this program does not know");

    int singles = 0;
    bytes_to_id_.reserve(id_to_bytes_.size() * 2);
    for (size_t id = 0; id < id_to_bytes_.size(); ++id) {
        const std::string& b = id_to_bytes_[id];
        if (b.empty()) return bad("token " + std::to_string(id) + " is missing");
        bytes_to_id_.emplace(b, static_cast<int32_t>(id));
        if (b.size() == 1) byte_id_[static_cast<unsigned char>(b[0])] = static_cast<int32_t>(id), ++singles;
    }
    if (singles != 256) return bad("not every byte has a token");
    size_t slots = 1;
    while (slots < merges.size() * 2) slots <<= 1, --merge_shift_;
    merges_.assign(slots, Merge());
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const auto l = by_spelling.find(merges[rank].first), r = by_spelling.find(merges[rank].second), both = by_spelling.find(merges[rank].first + merges[rank].second);
        if (l == by_spelling.end() || r == by_spelling.end() || both == by_spelling.end()) return bad("merge " + std::to_string(rank) + " names a token that does not exist");
        const uint64_t p = pair_of(l->second, r->second);
        size_t i = slot_of(p);
        while (merges_[i].pair != kNoPair && merges_[i].pair != p) i = (i + 1) & (slots - 1);
        if (merges_[i].pair == kNoPair) merges_[i] = Merge{p, static_cast<uint32_t>(rank), both->second};
    }
    index_specials();
    return true;
}

// Merges a piece by the list of merges: the pair of the lowest rank first, among equal pairs the leftmost.
void BpeTokenizer::merge_piece(const char* s, size_t n, std::vector<int32_t>& out) const {
    const auto whole = bytes_to_id_.find(std::string_view(s, n));
    if (whole != bytes_to_id_.end()) { out.push_back(whole->second); return; }
    constexpr size_t kShort = 64;
    if (n <= kShort) {                                               // the usual word: look for the lowest pair in a small array
        struct Part { int32_t id; int32_t made; uint32_t rank; } part[kShort];
        constexpr uint32_t kNone = 0xFFFFFFFFu;
        const auto pair = [&](size_t i, size_t next) {
            const Merge* m = next < n ? merge_of(part[i].id, part[next].id) : nullptr;
            part[i].rank = m ? m->rank : kNone;
            part[i].made = m ? m->id : -1;
        };
        for (size_t i = 0; i < n; ++i) part[i].id = byte_id_[static_cast<unsigned char>(s[i])];
        for (size_t i = 0; i < n; ++i) pair(i, i + 1);
        for (;;) {
            size_t best = 0;
            for (size_t i = 1; i < n; ++i) if (part[i].rank < part[best].rank) best = i;
            if (part[best].rank == kNone) break;
            part[best].id = part[best].made;
            std::memmove(part + best + 1, part + best + 2, (n - best - 2) * sizeof(Part));
            --n;
            pair(best, best + 1);
            if (best > 0) pair(best - 1, best);
        }
        for (size_t i = 0; i < n; ++i) out.push_back(part[i].id);
        return;
    }
    struct Part { int32_t id; uint32_t prev, next; };                // id < 0: merged into the part before it
    constexpr uint32_t kEnd = 0xFFFFFFFFu;
    std::vector<Part> part(n);
    using Item = std::tuple<uint32_t, uint32_t, int32_t, int32_t>;   // rank, left part, the two tokens it was seen with
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
    const auto push = [&](uint32_t l) {
        const uint32_t r = part[l].next;
        if (r == kEnd) return;
        if (const Merge* m = merge_of(part[l].id, part[r].id)) queue.emplace(m->rank, l, part[l].id, part[r].id);
    };
    for (size_t i = 0; i < n; ++i) part[i] = {byte_id_[static_cast<unsigned char>(s[i])], static_cast<uint32_t>(i) - 1u, i + 1 < n ? static_cast<uint32_t>(i) + 1u : kEnd};
    for (size_t i = 0; i + 1 < n; ++i) push(static_cast<uint32_t>(i));
    while (!queue.empty()) {
        const auto [rank, l, left, right] = queue.top();
        queue.pop();
        const uint32_t r = part[l].next;
        if (part[l].id != left || r == kEnd || part[r].id != right) continue;   // one of the two has changed since
        part[l].id = merge_of(left, right)->id;
        part[r].id = -1;
        part[l].next = part[r].next;
        if (part[l].next != kEnd) part[part[l].next].prev = l;
        if (l != 0) push(part[l].prev);
        push(l);
    }
    for (uint32_t i = 0; i != kEnd; i = part[i].next) out.push_back(part[i].id);
}

// ---------------------------------------------------------------------------------------------------------------- special tokens in a text

void BpeTokenizer::index_specials() {
    special_start_.assign(65536, 0);
    std::set<size_t> lengths;
    bool same = !special_to_id_.empty();
    for (const auto& kv : special_to_id_) {
        const std::string& t = kv.first;
        if (t.size() < 2) continue;
        special_start_[static_cast<unsigned char>(t[0]) << 8 | static_cast<unsigned char>(t[1])] = 1;
        lengths.insert(t.size());
        same = same && t[0] == special_to_id_.begin()->first[0];
    }
    special_len_.assign(lengths.rbegin(), lengths.rend());
    special_first_ = same ? special_to_id_.begin()->first[0] : 0;
}

size_t BpeTokenizer::next_special(const std::string& text, size_t from, int32_t& id, size_t& len) const {
    for (size_t p = from; p + 1 < text.size() && !special_len_.empty(); ++p) {
        if (special_first_) {
            p = text.find(special_first_, p);
            if (p == std::string::npos || p + 1 >= text.size()) break;
        }
        if (!special_start_[static_cast<unsigned char>(text[p]) << 8 | static_cast<unsigned char>(text[p + 1])]) continue;
        for (size_t n : special_len_) {
            if (n > text.size() - p) continue;
            const auto it = special_to_id_.find(std::string_view(text).substr(p, n));
            if (it == special_to_id_.end()) continue;
            id = it->second;
            len = n;
            return p;
        }
    }
    return std::string::npos;
}

namespace {
#include "unicode_tables.inc"

bool in_table(const uint32_t (*t)[2], size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c < t[mid][0]) hi = mid;
        else if (c > t[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}
#define IN_TAB(T, c) in_table(T, sizeof(T) / sizeof(T[0]), c)
bool is_L(uint32_t c) { return IN_TAB(kL, c); }
bool is_M(uint32_t c) { return IN_TAB(kM, c); }
bool is_N(uint32_t c) { return IN_TAB(kN, c); }
bool is_S(uint32_t c) { return IN_TAB(kWS, c); }

// Decode one UTF-8 code point at s[i]; invalid bytes become a 1-byte "other" char (0xFFFFFFFF).
uint32_t next_cp(const std::string& s, size_t i, size_t& len) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { len = 1; return c; }
    int n = (c >= 0xF0 && c < 0xF8) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC2 && c < 0xE0) ? 2 : 0;
    if (c >= 0xF8) n = 0;
    if (n == 0 || i + n > s.size()) { len = 1; return 0xFFFFFFFFu; }
    uint32_t cp = (n == 2) ? (c & 0x1F) : (n == 3) ? (c & 0x0F) : (c & 0x07);
    for (int k = 1; k < n; ++k) {
        unsigned char cc = static_cast<unsigned char>(s[i + k]);
        if ((cc & 0xC0) != 0x80) { len = 1; return 0xFFFFFFFFu; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    if ((n == 3 && cp < 0x800) || (n == 4 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp < 0xE000)) {
        len = 1; return 0xFFFFFFFFu;
    }
    len = static_cast<size_t>(n);
    return cp;
}

struct Cp { uint32_t c; size_t pos; size_t len; };

inline bool is_nl(uint32_t c) { return c == '\n' || c == '\r'; }

// Splits [b,e) of s into pre-tokens following the Qwen4 pattern:
//  (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//  | \s*[\r\n]+ | \s+(?!\S) | \s+
void pretokenize(const std::string& s, size_t b, size_t e, std::vector<std::pair<size_t, size_t>>& out) {
    std::vector<Cp> cps;
    cps.reserve(e - b);
    for (size_t i = b; i < e;) {
        size_t l;
        uint32_t c = next_cp(s, i, l);
        if (i + l > e) { l = 1; c = 0xFFFFFFFFu; }
        cps.push_back({c, i, l});
        i += l;
    }
    const size_t n = cps.size();
    auto end_pos = [&](size_t k) { return k < n ? cps[k].pos : e; };
    auto isLM = [&](size_t k) { return is_L(cps[k].c) || is_M(cps[k].c); };
    auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
    size_t i = 0;
    while (i < n) {
        const uint32_t c = cps[i].c;
        size_t j = 0;  // end (cp index) of match, 0 = none
        // 1. contractions
        if (c == '\'' && i + 1 < n) {
            uint32_t a = lower(cps[i + 1].c);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') j = i + 2;
            else if (i + 2 < n) {
                uint32_t b2 = lower(cps[i + 2].c);
                if ((a == 'r' && b2 == 'e') || (a == 'v' && b2 == 'e') || (a == 'l' && b2 == 'l')) j = i + 3;
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!j) {
            size_t k = i;
            if (!is_nl(c) && !is_L(c) && !is_N(c)) k = i + 1;   // optional prefix char
            if (k < n && isLM(k)) {
                while (k < n && isLM(k)) ++k;
                j = k;
            } else if (k == i + 1 && isLM(i)) {                 // backtrack: no prefix (prefix char is an M mark)
                k = i;
                while (k < n && isLM(k)) ++k;
                j = k;
            }
        }
        // 3. \p{N}
        if (!j && is_N(c)) j = i + 1;
        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (!j) {
            auto sym = [&](size_t k) { uint32_t x = cps[k].c; return !is_S(x) && !is_L(x) && !is_M(x) && !is_N(x); };
            size_t k = i;
            if (c == ' ') ++k;
            if (k < n && sym(k)) {
                while (k < n && sym(k)) ++k;
                while (k < n && is_nl(cps[k].c)) ++k;
                j = k;
            }
        }
        if (!j && is_S(c)) {
            size_t w = i;
            while (w < n && is_S(cps[w].c)) ++w;   // maximal whitespace run [i,w)
            size_t last_nl = n;
            for (size_t k = w; k > i; --k) if (is_nl(cps[k - 1].c)) { last_nl = k - 1; break; }
            if (last_nl != n) j = last_nl + 1;     // 5. \s*[\r\n]+
            else if (w == n) j = w;                // 6. \s+(?!\S) at end of text
            else if (w - i > 1) j = w - 1;         //    leave last space for the next token
            else j = w;                            // 7. \s+
        }
        if (!j) j = i + 1;   // unreachable for valid classes; safety
        out.emplace_back(cps[i].pos, end_pos(j));
        i = j;
    }
}

}  // namespace

void BpeTokenizer::bpe_piece(const std::string& s, size_t b, size_t e, std::vector<int32_t>& out) const {
    auto whole = bytes_to_id_.find(std::string_view(s).substr(b, e - b));
    if (whole != bytes_to_id_.end()) { out.push_back(whole->second); return; }
    const size_t n = e - b;
    // Doubly linked list of parts, min-heap on (rank, left start) -> same result as tiktoken's
    // "merge lowest rank pair, leftmost first".
    struct Node { size_t st, en; int prev, next; bool alive; };
    std::vector<Node> nd(n);
    for (size_t i = 0; i < n; ++i) nd[i] = {b + i, b + i + 1, static_cast<int>(i) - 1, (i + 1 < n) ? static_cast<int>(i) + 1 : -1, true};
    using Item = std::tuple<int32_t, size_t, int, size_t, size_t>;  // rank, start, left node, left end, right end (validation)
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    std::string cand;
    auto try_push = [&](int l) {
        int r = nd[l].next;
        if (r < 0) return;
        cand.assign(s, nd[l].st, nd[r].en - nd[l].st);
        auto it = bytes_to_id_.find(cand);
        if (it != bytes_to_id_.end()) pq.emplace(it->second, nd[l].st, l, nd[l].en, nd[r].en);
    };
    for (size_t i = 0; i + 1 < n; ++i) try_push(static_cast<int>(i));
    while (!pq.empty()) {
        auto [rank, st, l, len_, ren] = pq.top();
        pq.pop();
        (void)rank; (void)st;
        if (!nd[l].alive || nd[l].en != len_) continue;
        int r = nd[l].next;
        if (r < 0 || !nd[r].alive || nd[r].en != ren) continue;
        nd[l].en = nd[r].en;
        nd[r].alive = false;
        nd[l].next = nd[r].next;
        if (nd[r].next >= 0) nd[nd[r].next].prev = l;
        if (nd[l].prev >= 0) try_push(nd[l].prev);
        try_push(l);
    }
    for (int i = 0; i >= 0 && i < static_cast<int>(n); i = nd[i].next) {
        if (!nd[i].alive) break;
        cand.assign(s, nd[i].st, nd[i].en - nd[i].st);
        auto it = bytes_to_id_.find(cand);
        if (it != bytes_to_id_.end()) out.push_back(it->second);
        if (nd[i].next < 0) break;
    }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    size_t pos = 0;
    std::vector<std::pair<size_t, size_t>> pieces;
    while (pos < text.size()) {
        int32_t sp_id = -1;
        size_t sp_len = 0;
        const size_t next_sp = allow_special ? next_special(text, pos, sp_id, sp_len) : std::string::npos;
        size_t seg_end = (next_sp == std::string::npos) ? text.size() : next_sp;
        if (seg_end > pos) {
            pieces.clear();
            if (split_) {
                split_(text, pos, seg_end, pieces);
                for (const auto& pr : pieces) merge_piece(text.data() + pr.first, pr.second - pr.first, out);
            } else {
                pretokenize(text, pos, seg_end, pieces);
                for (const auto& pr : pieces) bpe_piece(text, pr.first, pr.second, out);
            }
        }
        if (next_sp != std::string::npos) {
            out.push_back(sp_id);
            pos = next_sp + sp_len;
        } else {
            break;
        }
    }
    return out;
}

std::string BpeTokenizer::decode_token(int32_t id) const {
    auto sit = id_to_special_.find(id);
    if (sit != id_to_special_.end()) return sit->second;
    if (id >= 0 && static_cast<size_t>(id) < id_to_bytes_.size()) {
        return id_to_bytes_[id];
    }
    return "";
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (int32_t id : ids) s += decode_token(id);
    return s;
}

}  // namespace bfuzed
