// state.cpp - GrammarState: the walker over a compiled grammar, lazy triggers, and the allowed-token mask.
#include <algorithm>
#include <regex>
#include <stdexcept>

#include "grammar/grammar.hpp"
#include "grammar/matcher_arena.hpp"

namespace bfuzed::grammar {
using detail::Arena;
using detail::kCompleteSet;
using detail::kEmptySet;

namespace {
constexpr size_t kNpos = static_cast<size_t>(-1);
constexpr size_t kArenaSetLimit = 50000;
constexpr size_t kArenaNodeLimit = 2000000;

using RegexList = std::vector<std::regex>;
const RegexList& regex_list(const std::shared_ptr<const void>& p) { return *static_cast<const RegexList*>(p.get()); }

// The offset where the grammar must start according to `rx` over `buf`: the first capture group that matched some text,
// else the start of the whole match.
bool pattern_start(const std::regex& rx, const std::string& pattern, const std::string& buf, size_t& start) {
    std::smatch m;
    bool found = false;
    if (pattern.size() >= 2 && pattern.front() == '^' && pattern.back() == '$') found = std::regex_match(buf, m, rx);
    if (!found) found = std::regex_search(buf, m, rx);
    if (!found) return false;
    start = static_cast<size_t>(m.position(0));
    for (size_t i = 1; i < m.size(); ++i) {
        if (m[i].matched && m[i].length() > 0) {
            start = static_cast<size_t>(m.position(i));
            break;
        }
    }
    return true;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ triggers

bool Triggers::valid(std::string& err) const {
    for (const std::string& p : patterns) {
        try {
            std::regex rx(p);
        } catch (const std::regex_error& e) {
            err = "trigger pattern '" + p + "': " + e.what();
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ construction

GrammarState::GrammarState(std::shared_ptr<const Grammar> grammar, Triggers triggers) : grammar_(std::move(grammar)), triggers_(std::move(triggers)) {
    std::string err;
    if (!triggers_.valid(err)) throw std::invalid_argument(err);
    if (!grammar_) return;
    auto rx = std::make_shared<RegexList>();
    for (const std::string& p : triggers_.patterns) rx->emplace_back(p);
    regexes_ = std::move(rx);
    for (const std::string& w : triggers_.words) longest_word_ = std::max(longest_word_, w.size());
    arena_ = std::make_shared<Arena>(*grammar_);
    active_ = !triggers_.lazy();
    set_ = arena_->initial_set();
}

void GrammarState::reset() {
    if (!grammar_) return;
    active_ = !triggers_.lazy();
    part_bits_ = 0;
    part_rem_ = 0;
    tail_.clear();
    pieces_.clear();
    set_ = arena_->initial_set();
}

void GrammarState::compact_if_large() {
    if (!arena_ || (arena_->set_count() < kArenaSetLimit && arena_->node_count() < kArenaNodeLimit)) return;
    const auto stacks = arena_->export_stacks(set_);
    auto fresh = std::make_shared<Arena>(*grammar_);
    set_ = fresh->import_stacks(stacks);
    arena_ = std::move(fresh);
}

// ------------------------------------------------------------------------------------------------ queries

bool GrammarState::accepting() const {
    if (!grammar_ || !active_) return true;
    return part_rem_ == 0 && arena_->set(set_).has_empty;
}

bool GrammarState::dead() const { return grammar_ && active_ && set_ == kEmptySet; }

bool GrammarState::at_rest() const { return set_ == kCompleteSet && part_rem_ == 0; }

size_t GrammarState::stack_count() const { return arena_ ? arena_->set(set_).stacks.size() : 0; }

// ------------------------------------------------------------------------------------------------ accept

// The token step: advances (set, bits, rem) over one token; on false they hold garbage (callers pass copies).
bool GrammarState::accept_active(std::string_view bytes, int32_t token_id, uint32_t& set, uint32_t& bits, int& rem) const {
    Arena& A = *arena_;
    if (set == kEmptySet) return false;
    if (!A.set(set).has_token) return A.feed(set, bits, rem, bytes.data(), bytes.size());

    // some stacks wait for a token id: those move on by id, the text stacks are fed the bytes
    const uint32_t text_set = A.set(set).text_set;
    const uint32_t moved = A.step_tokens(set, token_id);
    uint32_t ts = text_set, tb = bits;
    int tr = rem;
    bool text_ok = false;
    if (ts != kEmptySet) text_ok = A.feed(ts, tb, tr, bytes.data(), bytes.size());
    std::vector<uint32_t> parts{moved};
    if (text_ok) parts.push_back(ts);
    const uint32_t joined = A.union_sets(parts);
    if (joined == kEmptySet) return false;
    set = joined;
    if (text_ok) {
        bits = tb;
        rem = tr;
    }
    return true;
}

bool GrammarState::accept(std::string_view bytes, int32_t token_id) {
    if (!grammar_) return true;
    if (!active_) return accept_waiting(bytes, token_id);
    compact_if_large();
    uint32_t set = set_, bits = part_bits_;
    int rem = part_rem_;
    if (!accept_active(bytes, token_id, set, bits, rem)) return false;
    set_ = set;
    part_bits_ = bits;
    part_rem_ = rem;
    if (triggers_.lazy() && !triggers_.once && at_rest()) reset();
    return true;
}

bool GrammarState::accept_named(int32_t token_id) {
    if (!grammar_ || !active_ || part_rem_ != 0 || !arena_->set(set_).has_token) return false;
    const uint32_t moved = arena_->step_tokens(set_, token_id, true);
    if (moved == kEmptySet) return false;
    set_ = moved;
    if (triggers_.lazy() && !triggers_.once && at_rest()) reset();
    return true;
}

bool GrammarState::allows(std::string_view bytes, int32_t token_id) const {
    if (!grammar_) return true;
    if (!active_) {
        GrammarState copy(*this);
        return copy.accept(bytes, token_id);
    }
    uint32_t set = set_, bits = part_bits_;
    int rem = part_rem_;
    return accept_active(bytes, token_id, set, bits, rem);
}

// Replays text from a fresh start of the grammar; on success this state becomes active at the resulting position.
bool GrammarState::start_from_token(std::string_view bytes, int32_t token_id) {
    uint32_t set = arena_->initial_set(), bits = 0;
    int rem = 0;
    if (!accept_active(bytes, token_id, set, bits, rem)) return false;
    set_ = set;
    part_bits_ = bits;
    part_rem_ = rem;
    active_ = true;
    tail_.clear();
    pieces_.clear();
    if (!triggers_.once && at_rest()) reset();
    return true;
}

bool GrammarState::start_from_text(size_t from) {
    // tail_ / pieces_ already hold the new buffer
    uint32_t set = arena_->initial_set(), bits = 0;
    int rem = 0;
    if (!regex_list(regexes_).empty()) {
        for (const Piece& p : pieces_) {
            if (p.end <= from) continue;
            const size_t begin = std::max(p.begin, from);
            if (!accept_active(std::string_view(tail_).substr(begin, p.end - begin), p.id, set, bits, rem)) return false;
        }
    } else if (!accept_active(std::string_view(tail_).substr(from), -1, set, bits, rem)) {
        return false;
    }
    set_ = set;
    part_bits_ = bits;
    part_rem_ = rem;
    active_ = true;
    tail_.clear();
    pieces_.clear();
    if (!triggers_.once && at_rest()) reset();
    return true;
}

bool GrammarState::accept_waiting(std::string_view bytes, int32_t token_id) {
    if (token_id >= 0 && std::find(triggers_.tokens.begin(), triggers_.tokens.end(), token_id) != triggers_.tokens.end())
        return start_from_token(bytes, token_id);

    const RegexList& regexes = regex_list(regexes_);
    const bool with_patterns = !regexes.empty();
    std::string buf = tail_;
    buf.append(bytes);
    size_t from = kNpos;
    for (const std::string& w : triggers_.words) {
        if (w.empty()) continue;
        const size_t offset = tail_.size() >= w.size() ? tail_.size() - w.size() + 1 : 0;
        const size_t at = buf.find(w, offset);
        if (at != std::string::npos) from = std::min(from, at);
    }
    std::vector<Piece> pieces = pieces_;
    if (with_patterns) {
        pieces.push_back({token_id, tail_.size(), buf.size()});
        for (size_t i = 0; i < regexes.size(); ++i) {
            size_t start = 0;
            if (pattern_start(regexes[i], triggers_.patterns[i], buf, start)) {
                from = std::min(from, start);
                break;
            }
        }
    }
    if (from == kNpos) {
        if (with_patterns) {
            tail_ = std::move(buf);
            pieces_ = std::move(pieces);
        } else {
            const size_t keep = longest_word_ > 1 ? longest_word_ - 1 : 0;
            tail_ = buf.size() > keep ? buf.substr(buf.size() - keep) : std::move(buf);
        }
        return true;
    }
    // try the grammar over the buffer; the old tail is kept when it refuses
    std::string old_tail = std::move(tail_);
    std::vector<Piece> old_pieces = std::move(pieces_);
    tail_ = std::move(buf);
    pieces_ = std::move(pieces);
    if (start_from_text(from)) return true;
    tail_ = std::move(old_tail);
    pieces_ = std::move(old_pieces);
    return false;
}

// ------------------------------------------------------------------------------------------------ mask

namespace {
struct MaskWalk {
    Arena& a;
    const Vocab::Trie& t;
    uint8_t* out;

    void mark(uint32_t node) const {
        for (uint32_t i = t.tok_begin[node]; i < t.tok_begin[node + 1]; ++i) out[t.tok[i]] = 1;
    }

    void walk(uint32_t node, uint32_t set, uint32_t bits, int rem) {
        const uint32_t end = t.child_begin[node + 1];
        for (uint32_t i = t.child_begin[node]; i < end; ++i) {
            const unsigned char c = t.child_byte[i];
            const uint32_t child = t.child_node[i];
            uint32_t s = set, b = bits;
            int r = rem;
            if (rem == 0) {
                if (c < 0x80) {
                    s = a.step(set, c);
                    if (s == kEmptySet) continue;
                } else {
                    if (c >= 0xC2 && c <= 0xDF) {
                        b = c & 0x1F;
                        r = 1;
                    } else if (c >= 0xE0 && c <= 0xEF) {
                        b = c & 0x0F;
                        r = 2;
                    } else if (c >= 0xF0 && c <= 0xF4) {
                        b = c & 0x07;
                        r = 3;
                    } else {
                        continue;
                    }
                    if (!a.partial_ok(set, b, r)) continue;
                }
            } else {
                if ((c & 0xC0) != 0x80) continue;
                if (rem == 2 && bits == 0 && c < 0xA0) continue;
                if (rem == 2 && bits == 0x0D && c >= 0xA0) continue;
                if (rem == 3 && bits == 0 && c < 0x90) continue;
                if (rem == 3 && bits == 4 && c >= 0x90) continue;
                b = (bits << 6) | (c & 0x3F);
                r = rem - 1;
                if (r == 0) {
                    const uint32_t cp = b;
                    b = 0;
                    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) continue;
                    s = a.step(set, cp);
                    if (s == kEmptySet) continue;
                } else if (!a.partial_ok(set, b, r)) {
                    continue;
                }
            }
            mark(child);
            walk(child, s, b, r);
        }
    }
};

}  // namespace

void GrammarState::fill_mask(const Vocab& vocab, std::vector<uint8_t>& out, bool use_cache) const {
    const size_t V = vocab.size();
    if (!grammar_ || !active_) {
        out.assign(V, 1);
        return;
    }
    Arena& A = *arena_;
    const bool closed = part_rem_ == 0;
    if (use_cache && closed) {
        if (const std::vector<uint8_t>* hit = A.find_mask(vocab.id(), set_)) {
            out = *hit;
            return;
        }
    }
    out.assign(V, 0);

    // text: every token whose bytes the stacks accept
    MaskWalk w{A, vocab.trie(), out.data()};
    w.walk(0, set_, part_bits_, part_rem_);

    // tokens the grammar names by id
    if (closed && A.set(set_).has_token) {
        for (uint32_t n : std::vector<uint32_t>(A.set(set_).stacks)) {
            if (n == 0) continue;
            const ElemType ty = A.top_type(n);
            const uint32_t id = A.top_value(n);
            if (ty == ElemType::Token) {
                if (id < V) out[id] = 1;
            } else if (ty == ElemType::TokenNot) {
                for (size_t v = 0; v < V; ++v)
                    if (v != id && !vocab.bytes(static_cast<int32_t>(v)).empty()) out[v] = 1;
            }
        }
    }

    // the end tokens: allowed exactly when the grammar can end
    const uint8_t can_end = (closed && A.set(set_).has_empty) ? 1 : 0;
    for (int32_t e : vocab.end_ids())
        if (e >= 0 && static_cast<size_t>(e) < V) out[static_cast<size_t>(e)] = can_end;

    if (use_cache && closed) A.store_mask(vocab.id(), set_, out);
}

}  // namespace bfuzed::grammar
