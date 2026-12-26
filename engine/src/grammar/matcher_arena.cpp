// matcher_arena.cpp - stack and stack-set interning, expansion, transitions and the UTF-8 feeder.
#include "grammar/matcher_arena.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace bfuzed::grammar::detail {
namespace {
inline bool is_token_type(ElemType t) { return t == ElemType::Token || t == ElemType::TokenNot; }
}

Arena::Arena(const Grammar& g) : g_(&g) {
    nodes_.push_back({0, 0});   // node 0: the empty stack
    closure_of_.push_back(0);
    intern_set({});               // set 0: no stack
    intern_set({0});              // set 1: just the empty stack
}

uint32_t Arena::node(uint32_t pos, uint32_t below) {
    const uint64_t key = (static_cast<uint64_t>(pos) << 32) | below;
    auto it = node_index_.find(key);
    if (it != node_index_.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back({pos, below});
    closure_of_.push_back(0);
    node_index_.emplace(key, id);
    return id;
}

uint32_t Arena::intern_set(std::vector<uint32_t>&& stacks) {
    const std::string key(reinterpret_cast<const char*>(stacks.data()), stacks.size() * sizeof(uint32_t));
    auto it = set_index_.find(key);
    if (it != set_index_.end()) return it->second;

    const uint32_t id = static_cast<uint32_t>(sets_.size());
    SetData d;
    d.stacks = std::move(stacks);
    d.table = static_cast<uint32_t>(ascii_.size());
    ascii_.resize(ascii_.size() + 128, d.stacks.empty() ? 0 : kUnknown);
    d.has_empty = !d.stacks.empty() && d.stacks.front() == 0;
    for (uint32_t n : d.stacks)
        if (n != 0 && is_token_type(top_type(n))) d.has_token = true;
    d.text_set = id;
    std::vector<uint32_t> text;
    if (d.has_token) {
        for (uint32_t n : d.stacks)
            if (n == 0 || !is_token_type(top_type(n))) text.push_back(n);
    }
    sets_.push_back(std::move(d));
    set_index_.emplace(key, id);
    if (sets_[id].has_token) {
        const uint32_t ts = intern_set(std::move(text));
        sets_[id].text_set = ts;
    }
    return id;
}

uint32_t Arena::union_sets(std::vector<uint32_t>& parts) {
    parts.erase(std::remove(parts.begin(), parts.end(), kEmptySet), parts.end());
    std::sort(parts.begin(), parts.end());
    parts.erase(std::unique(parts.begin(), parts.end()), parts.end());
    if (parts.empty()) return kEmptySet;
    if (parts.size() == 1) return parts[0];
    std::vector<uint32_t> all;
    for (uint32_t p : parts) all.insert(all.end(), sets_[p].stacks.begin(), sets_[p].stacks.end());
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    return intern_set(std::move(all));
}

uint32_t Arena::closure(uint32_t start) {
    if (closure_of_[start]) return closure_of_[start] - 1;
    std::vector<uint32_t> work{start}, found;
    std::unordered_set<uint32_t> seen;
    while (!work.empty()) {
        const uint32_t n = work.back();
        work.pop_back();
        if (!seen.insert(n).second) continue;
        if (n == 0) {
            found.push_back(0);
            continue;
        }
        const uint32_t pos = nodes_[n].pos;
        const Element e = g_->elements()[pos];
        if (e.type != ElemType::RuleRef) {
            found.push_back(n);
            continue;
        }
        const uint32_t below = nodes_[n].below;
        const bool has_next = !g_->closes_alt(pos + 1);
        const size_t alts = g_->alt_count(e.value);
        for (size_t k = 0; k < alts; ++k) {
            uint32_t b = below;
            if (has_next) b = node(pos + 1, b);
            const uint32_t first = g_->alt_start(e.value, k);
            if (!g_->closes_alt(first)) b = node(first, b);
            work.push_back(b);
        }
    }
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());
    const uint32_t id = intern_set(std::move(found));
    closure_of_[start] = id + 1;
    return id;
}

uint32_t Arena::initial_set() {
    if (initial_ != 0) return initial_;
    const uint32_t root = g_->root();
    std::vector<uint32_t> parts;
    const size_t alts = g_->alt_count(root);
    for (size_t k = 0; k < alts; ++k) {
        const uint32_t s = g_->alt_start(root, k);
        const uint32_t base = g_->closes_alt(s) ? 0 : node(s, 0);
        parts.push_back(closure(base));
    }
    initial_ = union_sets(parts);
    if (initial_ == 0) initial_ = kEmptySet;
    return initial_;
}

bool Arena::class_matches(uint32_t pos, uint32_t cp, uint32_t& next) const {
    const std::vector<Element>& E = g_->elements();
    const bool positive = E[pos].type != ElemType::CharNot;
    bool found = false;
    uint32_t i = pos;
    do {
        if (E[i].type == ElemType::CharAny) {
            found = true;
            ++i;
        } else if (E[i + 1].type == ElemType::CharRngUpper) {
            if (E[i].value <= cp && cp <= E[i + 1].value) found = true;
            i += 2;
        } else {
            if (E[i].value == cp) found = true;
            ++i;
        }
    } while (E[i].type == ElemType::CharAlt);
    next = i;
    return found == positive;
}

bool Arena::class_may_match(uint32_t pos, uint32_t lo, uint32_t hi) const {
    const std::vector<Element>& E = g_->elements();
    const bool positive = E[pos].type != ElemType::CharNot;
    uint32_t i = pos;
    do {
        if (E[i].type == ElemType::CharAny) return true;
        if (E[i + 1].type == ElemType::CharRngUpper) {
            if (E[i].value <= hi && lo <= E[i + 1].value) return positive;
            i += 2;
        } else {
            if (lo <= E[i].value && E[i].value <= hi) return positive;
            ++i;
        }
    } while (E[i].type == ElemType::CharAlt);
    return !positive;
}

uint32_t Arena::compute_step(uint32_t set_id, uint32_t cp) {
    const std::vector<uint32_t> stacks = sets_[set_id].stacks;   // a copy: interning below may grow sets_
    std::vector<uint32_t> parts;
    for (uint32_t n : stacks) {
        if (n == 0) continue;
        const uint32_t pos = nodes_[n].pos;
        const uint32_t below = nodes_[n].below;
        if (is_token_type(g_->elements()[pos].type)) continue;
        uint32_t next = 0;
        if (!class_matches(pos, cp, next)) continue;
        uint32_t base = below;
        if (!g_->closes_alt(next)) base = node(next, base);
        parts.push_back(closure(base));
    }
    return union_sets(parts);
}

uint32_t Arena::step_slow(uint32_t set_id, uint32_t cp) {
    if (cp < 128) {
        const uint32_t r = compute_step(set_id, cp);
        ascii_[sets_[set_id].table + cp] = static_cast<int32_t>(r);
        return r;
    }
    const uint64_t key = (static_cast<uint64_t>(set_id) << 32) | cp;
    auto it = wide_.find(key);
    if (it != wide_.end()) return static_cast<uint32_t>(it->second);
    const uint32_t r = compute_step(set_id, cp);
    wide_.emplace(key, static_cast<int32_t>(r));
    return r;
}

uint32_t Arena::step_tokens(uint32_t set_id, int32_t token_id, bool named_only) {
    const std::vector<uint32_t> stacks = sets_[set_id].stacks;
    std::vector<uint32_t> parts;
    if (token_id < 0) return kEmptySet;
    for (uint32_t n : stacks) {
        if (n == 0) continue;
        const uint32_t pos = nodes_[n].pos;
        const Element e = g_->elements()[pos];
        if (!is_token_type(e.type) || (named_only && e.type != ElemType::Token)) continue;
        const bool hit = e.type == ElemType::Token ? static_cast<uint32_t>(token_id) == e.value : static_cast<uint32_t>(token_id) != e.value;
        if (!hit) continue;
        uint32_t base = nodes_[n].below;
        if (!g_->closes_alt(pos + 1)) base = node(pos + 1, base);
        parts.push_back(closure(base));
    }
    return union_sets(parts);
}

bool Arena::partial_ok(uint32_t set_id, uint32_t bits, int rem) {
    if (rem == 1 && bits < 2) return false;
    const uint64_t key = (static_cast<uint64_t>(set_id) << 32) | (static_cast<uint64_t>(bits) << 2) | static_cast<uint64_t>(rem);
    auto it = partial_.find(key);
    if (it != partial_.end()) return it->second;
    uint32_t lo = bits << (6 * rem);
    const uint32_t hi = lo + (1u << (6 * rem)) - 1;
    if (lo == 0) {
        if (rem == 2) lo = 0x800;
        else if (rem == 3) lo = 0x10000;
    }
    bool ok = false;
    for (uint32_t n : sets_[set_id].stacks) {
        if (n == 0) continue;
        const uint32_t pos = nodes_[n].pos;
        if (is_token_type(g_->elements()[pos].type)) continue;
        if (class_may_match(pos, lo, hi)) {
            ok = true;
            break;
        }
    }
    partial_.emplace(key, ok);
    return ok;
}

bool Arena::feed(uint32_t& set_id, uint32_t& bits, int& rem, const char* bytes, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(bytes[i]);
        if (rem == 0) {
            if (c < 0x80) {
                set_id = step(set_id, c);
                if (set_id == kEmptySet) return false;
                continue;
            }
            if (c >= 0xC2 && c <= 0xDF) {
                bits = c & 0x1F;
                rem = 1;
            } else if (c >= 0xE0 && c <= 0xEF) {
                bits = c & 0x0F;
                rem = 2;
            } else if (c >= 0xF0 && c <= 0xF4) {
                bits = c & 0x07;
                rem = 3;
            } else {
                return false;
            }
            continue;
        }
        if ((c & 0xC0) != 0x80) return false;
        if (rem == 2 && bits == 0 && c < 0xA0) return false;
        if (rem == 2 && bits == 0x0D && c >= 0xA0) return false;
        if (rem == 3 && bits == 0 && c < 0x90) return false;
        if (rem == 3 && bits == 4 && c >= 0x90) return false;
        bits = (bits << 6) | (c & 0x3F);
        --rem;
        if (rem == 0) {
            const uint32_t cp = bits;
            bits = 0;
            if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
            set_id = step(set_id, cp);
            if (set_id == kEmptySet) return false;
        }
    }
    if (rem > 0 && !partial_ok(set_id, bits, rem)) return false;
    return true;
}

std::vector<std::vector<uint32_t>> Arena::export_stacks(uint32_t set_id) const {
    std::vector<std::vector<uint32_t>> out;
    for (uint32_t n : sets_[set_id].stacks) {
        std::vector<uint32_t> positions;
        for (uint32_t cur = n; cur != 0; cur = nodes_[cur].below) positions.push_back(nodes_[cur].pos);
        std::reverse(positions.begin(), positions.end());
        out.push_back(std::move(positions));
    }
    return out;
}

uint32_t Arena::import_stacks(const std::vector<std::vector<uint32_t>>& stacks) {
    std::vector<uint32_t> ids;
    for (const auto& s : stacks) {
        uint32_t n = 0;
        for (uint32_t pos : s) n = node(pos, n);
        ids.push_back(n);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return intern_set(std::move(ids));
}

const std::vector<uint8_t>* Arena::find_mask(uint64_t vocab_id, uint32_t set_id) {
    for (MaskEntry& e : masks_) {
        if (e.vocab_id == vocab_id && e.set == set_id) {
            e.tick = ++tick_;
            return &e.mask;
        }
    }
    return nullptr;
}

void Arena::store_mask(uint64_t vocab_id, uint32_t set_id, const std::vector<uint8_t>& mask) {
    constexpr size_t kMaxEntries = 32;
    MaskEntry* slot = nullptr;
    if (masks_.size() < kMaxEntries) {
        masks_.emplace_back();
        slot = &masks_.back();
    } else {
        slot = &masks_[0];
        for (MaskEntry& e : masks_)
            if (e.tick < slot->tick) slot = &e;
    }
    slot->vocab_id = vocab_id;
    slot->set = set_id;
    slot->tick = ++tick_;
    slot->mask = mask;
}

}  // namespace bfuzed::grammar::detail
