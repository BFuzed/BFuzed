// matcher_arena.hpp - internal: the memo tables behind GrammarState.
//
// A stack of the pushdown machine is an interned node (position of its top element, node below it; node 0 is the empty
// stack), so two stacks are equal iff their ids are. A state holds a SET of stacks, also interned (sorted node ids), so
// "the state after this character" is a table lookup keyed by (set id, code point). One Arena belongs to one request and
// is shared by the copies of its state; it is not thread safe.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "grammar/grammar.hpp"

namespace bfuzed::grammar::detail {
constexpr uint32_t kEmptySet = 0;      ///< no stack at all (the walk is dead)
constexpr uint32_t kCompleteSet = 1;   ///< exactly the empty stack (parsing is complete)

class Arena {
public:
    explicit Arena(const Grammar& g);

    const Grammar& grammar() const { return *g_; }

    // ---- interning
    uint32_t node(uint32_t pos, uint32_t below);
    uint32_t intern_set(std::vector<uint32_t>&& sorted_unique);

    struct SetData {
        std::vector<uint32_t> stacks;   ///< sorted node ids
        uint32_t table = 0;             ///< offset of the 128 ASCII transitions in ascii_
        bool has_empty = false;         ///< contains the empty stack
        bool has_token = false;         ///< contains a stack that waits for a token id
        uint32_t text_set = 0;          ///< the same set without the token-waiting stacks
    };
    const SetData& set(uint32_t id) const { return sets_[id]; }
    size_t set_count() const { return sets_.size(); }
    size_t node_count() const { return nodes_.size(); }

    // ---- the machine
    uint32_t initial_set();
    /// The terminal stacks (and the empty stack) a stack expands to.
    uint32_t closure(uint32_t node);
    /// The set after one code point.
    uint32_t step(uint32_t set, uint32_t cp) {
        if (cp < 128) {
            const int32_t v = ascii_[sets_[set].table + cp];
            if (v != kUnknown) return static_cast<uint32_t>(v);
        }
        return step_slow(set, cp);
    }
    /// Feeds bytes through the UTF-8 decoder; false when a byte is invalid or the set dies. `bits`/`rem` = the open sequence.
    bool feed(uint32_t& set, uint32_t& bits, int& rem, const char* bytes, size_t n);
    /// Whether some live stack may still accept a completion of the open UTF-8 sequence.
    bool partial_ok(uint32_t set, uint32_t bits, int rem);

    /// Merges sets (by id) into one set.
    uint32_t union_sets(std::vector<uint32_t>& parts);

    /// The type of the element on top of a (non-empty) stack.
    ElemType top_type(uint32_t n) const { return g_->elements()[nodes_[n].pos].type; }
    uint32_t top_value(uint32_t n) const { return g_->elements()[nodes_[n].pos].value; }
    /// Token step for the stacks that wait for a token id: the set they move to (kEmptySet when none matches). `named_only`: not those that wait for any token but one.
    uint32_t step_tokens(uint32_t set, int32_t token_id, bool named_only = false);

    // ---- diagnostics / migration
    std::vector<std::vector<uint32_t>> export_stacks(uint32_t set) const;   ///< positions bottom to top
    uint32_t import_stacks(const std::vector<std::vector<uint32_t>>& stacks);

    // ---- mask memo
    struct MaskEntry {
        uint64_t vocab_id = 0;
        uint32_t set = 0;
        uint64_t tick = 0;
        std::vector<uint8_t> mask;
    };
    const std::vector<uint8_t>* find_mask(uint64_t vocab_id, uint32_t set);
    void store_mask(uint64_t vocab_id, uint32_t set, const std::vector<uint8_t>& mask);

private:
    static constexpr int32_t kUnknown = -2;

    struct Node {
        uint32_t pos;
        uint32_t below;
    };

    uint32_t step_slow(uint32_t set, uint32_t cp);
    uint32_t compute_step(uint32_t set, uint32_t cp);
    /// Whether the class starting at `pos` matches `cp`; `next` = position after the class.
    bool class_matches(uint32_t pos, uint32_t cp, uint32_t& next) const;
    bool class_may_match(uint32_t pos, uint32_t lo, uint32_t hi) const;

    const Grammar* g_;
    std::vector<Node> nodes_;
    std::unordered_map<uint64_t, uint32_t> node_index_;
    std::vector<uint32_t> closure_of_;   ///< per node: closure set id + 1 (0 = not computed)

    std::vector<SetData> sets_;
    std::unordered_map<std::string, uint32_t> set_index_;
    std::vector<int32_t> ascii_;
    std::unordered_map<uint64_t, int32_t> wide_;      ///< (set, cp >= 128) -> set
    std::unordered_map<uint64_t, bool> partial_;      ///< (set, bits, rem) -> verdict
    uint32_t initial_ = 0;

    std::vector<MaskEntry> masks_;
    uint64_t tick_ = 0;
};

}  // namespace bfuzed::grammar::detail
