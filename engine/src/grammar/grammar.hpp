// grammar.hpp - GBNF text -> compiled grammar, the pushdown state that follows generated text through it, the vocabulary
// trie and the allowed-token mask, and lazy triggers.
//
// A compiled Grammar is immutable and shared; every request owns a GrammarState (cheap to copy: copies share the
// per-request memo tables). Distinct states over one Grammar may run on different threads; one state and its copies may not.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace bfuzed::grammar {
namespace detail {
class Arena;
}

// ---------------------------------------------------------------------------------------------------- compiled form

enum class ElemType : uint8_t {
    End,            ///< ends the rule
    Alt,            ///< separates two alternatives of a rule
    RuleRef,        ///< value = rule id
    Char,           ///< first member of a character class, or a literal character; value = code point
    CharNot,        ///< first member of a negated class
    CharRngUpper,   ///< upper end of the range whose lower end is the previous element
    CharAlt,        ///< a further member of a class
    CharAny,        ///< any single code point
    Token,          ///< one token id
    TokenNot,       ///< any token id except this one
};

struct Element {
    ElemType type = ElemType::End;
    uint32_t value = 0;
};

/// Resolves the text "<name>" (angle brackets included) to a token id; false when it is not exactly one token.
using TokenResolver = std::function<bool(const std::string& text, uint32_t& id)>;

struct ParseOptions {
    std::string root = "root";   ///< name of the entry rule
    TokenResolver token;         ///< needed only for <name> token references (<[id]> needs none)
};

class Grammar {
public:
    /// Compiles GBNF text. Null with `err` ("grammar: ...") on failure; never throws.
    static std::shared_ptr<const Grammar> parse(std::string_view text, std::string& err);
    static std::shared_ptr<const Grammar> parse(std::string_view text, std::string& err, const ParseOptions& options);
    /// A grammar from rules already in element form (each rule ends with End; alternatives are separated by Alt).
    static std::shared_ptr<const Grammar> from_rules(const std::vector<std::vector<Element>>& rules, uint32_t root, std::string& err);

    const std::vector<Element>& elements() const { return elems_; }      ///< all rules back to back
    uint32_t root() const { return root_; }

    // ---- for the matcher (internal) ----
    size_t alt_count(uint32_t rule) const { return alt_index_[rule + 1] - alt_index_[rule]; }
    uint32_t alt_start(uint32_t rule, size_t k) const { return alt_starts_[alt_index_[rule] + k]; }
    /// True when the element at `pos` closes its alternative (End or Alt).
    bool closes_alt(uint32_t pos) const { return elems_[pos].type == ElemType::End || elems_[pos].type == ElemType::Alt; }

private:
    friend struct GrammarBuilder;
    Grammar() = default;

    std::vector<Element> elems_;
    std::vector<uint32_t> rule_start_;
    std::vector<uint32_t> alt_index_;    ///< alt_index_[r] .. alt_index_[r+1] index alt_starts_
    std::vector<uint32_t> alt_starts_;
    std::vector<std::string> names_;
    uint32_t root_ = 0;
};

// ---------------------------------------------------------------------------------------------------- vocabulary

/// The token vocabulary the mask is computed over: bytes[id] = UTF-8 bytes of the token (empty = never text) and the ids
/// that end generation. Immutable after construction; shared by many states and threads.
class Vocab {
public:
    Vocab(std::vector<std::string> bytes, std::vector<int32_t> end_ids);

    size_t size() const { return bytes_.size(); }
    const std::string& bytes(int32_t id) const { return bytes_[static_cast<size_t>(id)]; }
    const std::vector<int32_t>& end_ids() const { return end_ids_; }
    /// A process-unique non-zero number (every constructed Vocab gets a new one).
    uint64_t id() const { return id_; }

    /// Byte trie over the text tokens, flattened (for the matcher).
    struct Trie {
        std::vector<uint32_t> child_begin;   ///< per node: first index into child_byte / child_node (size = nodes + 1)
        std::vector<uint8_t> child_byte;
        std::vector<uint32_t> child_node;
        std::vector<uint32_t> tok_begin;     ///< per node: first index into tok (size = nodes + 1)
        std::vector<int32_t> tok;
    };
    const Trie& trie() const { return trie_; }

private:
    std::vector<std::string> bytes_;
    std::vector<int32_t> end_ids_;
    uint64_t id_ = 0;
    Trie trie_;
};

// ---------------------------------------------------------------------------------------------------- triggers

/// Lazy start conditions: until one fires the state does not constrain the text.
struct Triggers {
    std::vector<std::string> words;       ///< substrings of the output
    std::vector<int32_t> tokens;          ///< token ids
    std::vector<std::string> patterns;    ///< ECMAScript regular expressions over the output so far
    bool once = false;                    ///< after the grammar completes, stay complete instead of waiting for the next trigger

    bool lazy() const { return !words.empty() || !tokens.empty() || !patterns.empty(); }
    /// False with `err` = "trigger pattern 'P': <message>" for the first pattern that is not a valid regular expression.
    bool valid(std::string& err) const;
};

// ---------------------------------------------------------------------------------------------------- state

class GrammarState {
public:
    GrammarState() = default;   ///< a null state: accepts everything, mask all ones
    /// Throws std::invalid_argument (the text of Triggers::valid) when a trigger pattern is invalid.
    explicit GrammarState(std::shared_ptr<const Grammar> grammar, Triggers triggers = {});

    /// False only while a lazy state waits for its trigger.
    bool active() const { return grammar_ && active_; }
    /// The text so far is a complete sentence (always true while waiting for a trigger).
    bool accepting() const;
    /// Active with no live stack (cannot happen through accept(); kept for diagnostics).
    bool dead() const;

    /// Advances over the bytes of one token (token_id -1 = unknown). False leaves the state untouched.
    bool accept(std::string_view bytes, int32_t token_id = -1);
    bool allows(std::string_view bytes, int32_t token_id = -1) const;
    /// Advances over a token without text: only where the (active) grammar names it by its id.
    bool accept_named(int32_t token_id);

    /// out := vocab.size() entries, 1 = the token may follow. use_cache lets equal stack sets reuse earlier results.
    void fill_mask(const Vocab& vocab, std::vector<uint8_t>& out, bool use_cache = true) const;

    /// Back to the start (waiting for the trigger again when lazy).
    void reset();

    /// The live stacks.
    size_t stack_count() const;

private:
    bool accept_active(std::string_view bytes, int32_t token_id, uint32_t& set, uint32_t& part_bits, int& part_rem) const;
    bool accept_waiting(std::string_view bytes, int32_t token_id);
    bool start_from_token(std::string_view bytes, int32_t token_id);
    bool start_from_text(size_t from);
    bool at_rest() const;
    void compact_if_large();

    std::shared_ptr<const Grammar> grammar_;
    Triggers triggers_;
    std::shared_ptr<const void> regexes_;   ///< the compiled trigger patterns (std::vector<std::regex>, kept opaque so this header stays light)
    std::shared_ptr<detail::Arena> arena_;

    bool active_ = true;
    uint32_t set_ = 0;          ///< the live stacks (interned set id)
    uint32_t part_bits_ = 0;    ///< a UTF-8 sequence left open: the bits so far ...
    int part_rem_ = 0;          ///< ... and the continuation bytes still to come

    struct Piece {
        int32_t id;
        size_t begin, end;
    };
    std::string tail_;              ///< recent output while waiting for a trigger
    std::vector<Piece> pieces_;     ///< token spans inside tail_ (only with patterns)
    size_t longest_word_ = 0;
};

}  // namespace bfuzed::grammar
