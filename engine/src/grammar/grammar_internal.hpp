// grammar_internal.hpp - internal glue between the GBNF text parser and the grammar builder.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "grammar/grammar.hpp"

namespace bfuzed::grammar {
/// The rules the text parser produced: one element list per rule id (empty = referenced but never defined).
struct ParsedRules {
    std::vector<std::vector<Element>> rules;
    std::vector<std::string> names;   ///< name of every id (hidden rules included)
    bool has_root = false;
    uint32_t root = 0;
};

/// Parses GBNF text. False with `err` (without the "grammar: " prefix) on failure.
bool parse_gbnf_text(std::string_view text, const ParseOptions& options, ParsedRules& out, std::string& err);

/// Validates rules and turns them into a Grammar. Null with `err` (without prefix) on failure.
/// `names` empty = report rules by number.
struct GrammarBuilder {
    static std::shared_ptr<const Grammar> build(std::vector<std::vector<Element>> rules, uint32_t root, std::vector<std::string> names,
                                                bool from_rules, std::string& err);
};

}  // namespace bfuzed::grammar
