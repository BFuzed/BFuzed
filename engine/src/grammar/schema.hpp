// schema.hpp - JSON schema -> GBNF, tool list -> GBNF, and the mapping of a request's grammar spec to a compiled grammar.
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "grammar/grammar.hpp"
#include "grammar/tool_form.hpp"

namespace bfuzed::grammar {
/// GBNF text (root rule `root`) for a JSON schema document. "" with `err` set on failure.
std::string json_schema_to_gbnf(std::string_view schema_json, std::string& err);

struct ToolGrammarOptions {
    int max_permute = 6;            ///< up to this many required parameters may come in any order
    bool multiple_calls = true;     ///< several calls in one reply
    std::string answer_schema;      ///< non-empty: a JSON answer matching this schema is allowed instead of tool calls
};

/// GBNF text for tool calls in the current ToolForm. `tools_json` is an array of OpenAI-style or bare function objects.
/// "" with `err` set on failure.
std::string tool_call_gbnf(std::string_view tools_json, const ToolGrammarOptions& opt, std::string& err);

/// The GBNF of a text of `form`: literals, and the control tokens in it by their ids.
std::string form_literal(const ToolForm& form, const std::string& text);

struct RequestGrammar {
    std::shared_ptr<const Grammar> grammar;   ///< null = nothing to enforce
    Triggers triggers;                        ///< default: enforce from the first answer token
};

/// Maps the "spec text" (a JSON object with `kind`: json_object | json_schema | tools | gbnf, ...) to a compiled grammar.
/// A null grammar with an empty `err` means there is nothing to enforce. `err` is only written on failure.
RequestGrammar grammar_from_request(std::string_view grammar_json, std::string& err);

}  // namespace bfuzed::grammar
