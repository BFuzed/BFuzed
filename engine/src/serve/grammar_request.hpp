// grammar_request.hpp - maps an OpenAI chat request (response_format, tools, tool_choice, parallel_tool_calls) to a
// compiled grammar, with a cache of compiled grammars shared by all requests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "chat_format.hpp"
#include "grammar/schema.hpp"

namespace bfuzed::grammar {
enum class GrammarKind {
    none,           ///< nothing to enforce
    json,           ///< a JSON object or schema (with tools offered under "auto": tool calls or the JSON value), from the first answer token
    tools_forced,   ///< tool_choice "required" or a named function: a tool call from the first answer token
    tools_auto,     ///< tools under "auto": free text until the tool-call tag, then a tool call (lazy trigger)
    gbnf,           ///< the request's own GBNF text (the llama.cpp `grammar` field), from the first answer token
};

struct GrammarSpec {
    GrammarKind kind = GrammarKind::none;
    std::shared_ptr<const Grammar> grammar;   ///< null when kind is none
    Triggers triggers;                        ///< non-empty for tools_auto
    std::string error;                        ///< non-empty: the request is unusable (answer HTTP 400 with this text)

    /// The compiled form a Guard starts from.
    RequestGrammar compiled() const { return RequestGrammar{grammar, triggers}; }
};

/// A least-recently-used cache of compiled grammars keyed by the spec text. Thread safe.
class GrammarCache {
public:
    explicit GrammarCache(size_t capacity = 32) : capacity_(capacity ? capacity : 1) {}

    /// The compiled grammar of `spec_text` (the JSON object grammar_from_request reads). A miss compiles it outside the
    /// lock; false with `err` when the spec is unusable (errors are not cached).
    bool get(const std::string& spec_text, RequestGrammar& out, std::string& err);

    size_t size() const;
    uint64_t hits() const;
    uint64_t misses() const;

private:
    using Entry = std::pair<std::string, RequestGrammar>;
    size_t capacity_;
    mutable std::mutex mu_;
    std::list<Entry> order_;   ///< most recently used first
    std::unordered_map<std::string, std::list<Entry>::iterator> index_;
    uint64_t hits_ = 0, misses_ = 0;
};

/// The grammar request text for the OpenAI fields, or an error (kind is set to none then). Any pointer may be null
/// (field absent). `response_format` is {type: text | json_object | json_schema, json_schema: {schema}}; `tools` the
/// OpenAI tools array; `tool_choice` "none" | "auto" | "required" | {type: function, function: {name}}. Empty text
/// with an empty `err`: nothing to enforce.
std::string grammar_spec_text(const Json* response_format, const Json* tools, const Json* tool_choice,
                              bool parallel_tool_calls, GrammarKind& kind, std::string& err);

/// The compiled grammar of a GBNF text (the `grammar` request field), through `cache` (the process-wide cache when null). `chat`: it describes the answer of a chat reply, not a
/// completion's whole text. Thread safe.
GrammarSpec grammar_for_gbnf(const std::string& gbnf, bool chat = true, GrammarCache* cache = nullptr);

/// Maps the request to a compiled grammar, through `cache` (the process-wide cache when null). Thread safe.
GrammarSpec grammar_for_request(const Json* response_format, const Json* tools, const Json* tool_choice,
                                bool parallel_tool_calls, GrammarCache* cache = nullptr);

}  // namespace bfuzed::grammar
