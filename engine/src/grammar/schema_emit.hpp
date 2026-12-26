// schema_emit.hpp - internal: stage B of the schema converter, schema tree -> GBNF rules. Also the rule store the tool-call
// grammar writes its own rules into.
#pragma once

#include <deque>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "grammar/schema_tree.hpp"

namespace bfuzed::grammar::schema {
/// GBNF string literal for raw text: "..." with \r \n \" \\ and \xHH escapes.
std::string gbnf_literal(const std::string& text);
/// Class-content escape: bytes < 0x20 and 0x7F as \xHH, everything else raw.
std::string control_escape(const std::string& text);
/// Digits and '-' kept, every run of other characters becomes one '-'.
std::string sanitize_rule_name(const std::string& name);
/// item{min,max} with an optional separator (see the GBNF the schema converter emits). max = INT_MAX means unbounded.
std::string repetition_text(const std::string& item, int min, int max, const std::string& separator);
/// The body of the rule matching decimal integers in [min, max] (either side may be absent).
std::string integer_range_body(int64_t min, bool has_min, int64_t max, bool has_max);

class PatternConverter;

class Converter {
public:
    Converter();

    /// Converts a tree with its root named `name` ("" = the document root, rule `root`). Returns the rule name used
    /// ("" when the conversion reported an error). Scope-local reference bookkeeping starts fresh.
    std::string convert_schema(const std::string& name, const Node* root);

    /// Defines (or finds) a rule; returns the name actually used (the name is sanitised, a clash with a different body gets a numeric suffix).
    std::string define_rule(const std::string& name, const std::string& body);
    /// Defines the primitive rule `type` (and what it depends on) under its own name.
    std::string primitive(const std::string& type);

    void add_error(const std::string& message) { errors_.push_back(message); }
    const std::vector<std::string>& errors() const { return errors_; }
    /// All rules, sorted by name, one "NAME ::= BODY" line each.
    std::string text() const;

private:
    friend class PatternConverter;

    std::string convert(const Node* n, const std::string& name);
    std::string ref_rule(const Node* n);
    std::string convert_all_of(const Node* n, const std::string& name, const std::string& rule_name, const std::string& sub_name);
    std::string convert_string(const Node* n, const std::string& rule_name);
    std::string convert_array(const Node* n, const std::string& rule_name, const std::string& sub_name);
    std::string convert_integer(const Node* n, const std::string& rule_name);
    std::string convert_pattern(const std::string& pattern, const std::string& rule_name);
    std::string emit_primitive(const std::string& rule_name, const std::string& type);
    std::string define_primitive(const std::string& name, const std::string& type);

    struct ObjProp {
        std::string name;
        const Node* node;
    };
    std::string object_rule(const std::vector<ObjProp>& props, const std::set<std::string>& required, const std::string& name, const Node* extra);
    std::string not_strings_rule(const std::vector<std::string>& names);
    static bool is_reserved(const std::string& name);

    std::map<std::string, std::string> rules_;
    std::vector<std::string> errors_;
    std::map<const Node*, std::string> ref_names_;
    std::set<std::string> ref_reserved_;
    std::deque<Node> scratch_;   ///< nodes made while merging allOf branches
};

}  // namespace bfuzed::grammar::schema
