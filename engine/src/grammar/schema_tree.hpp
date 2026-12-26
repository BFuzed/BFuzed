// schema_tree.hpp - internal: the schema tree (stage A of the schema converter) and its builder.
#pragma once

#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "grammar/json_value.hpp"

namespace bfuzed::grammar::schema {
enum class Kind { Any, Ref, AnyOf, AllOf, Const, Enum, Null, Boolean, Number, Integer, String, Array, Tuple, Object };

struct Node;

struct Property {
    std::string name;
    Node* node = nullptr;
    bool required = false;
};

struct Node {
    Kind kind = Kind::Any;
    // Ref
    std::string ref;
    Node* target = nullptr;
    // Const (one value), Enum
    std::vector<JsonValue> values;
    // Integer
    int64_t min_int = std::numeric_limits<int64_t>::min();
    int64_t max_int = std::numeric_limits<int64_t>::max();
    // String
    std::string pattern;
    std::string format;   ///< "", "date", "time", "date-time" or "uuid"
    int min_len = 0;
    int max_len = -1;
    // Array
    Node* items = nullptr;
    int min_items = 0;
    int max_items = -1;
    // AnyOf, AllOf, Tuple
    std::vector<Node*> children;
    // Object
    std::vector<Property> props;
    Node* extra = nullptr;   ///< additional properties (null = not allowed)
};

/// A message of the form "JSON schema error at <path>: <what>".
struct SchemaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Tree {
    std::deque<Node> pool;
    Node* root = nullptr;
};

/// Builds the tree of `schema`; `$ref`s are resolved against `doc` (which must outlive the call). Throws SchemaError.
void build_tree(const JsonValue& schema, const JsonValue& doc, Tree& out);

/// Follows a "#/a/b/c" reference inside `doc`. Throws SchemaError (positioned at `path`) when it cannot be resolved.
const JsonValue& resolve_ref(const JsonValue& doc, const std::string& ref, const std::string& path);

}  // namespace bfuzed::grammar::schema
