// json_value.hpp - a small ordered JSON value, a strict reader and a compact printer.
//
// Objects keep their members in source order (duplicates included); numbers keep their source text, so a
// document can be printed back without losing digits. Used by the schema converter and by the LoRA adapter loader.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace bfuzed::grammar {
struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool b = false;                                           ///< Bool: the value
    std::string s;                                            ///< String: the text; Number: the source text
    std::vector<JsonValue> items;                             ///< Array
    std::vector<std::pair<std::string, JsonValue>> members;   ///< Object, in source order

    bool is(Type t) const { return type == t; }

    /// First member of that name, or null (also null when this is not an object).
    const JsonValue* get(std::string_view key) const;
    JsonValue* get(std::string_view key);
    bool contains(std::string_view key) const { return get(key) != nullptr; }
    /// Replaces the first member of that name, or appends one.
    void set(std::string_view key, JsonValue value);

    /// Number written without '.', 'e' or 'E'.
    bool is_integer() const;
    bool is_true() const { return type == Type::Bool && b; }
    /// C strtoll / strtod of the source text of a Number (saturating, 0 when this is not a number).
    int64_t as_int() const;
    double as_double() const;

    /// Compact text: no whitespace, members in stored order, numbers in the canonical form described by number_text().
    std::string dump() const;
    /// A JSON string literal for `text` (bytes >= 0x80 are copied unchanged).
    static std::string quote(std::string_view text);
    /// The canonical text of a number given its source text (integers print as integers, others as the shortest
    /// round-tripping decimal, always with a '.' or an exponent).
    static std::string number_text(const std::string& source);

    static JsonValue make_string(std::string text) {
        JsonValue j;
        j.type = Type::String;
        j.s = std::move(text);
        return j;
    }
    static JsonValue make_array() {
        JsonValue j;
        j.type = Type::Array;
        return j;
    }
    static JsonValue make_object() {
        JsonValue j;
        j.type = Type::Object;
        return j;
    }
};

struct JsonReader {
    /// Parses one JSON document. False with `err` = "json: <message> at byte <N>" (or "json: trailing data").
    static bool parse(std::string_view text, JsonValue& out, std::string& err);
};

}  // namespace bfuzed::grammar
