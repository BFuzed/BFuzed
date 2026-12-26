// schema_build.cpp - stage A of the schema converter: JSON schema document -> tree of Nodes.
#include <cmath>
#include <map>

#include "grammar/schema_tree.hpp"

namespace bfuzed::grammar::schema {
namespace {
[[noreturn]] void fail(const std::string& path, const std::string& what) { throw SchemaError("JSON schema error at " + path + ": " + what); }

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

int64_t clamp_to_int64(double d) {
    if (!(d == d)) return 0;
    if (d >= 9223372036854775807.0) return std::numeric_limits<int64_t>::max();
    if (d <= -9223372036854775808.0) return std::numeric_limits<int64_t>::min();
    return static_cast<int64_t>(d);
}

int64_t plus_one(int64_t v) { return v == std::numeric_limits<int64_t>::max() ? v : v + 1; }
int64_t minus_one(int64_t v) { return v == std::numeric_limits<int64_t>::min() ? v : v - 1; }

class Builder {
public:
    Builder(const JsonValue& doc, Tree& tree) : doc_(doc), tree_(tree) {}

    Node* build(const JsonValue& s, const std::string& path) {
        Node* n = alloc();
        fill(*n, s, path);
        return n;
    }

private:
    const JsonValue& doc_;
    Tree& tree_;
    std::map<std::string, Node*> targets_;   // one node per distinct $ref text

    Node* alloc() {
        tree_.pool.emplace_back();
        return &tree_.pool.back();
    }

    // the schema false, or a $ref chain (at most 32 hops) that ends at false
    bool unsatisfiable(const JsonValue& s) {
        if (s.is(JsonValue::Type::Bool)) return !s.b;
        const JsonValue* cur = &s;
        for (int hop = 0; hop < 32; ++hop) {
            if (!cur->is(JsonValue::Type::Object)) return false;
            const JsonValue* r = cur->get("$ref");
            if (!r || !r->is(JsonValue::Type::String) || !starts_with(r->s, "#/")) return false;
            cur = &resolve_ref(doc_, r->s, "#");
            if (cur->is(JsonValue::Type::Bool) && !cur->b) return true;
        }
        return false;
    }

    // minItems / maxItems / minLength / maxLength
    static int count_of(const JsonValue& s, const char* key, int fallback, const std::string& path) {
        const JsonValue* v = s.get(key);
        if (!v) return fallback;
        if (!v->is_integer()) fail(path, std::string(key) + " must be a non-negative integer");
        const int32_t n = static_cast<int32_t>(v->as_int());
        if (n < 0) fail(path, std::string(key) + " must be a non-negative integer");
        return n;
    }

    enum class Bound { Min, Max, ExclusiveMin, ExclusiveMax };
    static int64_t bound_of(const JsonValue& v, const char* key, Bound kind, const std::string& path) {
        if (!v.is(JsonValue::Type::Number)) fail(path, std::string(key) + " must be a number");
        if (v.is_integer()) {
            const int64_t i = v.as_int();
            if (kind == Bound::ExclusiveMin) return plus_one(i);
            if (kind == Bound::ExclusiveMax) return minus_one(i);
            return i;
        }
        const double d = v.as_double();
        switch (kind) {
            case Bound::Min: return clamp_to_int64(std::ceil(d));
            case Bound::Max: return clamp_to_int64(std::floor(d));
            case Bound::ExclusiveMin: return plus_one(clamp_to_int64(std::floor(d)));
            case Bound::ExclusiveMax: return minus_one(clamp_to_int64(std::ceil(d)));
        }
        return 0;
    }

    static bool known_format(const std::string& f, std::string& normal) {
        if (f == "date" || f == "time" || f == "date-time") {
            normal = f;
            return true;
        }
        if (f == "uuid" || f == "uuid1" || f == "uuid2" || f == "uuid3" || f == "uuid4" || f == "uuid5") {
            normal = "uuid";
            return true;
        }
        return false;
    }

    void fill(Node& n, const JsonValue& s, const std::string& path) {
        using T = JsonValue::Type;
        if (s.is(T::Bool)) {
            if (!s.b) fail(path, "the schema false has no valid value");
            n.kind = Kind::Any;
            return;
        }
        if (!s.is(T::Object)) fail(path, "schema must be an object or a boolean");

        // $ref
        if (const JsonValue* r = s.get("$ref")) {
            if (!r->is(T::String)) fail(path, "$ref must be a string");
            if (!starts_with(r->s, "#/")) fail(path, "unsupported $ref " + r->s + ", only references into the same document are supported");
            n.kind = Kind::Ref;
            n.ref = r->s;
            auto it = targets_.find(r->s);
            if (it == targets_.end()) {
                const JsonValue& resolved = resolve_ref(doc_, r->s, path);
                Node* t = alloc();
                targets_[r->s] = t;
                fill(*t, resolved, r->s);
                it = targets_.find(r->s);
            }
            n.target = it->second;
            return;
        }

        // oneOf / anyOf
        if (s.contains("oneOf") || s.contains("anyOf")) {
            const char* key = s.contains("oneOf") ? "oneOf" : "anyOf";
            const JsonValue* v = s.get(key);
            const std::string kpath = path + "/" + key;
            if (!v->is(T::Array)) fail(kpath, "must be an array of schemas");
            if (v->items.empty()) fail(kpath, "must not be empty");
            n.kind = Kind::AnyOf;
            for (size_t i = 0; i < v->items.size(); ++i) {
                if (unsatisfiable(v->items[i])) continue;
                n.children.push_back(build(v->items[i], kpath + "/" + std::to_string(i)));
            }
            if (n.children.empty()) fail(kpath, "every alternative is the schema false, no value is valid");
            return;
        }

        // type given as an array
        const JsonValue* type = s.get("type");
        if (type && type->is(T::Array)) {
            if (type->items.empty()) fail(path, "type must not be empty");
            n.kind = Kind::AnyOf;
            for (size_t i = 0; i < type->items.size(); ++i) {
                JsonValue copy = s;
                copy.set("type", type->items[i]);
                n.children.push_back(build(copy, path + "/type/" + std::to_string(i)));
            }
            return;
        }

        if (const JsonValue* c = s.get("const")) {
            n.kind = Kind::Const;
            n.values.push_back(*c);
            return;
        }
        if (const JsonValue* e = s.get("enum")) {
            if (!e->is(T::Array) || e->items.empty()) fail(path, "enum must be a non-empty array");
            n.kind = Kind::Enum;
            n.values = e->items;
            return;
        }

        if (type && type->is(T::Null)) type = nullptr;
        if (type && !type->is(T::String)) fail(path, "type must be a string or an array of strings");
        const std::string tname = type ? type->s : std::string();

        const JsonValue* addl = s.get("additionalProperties");
        const bool has_properties = s.contains("properties") || (addl && !(addl->is(T::Bool) && addl->b));

        auto fill_all_of = [&]() {
            const JsonValue* v = s.get("allOf");
            const std::string kpath = path + "/allOf";
            if (!v->is(T::Array)) fail(kpath, "must be an array of schemas");
            if (v->items.empty()) fail(kpath, "must not be empty");
            n.kind = Kind::AllOf;
            for (size_t i = 0; i < v->items.size(); ++i) n.children.push_back(build(v->items[i], kpath + "/" + std::to_string(i)));
        };

        if (tname.empty()) {
            if (has_properties) return fill_object(n, s, path);
            if (s.contains("allOf")) return fill_all_of();
            if (s.contains("items") || s.contains("prefixItems")) return fill_array(n, s, path);
            bool stringy = s.contains("pattern") || s.contains("minLength") || s.contains("maxLength");
            if (const JsonValue* f = s.get("format")) {
                if (!f->is(T::String)) fail(path, "format must be a string");
                std::string normal;
                if (known_format(f->s, normal)) stringy = true;
            }
            if (stringy) return fill_string(n, s, path);
            n.kind = Kind::Any;
            return;
        }
        if (tname == "object") {
            if (!has_properties && s.contains("allOf")) return fill_all_of();
            return fill_object(n, s, path);
        }
        if (tname == "string") {
            if (s.contains("allOf")) return fill_all_of();
            return fill_string(n, s, path);
        }
        if (tname == "array") return fill_array(n, s, path);
        if (tname == "integer") return fill_integer(n, s, path);
        if (tname == "number") {
            n.kind = Kind::Number;
            return;
        }
        if (tname == "boolean") {
            n.kind = Kind::Boolean;
            return;
        }
        if (tname == "null") {
            n.kind = Kind::Null;
            return;
        }
        fail(path, "unrecognized type " + tname);
    }

    void fill_object(Node& n, const JsonValue& s, const std::string& path) {
        using T = JsonValue::Type;
        n.kind = Kind::Object;
        std::vector<std::string> required;
        if (const JsonValue* r = s.get("required"))
            if (r->is(T::Array))
                for (const JsonValue& e : r->items)
                    if (e.is(T::String)) required.push_back(e.s);
        auto is_required = [&](const std::string& name) {
            for (const std::string& r : required)
                if (r == name) return true;
            return false;
        };
        const JsonValue* props = s.get("properties");
        if (props) {
            if (!props->is(T::Object)) fail(path, "properties must be an object");
            for (const auto& m : props->members) {
                const std::string ppath = path + "/properties/" + m.first;
                const bool req = is_required(m.first);
                if (unsatisfiable(m.second)) {
                    if (req) fail(ppath, "required property " + m.first + " has the schema false, no value is valid");
                    continue;
                }
                Property p;
                p.name = m.first;
                p.node = build(m.second, ppath);
                p.required = req;
                n.props.push_back(p);
            }
        }
        if (const JsonValue* a = s.get("additionalProperties")) {
            if (a->is(T::Bool)) {
                if (a->b) n.extra = alloc();
            } else if (a->is(T::Object)) {
                n.extra = build(*a, path + "/additionalProperties");
            } else {
                fail(path, "additionalProperties must be a boolean or a schema");
            }
        } else if (!props) {
            n.extra = alloc();
        }
    }

    void fill_array(Node& n, const JsonValue& s, const std::string& path) {
        using T = JsonValue::Type;
        const JsonValue* prefix = s.get("prefixItems");
        const JsonValue* items = s.get("items");
        n.kind = Kind::Array;
        if (!prefix && !items) {
            n.items = alloc();
            n.min_items = count_of(s, "minItems", 0, path);
            n.max_items = count_of(s, "maxItems", -1, path);
            return;
        }
        const bool closed = prefix && prefix->is(T::Array) && items && unsatisfiable(*items);
        const char* key = (closed || !items) ? "prefixItems" : "items";
        const JsonValue& v = *s.get(key);
        const std::string kpath = path + "/" + key;
        if (v.is(T::Array)) {
            n.kind = Kind::Tuple;
            for (size_t i = 0; i < v.items.size(); ++i) {
                const std::string ipath = kpath + "/" + std::to_string(i);
                if (unsatisfiable(v.items[i])) fail(ipath, "tuple item has the schema false, no value is valid");
                n.children.push_back(build(v.items[i], ipath));
            }
            return;
        }
        if (unsatisfiable(v)) {
            n.items = alloc();
            n.min_items = count_of(s, "minItems", 0, path);
            if (n.min_items > 0) fail(path, "items is the schema false but minItems asks for items");
            n.max_items = 0;
            return;
        }
        n.items = build(v, kpath);
        n.min_items = count_of(s, "minItems", 0, path);
        n.max_items = count_of(s, "maxItems", -1, path);
    }

    void fill_string(Node& n, const JsonValue& s, const std::string& path) {
        using T = JsonValue::Type;
        n.kind = Kind::String;
        if (const JsonValue* p = s.get("pattern")) {
            if (!p->is(T::String)) fail(path, "pattern must be a string");
            n.pattern = p->s;
        }
        if (const JsonValue* f = s.get("format")) {
            if (!f->is(T::String)) fail(path, "format must be a string");
            std::string normal;
            if (known_format(f->s, normal)) n.format = normal;
        }
        n.min_len = count_of(s, "minLength", 0, path);
        n.max_len = count_of(s, "maxLength", -1, path);
    }

    void fill_integer(Node& n, const JsonValue& s, const std::string& path) {
        n.kind = Kind::Integer;
        if (const JsonValue* v = s.get("minimum")) n.min_int = bound_of(*v, "minimum", Bound::Min, path);
        else if (const JsonValue* e = s.get("exclusiveMinimum")) n.min_int = bound_of(*e, "exclusiveMinimum", Bound::ExclusiveMin, path);
        if (const JsonValue* v = s.get("maximum")) n.max_int = bound_of(*v, "maximum", Bound::Max, path);
        else if (const JsonValue* e = s.get("exclusiveMaximum")) n.max_int = bound_of(*e, "exclusiveMaximum", Bound::ExclusiveMax, path);
    }
};

}  // namespace

const JsonValue& resolve_ref(const JsonValue& doc, const std::string& ref, const std::string& path) {
    // the text after '#', split at '/'; the first piece is empty
    const std::string rest = ref.substr(ref.find('#') == std::string::npos ? 0 : ref.find('#') + 1);
    std::vector<std::string> pieces;
    {
        size_t start = 0;
        for (;;) {
            const size_t slash = rest.find('/', start);
            if (slash == std::string::npos) {
                pieces.push_back(rest.substr(start));
                break;
            }
            pieces.push_back(rest.substr(start, slash - start));
            start = slash + 1;
        }
    }
    const JsonValue* cur = &doc;
    for (size_t i = 1; i < pieces.size(); ++i) {
        const std::string& piece = pieces[i];
        if (cur->is(JsonValue::Type::Object)) {
            const JsonValue* next = cur->get(piece);
            if (!next) fail(path, "cannot resolve $ref " + ref + ", " + piece + " not found");
            cur = next;
        } else if (cur->is(JsonValue::Type::Array)) {
            // a C++-style unsigned parse: the leading digits count
            bool ok = !piece.empty() && piece[0] >= '0' && piece[0] <= '9';
            size_t index = 0;
            if (ok) {
                for (char c : piece) {
                    if (c < '0' || c > '9') break;
                    if (index > (static_cast<size_t>(-1) - 9) / 10) {
                        ok = false;
                        break;
                    }
                    index = index * 10 + static_cast<size_t>(c - '0');
                }
            }
            if (!ok || index >= cur->items.size()) fail(path, "cannot resolve $ref " + ref + ", " + piece + " is out of range");
            cur = &cur->items[index];
        } else {
            fail(path, "cannot resolve $ref " + ref + ", " + piece + " not found");
        }
    }
    return *cur;
}

void build_tree(const JsonValue& schema, const JsonValue& doc, Tree& out) {
    Builder b(doc, out);
    out.root = b.build(schema, "#");
}

}  // namespace bfuzed::grammar::schema
