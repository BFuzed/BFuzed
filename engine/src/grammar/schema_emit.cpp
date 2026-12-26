// schema_emit.cpp - stage B of the schema converter: tree -> GBNF rules.
#include "grammar/schema_emit.hpp"

#include <algorithm>
#include <climits>

namespace bfuzed::grammar::schema {
// ------------------------------------------------------------------------------------------------ text helpers

std::string gbnf_literal(const std::string& text) {
    static const char* hex = "0123456789abcdef";
    std::string out = "\"";
    for (unsigned char c : text) {
        if (c == '\r') out += "\\r";
        else if (c == '\n') out += "\\n";
        else if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c < 0x20 || c == 0x7F) {
            out += "\\x";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
    return out;
}

std::string control_escape(const std::string& text) {
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (unsigned char c : text) {
        if (c < 0x20 || c == 0x7F) {
            out += "\\x";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string sanitize_rule_name(const std::string& name) {
    std::string out;
    bool in_run = false;
    for (unsigned char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
        if (ok) {
            out.push_back(static_cast<char>(c));
            in_run = false;
        } else if (!in_run) {
            out.push_back('-');
            in_run = true;
        }
    }
    return out;
}

std::string repetition_text(const std::string& item, int min, int max, const std::string& separator) {
    if (min < 0 || max < 0 || min > max) throw std::runtime_error("invalid repetition bounds");
    const bool has_max = max != INT_MAX;
    if (max == 0) return "";
    if (min == 0 && max == 1) return item + "?";
    if (separator.empty()) {
        if (min == 1 && !has_max) return item + "+";
        if (min == 0 && !has_max) return item + "*";
        return item + "{" + std::to_string(min) + "," + (has_max ? std::to_string(max) : std::string()) + "}";
    }
    std::string result = item + " " + repetition_text("(" + separator + " " + item + ")", min == 0 ? 0 : min - 1, has_max ? max - 1 : max, "");
    if (min == 0) result = "(" + result + ")?";
    return result;
}

// ------------------------------------------------------------------------------------------------ integer ranges

namespace {
std::string digit_range(char a, char b) {
    if (a == b) return std::string("[") + a + "]";
    return std::string("[") + a + "-" + b + "]";
}

std::string extra_digits(int lo, int hi) {
    if (lo == 1 && hi == 1) return "[0-9]";
    if (lo == hi) return "[0-9]{" + std::to_string(lo) + "}";
    if (hi == INT_MAX) return "[0-9]{" + std::to_string(lo) + ",}";
    return "[0-9]{" + std::to_string(lo) + "," + std::to_string(hi) + "}";
}

// decimal strings of equal length, from <= to
void same_length_range(std::string& out, const std::string& from, const std::string& to) {
    size_t common = 0;
    while (common < from.size() && from[common] == to[common]) ++common;
    if (common > 0) out += "\"" + from.substr(0, common) + "\"";
    if (common == from.size()) return;
    if (common > 0) out += " ";
    const int rest = static_cast<int>(from.size() - common - 1);
    const char f = from[common], t = to[common];
    if (rest == 0) {
        out += std::string("[") + f + "-" + t + "]";
        return;
    }
    const std::string from_sub = from.substr(common + 1), to_sub = to.substr(common + 1);
    const std::string zeros(static_cast<size_t>(rest), '0'), nines(static_cast<size_t>(rest), '9');
    bool to_reached = false;
    out += "(";
    if (from_sub == zeros) {
        out += digit_range(f, static_cast<char>(t - 1)) + " " + extra_digits(rest, rest);
    } else {
        out += std::string("[") + f + "] (";
        same_length_range(out, from_sub, nines);
        out += ")";
        if (f < t - 1) {
            out += " | ";
            if (to_sub == nines) {
                out += digit_range(static_cast<char>(f + 1), t);
                to_reached = true;
            } else {
                out += digit_range(static_cast<char>(f + 1), static_cast<char>(t - 1));
            }
            out += " " + extra_digits(rest, rest);
        }
    }
    if (!to_reached) {
        out += " | " + digit_range(t, t) + " ";
        same_length_range(out, zeros, to_sub);
    }
    out += ")";
}

// unsigned lo <= hi
void bounded_range(std::string& out, uint64_t lo_v, uint64_t hi_v) {
    std::string lo = std::to_string(lo_v);
    const std::string hi = std::to_string(hi_v);
    for (size_t digits = lo.size(); digits + 1 <= hi.size(); ++digits) {
        same_length_range(out, lo, std::string(digits, '9'));
        lo = "1" + std::string(digits, '0');
        out += " | ";
    }
    same_length_range(out, lo, hi);
}

// every number >= m (m a decimal string) with at most `rem` digits after the first; `top` = a leading zero is not allowed
void lower_bound_range(std::string& out, const std::string& m, int rem, bool top) {
    const int len = static_cast<int>(m.size());
    const int less = std::max(rem - 1, 1);
    if (m.find_first_not_of('0') == std::string::npos) {
        if (top) out += "[0] | [1-9] " + extra_digits(0, less);
        else out += extra_digits(len, rem);
        return;
    }
    const char c = m[0];
    const char start = top ? '1' : '0';
    if (len == 1) {
        if (c > start) out += digit_range(start, static_cast<char>(c - 1)) + " " + extra_digits(1, less) + " | ";
        out += digit_range(c, '9') + " " + extra_digits(0, less);
        return;
    }
    if (c > start) out += digit_range(start, static_cast<char>(c - 1)) + " " + extra_digits(len, less) + " | ";
    out += digit_range(c, c) + " (";
    lower_bound_range(out, m.substr(1), less, false);
    out += ")";
    if (c < '9') out += " | " + digit_range(static_cast<char>(c + 1), '9') + " " + extra_digits(len - 1, less);
}

uint64_t magnitude(int64_t v) { return v < 0 ? 0 - static_cast<uint64_t>(v) : static_cast<uint64_t>(v); }

}  // namespace

std::string integer_range_body(int64_t min, bool has_min, int64_t max, bool has_max) {
    std::string out;
    if (has_min && has_max) {
        if (min > max) throw std::runtime_error("minimum exceeds maximum");
        if (max < 0) {
            out += "\"-\" (";
            bounded_range(out, magnitude(max), magnitude(min));
            out += ")";
        } else if (min < 0) {
            out += "\"-\" (";
            bounded_range(out, 0, magnitude(min));
            out += ") | ";
            bounded_range(out, 0, static_cast<uint64_t>(max));
        } else {
            bounded_range(out, static_cast<uint64_t>(min), static_cast<uint64_t>(max));
        }
    } else if (has_min) {
        if (min < 0) {
            out += "\"-\" (";
            bounded_range(out, 0, magnitude(min));
            out += ") | [0] | [1-9] " + extra_digits(0, 15);
        } else {
            const std::string s = std::to_string(min);
            const int decimals = s.size() >= 16 ? static_cast<int>(s.size()) + 1 : 16;
            lower_bound_range(out, s, decimals, true);
        }
    } else if (has_max) {
        if (max >= 0) {
            out += "\"-\" [1-9] " + extra_digits(0, 15) + " | ";
            bounded_range(out, 0, static_cast<uint64_t>(max));
        } else {
            const std::string s = std::to_string(magnitude(max));
            const int decimals = s.size() >= 16 ? static_cast<int>(s.size()) + 1 : 16;
            out += "\"-\" (";
            lower_bound_range(out, s, decimals, false);
            out += ")";
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ primitives

namespace {
struct Primitive {
    const char* name;
    const char* body;
    std::vector<const char*> deps;
};

const std::vector<Primitive>& primitive_table() {
    static const std::vector<Primitive> table = {
        {"boolean", R"G(("true" | "false"))G", {}},
        {"decimal-part", R"G([0-9]{1,16})G", {}},
        {"integral-part", R"G([0] | [1-9] [0-9]{0,15})G", {}},
        {"number", R"G(("-"? integral-part) ("." decimal-part)? ([eE] [-+]? integral-part)?)G", {"integral-part", "decimal-part"}},
        {"integer", R"G(("-"? integral-part))G", {"integral-part"}},
        {"value", R"G(object | array | string | number | boolean | null)G", {"object", "array", "string", "number", "boolean", "null"}},
        {"object", R"G("{" space ( string ":" space value ("," space string ":" space value)* )? space "}")G", {"string", "value"}},
        {"array", R"G("[" space ( value ("," space value)* )? space "]")G", {"value"}},
        {"uuid", R"G("\"" [0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12} "\"")G", {}},
        {"char", R"G([^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4}))G", {}},
        {"string", R"G("\"" char* "\"")G", {"char"}},
        {"null", R"G("null")G", {}},
        {"date", R"G([0-9]{4} "-" ( "0" [1-9] | "1" [0-2] ) "-" ( "0" [1-9] | [1-2] [0-9] | "3" [0-1] ))G", {}},
        {"time", R"G(([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ( "." [0-9]{3} )? ( "Z" | ( "+" | "-" ) ( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] ))G", {}},
        {"date-time", R"G(date "T" time)G", {"date", "time"}},
        {"date-string", R"G("\"" date "\"")G", {"date"}},
        {"time-string", R"G("\"" time "\"")G", {"time"}},
        {"date-time-string", R"G("\"" date-time "\"")G", {"date-time"}},
    };
    return table;
}

const Primitive* find_primitive(const std::string& name) {
    for (const Primitive& p : primitive_table())
        if (name == p.name) return &p;
    return nullptr;
}

const char* kSpaceBody = R"G(| " " | "\n"{1,2} [ \t]{0,20})G";

}  // namespace

Converter::Converter() { rules_["space"] = kSpaceBody; }

bool Converter::is_reserved(const std::string& name) {
    return name == "root" || find_primitive(name) != nullptr;
}

std::string Converter::define_rule(const std::string& name, const std::string& body) {
    const std::string base = sanitize_rule_name(name);
    auto it = rules_.find(base);
    if (it == rules_.end() || it->second == body) {
        rules_[base] = body;
        return base;
    }
    for (int i = 0;; ++i) {
        const std::string candidate = base + std::to_string(i);
        auto c = rules_.find(candidate);
        if (c == rules_.end() || c->second == body) {
            rules_[candidate] = body;
            return candidate;
        }
    }
}

std::string Converter::define_primitive(const std::string& name, const std::string& type) {
    const Primitive* p = find_primitive(type);
    if (!p) {
        add_error("Rule " + type + " not known");
        return "";
    }
    const std::string used = define_rule(name, p->body);
    for (const char* dep : p->deps)
        if (!rules_.count(dep)) define_primitive(dep, dep);
    return used;
}

std::string Converter::primitive(const std::string& type) { return define_primitive(type, type); }

std::string Converter::emit_primitive(const std::string& rule_name, const std::string& type) {
    return define_primitive(rule_name == "root" ? "root" : type, type);
}

std::string Converter::text() const {
    std::string out;
    for (const auto& r : rules_) {
        out += r.first;
        out += " ::= ";
        out += r.second;
        out += "\n";
    }
    return out;
}

std::string Converter::convert_schema(const std::string& name, const Node* root) {
    ref_names_.clear();
    ref_reserved_.clear();
    return convert(root, name);
}

// ------------------------------------------------------------------------------------------------ conversion

std::string Converter::ref_rule(const Node* n) {
    if (!n->target) {
        add_error("Unresolved $ref " + n->ref);
        return "";
    }
    auto known = ref_names_.find(n->target);
    if (known != ref_names_.end()) return known->second;
    const size_t hash = n->ref.find('#');
    const std::string base = "ref" + sanitize_rule_name(hash == std::string::npos ? n->ref : n->ref.substr(hash + 1));
    std::string chosen = base;
    if (rules_.count(chosen) || ref_reserved_.count(chosen)) {
        for (int i = 0;; ++i) {
            chosen = base + std::to_string(i);
            if (!rules_.count(chosen) && !ref_reserved_.count(chosen)) break;
        }
    }
    ref_reserved_.insert(chosen);
    ref_names_[n->target] = chosen;
    const std::string actual = convert(n->target, chosen);
    ref_names_[n->target] = actual;
    if (actual != chosen) ref_reserved_.erase(chosen);
    return actual;
}

std::string Converter::convert(const Node* n, const std::string& name) {
    const std::string rule_name = is_reserved(name) ? name + "-" : (name.empty() ? "root" : name);
    const std::string sub_name = name.empty() ? "" : name + "-";
    switch (n->kind) {
        case Kind::Ref: return define_rule(rule_name, ref_rule(n));
        case Kind::AnyOf: {
            std::string alts;
            for (size_t i = 0; i < n->children.size(); ++i) {
                if (i) alts += " | ";
                alts += convert(n->children[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i));
            }
            return define_rule(rule_name, alts);
        }
        case Kind::AllOf: return convert_all_of(n, name, rule_name, sub_name);
        case Kind::Const: return define_rule(rule_name, gbnf_literal(n->values[0].dump()));
        case Kind::Enum: {
            std::string body = "(";
            for (size_t i = 0; i < n->values.size(); ++i) {
                if (i) body += " | ";
                body += gbnf_literal(n->values[i].dump());
            }
            return define_rule(rule_name, body + ")");
        }
        case Kind::Object: {
            if (n->props.empty() && n->extra && n->extra->kind == Kind::Any) return define_rule(rule_name, primitive("object"));
            std::vector<ObjProp> props;
            std::set<std::string> required;
            for (const Property& p : n->props) {
                props.push_back({p.name, p.node});
                if (p.required) required.insert(p.name);
            }
            return define_rule(rule_name, object_rule(props, required, name, n->extra));
        }
        case Kind::Tuple: {
            std::string body = "\"[\" space ";
            for (size_t i = 0; i < n->children.size(); ++i) {
                if (i > 0) body += " \",\" space ";
                body += convert(n->children[i], sub_name + "tuple-" + std::to_string(i));
            }
            body += " space \"]\"";
            return define_rule(rule_name, body);
        }
        case Kind::Array: return convert_array(n, rule_name, sub_name);
        case Kind::String: return convert_string(n, rule_name);
        case Kind::Integer: return convert_integer(n, rule_name);
        case Kind::Number: return emit_primitive(rule_name, "number");
        case Kind::Boolean: return emit_primitive(rule_name, "boolean");
        case Kind::Null: return emit_primitive(rule_name, "null");
        case Kind::Any: return define_rule(rule_name, primitive("value"));
    }
    return "";
}

std::string Converter::convert_array(const Node* n, const std::string& rule_name, const std::string& sub_name) {
    if (n->max_items >= 0 && n->min_items > n->max_items) {
        add_error("minItems exceeds maxItems");
        return "";
    }
    if (n->items->kind == Kind::Any && n->min_items == 0 && n->max_items < 0) return emit_primitive(rule_name, "array");
    const std::string item = convert(n->items, sub_name + "item");
    const int max = n->max_items < 0 ? INT_MAX : n->max_items;
    return define_rule(rule_name, "\"[\" space " + repetition_text(item, n->min_items, max, "\",\" space") + " space \"]\"");
}

std::string Converter::convert_string(const Node* n, const std::string& rule_name) {
    if (!n->pattern.empty()) return convert_pattern(n->pattern, rule_name);
    if (n->format == "uuid") return emit_primitive(rule_name, "uuid");
    if (!n->format.empty()) {
        const char* prim = n->format == "date" ? "date-string" : n->format == "time" ? "time-string" : "date-time-string";
        return define_rule(rule_name, primitive(prim));
    }
    if (n->min_len > 0 || n->max_len >= 0) {
        if (n->max_len >= 0 && n->min_len > n->max_len) {
            add_error("minLength exceeds maxLength");
            return "";
        }
        const std::string ch = primitive("char");
        const int max = n->max_len < 0 ? INT_MAX : n->max_len;
        return define_rule(rule_name, "\"\\\"\" " + repetition_text(ch, n->min_len, max, "") + " \"\\\"\"");
    }
    return emit_primitive(rule_name, "string");
}

std::string Converter::convert_integer(const Node* n, const std::string& rule_name) {
    const bool has_min = n->min_int != std::numeric_limits<int64_t>::min();
    const bool has_max = n->max_int != std::numeric_limits<int64_t>::max();
    if (!has_min && !has_max) return emit_primitive(rule_name, "integer");
    if (has_min && has_max && n->min_int > n->max_int) {
        add_error("minimum exceeds maximum");
        return "";
    }
    return define_rule(rule_name, "(" + integer_range_body(n->min_int, has_min, n->max_int, has_max) + ")");
}

// ------------------------------------------------------------------------------------------------ allOf

std::string Converter::convert_all_of(const Node* n, const std::string& name, const std::string& rule_name, const std::string& sub_name) {
    const std::vector<Node*>& C = n->children;

    auto distinct_literals = [](const Node* e) {
        std::set<std::string> lits;
        for (const JsonValue& v : e->values) lits.insert(gbnf_literal(v.dump()));
        return lits;
    };
    auto join = [](const std::set<std::string>& s) {
        std::string out;
        for (const std::string& x : s) {
            if (!out.empty()) out += " | ";
            out += x;
        }
        return out;
    };

    if (C.size() == 1) {
        std::set<const Node*> visited{n};
        const Node* cur = C[0];
        for (;;) {
            if (!visited.insert(cur).second) {
                add_error("Cyclic $ref in allOf");
                return "";
            }
            if (cur->kind == Kind::Ref) {
                if (!cur->target) {
                    add_error("Unresolved $ref " + cur->ref);
                    return "";
                }
                cur = cur->target;
                continue;
            }
            if (cur->kind == Kind::AllOf && cur->children.size() == 1) {
                cur = cur->children[0];
                continue;
            }
            break;
        }
        if (cur->kind == Kind::Enum) return define_rule(rule_name, "(" + join(distinct_literals(cur)) + ")");
        return convert(cur, name);
    }

    // several branches: gather what each one constrains
    struct Component {
        const Node* node;
        bool required;
    };
    std::vector<Component> components;
    for (const Node* c : C) {
        if (c->kind == Kind::AnyOf) {
            for (const Node* alt : c->children) components.push_back({alt, false});
        } else {
            components.push_back({c, true});
        }
    }

    std::vector<ObjProp> merged;
    std::set<std::string> required;
    bool saw_object = false, cyclic = false;
    int enum_branches = 0;
    std::map<std::string, int> enum_count;
    std::vector<const Node*> others;
    std::set<const Node*> active;

    struct Walker {
        Converter& self;
        std::vector<ObjProp>& merged;
        std::set<std::string>& required;
        bool& saw_object;
        bool& cyclic;
        int& enum_branches;
        std::map<std::string, int>& enum_count;
        std::vector<const Node*>& others;
        std::set<const Node*>& active;

        void visit(const Node* nd, bool req) {
            if (!active.insert(nd).second) {
                self.add_error("Cyclic $ref in allOf");
                cyclic = true;
                return;
            }
            switch (nd->kind) {
                case Kind::Ref:
                    if (!nd->target) self.add_error("Unresolved $ref " + nd->ref);
                    else visit(nd->target, req);
                    break;
                case Kind::AllOf:
                    for (const Node* ch : nd->children) {
                        if (ch->kind == Kind::AnyOf) {
                            for (const Node* alt : ch->children) visit(alt, false);
                        } else {
                            visit(ch, req);
                        }
                    }
                    break;
                case Kind::Object:
                    saw_object = true;
                    for (const Property& p : nd->props) {
                        auto it = std::find_if(merged.begin(), merged.end(), [&](const ObjProp& m) { return m.name == p.name; });
                        if (it == merged.end()) merged.push_back({p.name, p.node});
                        else if (it->node->kind == Kind::Any && p.node->kind != Kind::Any) it->node = p.node;
                        if (req && p.required) required.insert(p.name);
                    }
                    break;
                case Kind::Enum: {
                    ++enum_branches;
                    std::set<std::string> lits;
                    for (const JsonValue& v : nd->values) lits.insert(gbnf_literal(v.dump()));
                    for (const std::string& l : lits) ++enum_count[l];
                    break;
                }
                case Kind::Any: break;
                default: others.push_back(nd);
            }
            active.erase(nd);
        }
    } walker{*this, merged, required, saw_object, cyclic, enum_branches, enum_count, others, active};

    for (const Component& c : components) walker.visit(c.node, c.required);
    if (cyclic) return "";

    if (enum_branches > 0) {
        std::set<std::string> present;
        for (const auto& e : enum_count)
            if (e.second == enum_branches) present.insert(e.first);
        if (!present.empty()) return define_rule(rule_name, "(" + join(present) + ")");
        if (!saw_object) {
            add_error("allOf enum branches have empty intersection");
            return "";
        }
    }
    if (saw_object) return define_rule(rule_name, object_rule(merged, required, name, nullptr));
    if (others.empty()) return define_rule(rule_name, primitive("value"));
    if (others.size() == 1) return convert(others[0], name);
    for (const Node* o : others)
        if (o->kind == Kind::Const) return convert(o, name);

    const Kind kind = others[0]->kind;
    for (const Node* o : others) {
        if (o->kind != kind) {
            add_error("Unsupported non-object allOf combination");
            return "";
        }
    }
    switch (kind) {
        case Kind::String: {
            scratch_.emplace_back();
            Node& m = scratch_.back();
            m.kind = Kind::String;
            for (const Node* o : others) {
                m.min_len = std::max(m.min_len, o->min_len);
                if (o->max_len >= 0) m.max_len = m.max_len < 0 ? o->max_len : std::min(m.max_len, o->max_len);
                if (m.pattern.empty()) m.pattern = o->pattern;
                if (m.format.empty()) m.format = o->format;
            }
            return convert(&m, name);
        }
        case Kind::Integer: {
            scratch_.emplace_back();
            Node& m = scratch_.back();
            m.kind = Kind::Integer;
            for (const Node* o : others) {
                m.min_int = std::max(m.min_int, o->min_int);
                m.max_int = std::min(m.max_int, o->max_int);
            }
            return convert(&m, name);
        }
        case Kind::Array: {
            scratch_.emplace_back();
            Node& m = scratch_.back();
            m.kind = Kind::Array;
            m.items = others[0]->items;
            for (const Node* o : others) {
                m.min_items = std::max(m.min_items, o->min_items);
                if (o->max_items >= 0) m.max_items = m.max_items < 0 ? o->max_items : std::min(m.max_items, o->max_items);
                if ((!m.items || m.items->kind == Kind::Any) && o->items && o->items->kind != Kind::Any) m.items = o->items;
            }
            if (!m.items) {
                scratch_.emplace_back();
                scratch_.back().kind = Kind::Any;
                m.items = &scratch_.back();
            }
            return convert(&m, name);
        }
        case Kind::Number:
        case Kind::Boolean:
        case Kind::Null: return convert(others[0], name);
        default: break;
    }
    (void)sub_name;
    add_error("Unsupported non-object allOf combination");
    return "";
}

// ------------------------------------------------------------------------------------------------ objects

std::string Converter::object_rule(const std::vector<ObjProp>& props, const std::set<std::string>& required, const std::string& name,
                                   const Node* extra) {
    const std::string prefix = name.empty() ? "" : name + "-";
    struct Entry {
        std::string name, kv;
        bool additional;
    };
    std::vector<std::string> required_kv;
    std::vector<Entry> optional;
    std::vector<std::string> names;
    for (const ObjProp& p : props) {
        names.push_back(p.name);
        const std::string value = convert(p.node, prefix + p.name);
        const std::string kv = define_rule(prefix + p.name + "-kv", gbnf_literal(JsonValue::quote(p.name)) + " space \":\" space " + value);
        if (required.count(p.name)) required_kv.push_back(kv);
        else optional.push_back({p.name, kv, false});
    }
    if (extra) {
        const std::string base = prefix + "additional";
        const std::string value = extra->kind == Kind::Any ? primitive("value") : convert(extra, base + "-value");
        const std::string key = props.empty() ? primitive("string") : define_rule(base + "-k", not_strings_rule(names));
        const std::string kv = define_rule(base + "-kv", key + " \":\" space " + value);
        optional.push_back({"*", kv, true});
    }
    if (required_kv.empty() && optional.empty()) return "\"{\" space \"}\"";

    std::string body = "\"{\" space ";
    for (size_t i = 0; i < required_kv.size(); ++i) {
        if (i) body += " \",\" space ";
        body += required_kv[i];
    }
    if (!optional.empty()) {
        body += " (";
        if (!required_kv.empty()) body += " \",\" space ( ";

        // the text of "optional entry i and whatever optional entries follow it"; `preceded`: something was already written
        struct Chain {
            Converter& self;
            const std::vector<Entry>& optional;
            const std::string& prefix;
            std::string make(size_t i, bool preceded) {
                const Entry& p = optional[i];
                const std::string comma = "( \",\" space " + p.kv + " )";
                std::string s;
                if (preceded) {
                    s = comma + (p.additional ? "*" : "?");
                } else {
                    s = p.kv;
                    if (p.additional) s += " " + comma + "*";
                }
                if (i + 1 < optional.size()) {
                    const std::string rest = self.define_rule(prefix + p.name + "-rest", make(i + 1, true));
                    s += " " + rest;
                }
                return s;
            }
        } chain{*this, optional, prefix};
        for (size_t i = 0; i < optional.size(); ++i) {
            if (i) body += " | ";
            body += chain.make(i, false);
        }
        if (!required_kv.empty()) body += " )";
        body += " )?";
    }
    body += " space \"}\"";
    return body;
}

// ------------------------------------------------------------------------------------------------ keys that avoid given names

namespace {
struct TrieNode {
    std::map<uint32_t, TrieNode> next;
    bool word_end = false;
};

// UTF-8 decode up to the first bad byte
std::vector<uint32_t> code_points(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        int len;
        uint32_t cp;
        if (c < 0x80) {
            len = 1;
            cp = c;
        } else if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        } else {
            break;
        }
        if (i + static_cast<size_t>(len) > s.size()) break;
        bool ok = true;
        for (int k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        static const uint32_t min_for[5] = {0, 0, 0x80, 0x800, 0x10000};
        if (!ok || cp < min_for[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) break;
        out.push_back(cp);
        i += static_cast<size_t>(len);
    }
    return out;
}

std::string utf8_of(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// a code point as it appears inside a GBNF class
std::string class_char(uint32_t cp) {
    switch (cp) {
        case '\\': return "\\\\";
        case '"': return "\\\"";
        case '[': return "\\[";
        case ']': return "\\]";
        case '-': return "\\-";
        case '^': return "\\x5e";
        default: return control_escape(utf8_of(cp));
    }
}

class NotStrings {
public:
    NotStrings(const std::string& char_rule) : ch_(char_rule) {}

    std::string build(const std::vector<std::string>& names) {
        TrieNode root;
        for (const std::string& n : names) {
            const std::string quoted = JsonValue::quote(n);
            TrieNode* cur = &root;
            for (uint32_t cp : code_points(quoted.substr(1, quoted.size() - 2))) cur = &cur->next[cp];
            cur->word_end = true;
        }
        if (root.next.empty()) return "[\"] " + ch_ + (root.word_end ? "+" : "*") + " [\"]";
        return "[\"] ( " + walk(root, false, 0) + " )" + (root.word_end ? "" : "?") + " [\"]";
    }

private:
    std::string ch_;

    std::string walk(const TrieNode& node, bool after_backslash, int hex_left) {
        std::string out, rejects;
        bool has_backslash = false, first = true;
        for (const auto& kv : node.next) {
            const uint32_t cp = kv.first;
            const TrieNode& child = kv.second;
            const std::string cls = class_char(cp);
            if (!after_backslash && hex_left == 0) {
                if (cp == '\\') has_backslash = true;
                else if (cp != '"' && cp >= 0x20 && cp != 0x7F) rejects += cls;
            }
            if (!first) out += " | ";
            first = false;
            out += "[" + cls + "]";
            if (!after_backslash && hex_left == 0 && cp == '\\') out += " (" + walk(child, true, 0) + ")";
            else if (after_backslash && cp == 'u') out += " (" + walk(child, false, 4) + ")";
            else if (hex_left > 1) out += " (" + walk(child, false, hex_left - 1) + ")";
            else if (!child.next.empty()) out += " (" + walk(child, false, 0) + ")" + (child.word_end ? "" : "?");
            else out += " " + ch_ + "+";
        }
        if (after_backslash) {
            std::string remaining;
            for (char e : std::string("\"\\bfnrt"))
                if (!node.next.count(static_cast<unsigned char>(e))) remaining += class_char(static_cast<unsigned char>(e));
            if (!remaining.empty()) out += " | [" + remaining + "] " + ch_ + "*";
            if (!node.next.count('u')) out += " | \"u\" [0-9a-fA-F]{4} " + ch_ + "*";
        } else if (hex_left > 0) {
            std::string remaining;
            for (char h : std::string("0123456789abcdefABCDEF"))
                if (!node.next.count(static_cast<unsigned char>(h))) remaining.push_back(h);
            if (!remaining.empty()) {
                out += " | [" + remaining + "]";
                if (hex_left > 1) out += " [0-9a-fA-F]{" + std::to_string(hex_left - 1) + "}";
                out += " " + ch_ + "*";
            }
        } else if (!node.next.empty()) {
            if (has_backslash) out += " | [^\"\\\\\\x7F\\x00-\\x1F" + rejects + "] " + ch_ + "*";
            else out += " | ([^\"\\\\\\x7F\\x00-\\x1F" + rejects + "] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})) " + ch_ + "*";
        }
        return out;
    }
};

}  // namespace

std::string Converter::not_strings_rule(const std::vector<std::string>& names) {
    const std::string ch = primitive("char");
    return NotStrings(ch).build(names);
}

}  // namespace bfuzed::grammar::schema
