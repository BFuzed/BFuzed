// tool_grammar.cpp - tool list (OpenAI / Messages style function descriptions) -> GBNF of the tool-call text.
#include <algorithm>
#include <set>

#include "grammar/schema.hpp"
#include "grammar/schema_emit.hpp"

namespace bfuzed::grammar {
using schema::Converter;
using schema::gbnf_literal;
using T = JsonValue::Type;

namespace {
bool has_prefix(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

bool is_string_array_member(const JsonValue* v, const char* word) {
    if (!v) return false;
    if (v->is(T::String)) return v->s == word;
    if (v->is(T::Array))
        for (const JsonValue& e : v->items)
            if (e.is(T::String) && e.s == word) return true;
    return false;
}

// Walks "#/a/b/0" inside `root`; null when it does not lead anywhere.
const JsonValue* follow_pointer(const JsonValue* root, const std::string& ref) {
    if (!root) return nullptr;
    std::vector<std::string> pieces;
    size_t start = 0;
    for (;;) {
        const size_t slash = ref.find('/', start);
        if (slash == std::string::npos) {
            pieces.push_back(ref.substr(start));
            break;
        }
        pieces.push_back(ref.substr(start, slash - start));
        start = slash + 1;
    }
    const JsonValue* cur = root;
    for (size_t i = 1; i < pieces.size(); ++i) {
        const std::string& piece = pieces[i];
        if (cur->is(T::Object)) {
            cur = cur->get(piece);
            if (!cur) return nullptr;
        } else if (cur->is(T::Array)) {
            if (piece.empty()) return nullptr;
            size_t index = 0;
            for (char c : piece) {
                if (c < '0' || c > '9') return nullptr;
                if (index > (static_cast<size_t>(-1) - 9) / 10) return nullptr;
                index = index * 10 + static_cast<size_t>(c - '0');
            }
            if (index >= cur->items.size()) return nullptr;
            cur = &cur->items[index];
        } else {
            return nullptr;
        }
    }
    return cur;
}

// Follows local "$ref" links (at most 32); null when one cannot be followed.
const JsonValue* ref_follow(const JsonValue* root, const JsonValue* s) {
    for (int hop = 0; hop < 32; ++hop) {
        if (!s || !s->is(T::Object)) return s;
        const JsonValue* r = s->get("$ref");
        if (!r || !r->is(T::String)) return s;
        if (!has_prefix(r->s, "#/") || !root) return nullptr;
        s = follow_pointer(root, r->s);
    }
    if (s && s->is(T::Object)) {
        const JsonValue* r = s->get("$ref");
        if (r && r->is(T::String)) return nullptr;
    }
    return s;
}

// ------------------------------------------------------------------------------------------------ text unions

bool plain_text_branch(const JsonValue* b, bool& can_be_text) {
    can_be_text = false;
    if (!b || !b->is(T::Object)) return false;
    for (const char* k : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
        if (b->contains(k)) return false;
    const JsonValue* t = b->get("type");
    if (!t) return false;
    if (t->is(T::String)) {
        if (t->s != "string" && t->s != "null") return false;
        can_be_text = t->s == "string";
        return true;
    }
    if (t->is(T::Array)) {
        for (const JsonValue& e : t->items) {
            if (!e.is(T::String) || (e.s != "string" && e.s != "null")) return false;
            if (e.s == "string") can_be_text = true;
        }
        return true;
    }
    return false;
}

// a parameter written as anyOf/oneOf of string / null branches: free text
bool text_union(const JsonValue* s, const JsonValue* doc) {
    if (!s || !s->is(T::Object)) return false;
    for (const char* k : {"type", "enum", "const", "properties", "items"})
        if (s->contains(k)) return false;
    const char* key = nullptr;
    for (const char* k : {"anyOf", "oneOf", "allOf"}) {
        if (s->contains(k)) {
            if (key) return false;
            key = k;
        }
    }
    if (!key) return false;
    const JsonValue* arr = s->get(key);
    if (!arr->is(T::Array) || arr->items.empty()) return false;
    if (std::string(key) == "allOf" && arr->items.size() != 1) return false;
    bool any_text = false;
    for (const JsonValue& branch : arr->items) {
        const JsonValue* b = ref_follow(doc, &branch);
        bool can = false;
        if (!plain_text_branch(b, can)) return false;
        any_text = any_text || can;
    }
    return any_text;
}

// ------------------------------------------------------------------------------------------------ union flattening

bool string_enum(const JsonValue& v) {
    if (!v.is(T::Object)) return false;
    const JsonValue* e = v.get("enum");
    if (!e || !e->is(T::Array)) return false;
    for (const JsonValue& x : e->items)
        if (!x.is(T::String)) return false;
    return true;
}

// Parameters given as a union of objects: one object with the union of the properties. False when not applicable.
bool flatten_union(const JsonValue& params, JsonValue& out) {
    if (!params.is(T::Object)) return false;
    const JsonValue* props = params.get("properties");
    if (props && props->is(T::Object) && !props->members.empty()) return false;
    const JsonValue* one_of = params.get("oneOf");
    const JsonValue* any_of = params.get("anyOf");
    const bool one_ok = one_of && one_of->is(T::Array), any_ok = any_of && any_of->is(T::Array);
    if (!one_ok && !any_ok) return false;

    std::vector<const JsonValue*> variants;
    struct Collector {
        const JsonValue& params;
        std::vector<const JsonValue*>& variants;
        void run(const JsonValue* alt, int depth) {
            alt = ref_follow(&params, alt);
            if (!alt || !alt->is(T::Object)) return;
            const JsonValue* o = alt->get("oneOf");
            const JsonValue* a = alt->get("anyOf");
            const bool o_ok = o && o->is(T::Array), a_ok = a && a->is(T::Array);
            if (o_ok || a_ok) {
                if (depth >= 8) return;
                if (o_ok)
                    for (const JsonValue& x : o->items) run(&x, depth + 1);
                if (a_ok)
                    for (const JsonValue& x : a->items) run(&x, depth + 1);
                return;
            }
            const JsonValue* p = alt->get("properties");
            if (p && p->is(T::Object)) variants.push_back(alt);
        }
    } collect{params, variants};
    if (one_ok)
        for (const JsonValue& x : one_of->items) collect.run(&x, 0);
    if (any_ok)
        for (const JsonValue& x : any_of->items) collect.run(&x, 0);
    if (variants.empty()) return false;

    JsonValue merged = JsonValue::make_object();
    for (const JsonValue* v : variants) {
        for (const auto& m : v->get("properties")->members) {
            const JsonValue* d = ref_follow(&params, &m.second);
            JsonValue schema = d ? *d : JsonValue::make_object();
            JsonValue* have = merged.get(m.first);
            if (!have) {
                merged.members.emplace_back(m.first, std::move(schema));
                continue;
            }
            if (have->dump() == schema.dump()) continue;
            if (string_enum(*have) && string_enum(schema)) {
                JsonValue* list = have->get("enum");
                for (const JsonValue& s : schema.get("enum")->items) {
                    bool present = false;
                    for (const JsonValue& e : list->items) present = present || e.s == s.s;
                    if (!present) list->items.push_back(s);
                }
                continue;
            }
            JsonValue alts = JsonValue::make_array();
            if (have->is(T::Object) && have->members.size() == 1 && have->members[0].first == "anyOf" && have->members[0].second.is(T::Array)) alts = have->members[0].second;
            else alts.items.push_back(*have);
            bool present = false;
            const std::string text = schema.dump();
            for (const JsonValue& e : alts.items) present = present || e.dump() == text;
            if (!present) alts.items.push_back(std::move(schema));
            JsonValue wrapped = JsonValue::make_object();
            wrapped.members.emplace_back("anyOf", std::move(alts));
            *have = std::move(wrapped);
        }
    }

    std::map<std::string, size_t> counts;
    for (const JsonValue* v : variants) {
        const JsonValue* r = v->get("required");
        if (r && r->is(T::Array))
            for (const JsonValue& e : r->items)
                if (e.is(T::String)) ++counts[e.s];
    }
    JsonValue required = JsonValue::make_array();
    for (const auto& m : merged.members) {
        auto it = counts.find(m.first);
        if (it != counts.end() && it->second == variants.size()) required.items.push_back(JsonValue::make_string(m.first));
    }

    out = JsonValue::make_object();
    out.members.emplace_back("type", JsonValue::make_string("object"));
    out.members.emplace_back("properties", std::move(merged));
    out.members.emplace_back("required", std::move(required));
    for (const char* k : {"$defs", "definitions"})
        if (const JsonValue* d = params.get(k)) out.members.emplace_back(k, *d);
    return true;
}

// ------------------------------------------------------------------------------------------------ free text

// Characters of UTF-8 text.
std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (i + len > s.size()) len = s.size() - i;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

// Rules free-text-0 .. free-text-(n-1): any text that never contains `tag` (a small automaton over how much of the tag was just seen).
void define_free_text(Converter& conv, const std::string& tag) {
    const std::vector<std::string> T_ = utf8_chars(tag);
    const size_t n = T_.size();
    if (n == 0) {
        conv.define_rule("free-text-0", ". free-text-0 | \"\"");
        return;
    }
    std::vector<std::string> alphabet(T_);
    std::sort(alphabet.begin(), alphabet.end());
    alphabet.erase(std::unique(alphabet.begin(), alphabet.end()), alphabet.end());
    std::string chars;
    for (const std::string& a : alphabet) {
        if (a.size() == 1) {
            static const char* hex = "0123456789abcdef";
            const unsigned char c = static_cast<unsigned char>(a[0]);
            chars += "\\x";
            chars.push_back(hex[c >> 4]);
            chars.push_back(hex[c & 15]);
        } else {
            chars += a;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        std::string body;
        for (const std::string& a : alphabet) {
            std::vector<std::string> seen(T_.begin(), T_.begin() + static_cast<std::ptrdiff_t>(i));
            seen.push_back(a);
            size_t k = std::min(n, seen.size());
            for (; k > 0; --k) {
                bool same = true;
                for (size_t j = 0; j < k && same; ++j) same = T_[j] == seen[seen.size() - k + j];
                if (same) break;
            }
            if (k == n) continue;
            if (!body.empty()) body += " | ";
            body += gbnf_literal(a) + " free-text-" + std::to_string(k);
        }
        if (!body.empty()) body += " | ";
        body += "[^" + chars + "] free-text-0 | \"\"";
        conv.define_rule("free-text-" + std::to_string(i), body);
    }
}

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

}  // namespace

std::string form_literal(const ToolForm& form, const std::string& text) {
    std::string out;
    for (size_t at = 0; at < text.size() || out.empty();) {
        size_t next = std::string::npos;
        const std::pair<std::string, int32_t>* hit = nullptr;
        for (const auto& c : form.control)
            if (const size_t p = text.find(c.first, at); p < next) next = p, hit = &c;
        if (next != at) out += (out.empty() ? "" : " ") + gbnf_literal(text.substr(at, next == std::string::npos ? next : next - at));
        if (!hit) break;
        out += (out.empty() ? "" : " ") + ("<[" + std::to_string(hit->second) + "]>");
        at = next + hit->first.size();
    }
    return out;
}

std::string tool_call_gbnf(std::string_view tools_json, const ToolGrammarOptions& opt, std::string& err) {
    const ToolForm& form = tool_form();
    if (form.call_open.empty()) {
        err = "tools: this model has no tool-call grammar";
        return "";
    }
    JsonValue root;
    if (!JsonReader::parse(tools_json, root, err)) return "";
    if (!root.is(T::Array) || root.items.empty()) {
        err = "tools: expected a non-empty array";
        return "";
    }

    Converter conv;
    bool free_text_made = false;
    std::vector<std::string> fn_rules;

    for (size_t ti = 0; ti < root.items.size(); ++ti) {
        const std::string fn_id = "fn" + std::to_string(ti);
        const JsonValue* tool = &root.items[ti];
        if (tool->is(T::Object))
            if (const JsonValue* f = tool->get("function")) tool = f;
        const JsonValue* nm = tool->get("name");
        if (!nm || !nm->is(T::String) || nm->s.empty()) {
            err = "tools: every tool needs a name";
            return "";
        }
        const std::string name = nm->s;

        const JsonValue* params = tool->get("parameters");
        if (!params) params = tool->get("input_schema");
        JsonValue flat;
        if (params && flatten_union(*params, flat)) params = &flat;

        // arguments as one JSON object
        if (form.json_args) {
            static const JsonValue empty_object = [] {
                JsonValue o = JsonValue::make_object();
                o.members.emplace_back("type", JsonValue::make_string("object"));
                return o;
            }();
            const JsonValue* schema = params && params->is(T::Object) ? params : &empty_object;
            schema::Tree tree;
            std::string args;
            try {
                schema::build_tree(*schema, *schema, tree);
                args = conv.convert_schema(fn_id + "-args", tree.root);
            } catch (const std::exception& e) {
                err = "tools: " + name + ": " + e.what();
                return "";
            }
            std::string mid = form.fn_mid;
            const std::string quoted = JsonValue::quote(name);
            for (size_t at = mid.find("{name}"); at != std::string::npos; at = mid.find("{name}", at + quoted.size())) mid.replace(at, 6, quoted);
            fn_rules.push_back(conv.define_rule(fn_id, gbnf_literal(form.fn_open + name + mid) + " " + args + " " + gbnf_literal(form.fn_close)));
            continue;
        }

        const JsonValue* props = params && params->is(T::Object) ? params->get("properties") : nullptr;
        std::set<std::string> required;
        if (params && params->is(T::Object))
            if (const JsonValue* r = params->get("required"))
                if (r->is(T::Array))
                    for (const JsonValue& e : r->items)
                        if (e.is(T::String)) required.insert(e.s);

        std::vector<std::string> required_items, optional_items;
        if (props && props->is(T::Object)) {
            static const JsonValue empty_schema = JsonValue::make_object();
            for (const auto& member : props->members) {
                const std::string& pname = member.first;
                const JsonValue* ps = ref_follow(params, &member.second);
                if (ps && ps->is(T::Bool) && !ps->b) {
                    if (required.count(pname)) {
                        err = "tools: " + name + "." + pname + ": required parameter has the schema false, no value is valid";
                        return "";
                    }
                    continue;
                }
                if (!ps || ps->is(T::Bool)) ps = &empty_schema;

                bool raw = false;
                std::string value;
                const JsonValue* en = ps->get("enum");
                if (en && en->is(T::Array) && !en->items.empty()) {
                    bool all_strings = true;
                    for (const JsonValue& e : en->items) all_strings = all_strings && e.is(T::String);
                    if (all_strings) {
                        std::string body = "(";
                        for (size_t k = 0; k < en->items.size(); ++k) {
                            if (k) body += " | ";
                            body += gbnf_literal(en->items[k].s);
                        }
                        value = conv.define_rule(fn_id + "-" + pname + "-enum", body + ")");
                        raw = true;
                    }
                } else if (is_string_array_member(ps->get("type"), "string")) {
                    raw = true;
                } else if (text_union(ps, params)) {
                    raw = true;
                } else if (!ps->contains("type")) {
                    raw = true;
                    for (const char* k : {"anyOf", "oneOf", "allOf", "const", "properties", "items"})
                        if (ps->contains(k)) raw = false;
                }
                if (raw && value.empty()) {
                    if (!free_text_made) {
                        define_free_text(conv, form.text_end);
                        free_text_made = true;
                    }
                    value = "free-text-0";
                }
                if (!raw) {
                    std::string rule;
                    try {
                        schema::Tree tree;
                        schema::build_tree(*ps, *params, tree);
                        rule = conv.convert_schema(fn_id + "-" + pname, tree.root);
                    } catch (const std::exception& e) {
                        err = "tools: " + name + "." + pname + ": " + e.what();
                        return "";
                    }
                    if (rule.empty()) {
                        err = "tools: " + name + "." + pname + ": no rule";
                        return "";
                    }
                    value = rule;
                }
                const std::string item = gbnf_literal(form.param_open + (form.attribute ? form.attribute(pname) : pname) + (raw ? form.param_mid_text : form.param_mid_value)) + " " + value +
                                         " " + gbnf_literal(form.param_close);
                (required.count(pname) ? required_items : optional_items).push_back(item);
            }
        }

        std::string body;
        const size_t n = required_items.size();
        if (n == 1 || n > static_cast<size_t>(std::max(opt.max_permute, 0))) {
            for (const std::string& it : required_items) body += it + " ";
        } else if (n >= 2) {
            std::vector<std::string> names(static_cast<size_t>(1) << n);
            for (size_t mask = 1; mask < names.size(); ++mask) {
                std::string alts;
                for (size_t i = 0; i < n; ++i) {
                    if (!(mask & (static_cast<size_t>(1) << i))) continue;
                    if (!alts.empty()) alts += " | ";
                    alts += required_items[i];
                    const size_t rest = mask & ~(static_cast<size_t>(1) << i);
                    if (rest) alts += " " + names[rest];
                }
                names[mask] = conv.define_rule(fn_id + "-req" + std::to_string(mask), alts);
            }
            body = names.back() + " ";
        }
        if (!optional_items.empty()) body += "(" + conv.define_rule(fn_id + "-opt", join(optional_items, " | ")) + ")* ";
        std::string mid = form.fn_mid;
        if (form.attribute)
            if (const size_t at = mid.find("{name}"); at != std::string::npos) mid.replace(at, 6, form.attribute(name));
        fn_rules.push_back(conv.define_rule(fn_id, form_literal(form, form.fn_open + name + mid) + " " + body + form_literal(form, form.fn_close)));
    }

    const std::string one = "(" + join(fn_rules, " | ") + ")";
    const bool shared = form.calls_share_block && opt.multiple_calls;
    const std::string call =
        conv.define_rule("call", form_literal(form, form.call_open) + " " + (shared ? one + " (" + gbnf_literal("\n") + " " + one + ")*" : one) + " " + form_literal(form, form.call_close));
    const std::string between = form.call_between.empty() ? "[ \\t\\n]*" : form_literal(form, form.call_between);
    std::string root_text = (opt.multiple_calls && !form.calls_share_block) ? call + " (" + between + " " + call + ")*" : call;

    if (!opt.answer_schema.empty()) {
        JsonValue answer;
        if (!JsonReader::parse(opt.answer_schema, answer, err)) return "";
        try {
            schema::Tree tree;
            schema::build_tree(answer, answer, tree);
            root_text = "(" + root_text + ") | " + (form.answer_open.empty() ? "" : form_literal(form, form.answer_open) + " ") + conv.convert_schema("answer", tree.root);
        } catch (const std::exception& e) {
            err = std::string("schema: ") + e.what();
            return "";
        }
    }
    conv.define_rule("root", form.lead.empty() ? root_text : form.lead + " (" + root_text + ")");
    if (!conv.errors().empty()) {
        err = "tools: JSON schema conversion failed:\n" + join(conv.errors(), "\n");
        return "";
    }
    return conv.text();
}

}  // namespace bfuzed::grammar
