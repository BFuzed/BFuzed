// gbnf_parse.cpp - GBNF text -> rules in element form.
//
// Syntax (informally):   rule := NAME "::=" alternatives EOL     alternatives := sequence {"|" sequence}
//   item := "literal" | [class] | <[id]> | <name> | !<..> | NAME | ( alternatives ) | .    followed by * + ? {m} {m,} {m,n}
// Newlines end a rule except inside parentheses and after "::=" and "|". Groups and repetitions become hidden rules.
#include <cstring>
#include <map>

#include "grammar/grammar_internal.hpp"

namespace bfuzed::grammar {
namespace {
struct Failure {
    std::string message;
};

constexpr uint64_t kIntegerCap = 1ull << 40;
constexpr uint64_t kRepeatLimit = 2000;

inline bool is_name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
}
inline bool is_digit(char c) { return c >= '0' && c <= '9'; }
inline int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// "unbounded" upper repetition bound
constexpr int64_t kUnbounded = -1;

class Parser {
public:
    Parser(const std::string& text, const ParseOptions& opt) : text_(text), opt_(opt) {}

    void run(ParsedRules& out) {
        const char* p = text_.c_str();
        p = skip_space(p, true);
        while (*p) p = parse_rule(p);
        auto it = ids_.find(opt_.root);
        if (it != ids_.end()) {
            out.has_root = true;
            out.root = it->second;
        }
        out.rules = std::move(rules_);
        out.names = std::move(names_);
    }

private:
    const std::string& text_;
    const ParseOptions& opt_;
    std::map<std::string, uint32_t> ids_;
    std::vector<std::string> names_;
    std::vector<std::vector<Element>> rules_;

    // ---------------------------------------------------------------- errors
    static std::string context(const char* at) {
        size_t n = 0;
        while (n < 24 && at[n]) ++n;
        return std::string(at, n);
    }
    [[noreturn]] static void fail(const std::string& what, const char* at) {
        const std::string here = context(at);
        throw Failure{what + (here.empty() ? " at the end of the text" : " at '" + here + "'")};
    }
    [[noreturn]] static void fail_plain(const std::string& what) { throw Failure{what}; }

    // ---------------------------------------------------------------- symbols
    uint32_t symbol_id(const std::string& name) {
        auto it = ids_.find(name);
        if (it != ids_.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(names_.size());
        ids_.emplace(name, id);
        names_.push_back(name);
        return id;
    }
    // A fresh hidden rule of the named rule `base`.
    uint32_t hidden_id(const std::string& base) {
        const uint32_t id = static_cast<uint32_t>(names_.size());
        const std::string name = base + "_" + std::to_string(id);
        ids_.emplace(name, id);
        names_.push_back(name);
        return id;
    }
    void set_rule(uint32_t id, std::vector<Element> body) {
        if (rules_.size() <= id) rules_.resize(static_cast<size_t>(id) + 1);
        rules_[id] = std::move(body);
    }

    // ---------------------------------------------------------------- lexical
    static const char* skip_space(const char* p, bool newline_ok) {
        for (;;) {
            const char c = *p;
            if (c == ' ' || c == '\t') {
                ++p;
            } else if (c == '#') {
                while (*p && *p != '\r' && *p != '\n') ++p;
            } else if (newline_ok && (c == '\r' || c == '\n')) {
                ++p;
            } else {
                return p;
            }
        }
    }

    static const char* name_end(const char* p) {
        while (is_name_char(*p)) ++p;
        return p;
    }

    // One character of a literal or class: a UTF-8 sequence or an escape. Advances p.
    static uint32_t parse_char(const char*& p) {
        if (*p == '\\') {
            const char* esc = p;
            const char c = p[1];
            if (c == 'x') return parse_hex(p, 2);
            if (c == 'u') return parse_hex(p, 4);
            if (c == 'U') return parse_hex(p, 8);
            p += 2;
            switch (c) {
                case 't': return '\t';
                case 'r': return '\r';
                case 'n': return '\n';
                case '\\':
                case '"':
                case '[':
                case ']':
                case '-': return static_cast<unsigned char>(c);
                default: fail("unknown escape", esc);
            }
        }
        if (*p == '\0') fail_plain("unexpected end of input");
        const char* start = p;
        const unsigned char lead = static_cast<unsigned char>(*p);
        int len;
        uint32_t cp;
        if (lead < 0x80) {
            ++p;
            return lead;
        } else if ((lead & 0xE0) == 0xC0) {
            len = 2;
            cp = lead & 0x1F;
        } else if ((lead & 0xF0) == 0xE0) {
            len = 3;
            cp = lead & 0x0F;
        } else if ((lead & 0xF8) == 0xF0) {
            len = 4;
            cp = lead & 0x07;
        } else {
            fail("invalid UTF-8", start);
        }
        for (int k = 1; k < len; ++k) {
            const unsigned char c = static_cast<unsigned char>(start[k]);
            if ((c & 0xC0) != 0x80) fail("invalid UTF-8", start);
            cp = (cp << 6) | (c & 0x3F);
        }
        static const uint32_t min_for_len[5] = {0, 0, 0x80, 0x800, 0x10000};
        if (cp < min_for_len[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) fail("invalid UTF-8", start);
        p = start + len;
        return cp;
    }

    // \xHH, \uHHHH, \UHHHHHHHH starting at the backslash.
    static uint32_t parse_hex(const char*& p, int digits) {
        const char* d = p + 2;
        uint32_t v = 0;
        for (int k = 0; k < digits; ++k) {
            const int h = hex_value(d[k]);
            if (h < 0) fail("expecting hex digits", d);
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        p = d + digits;
        return v;
    }

    // Decimal integer with a cap on the value.
    static uint64_t parse_int(const char*& p, const char* expecting = "expecting an integer") {
        if (!is_digit(*p)) fail(expecting, p);
        uint64_t v = 0;
        while (is_digit(*p)) {
            v = v * 10 + static_cast<uint64_t>(*p - '0');
            if (v > kIntegerCap) fail("integer too large", p);
            ++p;
        }
        return v;
    }

    // ---------------------------------------------------------------- syntax
    const char* parse_rule(const char* p) {
        const char* end = name_end(p);
        if (end == p) fail("expecting name", p);
        const std::string name(p, static_cast<size_t>(end - p));
        const uint32_t id = symbol_id(name);
        p = skip_space(end, false);
        if (!(p[0] == ':' && p[1] == ':' && p[2] == '=')) fail("expecting ::=", p);
        p = skip_space(p + 3, true);
        p = parse_alternatives(p, name, id, false);
        if (*p == '\r') {
            p += (p[1] == '\n') ? 2 : 1;
        } else if (*p == '\n') {
            ++p;
        } else if (*p) {
            fail("expecting newline or end", p);
        }
        return skip_space(p, true);
    }

    const char* parse_alternatives(const char* p, const std::string& rule_name, uint32_t rule_id, bool nested) {
        std::vector<Element> body;
        p = parse_sequence(p, rule_name, body, nested);
        while (*p == '|') {
            body.push_back({ElemType::Alt, 0});
            p = skip_space(p + 1, true);
            p = parse_sequence(p, rule_name, body, nested);
        }
        body.push_back({ElemType::End, 0});
        set_rule(rule_id, std::move(body));
        return p;
    }

    // Reads items until something that cannot start one. `body` receives the elements (it may already hold the earlier alternatives).
    const char* parse_sequence(const char* p, const std::string& rule_name, std::vector<Element>& body, bool nested) {
        // an alternative starts here: repetition operators may only reach back to this point
        const size_t alt_begin = body.size();
        size_t item_begin = body.size();   // first element of the most recent item
        uint64_t weight = 1;               // how many rules the most recent item (with its repetitions) stands for
        while (*p) {
            const char c = *p;
            if (c == '"') {
                ++p;
                item_begin = body.size();
                while (*p != '"') body.push_back({ElemType::Char, parse_char(p)});
                p = skip_space(p + 1, nested);
                weight = 1;
            } else if (c == '[') {
                ++p;
                ElemType first = ElemType::Char;
                if (*p == '^') {
                    ++p;
                    first = ElemType::CharNot;
                }
                item_begin = body.size();
                while (*p != ']') {
                    const uint32_t lo = parse_char(p);
                    body.push_back({body.size() == item_begin ? first : ElemType::CharAlt, lo});
                    if (*p == '-' && p[1] != ']') {
                        ++p;
                        body.push_back({ElemType::CharRngUpper, parse_char(p)});
                    }
                }
                p = skip_space(p + 1, nested);
                weight = 1;
            } else if (c == '<' || c == '!') {
                item_begin = body.size();
                p = parse_token(p, body);
                p = skip_space(p, nested);
                weight = 1;
            } else if (c == '.') {
                item_begin = body.size();
                body.push_back({ElemType::CharAny, 0});
                p = skip_space(p + 1, nested);
                weight = 1;
            } else if (is_name_char(c)) {
                const char* end = name_end(p);
                const uint32_t ref = symbol_id(std::string(p, static_cast<size_t>(end - p)));
                item_begin = body.size();
                body.push_back({ElemType::RuleRef, ref});
                p = skip_space(end, nested);
                weight = 1;
            } else if (c == '(') {
                p = skip_space(p + 1, true);
                const size_t symbols_before = names_.size();
                const uint32_t group = hidden_id(rule_name);
                p = parse_alternatives(p, rule_name, group, true);
                if (*p != ')') fail("expecting ')'", p);
                p = skip_space(p + 1, nested);
                item_begin = body.size();
                body.push_back({ElemType::RuleRef, group});
                const uint64_t created = names_.size() - symbols_before;
                weight = created > 1 ? created : 1;
            } else if (c == '*' || c == '+' || c == '?' || c == '{') {
                int64_t lo = 0, hi = kUnbounded;
                if (c == '*') {
                    ++p;
                } else if (c == '+') {
                    lo = 1;
                    ++p;
                } else if (c == '?') {
                    hi = 1;
                    ++p;
                } else {
                    p = skip_space(p + 1, nested);
                    lo = static_cast<int64_t>(parse_int(p));
                    p = skip_space(p, nested);
                    if (*p == '}') {
                        hi = lo;
                    } else if (*p == ',') {
                        p = skip_space(p + 1, nested);
                        if (is_digit(*p)) {
                            hi = static_cast<int64_t>(parse_int(p));
                            p = skip_space(p, nested);
                        }
                        if (*p != '}') fail("expecting '}'", p);
                    } else {
                        fail("expecting ','", p);
                    }
                    ++p;
                    if (static_cast<uint64_t>(lo) > kRepeatLimit) fail_plain("repetition is too large");
                    if (hi != kUnbounded && hi < lo) fail_plain("repetition minimum exceeds maximum");
                    if (hi != kUnbounded && static_cast<uint64_t>(hi) > kRepeatLimit) hi = kUnbounded;
                }
                if (item_begin >= body.size() || item_begin < alt_begin) fail("expecting an item before a repetition", p);
                uint64_t total;
                if (hi != kUnbounded && hi > 0) total = static_cast<uint64_t>(hi);
                else if (lo > 0) total = static_cast<uint64_t>(lo);
                else total = 1;
                if (total > kRepeatLimit / (weight > 1 ? weight : 1)) fail_plain("repetition is too large");
                repeat(rule_name, body, item_begin, lo, hi);
                weight *= total;
                p = skip_space(p, nested);
            } else {
                break;
            }
        }
        return p;
    }

    // <[id]>, <name>, !<[id]>, !<name> at p; appends one Token / TokenNot element. Returns the position after the closing '>'.
    const char* parse_token(const char* p, std::vector<Element>& body) {
        bool negate = false;
        if (*p == '!') {
            negate = true;
            ++p;
            if (*p != '<') fail("expecting '<'", p);
        }
        const char* open = p;
        ++p;
        uint32_t id = 0;
        if (*p == '[') {
            ++p;
            const char* digits = p;
            const uint64_t v = parse_int(p, "expecting integer");
            if (v > 0xFFFFFFFFull) fail("token id is too big", digits);
            id = static_cast<uint32_t>(v);
            if (*p != ']') fail("expecting ']'", p);
            ++p;
            if (*p != '>') fail("expecting '>'", p);
            ++p;
        } else {
            if (!opt_.token) fail("no vocabulary to look up the token", open);
            const char* q = p;
            while (*q && *q != '>') ++q;
            if (*q != '>') fail("expecting '>'", q);
            const std::string full(open, static_cast<size_t>(q - open) + 1);
            if (!opt_.token(full, id)) fail_plain("invalid token '" + full + "'");
            p = q + 1;
        }
        body.push_back({negate ? ElemType::TokenNot : ElemType::Token, id});
        return p;
    }

    // Applies {lo, hi} (hi == kUnbounded: none) to the elements body[item_begin..).
    void repeat(const std::string& rule_name, std::vector<Element>& body, size_t item_begin, int64_t lo, int64_t hi) {
        const std::vector<Element> prev(body.begin() + static_cast<std::ptrdiff_t>(item_begin), body.end());
        if (lo == 0) {
            body.resize(item_begin);
        } else {
            for (int64_t k = 1; k < lo; ++k) body.insert(body.end(), prev.begin(), prev.end());
        }
        if (hi == kUnbounded) {
            const uint32_t loop = hidden_id(rule_name);
            std::vector<Element> rule(prev);
            rule.push_back({ElemType::RuleRef, loop});
            rule.push_back({ElemType::Alt, 0});
            rule.push_back({ElemType::End, 0});
            set_rule(loop, std::move(rule));
            body.push_back({ElemType::RuleRef, loop});
        } else if (hi > lo) {
            uint32_t last = 0;
            for (int64_t k = 0; k < hi - lo; ++k) {
                const uint32_t id = hidden_id(rule_name);
                std::vector<Element> rule(prev);
                if (k > 0) rule.push_back({ElemType::RuleRef, last});
                rule.push_back({ElemType::Alt, 0});
                rule.push_back({ElemType::End, 0});
                set_rule(id, std::move(rule));
                last = id;
            }
            body.push_back({ElemType::RuleRef, last});
        }
    }
};

}  // namespace

bool parse_gbnf_text(std::string_view text, const ParseOptions& options, ParsedRules& out, std::string& err) {
    if (text.find('\0') != std::string_view::npos) {
        err = "the grammar text contains a raw NUL byte";
        return false;
    }
    const std::string copy(text);
    try {
        Parser parser(copy, options);
        parser.run(out);
    } catch (const Failure& f) {
        err = f.message;
        return false;
    }
    return true;
}

}  // namespace bfuzed::grammar
