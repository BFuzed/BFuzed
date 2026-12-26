// schema_pattern.cpp - a string `pattern` (a small anchored regular-expression subset) -> GBNF.
#include <climits>

#include "grammar/schema_emit.hpp"

namespace bfuzed::grammar::schema {
namespace {
struct Unsupported {
    std::string why;
};
struct Invalid {
    std::string why;
};

struct Item {
    std::string text;
    bool literal;   // text is GBNF-escaped characters meant to sit between quotes
};

bool is_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

// Length of the escape the GBNF text parser knows, starting at the backslash at p[i]; 0 when it is not one.
size_t known_escape_len(const std::string& p, size_t i) {
    if (i + 1 >= p.size()) return 0;
    auto hex_run = [&](size_t n) {
        if (i + 2 + n > p.size()) return false;
        for (size_t k = 0; k < n; ++k)
            if (!is_hex(p[i + 2 + k])) return false;
        return true;
    };
    switch (p[i + 1]) {
        case 'x': return hex_run(2) ? 4 : 0;
        case 'u': return hex_run(4) ? 6 : 0;
        case 'U': return hex_run(8) ? 10 : 0;
        case 't':
        case 'r':
        case 'n':
        case '\\':
        case '"':
        case '[':
        case ']':
        case '-': return 2;
        default: return 0;
    }
}

}  // namespace

class PatternConverter {
public:
    PatternConverter(Converter& c, const std::string& pattern, const std::string& rule_name) : c_(c), p_(pattern), rule_(rule_name) {}

    // the rule body for the text between the anchors
    std::string run() {
        p_ = p_.substr(1, p_.size() - 2);
        i_ = 0;
        return render(scan(0));
    }

private:
    Converter& c_;
    std::string p_;
    std::string rule_;
    size_t i_ = 0;
    std::map<std::string, std::string> registry_;   // sub-rule text -> rule name

    static std::string quoted_run(const std::string& lit) { return "\"" + lit + "\""; }

    static std::string render(const std::vector<Item>& items) {
        std::vector<std::string> parts;
        std::string run;
        bool in_run = false;
        auto flush = [&]() {
            if (in_run) parts.push_back(quoted_run(run));
            run.clear();
            in_run = false;
        };
        for (const Item& it : items) {
            if (it.literal) {
                run += it.text;
                in_run = true;
            } else {
                flush();
                parts.push_back(it.text);
            }
        }
        flush();
        std::string out;
        for (size_t k = 0; k < parts.size(); ++k) {
            if (k) out += " ";
            out += parts[k];
        }
        return out;
    }

    static std::string render_one(const Item& it) { return it.literal ? quoted_run(it.text) : it.text; }

    static bool nothing_to_repeat(const std::vector<Item>& items, bool last_quantified) {
        return items.empty() || (!items.back().literal && items.back().text == "|") || last_quantified;
    }

    std::vector<Item> scan(int depth) {
        std::vector<Item> items;
        bool last_quantified = false;
        while (i_ < p_.size()) {
            const char c = p_[i_];
            if (c == ')') {
                if (depth == 0) throw Invalid{"unbalanced parentheses"};
                ++i_;
                return items;
            }
            if (c == '^' || c == '$') throw Unsupported{"anchor inside the pattern"};
            if (c == '.') {
                items.push_back({c_.define_rule("dot", "[^\\x0A\\x0D]"), false});
                ++i_;
                last_quantified = false;
            } else if (c == '(') {
                ++i_;
                if (i_ < p_.size() && p_[i_] == '?') {
                    if (i_ + 1 < p_.size() && p_[i_ + 1] == ':') i_ += 2;
                    else throw Unsupported{"unsupported group syntax"};
                }
                if (depth + 1 > 100) throw Unsupported{"pattern nesting too deep"};
                const std::vector<Item> inner = scan(depth + 1);
                items.push_back({"(" + render(inner) + ")", false});
                last_quantified = false;
            } else if (c == '[') {
                items.push_back({char_class(), false});
                last_quantified = false;
            } else if (c == '|') {
                items.push_back({"|", false});
                ++i_;
                last_quantified = false;
            } else if (c == '*' || c == '+' || c == '?') {
                if (nothing_to_repeat(items, last_quantified)) throw Invalid{"nothing to repeat"};
                items.back() = {render_one(items.back()) + c, false};
                ++i_;
                if (i_ < p_.size() && p_[i_] == '?') ++i_;
                last_quantified = true;
            } else if (c == '{') {
                curly(items, last_quantified);
                last_quantified = true;
            } else if (c == '\\') {
                if (i_ + 1 >= p_.size()) throw Invalid{"trailing backslash"};
                const char e = p_[i_ + 1];
                if (std::string("^$.[](){}|*+?").find(e) != std::string::npos) {
                    items.push_back({std::string(1, e), true});
                    i_ += 2;
                } else if (const size_t len = known_escape_len(p_, i_)) {
                    items.push_back({p_.substr(i_, len), true});
                    i_ += len;
                } else {
                    throw Unsupported{"unsupported escape: " + p_.substr(i_, 2)};
                }
                last_quantified = false;
            } else if (c == '"') {
                items.push_back({"\\\"", true});
                ++i_;
                last_quantified = false;
            } else if (c == ']' || c == '}') {
                throw Unsupported{std::string("unsupported character: ") + c};
            } else {
                items.push_back({one_character(), true});
                last_quantified = false;
            }
        }
        if (depth != 0) throw Invalid{"unbalanced parentheses"};
        return items;
    }

    // [ ... ] copied into one GBNF class
    std::string char_class() {
        std::string out = "[";
        ++i_;
        if (i_ < p_.size() && p_[i_] == '^') {
            out += "^";
            ++i_;
        }
        for (;;) {
            if (i_ >= p_.size()) throw Invalid{"unterminated character class"};
            const char c = p_[i_];
            if (c == ']') {
                ++i_;
                out += "]";
                return out;
            }
            if (c == '\\') {
                const size_t len = known_escape_len(p_, i_);
                if (len == 0) throw Unsupported{"unsupported escape in character class: " + p_.substr(i_, 2)};
                out += p_.substr(i_, len);
                i_ += len;
            } else {
                out += control_escape(std::string(1, c));
                ++i_;
            }
        }
    }

    void curly(std::vector<Item>& items, bool last_quantified) {
        const size_t close = p_.find('}', i_ + 1);
        if (close == std::string::npos) throw Unsupported{"unterminated curly brackets"};
        const std::string inner = p_.substr(i_ + 1, close - i_ - 1);
        std::vector<std::string> parts;
        {
            size_t start = 0;
            for (;;) {
                const size_t comma = inner.find(',', start);
                if (comma == std::string::npos) {
                    parts.push_back(inner.substr(start));
                    break;
                }
                parts.push_back(inner.substr(start, comma - start));
                start = comma + 1;
            }
        }
        if (parts.size() != 1 && parts.size() != 2) throw Unsupported{"wrong number of values in curly brackets"};
        auto number = [&](const std::string& s) {
            if (s.empty()) throw Unsupported{"invalid number in curly brackets"};
            long long v = 0;
            for (char ch : s) {
                if (ch < '0' || ch > '9') throw Unsupported{"invalid number in curly brackets"};
                v = v * 10 + (ch - '0');
                if (v > INT_MAX) throw Unsupported{"invalid number in curly brackets"};
            }
            return static_cast<int>(v);
        };
        const int min = number(parts[0]);
        const int max = parts.size() == 1 ? min : (parts[1].empty() ? INT_MAX : number(parts[1]));
        if (min > max) throw Invalid{"repetition minimum exceeds maximum"};
        if (nothing_to_repeat(items, last_quantified)) throw Invalid{"nothing to repeat"};
        Item last = items.back();
        if (!last.literal) {
            auto it = registry_.find(last.text);
            if (it == registry_.end()) {
                const size_t k = registry_.size() + 1;
                const std::string name = c_.define_rule(rule_ + "-" + std::to_string(k), last.text);
                it = registry_.emplace(last.text, name).first;
            }
            last.text = it->second;
        }
        items.back() = {repetition_text(render_one(last), min, max, ""), false};
        i_ = close + 1;
        if (i_ < p_.size() && p_[i_] == '?') ++i_;
    }

    // one UTF-8 encoded character as literal text
    std::string one_character() {
        const unsigned char lead = static_cast<unsigned char>(p_[i_]);
        size_t len;
        uint32_t cp;
        if (lead < 0x80) {
            len = 1;
            cp = lead;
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
            throw Invalid{"invalid UTF-8 in pattern"};
        }
        if (i_ + len > p_.size()) throw Invalid{"invalid UTF-8 in pattern"};
        for (size_t k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(p_[i_ + k]);
            if ((cc & 0xC0) != 0x80) throw Invalid{"invalid UTF-8 in pattern"};
            cp = (cp << 6) | (cc & 0x3F);
        }
        static const uint32_t min_for[5] = {0, 0, 0x80, 0x800, 0x10000};
        if (cp < min_for[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) throw Invalid{"invalid UTF-8 in pattern"};
        const std::string raw = p_.substr(i_, len);
        i_ += len;
        return len == 1 ? control_escape(raw) : raw;
    }
};

std::string Converter::convert_pattern(const std::string& pattern, const std::string& rule_name) {
    const std::map<std::string, std::string> snapshot = rules_;
    const bool anchored = pattern.size() >= 2 && pattern.front() == '^' && pattern.back() == '$';
    if (anchored) {
        try {
            PatternConverter pc(*this, pattern, rule_name);
            const std::string body = pc.run();
            return define_rule(rule_name, "\"\\\"\" (" + body + ") \"\\\"\"");
        } catch (const Unsupported&) {
            rules_ = snapshot;
        } catch (const Invalid& e) {
            rules_ = snapshot;
            add_error("Invalid pattern " + pattern + ": " + e.why);
            return "";
        }
    }
    return define_rule(rule_name, primitive("string"));
}

}  // namespace bfuzed::grammar::schema
