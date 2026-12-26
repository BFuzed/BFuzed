// json_value.cpp - reader, printer and number formatting of JsonValue.
#include "grammar/json_value.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace bfuzed::grammar {
// ------------------------------------------------------------------------------------------------ value access

const JsonValue* JsonValue::get(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& m : members)
        if (m.first == key) return &m.second;
    return nullptr;
}

JsonValue* JsonValue::get(std::string_view key) {
    return const_cast<JsonValue*>(static_cast<const JsonValue*>(this)->get(key));
}

void JsonValue::set(std::string_view key, JsonValue value) {
    if (JsonValue* existing = get(key)) {
        *existing = std::move(value);
        return;
    }
    if (type != Type::Object) {
        type = Type::Object;
        members.clear();
    }
    members.emplace_back(std::string(key), std::move(value));
}

bool JsonValue::is_integer() const {
    if (type != Type::Number) return false;
    return s.find_first_of(".eE") == std::string::npos;
}

int64_t JsonValue::as_int() const {
    if (type != Type::Number) return 0;
    return static_cast<int64_t>(std::strtoll(s.c_str(), nullptr, 10));
}

double JsonValue::as_double() const {
    if (type != Type::Number) return 0.0;
    return std::strtod(s.c_str(), nullptr);
}

// ------------------------------------------------------------------------------------------------ printing

std::string JsonValue::quote(std::string_view text) {
    static const char* hex = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(hex[c >> 4]);
                    out.push_back(hex[c & 15]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

namespace {
// The shortest "%.{p}e" text (p = 0..16) of a positive finite value that reads back as exactly the same double.
std::string shortest_scientific(double v) {
    char buf[64];
    for (int p = 0; p <= 16; ++p) {
        std::snprintf(buf, sizeof buf, "%.*e", p, v);
        if (std::strtod(buf, nullptr) == v) return buf;
    }
    return buf;
}

}  // namespace

std::string JsonValue::number_text(const std::string& s) {
    const bool integer_form = s.find_first_of(".eE") == std::string::npos;
    if (integer_form) {
        if (s.size() < 19) return std::to_string(static_cast<long long>(std::strtoll(s.c_str(), nullptr, 10)));
        errno = 0;
        char* end = nullptr;
        if (s[0] != '-') {
            const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
            if (errno != ERANGE) return std::to_string(v);
        } else {
            const long long v = std::strtoll(s.c_str(), &end, 10);
            if (errno != ERANGE) return std::to_string(v);
        }
    }
    const double d = std::strtod(s.c_str(), nullptr);
    if (!std::isfinite(d)) return s.empty() ? std::string("0") : s;
    if (d == 0.0) return std::signbit(d) ? "-0.0" : "0.0";

    const std::string sci = shortest_scientific(std::fabs(d));   // d.ddde+XX
    const size_t epos = sci.find('e');
    std::string digits;
    for (size_t i = 0; i < epos; ++i)
        if (sci[i] != '.') digits.push_back(sci[i]);
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int exp10 = std::atoi(sci.c_str() + epos + 1);
    const int k = static_cast<int>(digits.size());
    const int dec = exp10 - (k - 1);
    const int n = k + dec;

    std::string out;
    if (d < 0) out.push_back('-');
    if (dec >= 0 && n <= 15) {
        out += digits;
        out.append(static_cast<size_t>(dec), '0');
        out += ".0";
    } else if (n > 0 && n <= 15) {
        out.append(digits, 0, static_cast<size_t>(n));
        out.push_back('.');
        out.append(digits, static_cast<size_t>(n), std::string::npos);
    } else if (n > -4 && n <= 0) {
        out += "0.";
        out.append(static_cast<size_t>(-n), '0');
        out += digits;
    } else {
        out.push_back(digits[0]);
        if (k > 1) {
            out.push_back('.');
            out.append(digits, 1, std::string::npos);
        }
        out.push_back('e');
        const int e = n - 1;
        out.push_back(e < 0 ? '-' : '+');
        char eb[16];
        std::snprintf(eb, sizeof eb, "%02d", e < 0 ? -e : e);
        out += eb;
    }
    return out;
}

std::string JsonValue::dump() const {
    switch (type) {
        case Type::Null: return "null";
        case Type::Bool: return b ? "true" : "false";
        case Type::Number: return number_text(s);
        case Type::String: return quote(s);
        case Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < items.size(); ++i) {
                if (i) out.push_back(',');
                out += items[i].dump();
            }
            out.push_back(']');
            return out;
        }
        case Type::Object: {
            std::string out = "{";
            for (size_t i = 0; i < members.size(); ++i) {
                if (i) out.push_back(',');
                out += quote(members[i].first);
                out.push_back(':');
                out += members[i].second.dump();
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

// ------------------------------------------------------------------------------------------------ reader

namespace {
constexpr int kMaxDepth = 200;

struct ReadFailure {
    const char* message;
    size_t at;
};

class Reader {
public:
    explicit Reader(std::string_view text) : t_(text) {}

    JsonValue read_document() {
        skip_ws();
        JsonValue v = read_value(0);
        skip_ws();
        if (i_ != t_.size()) throw TrailingData{};
        return v;
    }

    struct TrailingData {};

private:
    std::string_view t_;
    size_t i_ = 0;
    size_t hex_fail_ = 0;

    [[noreturn]] void fail(const char* msg) const { throw ReadFailure{msg, i_}; }
    [[noreturn]] void fail_at(const char* msg, size_t at) const { throw ReadFailure{msg, at}; }

    bool at_end() const { return i_ >= t_.size(); }
    char peek() const { return t_[i_]; }

    void skip_ws() {
        while (i_ < t_.size()) {
            const char c = t_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i_;
            else break;
        }
    }

    bool literal(std::string_view word) {
        if (t_.compare(i_, word.size(), word) != 0) return false;
        i_ += word.size();
        return true;
    }

    JsonValue read_value(int depth) {
        if (at_end()) fail("unexpected end");
        const char c = peek();
        if (c == '{') return read_object(depth);
        if (c == '[') return read_array(depth);
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.s = read_string();
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return read_number();
        JsonValue v;
        if (c == 't') {
            if (!literal("true")) fail("unexpected character");
            v.type = JsonValue::Type::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f') {
            if (!literal("false")) fail("unexpected character");
            v.type = JsonValue::Type::Bool;
            return v;
        }
        if (c == 'n') {
            if (!literal("null")) fail("unexpected character");
            return v;
        }
        fail("unexpected character");
    }

    JsonValue read_object(int depth) {
        if (depth > kMaxDepth) fail("nesting too deep");
        ++i_;   // {
        JsonValue v = JsonValue::make_object();
        skip_ws();
        if (!at_end() && peek() == '}') {
            ++i_;
            return v;
        }
        for (;;) {
            skip_ws();
            if (at_end() || peek() != '"') fail("expected a key");
            std::string key = read_string();
            skip_ws();
            if (at_end() || peek() != ':') fail("expected ':'");
            ++i_;
            skip_ws();
            JsonValue member = read_value(depth + 1);
            v.members.emplace_back(std::move(key), std::move(member));
            skip_ws();
            if (!at_end() && peek() == ',') {
                ++i_;
                continue;
            }
            if (!at_end() && peek() == '}') {
                ++i_;
                return v;
            }
            fail("expected ',' or '}'");
        }
    }

    JsonValue read_array(int depth) {
        if (depth > kMaxDepth) fail("nesting too deep");
        ++i_;   // [
        JsonValue v = JsonValue::make_array();
        skip_ws();
        if (!at_end() && peek() == ']') {
            ++i_;
            return v;
        }
        for (;;) {
            skip_ws();
            v.items.push_back(read_value(depth + 1));
            skip_ws();
            if (!at_end() && peek() == ',') {
                ++i_;
                continue;
            }
            if (!at_end() && peek() == ']') {
                ++i_;
                return v;
            }
            fail("expected ',' or ']'");
        }
    }

    static bool is_digit(char c) { return c >= '0' && c <= '9'; }

    JsonValue read_number() {
        const size_t begin = i_;
        if (peek() == '-') ++i_;
        if (at_end() || !is_digit(peek())) fail("bad number");
        if (peek() == '0') {
            ++i_;
        } else {
            while (!at_end() && is_digit(peek())) ++i_;
        }
        if (!at_end() && peek() == '.') {
            ++i_;
            if (at_end() || !is_digit(peek())) fail("bad number");
            while (!at_end() && is_digit(peek())) ++i_;
        }
        if (!at_end() && (peek() == 'e' || peek() == 'E')) {
            ++i_;
            if (!at_end() && (peek() == '+' || peek() == '-')) ++i_;
            if (at_end() || !is_digit(peek())) fail("bad number");
            while (!at_end() && is_digit(peek())) ++i_;
        }
        JsonValue v;
        v.type = JsonValue::Type::Number;
        v.s.assign(t_.substr(begin, i_ - begin));
        return v;
    }

    // Four hex digits at i_; advances past them. -1 when they are not there.
    // On failure hex_fail_ is where it is reported: the first digit when fewer than four characters are left, else the first character that is no hex digit.
    int32_t hex4() {
        hex_fail_ = i_;
        if (i_ + 4 > t_.size()) return -1;
        int32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = t_[i_ + static_cast<size_t>(k)];
            int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else {
                hex_fail_ = i_ + static_cast<size_t>(k);
                return -1;
            }
            v = v * 16 + d;
        }
        i_ += 4;
        return v;
    }

    static void put_utf8(std::string& out, uint32_t cp) {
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
    }

    std::string read_string() {
        ++i_;   // opening quote
        std::string out;
        for (;;) {
            if (at_end()) fail("unterminated string");
            const char c = t_[i_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (at_end()) fail("unterminated string");
            const char e = t_[i_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    const int32_t u = hex4();
                    if (u < 0) fail_at("bad \\u escape", hex_fail_);
                    uint32_t cp = static_cast<uint32_t>(u);
                    if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 1 < t_.size() && t_[i_] == '\\' && t_[i_ + 1] == 'u') {
                        const size_t save = i_;
                        i_ += 2;
                        const int32_t lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (static_cast<uint32_t>(lo) - 0xDC00);
                        } else {
                            i_ = save;   // the second escape is read on its own
                        }
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: fail_at("bad escape", i_);
            }
        }
    }
};

}  // namespace

bool JsonReader::parse(std::string_view text, JsonValue& out, std::string& err) {
    try {
        Reader r(text);
        out = r.read_document();
        return true;
    } catch (const ReadFailure& f) {
        err = std::string("json: ") + f.message + " at byte " + std::to_string(f.at);
    } catch (const Reader::TrailingData&) {
        err = "json: trailing data";
    }
    out = JsonValue{};
    return false;
}

}  // namespace bfuzed::grammar
