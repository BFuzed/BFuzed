#include "doc_text.hpp"

#include <cctype>
#include <vector>

#include "serve/utf8.hpp"

namespace bfuzed::doctext {
namespace {
inline unsigned char byte_at(std::string_view s, size_t i) { return static_cast<unsigned char>(s[i]); }

// One (possibly malformed) character read from position i: its value and its length in bytes. The length follows the lead byte; a
// sequence running past the end counts as one byte. The continuation bytes are not checked.
struct Glyph {
    uint32_t cp;
    size_t len;
};

Glyph glyph_at(std::string_view s, size_t i) {
    const unsigned char b = byte_at(s, i);
    size_t len = 1;
    if (b >= 0xF0) len = 4;
    else if (b >= 0xE0) len = 3;
    else if (b >= 0xC0) len = 2;
    if (len == 1 || i + len > s.size()) return {b, 1};
    uint32_t cp = b & (len == 2 ? 0x1Fu : len == 3 ? 0x0Fu : 0x07u);
    for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (byte_at(s, i + k) & 0x3Fu);
    return {cp, len};
}

bool is_ascii_alnum(unsigned char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_alpha(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

}  // namespace

bool is_space(uint32_t c) {
    if (c <= 0x20) return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20);
    if (c < 0x85) return false;
    if (c == 0x85 || c == 0xA0 || c == 0x1680) return true;
    if (c >= 0x2000 && c <= 0x200A) return true;
    return c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

std::string rstrip(std::string_view s) {
    size_t end = s.size();
    while (end > 0) {
        // Find the start of the last character: step back over at most 3 continuation bytes.
        size_t k = end - 1;
        for (int back = 0; k > 0 && back < 3 && (byte_at(s, k) & 0xC0) == 0x80; ++back) --k;
        Glyph g = glyph_at(s, k);
        if (k + g.len != end) {   // the bytes do not form one character that ends here: judge the last byte alone
            k = end - 1;
            g = {byte_at(s, k), 1};
        }
        if (!is_space(g.cp)) break;
        end = k;
    }
    return std::string(s.substr(0, end));
}

std::string strip(std::string_view s) {
    size_t begin = 0;
    while (begin < s.size()) {
        const Glyph g = glyph_at(s, begin);
        if (!is_space(g.cp)) break;
        begin += g.len;
    }
    return rstrip(s.substr(begin));
}

std::string clean(std::string_view s) {
    // 1. line ends become LF, NUL bytes disappear
    std::string unified;
    unified.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '\r') {
            if (i + 1 < s.size() && s[i + 1] == '\n') ++i;
            unified.push_back('\n');
        } else if (c != '\0') {
            unified.push_back(c);
        }
    }
    // 2. every line loses its trailing white space; 3. blank runs shrink to one blank line
    std::string out;
    out.reserve(unified.size());
    size_t pos = 0;
    int run = 0;   // LFs written since the last text
    bool first = true;
    while (pos <= unified.size()) {
        size_t nl = unified.find('\n', pos);
        const size_t stop = nl == std::string::npos ? unified.size() : nl;
        const std::string line = rstrip(std::string_view(unified).substr(pos, stop - pos));
        if (!first) {
            // this line is preceded by an LF
            if (run < 2) out.push_back('\n');
            ++run;
        }
        first = false;
        if (!line.empty()) {
            out += line;
            run = 0;
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    // 4. the ends
    return strip(out);
}

std::string quoted(std::string_view name) {
    std::string out = "\"";
    bool in_control = false;
    for (const char ch : name) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20 || c == 0x7F) {
            if (!in_control) out.push_back(' ');
            in_control = true;
            continue;
        }
        in_control = false;
        out.push_back(c == '"' ? '\'' : ch);
    }
    out.push_back('"');
    return out;
}

std::string repr(std::string_view s) {
    const bool has_single = s.find('\'') != std::string_view::npos;
    const bool has_double = s.find('"') != std::string_view::npos;
    const char q = (has_single && !has_double) ? '"' : '\'';
    std::string out(1, q);
    static const char* kHex = "0123456789abcdef";
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (ch == q || ch == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\r') {
            out += "\\r";
        } else if (ch == '\t') {
            out += "\\t";
        } else if (c < 0x20 || c == 0x7F) {
            out += "\\x";
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 15]);
        } else {
            out.push_back(ch);
        }
    }
    out.push_back(q);
    return out;
}

std::string url_name(std::string_view source) {
    // Is it "scheme://..." (a scheme is at least 2 characters)?
    size_t scheme_len = 0;
    if (!source.empty() && is_ascii_alpha(byte_at(source, 0))) {
        size_t i = 1;
        while (i < source.size() && (is_ascii_alnum(byte_at(source, i)) || source[i] == '+' || source[i] == '.' || source[i] == '-')) ++i;
        if (i >= 2 && source.substr(i, 3) == "://") scheme_len = i;
    }
    std::string text;
    if (scheme_len > 0) {
        std::string scheme(source.substr(0, scheme_len));
        for (char& c : scheme) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        std::string_view rest = source.substr(scheme_len + 3);
        if (const size_t hash = rest.find('#'); hash != std::string_view::npos) rest = rest.substr(0, hash);
        if (const size_t query = rest.find('?'); query != std::string_view::npos) rest = rest.substr(0, query);
        const size_t slash = rest.find('/');
        const std::string_view netloc = slash == std::string_view::npos ? rest : rest.substr(0, slash);
        const std::string_view path = slash == std::string_view::npos ? std::string_view() : rest.substr(slash);
        std::string_view chosen = !path.empty() ? path : (scheme == "file" ? netloc : std::string_view());
        text = bfuzed::sanitize_utf8(percent_decode(chosen));
    } else {
        text.assign(source);
    }
    while (!text.empty() && (text.back() == '/' || text.back() == '\\')) text.pop_back();
    const size_t cut = text.find_last_of("/\\");
    std::string name = cut == std::string::npos ? text : text.substr(cut + 1);
    return name.empty() ? std::string("document") : name;
}

bool valid_utf8(std::string_view s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = byte_at(s, i);
        if (c < 0x80) {
            ++i;
            continue;
        }
        size_t len;
        uint32_t cp;
        uint32_t min;
        if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1Fu; min = 0x80; }
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0Fu; min = 0x800; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07u; min = 0x10000; }
        else return false;
        if (i + len > n) return false;
        for (size_t k = 1; k < len; ++k) {
            const unsigned char cc = byte_at(s, i + k);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += len;
    }
    return true;
}

std::string strip_bom(std::string_view s) {
    if (s.size() >= 3 && byte_at(s, 0) == 0xEF && byte_at(s, 1) == 0xBB && byte_at(s, 2) == 0xBF) s.remove_prefix(3);
    return std::string(s);
}

std::string percent_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() + 0 && hex_value(s[i + 1]) >= 0 && hex_value(s[i + 2]) >= 0) {
            out.push_back(static_cast<char>(hex_value(s[i + 1]) * 16 + hex_value(s[i + 2])));
            i += 2;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

size_t count_codepoints(std::string_view s) {
    size_t n = 0;
    for (const char c : s)
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) ++n;
    return n;
}

std::string_view trim_ascii(std::string_view s) {
    auto sp = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; };
    while (!s.empty() && sp(s.front())) s.remove_prefix(1);
    while (!s.empty() && sp(s.back())) s.remove_suffix(1);
    return s;
}

void append_utf8(std::string& out, uint32_t cp) {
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

}  // namespace bfuzed::doctext
