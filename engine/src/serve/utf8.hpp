#pragma once
// UTF-8 helpers shared by the response assembler and the JSON writers.
#include <cstddef>
#include <string>

namespace bfuzed {
// Length of the longest prefix of `s` that does not end inside a multi-byte sequence (an incomplete tail of at most 3 bytes is excluded).
inline size_t utf8_complete_prefix(const std::string& s) {
    size_t k = s.size(), back = 0;
    while (k > 0 && back < 3 && (static_cast<unsigned char>(s[k - 1]) & 0xC0) == 0x80) { --k; ++back; }
    if (k == 0) return s.size();
    const unsigned char lead = static_cast<unsigned char>(s[k - 1]);
    const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (need > 1 && s.size() - (k - 1) < need) return k - 1;
    return s.size();
}

// Copy of `s` with every invalid UTF-8 byte sequence replaced by U+FFFD, so the result is always valid UTF-8.
inline std::string sanitize_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 0;
        if (c < 0x80) len = 1;
        else if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c >= 0xE0 && c <= 0xEF) len = 3;
        else if (c >= 0xF0 && c <= 0xF4) len = 4;
        bool ok = len > 0 && i + len <= n;
        if (ok) {
            for (size_t k = 1; k < len; ++k)
                if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) { ok = false; break; }
        }
        if (ok && len == 3) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) ok = false;   // overlong / surrogate
        }
        if (ok && len == 4) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 >= 0x90)) ok = false;   // overlong / above U+10FFFF
        }
        if (ok) { out.append(s, i, len); i += len; }
        else { out += "\xEF\xBF\xBD"; ++i; }
    }
    return out;
}

}  // namespace bfuzed
