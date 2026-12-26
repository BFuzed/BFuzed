#pragma once
// Base64 (RFC 4648, standard alphabet, padded).
#include <cstdint>
#include <string>

namespace bfuzed {
inline std::string base64_encode(const uint8_t* data, size_t n) {
    static const char* kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (i + 1 < n ? static_cast<uint32_t>(data[i + 1]) << 8 : 0u) | (i + 2 < n ? data[i + 2] : 0u);
        out += kAlphabet[(v >> 18) & 63];
        out += kAlphabet[(v >> 12) & 63];
        out += i + 1 < n ? kAlphabet[(v >> 6) & 63] : '=';
        out += i + 2 < n ? kAlphabet[v & 63] : '=';
    }
    return out;
}

// False when `in` is not valid padded base64.
inline bool base64_decode(const std::string& in, std::string& out) {
    out.clear();
    if (in.size() % 4 != 0) return false;
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    for (size_t i = 0; i < in.size(); i += 4) {
        int a = val(in[i]), b = val(in[i + 1]);
        const bool pad2 = in[i + 2] == '=', pad3 = in[i + 3] == '=';
        if (a < 0 || b < 0 || (pad2 && !pad3) || ((pad2 || pad3) && i + 4 != in.size())) return false;
        const int c = pad2 ? 0 : val(in[i + 2]), d = pad3 ? 0 : val(in[i + 3]);
        if (c < 0 || d < 0) return false;
        const uint32_t v = (static_cast<uint32_t>(a) << 18) | (static_cast<uint32_t>(b) << 12) | (static_cast<uint32_t>(c) << 6) | static_cast<uint32_t>(d);
        out += static_cast<char>((v >> 16) & 255);
        if (!pad2) out += static_cast<char>((v >> 8) & 255);
        if (!pad3) out += static_cast<char>(v & 255);
    }
    return true;
}

}  // namespace bfuzed
