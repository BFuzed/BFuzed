#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#endif
#include "platform/net.hpp"

#include "platform/ip.hpp"

#include <algorithm>
#include <cstring>

namespace bfuzed {
namespace {
// Four decimal numbers without leading zeros: every other spelling is read differently by different programs.
bool read_four(std::string_view s, uint8_t* out) {
    size_t i = 0;
    for (int part = 0; part < 4; ++part) {
        const size_t start = i;
        unsigned v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9' && i - start < 3) v = v * 10 + static_cast<unsigned>(s[i++] - '0');
        if (i == start || (i - start > 1 && s[start] == '0') || v > 255) return false;
        out[part] = static_cast<uint8_t>(v);
        if (part < 3 && (i >= s.size() || s[i++] != '.')) return false;
    }
    return i == s.size();
}

bool begins(const Ip& ip, std::initializer_list<uint8_t> bytes, int bits) {
    Ip net;
    net.six = ip.six;
    std::copy(bytes.begin(), bytes.end(), net.bytes.begin());
    return in_net(ip, net, bits);
}

}  // namespace

std::optional<Ip> read_ip(std::string_view s) {
    Ip ip;
    if (read_four(s, ip.bytes.data())) return ip;
    if (s.size() > 2 && s.front() == '[' && s.back() == ']') s = s.substr(1, s.size() - 2);
    if (const size_t scope = s.find('%'); scope != std::string_view::npos) {
        if (scope == 0 || scope + 1 == s.size()) return std::nullopt;
        s = s.substr(0, scope);
    }
    if (s.find(':') == std::string_view::npos || inet_pton(AF_INET6, std::string(s).c_str(), ip.bytes.data()) != 1) return std::nullopt;
    static constexpr uint8_t kMapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};
    if (std::memcmp(ip.bytes.data(), kMapped, 12) == 0) {
        Ip four;
        std::copy(ip.bytes.begin() + 12, ip.bytes.end(), four.bytes.begin());
        return four;
    }
    ip.six = true;
    return ip;
}

std::string to_text(const Ip& ip) {
    char b[INET6_ADDRSTRLEN] = {};
    return inet_ntop(ip.six ? AF_INET6 : AF_INET, ip.bytes.data(), b, sizeof(b)) ? b : "";
}

bool in_net(const Ip& ip, const Ip& net, int bits) {
    if (ip.six != net.six || bits < 0 || bits > (ip.six ? 128 : 32)) return false;
    const size_t whole = static_cast<size_t>(bits / 8);
    if (!std::equal(ip.bytes.begin(), ip.bytes.begin() + static_cast<std::ptrdiff_t>(whole), net.bytes.begin())) return false;
    const int rest = bits % 8;
    return rest == 0 || (ip.bytes[whole] >> (8 - rest)) == (net.bytes[whole] >> (8 - rest));
}

bool is_loopback(const Ip& ip) { return ip.six ? begins(ip, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, 128) : ip.bytes[0] == 127; }
bool is_link_local(const Ip& ip) { return ip.six ? begins(ip, {0xFE, 0x80}, 10) : begins(ip, {169, 254}, 16); }

bool is_private(const Ip& ip) {
    if (is_loopback(ip) || is_link_local(ip)) return true;
    if (ip.six) return begins(ip, {0xFC}, 7);
    return ip.bytes[0] == 10 || begins(ip, {172, 16}, 12) || begins(ip, {192, 168}, 16) || begins(ip, {100, 64}, 10);
}

}  // namespace bfuzed
