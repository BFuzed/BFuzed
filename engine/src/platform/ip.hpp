#pragma once
// IP addresses: how they are written, and what kind of network one belongs to.
#include <array>
#include <compare>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace bfuzed {
struct Ip {
    bool six = false;
    std::array<uint8_t, 16> bytes{};                          // IPv4: the first four
    auto operator<=>(const Ip&) const = default;
};

// "192.168.1.20", "fe80::1%12" (the scope is dropped), "::ffff:192.168.1.20" (an IPv4 address in an IPv6 socket, and that is what comes back). Other spellings such as 127.1 are no addresses.
std::optional<Ip> read_ip(std::string_view text);
std::string to_text(const Ip& ip);

bool is_loopback(const Ip& ip);                               // 127.0.0.0/8, ::1
bool is_link_local(const Ip& ip);                             // 169.254.0.0/16, fe80::/10
// Of a network at home or at work, of a VPN such as Tailscale, or of this link: nobody on the internet has such an address.
bool is_private(const Ip& ip);
bool in_net(const Ip& ip, const Ip& net, int bits);

}  // namespace bfuzed
