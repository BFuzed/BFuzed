#pragma once
// The networks this computer is in: under which addresses and names others reach it, the likely one first; and who has an address.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "platform/ip.hpp"

namespace bfuzed {
enum class NetKind { Ethernet, WiFi, Hotspot, Mobile, Other, Vpn, Virtual };                    // Virtual: a network inside this computer (WSL, Docker, Hyper-V, VirtualBox ...)

struct NetAddress {
    Ip ip;
    int bits = 0;                                             // of its network: 24
    NetKind kind = NetKind::Other;
    std::string name;                                         // for the user: "Ethernet", "Wi-Fi", "Tailscale", "WSL"; two of the same kind: "Ethernet (Ethernet 2)"
    std::string adapter;                                      // as the system calls it: "{4D36E972-...}", "enp3s0"
    bool likely = false;                                      // other devices at home or at work reach it there
};
// IPv4 and IPv6, those first that other devices are likely to use. This computer's own loopback is not among them. A millisecond or two.
std::vector<NetAddress> net_addresses();

// The kind and the name of an adapter by what the system says of it; `kind` as far as the system knows it.
struct NetName { NetKind kind; std::string name; };
NetName name_adapter(NetKind kind, const std::string& called, const std::string& description, bool has_gateway);

std::string computer_name();                                  // as its owner has written it: "STUDY-PC"
// All names by which it may be asked for, in lower case: "study-pc", "study-pc.local", and with the endings of its networks "study-pc.fritz.box".
std::vector<std::string> computer_names();

// The name by which other devices find this computer, tried: the one that the network's own name server knows, else the one it answers to itself ("study-pc.local"). Empty: none works. Takes up to two seconds.
std::string reachable_name(const std::vector<NetAddress>& addresses);

// The name of another device: "LAPTOP"; empty: nobody knows it. Takes up to some seconds.
std::string device_name(const Ip& ip);

// Calls `changed` when an address comes or goes, on a thread of the system, until it is destroyed. Nothing runs meanwhile.
class NetworkWatch {
public:
    explicit NetworkWatch(std::function<void()> changed);
    ~NetworkWatch();
    NetworkWatch(const NetworkWatch&) = delete;
    NetworkWatch& operator=(const NetworkWatch&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed
