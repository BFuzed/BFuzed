#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#endif
#include "platform/net.hpp"

#include "platform/network.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <tuple>

#ifdef _WIN32
#include <iphlpapi.h>
#include <windns.h>
#pragma comment(lib, "dnsapi.lib")
#pragma comment(lib, "iphlpapi.lib")
#pragma comment(lib, "ws2_32.lib")
#else
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ifaddrs.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>
#include <net/if.h>
#include <netdb.h>
#include <sstream>
#include <sys/eventfd.h>
#include <thread>
#endif

namespace bfuzed {
namespace {
std::string lower(std::string s) {
    for (char& c : s) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return s;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

std::optional<Ip> ip_of(const sockaddr* a) {
    if (!a) return std::nullopt;
    char text[INET6_ADDRSTRLEN] = {};
    if (a->sa_family == AF_INET) inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in*>(a)->sin_addr, text, sizeof(text));
    else if (a->sa_family == AF_INET6) inet_ntop(AF_INET6, &reinterpret_cast<const sockaddr_in6*>(a)->sin6_addr, text, sizeof(text));
    return read_ip(text);
}

struct Found {                                                // an address with what decides its place in the list
    NetAddress a;
    std::string called;                                       // the adapter's name as the user sees it in the system
    bool gateway = false;
    uint32_t metric = 0;
};

std::vector<NetAddress> in_order(std::vector<Found> all) {
    const auto physical = [](const Found& f) { return f.a.kind == NetKind::Ethernet || f.a.kind == NetKind::WiFi || f.a.kind == NetKind::Hotspot; };
    const auto usual = [](const Found& f) { return !f.a.ip.six && !is_link_local(f.a.ip); };
    bool any = false;
    for (Found& f : all) any |= f.a.likely = physical(f) && usual(f) && (f.gateway || f.a.kind == NetKind::Hotspot);
    if (!any)                                                 // a network of its own, without a way out
        for (Found& f : all) f.a.likely = physical(f) && usual(f);
    std::stable_sort(all.begin(), all.end(), [&](const Found& x, const Found& y) {
        const auto rank = [&](const Found& f) { return std::tuple(!f.a.likely, !usual(f), static_cast<int>(f.a.kind) >= static_cast<int>(NetKind::Vpn), f.a.kind == NetKind::Hotspot, f.metric, static_cast<int>(f.a.kind)); };
        return rank(x) < rank(y);
    });
    std::map<std::string, std::string> first;                 // the adapter that has a name
    for (const Found& f : all) first.emplace(f.a.name, f.a.adapter);
    std::map<std::string, bool> twice;
    for (const Found& f : all) twice[f.a.name] |= first[f.a.name] != f.a.adapter;
    std::vector<NetAddress> r;
    for (Found& f : all) {
        if (twice[f.a.name] && !f.called.empty() && lower(f.called) != lower(f.a.name)) f.a.name += " (" + f.called + ")";
        r.push_back(std::move(f.a));
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// The computer's name, asked for as others would
// ---------------------------------------------------------------------------------------------------------------------

std::string as_labels(const std::string& name) {              // as a question has it: 8 study-pc 5 local 0
    std::string s;
    for (size_t from = 0; from < name.size();) {
        const size_t dot = std::min(name.find('.', from), name.size());
        s += static_cast<char>(dot - from);
        s += name.substr(from, dot - from);
        from = dot + 1;
    }
    return s + '\0';
}

// Whether an answer holds one of our addresses: four bytes behind "type A, class IN, so many seconds, length 4".
bool names_one(const char* b, int n, const std::vector<NetAddress>& addresses) {
    for (int i = 12; i + 14 <= n; ++i) {
        if (b[i] != 0 || b[i + 1] != 1 || (b[i + 2] & 0x7F) != 0 || b[i + 3] != 1 || b[i + 8] != 0 || b[i + 9] != 4) continue;
        for (const NetAddress& a : addresses)
            if (a.likely && !a.ip.six && std::memcmp(b + i + 10, a.ip.bytes.data(), 4) == 0) return true;
    }
    return false;
}

// Multicast DNS (RFC 6762): whoever has the name answers to all; a question from another port than 5353 is answered to the one who has asked. Our own answer means that the others get it, too.
bool answers_to(const std::string& name, const std::vector<NetAddress>& addresses, const NetAddress& at) {
    const SOCKET s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) return false;
    in_addr from{};                                           // (not bound to it: a program that waits for datagrams at an address of the network makes the firewall of Windows ask the user)
    std::memcpy(&from, at.ip.bytes.data(), 4);
    setsockopt(s, IPPROTO_IP, IP_MULTICAST_IF, reinterpret_cast<const char*>(&from), sizeof(from));
    const int one = 1;                                        // back to ourselves, and no further than this network
    setsockopt(s, IPPROTO_IP, IP_MULTICAST_LOOP, reinterpret_cast<const char*>(&one), sizeof(one));
    setsockopt(s, IPPROTO_IP, IP_MULTICAST_TTL, reinterpret_cast<const char*>(&one), sizeof(one));
    set_recv_timeout_ms(s, 350);
    const std::string question = std::string("\0\0\0\0\0\1\0\0\0\0\0\0", 12) + as_labels(name) + std::string("\0\1\0\1", 4);        // its IPv4 address
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(5353);
    inet_pton(AF_INET, "224.0.0.251", &to.sin_addr);
    bool yes = false;
    for (int tries = 0; tries < 2 && !yes; ++tries) {
        if (::sendto(s, question.data(), static_cast<int>(question.size()), 0, reinterpret_cast<const sockaddr*>(&to), sizeof(to)) <= 0) break;
        char b[1500];
        for (int n = 0, answers = 0; !yes && answers < 20 && (n = static_cast<int>(::recv(s, b, sizeof(b), 0))) > 0; ++answers) yes = names_one(b, n, addresses);
    }
    closesocket(s);
    return yes;
}

}  // namespace

NetName name_adapter(NetKind kind, const std::string& called, const std::string& description, bool has_gateway) {
    const std::string d = lower(description), n = lower(called), both = n + " " + d;
    static constexpr struct { const char *part, *name; } kVpn[] = {
        {"tailscale", "Tailscale"}, {"zerotier", "ZeroTier"}, {"hamachi", "Hamachi"}, {"radmin vpn", "Radmin VPN"}, {"nordlynx", "NordVPN"}, {"nordvpn", "NordVPN"}, {"netbird", "NetBird"}, {"cloudflare warp", "Cloudflare WARP"},
        {"mullvad", "Mullvad VPN"}, {"protonvpn", "Proton VPN"}, {"proton vpn", "Proton VPN"}, {"wireguard", "WireGuard"}, {"openvpn", "OpenVPN"}, {"tap-windows", "OpenVPN"}, {"wintun", "VPN"}, {"tap-", "VPN"}, {"vpn", "VPN"},
        {"anyconnect", "VPN"}, {"fortinet", "VPN"}, {"pangp", "VPN"}, {"check point", "VPN"}, {"juniper", "VPN"}, {"wan miniport", "VPN"}};
    for (const auto& v : kVpn)
        if (has(both, v.part)) return {NetKind::Vpn, v.name};
    if (has(n, "wsl")) return {NetKind::Virtual, "WSL"};
    if (has(both, "docker") || has(n, "vethernet (nat)")) return {NetKind::Virtual, "Docker"};
    if (has(both, "podman")) return {NetKind::Virtual, "Podman"};
    if (has(both, "vmware")) return {NetKind::Virtual, "VMware"};
    if (has(both, "virtualbox")) return {NetKind::Virtual, "VirtualBox"};
    if (has(d, "hyper-v virtual")) return has_gateway ? NetName{NetKind::Ethernet, "Ethernet"} : NetName{NetKind::Virtual, "Hyper-V"};                        // a switch to the outside has taken over the real adapter's address
    if (has(both, "loopback")) return {NetKind::Virtual, "Virtual network"};
    if (has(d, "wi-fi direct virtual") || has(d, "hosted network")) return {NetKind::Hotspot, "Mobile hotspot"};
    if (has(both, "bluetooth")) return {NetKind::Other, "Bluetooth"};
    if (has(d, "thunderbolt") || has(d, "usb4")) return {NetKind::Other, "Thunderbolt"};
    switch (kind) {
        case NetKind::Ethernet: return {kind, "Ethernet"};
        case NetKind::WiFi: return {kind, "Wi-Fi"};
        case NetKind::Hotspot: return {kind, "Mobile hotspot"};
        case NetKind::Mobile: return {kind, "Mobile network"};
        case NetKind::Vpn: return {kind, "VPN"};
        case NetKind::Virtual: return {kind, "Virtual network"};
        case NetKind::Other: break;
    }
    return {NetKind::Other, called.empty() ? "Network" : called};
}

#ifdef _WIN32

namespace {
std::string narrow(const wchar_t* w) {
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(std::max(n, 1)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.resize(std::strlen(s.c_str()));
    return s;
}
std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(std::max(n, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

template <class F>
void each_adapter(const F& f) {
    ULONG size = 32 * 1024;
    std::vector<char> buffer;
    for (int tries = 0; tries < 5; ++tries) {
        buffer.resize(size);
        auto* a = reinterpret_cast<IP_ADAPTER_ADDRESSES*>(buffer.data());
        const ULONG r = GetAdaptersAddresses(AF_UNSPEC, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER | GAA_FLAG_INCLUDE_GATEWAYS, nullptr, a, &size);
        if (r == ERROR_BUFFER_OVERFLOW) continue;
        for (; r == NO_ERROR && a; a = a->Next)
            if (a->OperStatus == IfOperStatusUp && a->IfType != IF_TYPE_SOFTWARE_LOOPBACK) f(*a);
        return;
    }
}

std::string name_part(COMPUTER_NAME_FORMAT which) {
    wchar_t w[512];
    DWORD n = 512;
    return GetComputerNameExW(which, w, &n) ? narrow(w) : std::string();
}

}  // namespace

std::vector<NetAddress> net_addresses() {
    std::vector<Found> all;
    each_adapter([&](const IP_ADAPTER_ADDRESSES& a) {
        NetKind kind = NetKind::Other;
        switch (a.IfType) {
            case IF_TYPE_ETHERNET_CSMACD: kind = NetKind::Ethernet; break;
            case IF_TYPE_IEEE80211: kind = NetKind::WiFi; break;
            case IF_TYPE_WWANPP: case IF_TYPE_WWANPP2: kind = NetKind::Mobile; break;
            case IF_TYPE_PPP: case IF_TYPE_PROP_VIRTUAL: case IF_TYPE_TUNNEL: kind = NetKind::Vpn; break;
            default: break;
        }
        Found f;
        f.called = narrow(a.FriendlyName);
        f.gateway = a.FirstGatewayAddress != nullptr;
        f.metric = a.Ipv4Metric;
        const NetName named = name_adapter(kind, f.called, narrow(a.Description), f.gateway);
        f.a.kind = named.kind, f.a.name = named.name, f.a.adapter = a.AdapterName ? a.AdapterName : "";
        for (const IP_ADAPTER_UNICAST_ADDRESS* u = a.FirstUnicastAddress; u; u = u->Next)
            if (const std::optional<Ip> ip = ip_of(u->Address.lpSockaddr)) {
                f.a.ip = *ip, f.a.bits = u->OnLinkPrefixLength;
                all.push_back(f);
            }
    });
    return in_order(std::move(all));
}

std::string computer_name() { return name_part(ComputerNameDnsHostname); }

std::vector<std::string> computer_names() {
    std::vector<std::string> r;
    const auto add = [&r](std::string s) {
        s = lower(std::move(s));
        if (!s.empty() && s.front() != '.' && s.back() != '.' && std::find(r.begin(), r.end(), s) == r.end()) r.push_back(std::move(s));
    };
    const std::string name = computer_name();
    if (name.empty()) return r;
    add(name), add(name + ".local"), add(name_part(ComputerNameDnsFullyQualified)), add(name_part(ComputerNameNetBIOS));
    each_adapter([&](const IP_ADAPTER_ADDRESSES& a) { add(name + "." + narrow(a.DnsSuffix)); });
    return r;
}

std::string reachable_name(const std::vector<NetAddress>& addresses) {
    const std::string name = lower(computer_name());
    if (name.empty()) return {};
    std::vector<std::string> endings;
    each_adapter([&](const IP_ADAPTER_ADDRESSES& a) {
        const std::string end = narrow(a.DnsSuffix), id = a.AdapterName ? a.AdapterName : "";
        const bool likely = std::any_of(addresses.begin(), addresses.end(), [&](const NetAddress& x) { return x.likely && x.adapter == id; });
        if (likely && !end.empty() && std::find(endings.begin(), endings.end(), end) == endings.end()) endings.push_back(lower(end));
    });
    for (const std::string& end : endings) {
        DNS_RECORD* list = nullptr;
        const std::string full = name + "." + end;
        // what the name server says, not what this computer knows of itself
        constexpr DWORD kAsOthers = DNS_QUERY_BYPASS_CACHE | DNS_QUERY_NO_HOSTS_FILE | DNS_QUERY_NO_LOCAL_NAME | DNS_QUERY_NO_NETBT | DNS_QUERY_NO_MULTICAST | DNS_QUERY_TREAT_AS_FQDN;
        bool ours = false;
        if (DnsQuery_W(wide(full).c_str(), DNS_TYPE_A, kAsOthers, nullptr, &list, nullptr) == 0)
            for (const DNS_RECORD* r = list; r; r = r->pNext)
                for (const NetAddress& a : addresses) ours |= r->wType == DNS_TYPE_A && a.likely && !a.ip.six && std::memcmp(&r->Data.A.IpAddress, a.ip.bytes.data(), 4) == 0;
        if (list) DnsRecordListFree(list, DnsFreeRecordList);
        if (ours) return full;
    }
    for (const NetAddress& a : addresses)
        if (a.likely) return answers_to(name + ".local", addresses, a) ? name + ".local" : std::string();
    return {};
}

struct NetworkWatch::Impl {
    std::function<void()> changed;
    HANDLE handle = nullptr;
};

NetworkWatch::NetworkWatch(std::function<void()> changed) : p_(std::make_unique<Impl>()) {
    p_->changed = std::move(changed);
    NotifyUnicastIpAddressChange(AF_UNSPEC, [](PVOID me, PMIB_UNICASTIPADDRESS_ROW, MIB_NOTIFICATION_TYPE) { static_cast<Impl*>(me)->changed(); }, p_.get(), FALSE, &p_->handle);
}
NetworkWatch::~NetworkWatch() {
    if (p_->handle) CancelMibChangeNotify2(p_->handle);       // waits for one that is under way
}

#else

namespace {
namespace fs = std::filesystem;

std::string first_line(const fs::path& file) {
    std::ifstream f(file);
    std::string s;
    std::getline(f, s);
    return s;
}

// Interfaces by which something leads out, with the price of that way.
std::map<std::string, uint32_t> ways_out() {
    std::map<std::string, uint32_t> r;
    std::ifstream f("/proc/net/route");
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::string name, to, gateway, flags, count, use, metric;
        if (!(in >> name >> to >> gateway >> flags >> count >> use >> metric) || to != "00000000" || gateway == "00000000") continue;
        const uint32_t m = static_cast<uint32_t>(std::strtoul(metric.c_str(), nullptr, 10));
        if (const auto [at, fresh] = r.emplace(name, m); !fresh) at->second = std::min(at->second, m);
    }
    return r;
}

bool is_wsl() { return has(lower(first_line("/proc/version")), "microsoft"); }

NetKind kind_of(const std::string& name) {
    const fs::path at = fs::path("/sys/class/net") / name;
    std::error_code ec;
    const auto begins = [&](const char* s) { return name.rfind(s, 0) == 0; };
    if (fs::exists(at / "wireless", ec) || fs::exists(at / "phy80211", ec)) return NetKind::WiFi;
    if (begins("wwan") || begins("ppp")) return NetKind::Mobile;
    if (begins("tun") || begins("tap") || begins("wg") || begins("zt") || begins("utun") || begins("ipsec")) return NetKind::Vpn;
    if (begins("docker") || begins("br-") || begins("veth") || begins("virbr") || begins("lxc") || begins("lxd") || begins("incus") || begins("cni") || begins("flannel") || begins("cali") || begins("vmnet") || begins("vboxnet") || begins("podman"))
        return NetKind::Virtual;
    return NetKind::Ethernet;
}

// What stands behind "search" and "domain": the endings of the networks.
std::vector<std::string> endings() {
    std::vector<std::string> r;
    for (const char* file : {"/etc/resolv.conf", "/run/systemd/resolve/resolv.conf"}) {
        std::ifstream f(file);
        for (std::string line; std::getline(f, line);) {
            std::istringstream in(line);
            std::string word;
            if (!(in >> word) || (word != "search" && word != "domain")) continue;
            while (in >> word)
                if (word != "." && std::find(r.begin(), r.end(), lower(word)) == r.end()) r.push_back(lower(word));
        }
    }
    return r;
}

// Asks the name servers of the network themselves: the system's own way would find this computer in its list of hosts.
bool server_knows(const std::string& full, const std::vector<NetAddress>& addresses) {
    std::vector<std::string> servers;
    for (const char* file : {"/run/systemd/resolve/resolv.conf", "/etc/resolv.conf"}) {
        std::ifstream f(file);
        for (std::string line; std::getline(f, line);) {
            std::istringstream in(line);
            std::string word, server;
            if ((in >> word >> server) && word == "nameserver" && server.rfind("127.", 0) != 0 && std::find(servers.begin(), servers.end(), server) == servers.end()) servers.push_back(server);
        }
    }
    for (size_t i = 0; i < servers.size() && i < 2; ++i) {
        const std::optional<Ip> ip = read_ip(servers[i]);
        if (!ip || ip->six) continue;
        const SOCKET s = ::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        if (s == INVALID_SOCKET) return false;
        sockaddr_in to{};
        to.sin_family = AF_INET;
        to.sin_port = htons(53);
        std::memcpy(&to.sin_addr, ip->bytes.data(), 4);
        const std::string q = std::string("\x42\x46\1\0\0\1\0\0\0\0\0\0", 12) + as_labels(full) + std::string("\0\1\0\1", 4);
        set_recv_timeout_ms(s, 700);
        char b[1500];
        const bool sent = ::connect(s, reinterpret_cast<const sockaddr*>(&to), sizeof(to)) == 0 && ::send(s, q.data(), q.size(), 0) > 0;
        const bool yes = sent && names_one(b, static_cast<int>(::recv(s, b, sizeof(b), 0)), addresses);
        closesocket(s);
        if (yes) return true;
    }
    return false;
}

}  // namespace

std::vector<NetAddress> net_addresses() {
    std::vector<Found> all;
    ifaddrs* list = nullptr;
    if (getifaddrs(&list) != 0) return {};
    const std::map<std::string, uint32_t> out = ways_out();
    const bool wsl = is_wsl() && if_nametoindex("loopback0") == 0;                                            // (which is there only in the mirrored mode: then its networks are those of Windows)
    for (const ifaddrs* i = list; i; i = i->ifa_next) {
        const std::optional<Ip> ip = ip_of(i->ifa_addr);
        if (!ip || (i->ifa_flags & IFF_LOOPBACK) || !(i->ifa_flags & IFF_UP)) continue;
        const std::string name = i->ifa_name;
        const auto way = out.find(name);
        Found f;
        f.called = name;
        f.gateway = way != out.end();
        f.metric = f.gateway ? way->second : 0;
        NetName named = name_adapter(kind_of(name), name, "", f.gateway);
        if (named.kind == NetKind::Virtual && named.name == "Virtual network" && f.gateway) named = {NetKind::Ethernet, "Ethernet"};                       // a bridge that holds the computer's own address
        if (named.kind == NetKind::Virtual && name.rfind("br-", 0) == 0) named.name = "Docker";
        if (wsl && named.kind == NetKind::Ethernet) named = {NetKind::Virtual, "WSL"};
        f.a.kind = named.kind, f.a.name = named.name, f.a.adapter = name, f.a.ip = *ip;
        if (const auto mask = i->ifa_netmask) {
            const auto* bytes = i->ifa_addr->sa_family == AF_INET ? reinterpret_cast<const uint8_t*>(&reinterpret_cast<const sockaddr_in*>(mask)->sin_addr) : reinterpret_cast<const uint8_t*>(&reinterpret_cast<const sockaddr_in6*>(mask)->sin6_addr);
            for (int k = 0; k < (ip->six ? 16 : 4); ++k) f.a.bits += __builtin_popcount(bytes[k]);
        }
        all.push_back(std::move(f));
    }
    freeifaddrs(list);
    return in_order(std::move(all));
}

std::string computer_name() {
    char name[256] = {};
    if (gethostname(name, sizeof(name) - 1) != 0) return {};
    const std::string full = name;
    return full.substr(0, full.find('.'));
}

std::vector<std::string> computer_names() {
    std::vector<std::string> r;
    const auto add = [&r](std::string s) {
        s = lower(std::move(s));
        if (!s.empty() && std::find(r.begin(), r.end(), s) == r.end()) r.push_back(std::move(s));
    };
    const std::string name = computer_name();
    if (name.empty()) return r;
    char full[256] = {};
    gethostname(full, sizeof(full) - 1);
    add(name), add(name + ".local"), add(full);
    for (const std::string& end : endings()) add(name + "." + end);
    std::ifstream hosts("/etc/hosts");                        // the computer's other names stand in its own line there
    for (std::string line; std::getline(hosts, line);) {
        std::istringstream in(line.substr(0, line.find('#')));
        std::vector<std::string> words;
        for (std::string w; in >> w;) words.push_back(lower(w));
        if (words.size() > 1 && std::find(words.begin() + 1, words.end(), lower(name)) != words.end())
            for (size_t i = 1; i < words.size(); ++i) add(words[i]);
    }
    return r;
}

std::string reachable_name(const std::vector<NetAddress>& addresses) {
    const std::string name = lower(computer_name());
    if (name.empty()) return {};
    for (const std::string& end : endings())
        if (server_knows(name + "." + end, addresses)) return name + "." + end;
    for (const NetAddress& a : addresses)
        if (a.likely) return answers_to(name + ".local", addresses, a) ? name + ".local" : std::string();
    return {};
}

struct NetworkWatch::Impl {
    std::function<void()> changed;
    int news = -1, end = -1;
    std::thread thread;
    void run() {
        pollfd p[2] = {{news, POLLIN, 0}, {end, POLLIN, 0}};
        for (;;) {
            if (::poll(p, 2, -1) < 0 && errno != EINTR) return;
            if (p[1].revents) return;
            if (!p[0].revents) continue;
            char b[8192];
            while (::recv(news, b, sizeof(b), MSG_DONTWAIT) > 0) {}
            changed();
        }
    }
};

NetworkWatch::NetworkWatch(std::function<void()> changed) : p_(std::make_unique<Impl>()) {
    p_->changed = std::move(changed);
    p_->news = ::socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
    p_->end = ::eventfd(0, EFD_CLOEXEC);
    sockaddr_nl at{};
    at.nl_family = AF_NETLINK;
    at.nl_groups = RTMGRP_IPV4_IFADDR | RTMGRP_IPV6_IFADDR;
    if (p_->news >= 0 && ::bind(p_->news, reinterpret_cast<const sockaddr*>(&at), sizeof(at)) == 0) p_->thread = std::thread([this] { p_->run(); });
}
NetworkWatch::~NetworkWatch() {
    const uint64_t one = 1;
    if (p_->thread.joinable()) {
        while (::write(p_->end, &one, sizeof(one)) < 0 && errno == EINTR) {}
        p_->thread.join();
    }
    if (p_->news >= 0) ::close(p_->news);
    if (p_->end >= 0) ::close(p_->end);
}

#endif

std::string device_name(const Ip& ip) {
    sockaddr_storage to{};
    socklen_t size = 0;
    if (ip.six) {
        auto& a = reinterpret_cast<sockaddr_in6&>(to);
        a.sin6_family = AF_INET6;
        std::memcpy(&a.sin6_addr, ip.bytes.data(), 16);
        size = sizeof(sockaddr_in6);
    } else {
        auto& a = reinterpret_cast<sockaddr_in&>(to);
        a.sin_family = AF_INET;
        std::memcpy(&a.sin_addr, ip.bytes.data(), 4);
        size = sizeof(sockaddr_in);
    }
    char name[1025] = {};
    if (getnameinfo(reinterpret_cast<const sockaddr*>(&to), size, name, sizeof(name), nullptr, 0, NI_NAMEREQD) != 0) return {};
    std::string s = name;
    s = s.substr(0, s.find('.'));
    // some routers call a device they do not know by its address: "192-168-1-33", "dhcp-33"
    return s.empty() || s.find_first_not_of("0123456789-_") == std::string::npos ? std::string() : s;
}

}  // namespace bfuzed
