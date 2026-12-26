#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#endif
#include "platform/net.hpp"

#include "platform/port.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <utility>

#include "product.hpp"

#ifdef _WIN32
#include <iphlpapi.h>
#include <tlhelp32.h>
#pragma comment(lib, "iphlpapi.lib")
#pragma comment(lib, "ws2_32.lib")
#else
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/file.h>
#include <sys/stat.h>
#endif

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
// ---------------------------------------------------------------------------------------------------------------- addresses

struct Ip {
    bool six = false;
    std::array<uint8_t, 16> bytes{};                          // IPv4: the first four
    bool any() const { return std::all_of(bytes.begin(), bytes.end(), [](uint8_t b) { return b == 0; }); }
    bool operator==(const Ip&) const = default;
};

const Ip kHere4{false, {127, 0, 0, 1}}, kHere6{true, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}}, kAll4{false, {}}, kAll6{true, {}};

// Where a server for this host listens; empty: that is no address.
std::vector<Ip> places_of(std::string host) {
    if (host.empty() || host == "localhost" || host == "127.0.0.1" || host == "::1") return {kHere4, kHere6};
    if (host == "0.0.0.0" || host == "::") return {kAll4, kAll6};
    if (host.size() > 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
    Ip ip;
    if (inet_pton(AF_INET, host.c_str(), ip.bytes.data()) != 1) {
        ip.six = true;
        if (inet_pton(AF_INET6, host.c_str(), ip.bytes.data()) != 1) return {};
    }
    std::vector<Ip> all = {ip};
    for (const Ip& here : {kHere4, kHere6})
        if (ip != here) all.push_back(here);
    return all;
}

// Whether a program that listens at one address is in the way of one that wants the other. The same family is not asked for when a program has all addresses: an IPv6 socket for all of them takes IPv4 as well.
bool meet(const Ip& theirs, const Ip& ours) { return theirs == ours || theirs.any() || (ours.any() && ours.six == theirs.six); }

// ---------------------------------------------------------------------------------------------------------------- sockets

enum class No { None, InUse, Refused, NotHere, NoFamily, Other };

No kind_of(int error) {
#ifdef _WIN32
    switch (error) {
        case 0: return No::None;
        case WSAEADDRINUSE: return No::InUse;
        case WSAEACCES: return No::Refused;
        case WSAEADDRNOTAVAIL: return No::NotHere;
        case WSAEAFNOSUPPORT:
        case WSAEPROTONOSUPPORT: return No::NoFamily;
        default: return No::Other;
    }
#else
    switch (error) {
        case 0: return No::None;
        case EADDRINUSE: return No::InUse;
        case EACCES:
        case EPERM: return No::Refused;
        case EADDRNOTAVAIL: return No::NotHere;
        case EAFNOSUPPORT: return No::NoFamily;
        default: return No::Other;
    }
#endif
}

void prepare_sockets() {
#ifdef _WIN32
    static const int once = [] { WSADATA w{}; return WSAStartup(MAKEWORD(2, 2), &w); }();
    (void)once;
#endif
}

void set_address(sockaddr_storage& to, socklen_t& size, const Ip& ip, int port) {
    to = {};
    if (ip.six) {
        auto& a = reinterpret_cast<sockaddr_in6&>(to);
        a.sin6_family = AF_INET6;
        a.sin6_port = htons(static_cast<u_short>(port));
        std::memcpy(&a.sin6_addr, ip.bytes.data(), 16);
        size = sizeof(sockaddr_in6);
    } else {
        auto& a = reinterpret_cast<sockaddr_in&>(to);
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<u_short>(port));
        std::memcpy(&a.sin_addr, ip.bytes.data(), 4);
        size = sizeof(sockaddr_in);
    }
}

// A socket of its own at this address, or INVALID_SOCKET with the system's number. One that does not listen is only a question: to listen for the network makes the firewall of Windows ask the user.
SOCKET open_at(const Ip& ip, int port, bool listens, int& error) {
    prepare_sockets();
    const int family = ip.six ? AF_INET6 : AF_INET;
    // One server a port. On Windows SO_REUSEADDR lets a second program listen on the same port, and the clients reach either of them; elsewhere it only means that a port whose old connections have not timed
    // out yet can be taken.
#ifdef _WIN32
    const SOCKET s = WSASocketW(family, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
    constexpr int kOwn = SO_EXCLUSIVEADDRUSE;
#else
    const SOCKET s = ::socket(family, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP);
    constexpr int kOwn = SO_REUSEADDR;
#endif
    if (s == INVALID_SOCKET) { error = WSAGetLastError(); return s; }
    int one = 1;
    setsockopt(s, SOL_SOCKET, kOwn, reinterpret_cast<const char*>(&one), sizeof(one));
    if (ip.six) setsockopt(s, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&one), sizeof(one));                      // IPv4 has a socket of its own
    sockaddr_storage to;
    socklen_t size = 0;
    set_address(to, size, ip, port);
    if (::bind(s, reinterpret_cast<sockaddr*>(&to), size) != 0 || (listens && ::listen(s, SOMAXCONN) != 0)) {
        error = WSAGetLastError();
        closesocket(s);
        return INVALID_SOCKET;
    }
    error = 0;
    return s;
}

int port_of(SOCKET s) {
    sockaddr_storage at{};
    socklen_t size = sizeof(at);
    if (getsockname(s, reinterpret_cast<sockaddr*>(&at), &size) != 0) return 0;
    return ntohs(at.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6&>(at).sin6_port : reinterpret_cast<sockaddr_in&>(at).sin_port);
}

// All places at one port (0: the first one gets it from the system, the others the same), or none and what the system said.
bool open_all(const std::vector<Ip>& at, int& port, bool listens, std::vector<uintptr_t>& out, int& error) {
    error = 0;
    for (const Ip& ip : at) {
        int e = 0;
        const SOCKET s = open_at(ip, port, listens, e);
        if (s == INVALID_SOCKET) {
            const No no = kind_of(e);
            const bool without = ip.six && (ip == kHere6 || ip == kAll6) && (no == No::NoFamily || no == No::NotHere);         // a system without IPv6
            error = e;
            if (without) continue;
            for (const uintptr_t x : out) closesocket(static_cast<SOCKET>(x));
            out.clear();
            return false;
        }
        if (port == 0) port = port_of(s);
        out.push_back(static_cast<uintptr_t>(s));
    }
    if (!out.empty()) error = 0;
    return !out.empty();
}

std::string system_words(int error) {
#ifdef _WIN32
    return "Windows Sockets error " + std::to_string(error);
#else
    return std::string(std::strerror(error)) + " (" + std::to_string(error) + ")";
#endif
}

// ---------------------------------------------------------------------------------------------------------------- who has it

struct Seat {
    Ip at;
    int port = 0;
    bool listens = false;
    uint32_t pid = 0;
    uint64_t inode = 0;                                       // Linux: leads to the process
};

// Whatever uses one of these ports of this computer now, listening or connected; those that listen first.
std::vector<Seat> seats_at(int from, int to) {
    std::vector<Seat> all;
#ifdef _WIN32
    const auto table = [](ULONG family, std::vector<char>& buffer) {
        ULONG size = 64 * 1024;
        for (int tries = 0; tries < 8; ++tries) {             // it grows between two calls
            buffer.resize(size);
            const DWORD r = GetExtendedTcpTable(buffer.data(), &size, FALSE, family, TCP_TABLE_OWNER_PID_ALL, 0);
            if (r == NO_ERROR) return true;
            if (r != ERROR_INSUFFICIENT_BUFFER) return false;
            size += 16 * 1024;
        }
        return false;
    };
    std::vector<char> buffer;
    if (table(AF_INET, buffer)) {
        const auto* t = reinterpret_cast<const MIB_TCPTABLE_OWNER_PID*>(buffer.data());
        for (DWORD i = 0; i < t->dwNumEntries; ++i) {
            const MIB_TCPROW_OWNER_PID& r = t->table[i];
            Seat s;
            s.port = ntohs(static_cast<u_short>(r.dwLocalPort));
            if (s.port < from || s.port > to) continue;
            std::memcpy(s.at.bytes.data(), &r.dwLocalAddr, 4);
            s.listens = r.dwState == MIB_TCP_STATE_LISTEN;
            s.pid = r.dwOwningPid;
            all.push_back(s);
        }
    }
    if (table(AF_INET6, buffer)) {
        const auto* t = reinterpret_cast<const MIB_TCP6TABLE_OWNER_PID*>(buffer.data());
        for (DWORD i = 0; i < t->dwNumEntries; ++i) {
            const MIB_TCP6ROW_OWNER_PID& r = t->table[i];
            Seat s;
            s.port = ntohs(static_cast<u_short>(r.dwLocalPort));
            if (s.port < from || s.port > to) continue;
            s.at.six = true;
            std::memcpy(s.at.bytes.data(), r.ucLocalAddr, 16);
            s.listens = r.dwState == MIB_TCP_STATE_LISTEN;
            s.pid = r.dwOwningPid;
            all.push_back(s);
        }
    }
#else
    for (const bool six : {false, true}) {
        std::ifstream f(six ? "/proc/net/tcp6" : "/proc/net/tcp");
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            std::istringstream in(line);
            std::string number, local, remote, state, queues, timer, again, uid, timeout, inode;
            if (!(in >> number >> local >> remote >> state >> queues >> timer >> again >> uid >> timeout >> inode)) continue;
            const size_t colon = local.find(':');
            if (colon == std::string::npos) continue;
            Seat s;
            s.port = static_cast<int>(std::strtol(local.c_str() + colon + 1, nullptr, 16));
            if (s.port < from || s.port > to) continue;
            s.at.six = six;
            for (size_t word = 0; word * 8 + 8 <= colon; ++word) {                              // words of 32 bits as this processor has them in memory
                const uint32_t v = static_cast<uint32_t>(std::strtoul(local.substr(word * 8, 8).c_str(), nullptr, 16));
                std::memcpy(s.at.bytes.data() + word * 4, &v, 4);
            }
            s.listens = state == "0A";
            s.inode = std::strtoull(inode.c_str(), nullptr, 10);
            all.push_back(s);
        }
    }
#endif
    std::stable_sort(all.begin(), all.end(), [](const Seat& a, const Seat& b) { return a.listens > b.listens; });
    return all;
}

std::string text_of(const fs::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

uint32_t own_pid() {
#ifdef _WIN32
    return GetCurrentProcessId();
#else
    return static_cast<uint32_t>(::getpid());
#endif
}

#ifndef _WIN32
// The process that holds this socket; 0: it belongs to another user, and only the administrator may look.
uint32_t process_with(uint64_t inode) {
    if (inode == 0) return 0;
    const std::string wanted = "socket:[" + std::to_string(inode) + "]";
    std::error_code ec;
    for (const fs::directory_entry& p : fs::directory_iterator("/proc", ec)) {
        const std::string name = p.path().filename().string();
        if (name.empty() || name[0] < '0' || name[0] > '9') continue;
        std::error_code ec2;
        for (fs::directory_iterator f(p.path() / "fd", ec2), end; !ec2 && f != end; f.increment(ec2)) {
            std::error_code ec3;
            if (fs::read_symlink(f->path(), ec3).string() == wanted) return static_cast<uint32_t>(std::strtoul(name.c_str(), nullptr, 10));
        }
    }
    return 0;
}
#endif

void name_program(PortHolder& h) {
    fs::path file;
#ifdef _WIN32
    if (h.pid == 4) { h.program = "System"; return; }         // http.sys: services of Windows share it
    if (const HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, h.pid)) {
        std::wstring name(32768, L'\0');
        DWORD n = static_cast<DWORD>(name.size());
        if (QueryFullProcessImageNameW(p, 0, name.data(), &n)) file = name.substr(0, n);
        CloseHandle(p);
    }
    if (file.empty()) {                                       // a service, a program that was started as administrator: the list of processes has the bare name
        const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        PROCESSENTRY32W e{};
        e.dwSize = sizeof(e);
        if (all != INVALID_HANDLE_VALUE) {
            for (BOOL more = Process32FirstW(all, &e); more; more = Process32NextW(all, &e))
                if (e.th32ProcessID == h.pid) { h.program = text_of(e.szExeFile); break; }
            CloseHandle(all);
        }
        return;
    }
#else
    if (h.pid == 0) return;
    const fs::path at = fs::path("/proc") / std::to_string(h.pid);
    std::error_code ec;
    file = fs::read_symlink(at / "exe", ec);
    if (std::string s = file.string(); s.size() > 10 && s.compare(s.size() - 10, 10, " (deleted)") == 0) file = s.substr(0, s.size() - 10);     // its file was replaced by a newer one
    if (file.empty()) {
        std::ifstream f(at / "comm");
        std::getline(f, h.program);
        return;
    }
#endif
    h.program = text_of(file.filename());
    h.path = text_of(file);
    std::string stem = text_of(file.stem());
    for (char& c : stem) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    h.bfuzed = stem == product_slug();
}

// Of several who have the port the one that says most: this folder's server, another one of ours, any other.
std::optional<PortHolder> holder_of(const std::vector<Seat>& seats, const std::vector<Ip>& ours, bool listening, int port, const std::string& user_data) {
    std::vector<uint32_t> seen;
    std::optional<PortHolder> best;
    std::optional<RunningServer> here;
    bool asked = false;
    for (const Seat& s : seats) {
        if (s.port != port || s.listens != listening || std::none_of(ours.begin(), ours.end(), [&](const Ip& o) { return meet(s.at, o); })) continue;
        PortHolder h;
#ifdef _WIN32
        h.pid = s.pid;
        if (h.pid == 0) continue;                             // a connection that outlived its program
#else
        h.pid = process_with(s.inode);
        if (!listening && h.pid == 0 && s.inode == 0) continue;
#endif
        if (std::find(seen.begin(), seen.end(), h.pid) != seen.end()) continue;
        seen.push_back(h.pid);
        name_program(h);
        if (h.pid == own_pid()) h.bfuzed = h.this_home = true;
        if (h.bfuzed && !h.this_home && !user_data.empty()) {
            if (!asked) here = running_server(user_data), asked = true;
            h.this_home = here && here->pid == h.pid;
        }
        if (h.bfuzed) h.address = "http://127.0.0.1:" + std::to_string(port);
        const auto worth = [](const PortHolder& x) { return x.this_home ? 3 : x.bfuzed ? 2 : x.program.empty() ? 0 : 1; };
        if (!best || worth(h) > worth(*best)) best = std::move(h);
    }
    return best;
}

// ---------------------------------------------------------------------------------------------------------------- what is said

// "Bad ports" of the Fetch standard (fetch.spec.whatwg.org, 2.9): no browser opens a page there.
bool browsers_refuse(int port) {
    static constexpr int kBad[] = {1,   7,   9,   11,  13,  15,  17,  19,  20,  21,  22,  23,  25,  37,  42,  43,  53,   69,   77,   79,   87,   95,   101,  102,  103,  104,  109,  110,
                                   111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513,  514,  515,  526,  530,  531,  532,  540,  548,  554,  556,  563,
                                   587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080};
    return std::binary_search(std::begin(kBad), std::end(kBad), port);
}

std::string folder_of(const std::string& path) { return text_of(fs::path(std::u8string(path.begin(), path.end())).parent_path()); }

std::string sentence(const PortLook& l, bool connected) {
    const std::string port = "Port " + std::to_string(l.port);
    switch (l.state) {
        case PortState::Free: return std::to_string(l.port) + " is free.";
        case PortState::Closing: return port + " is still being closed by the system and is free again in a moment.";
#ifdef _WIN32
        case PortState::Reserved: return "Windows keeps port " + std::to_string(l.port) + " for itself (Hyper-V, WSL or Docker).";
#else
        case PortState::Reserved: return "This system does not give out port " + std::to_string(l.port) + ".";
#endif
        case PortState::NoRight: return "Below 1024 Linux needs special rights.";
        case PortState::Unsafe: return "Browsers refuse port " + std::to_string(l.port) + ": the interface could not be opened there.";
        case PortState::Impossible: return "Not a port: 1 to 65535.";
        case PortState::Taken: break;
    }
    if (!l.holder || l.holder->program.empty()) return port + " is used by another program.";
    const PortHolder& h = *l.holder;
    if (h.pid == own_pid()) return port + " is the one that " + kProductName + " uses now.";
    if (h.this_home) return std::string(kProductName) + " runs already, on port " + std::to_string(l.port) + ".";
    if (h.bfuzed) return std::string("Another ") + kProductName + " uses port " + std::to_string(l.port) + (h.path.empty() ? "." : ": " + folder_of(h.path) + ".");
    static constexpr struct { const char *file, *is; } kKnown[] = {
        {"System", "a service of Windows"}, {"svchost.exe", "a service of Windows (svchost.exe)"}, {"wslrelay.exe", "a program in WSL (wslrelay.exe)"}, {"wslhost.exe", "a program in WSL (wslhost.exe)"},
        {"com.docker.backend.exe", "Docker"}, {"docker-proxy", "Docker"}, {"vpnkit.exe", "Docker"}};
    std::string who = h.program;
    for (const auto& k : kKnown)
        if (h.program == k.file) who = k.is;
    return port + " is used by " + who + (connected ? " for a connection at the moment." : ".");
}

// Why the port cannot be had, after the system has said so.
void explain(PortLook& l, const std::string& host, const std::vector<Ip>& ours, const std::vector<Seat>& seats, int error, const std::string& user_data) {
    const No no = kind_of(error);
    bool connected = false;
    l.detail = system_words(error);
    l.holder = holder_of(seats, ours, true, l.port, user_data);
    if (!l.holder && no == No::InUse) l.holder = holder_of(seats, ours, false, l.port, user_data), connected = l.holder.has_value();
    if (l.holder) l.state = PortState::Taken;
    else if (no == No::InUse) l.state = std::any_of(seats.begin(), seats.end(), [&](const Seat& s) { return s.port == l.port && s.listens; }) ? PortState::Taken : PortState::Closing;
    else if (no == No::Refused) l.state = l.port < 1024 ? PortState::NoRight : PortState::Reserved;
    else if (no == No::NotHere) l.state = PortState::Impossible;
    else l.state = PortState::Reserved;
    l.text = l.state == PortState::Impossible ? host + " is no address of this computer." : sentence(l, connected);
}

bool plausible(PortLook& l, const std::string& host, const std::vector<Ip>& ours) {
    if (l.port >= 1 && l.port <= 65535 && !ours.empty()) return true;
    l.state = PortState::Impossible;
    l.text = ours.empty() ? "'" + host + "' is no address of this computer (127.0.0.1 or 0.0.0.0, for example)." : sentence(l, false);
    return false;
}

double seconds_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

const char* word(PortState s) {
    static constexpr const char* kWords[] = {"free", "taken", "closing", "reserved", "no_right", "unsafe", "impossible"};
    return kWords[static_cast<int>(s)];
}

namespace {
PortLook look(int port, const std::string& host, const std::vector<Ip>& ours, const std::vector<Seat>& seats, const std::string& user_data) {
    PortLook l;
    l.port = port;
    if (!plausible(l, host, ours)) return l;
    if (browsers_refuse(port)) {
        l.state = PortState::Unsafe;
        l.text = sentence(l, false);
        return l;
    }
    // Who listens is asked first: Windows gives a port of 127.0.0.1 also when another program has it for all addresses, and then this computer's clients of that program would come to us.
    l.holder = holder_of(seats, ours, true, port, user_data);
    if (l.holder) {
        l.state = PortState::Taken;
        l.text = sentence(l, false);
        return l;
    }
    std::vector<uintptr_t> sockets;
    int got = port, error = 0;
    if (open_all(ours, got, false, sockets, error)) {
        for (const uintptr_t s : sockets) closesocket(static_cast<SOCKET>(s));
        l.text = sentence(l, false);
        return l;
    }
    explain(l, host, ours, seats, error, user_data);
    return l;
}

}  // namespace

PortLook look_at_port(int port, const std::string& host, const std::string& user_data) { return look(port, host, places_of(host), seats_at(port, port), user_data); }

std::optional<int> next_free_port(int from, const std::string& host) {
    from = std::max(1, from);
    const int to = std::min(from + 99, 65535);
    const std::vector<Ip> ours = places_of(host);
    const std::vector<Seat> seats = seats_at(from, to);       // asked for once: it is what costs
    for (int port = from; port <= to; ++port)
        if (look(port, host, ours, seats, {}).state == PortState::Free) return port;
    return std::nullopt;
}

std::string port_json(const PortLook& l, std::optional<int> next) {
    const auto quote = [](const std::string& s) {
        std::string r = "\"";
        for (const char c : s) {
            if (c == '"' || c == '\\') r += '\\';
            r += static_cast<unsigned char>(c) < 32 ? ' ' : c;
        }
        return r + "\"";
    };
    std::string s = "{\"port\":" + std::to_string(l.port) + ",\"state\":\"" + word(l.state) + "\",\"text\":" + quote(l.text) + ",\"holder\":";
    if (!l.holder) s += "null";
    else
        s += "{\"pid\":" + (l.holder->pid ? std::to_string(l.holder->pid) : "null") + ",\"program\":" + (l.holder->program.empty() ? "null" : quote(l.holder->program)) + ",\"path\":" + (l.holder->path.empty() ? "null" : quote(l.holder->path)) + ",\"bfuzed\":" + (l.holder->bfuzed ? "true" : "false") +
             ",\"this_home\":" + (l.holder->this_home ? "true" : "false") + ",\"address\":" + (l.holder->address.empty() ? "null" : quote(l.holder->address)) + "}";
    return s + ",\"next\":" + (next ? std::to_string(*next) : "null") + "}";
}

// ---------------------------------------------------------------------------------------------------------------- taking it

Listening& Listening::operator=(Listening&& other) noexcept {
    if (this == &other) return *this;
    close();
    port_ = other.port_;
    sockets_ = std::move(other.sockets_);
    other.port_ = 0;
    other.sockets_.clear();
    return *this;
}

void Listening::close() {
    for (const uintptr_t s : sockets_) closesocket(static_cast<SOCKET>(s));
    sockets_.clear();
    port_ = 0;
}

std::vector<uintptr_t> Listening::release() {
    port_ = 0;
    return std::exchange(sockets_, {});
}

bool listen_on(int port, const std::string& host, double patience, Listening& out, PortLook& why, const std::string& user_data) {
    const std::vector<Ip> ours = places_of(host);
    why = PortLook();
    why.port = port;
    if (port == 0) {
        for (int tries = 0; tries < 50; ++tries) {
            Listening l;
            int got = 0, error = 0;
            const bool ok = !ours.empty() && open_all(ours, got, true, l.sockets_, error);
            l.port_ = got;
            // not one that a browser refuses, and not one of those that servers like this one are asked for
            if (ok && !browsers_refuse(got) && (got < kDefaultPort || got >= kDefaultPort + 100)) {
                out = std::move(l);
                why.port = got;
                why.text = sentence(why, false);
                return true;
            }
            if (!ok && kind_of(error) != No::InUse && kind_of(error) != No::Refused) { why.detail = system_words(error); break; }
        }
        why.state = PortState::Impossible;
        why.text = "The system gives no port.";
        return false;
    }
    if (!plausible(why, host, ours)) return false;
    const double until = seconds_now() + patience;
    for (;;) {
        Listening l;
        int got = port, error = 0;
        why = PortLook();
        why.port = port;
        if (open_all(ours, got, true, l.sockets_, error)) {
            l.port_ = port;
            // Now that it is ours nobody else can come; somebody who had it for other addresses before is found in this moment, and the one who came later gives way.
            std::vector<Seat> seats = seats_at(port, port);
            std::erase_if(seats, [](const Seat& s) { return s.pid == own_pid(); });
#ifndef _WIN32
            std::erase_if(seats, [&](const Seat& s) { return std::any_of(l.sockets_.begin(), l.sockets_.end(), [&](uintptr_t x) { struct stat st {}; return ::fstat(static_cast<int>(x), &st) == 0 && st.st_ino == s.inode; }); });
#endif
            why.holder = holder_of(seats, ours, true, port, user_data);
            if (!why.holder) {
                if (browsers_refuse(port)) why.state = PortState::Unsafe;                       // it can be had all the same: somebody has said so on the command line
                why.text = sentence(why, false);
                out = std::move(l);
                return true;
            }
            why.state = PortState::Taken;
            why.text = sentence(why, false);
        } else {
            explain(why, host, ours, seats_at(port, port), error, user_data);
        }
        const bool passes = why.state == PortState::Closing || (why.state == PortState::Taken && why.holder && why.holder->bfuzed && why.holder->pid != own_pid());
        if (!passes || seconds_now() >= until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

// ---------------------------------------------------------------------------------------------------------------- the one server of a folder

namespace {
constexpr size_t kFileBytes = 512;                            // always as long, so that a reader never sees the end of an older text behind a shorter new one

fs::path running_file(const std::string& user_data) { return fs::path(std::u8string(user_data.begin(), user_data.end())) / "running.json"; }

std::string file_text(const RunningServer& s) {
    char t[kFileBytes];
    int n = std::snprintf(t, sizeof(t), "{\"pid\": %u, \"started\": %.3f, \"version\": \"%.40s\", \"host\": \"%.60s\", \"port\": %d, \"page_port\": %d, \"owner\": %u}", s.pid, s.started, s.version.c_str(), s.host.c_str(),
                          s.port, s.page_port, s.owner);
    std::string r(t, static_cast<size_t>(std::max(0, n)));
    r.resize(kFileBytes - 1, ' ');
    return r + '\n';
}

// What stands behind a name in the object above; numbers and words without signs that would have to be masked.
std::string value_of(const std::string& text, const char* name) {
    const std::string key = std::string("\"") + name + "\": ";
    size_t at = text.find(key);
    if (at == std::string::npos) return {};
    at += key.size();
    if (at < text.size() && text[at] == '"') return text.substr(at + 1, text.find('"', at + 1) - at - 1);
    return text.substr(at, text.find_first_of(",}", at) - at);
}

RunningServer from_text(const std::string& t) {
    RunningServer s;
    s.pid = static_cast<uint32_t>(std::strtoul(value_of(t, "pid").c_str(), nullptr, 10));
    s.started = std::strtod(value_of(t, "started").c_str(), nullptr);
    s.version = value_of(t, "version");
    s.host = value_of(t, "host");
    s.port = std::atoi(value_of(t, "port").c_str());
    s.page_port = std::atoi(value_of(t, "page_port").c_str());
    s.owner = static_cast<uint32_t>(std::strtoul(value_of(t, "owner").c_str(), nullptr, 10));
    return s;
}

bool lives(uint32_t pid) {
#ifdef _WIN32
    const HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (p) CloseHandle(p);
    return p || GetLastError() == ERROR_ACCESS_DENIED;
#else
    return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

// What the holder of the lock has written. In its first moment there is nothing yet, or what a power cut has left of another one.
template <class Read>
RunningServer told(const Read& read) {
    for (int tries = 0;; ++tries) {
        const RunningServer s = from_text(read());
        if ((s.pid != 0 && lives(s.pid)) || tries == 20) return s;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

}  // namespace

#ifdef _WIN32

struct OnlyServer::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    void write(const RunningServer& s) const {
        const std::string t = file_text(s);
        OVERLAPPED at{};
        DWORD n = 0;
        WriteFile(file, t.data(), static_cast<DWORD>(t.size()), &n, &at);
    }
};

OnlyServer::~OnlyServer() {
    if (p_->file != INVALID_HANDLE_VALUE) CloseHandle(p_->file);                               // and with it goes the file
}

OnlyServer::Result OnlyServer::become(const std::string& user_data, const RunningServer& me, double patience, RunningServer& other, std::string& err) {
    const fs::path file = running_file(user_data);
    const double begun = seconds_now();
    for (;;) {
        // Nobody else may write to it or take it: that is the lock. The system deletes it with the last handle, whatever happens to this process.
        p_->file = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (p_->file != INVALID_HANDLE_VALUE) {
            p_->write(me);
            return Result::Yes;
        }
        const DWORD e = GetLastError();
        const bool held = e == ERROR_SHARING_VIOLATION || e == ERROR_ACCESS_DENIED || e == ERROR_DELETE_PENDING;            // denied: it is being deleted while somebody still reads it
        if (!held) { err = "'" + text_of(file) + "' cannot be written (Windows error " + std::to_string(e) + ")."; return Result::CannotTell; }
        const std::optional<RunningServer> there = running_server(user_data);
        const double waited = seconds_now() - begun;
        if (there && waited >= patience) { other = *there; return Result::Another; }
        if (!there && waited >= std::max(patience, 2.0)) { err = "'" + text_of(file) + "' is held by another program (Windows error " + std::to_string(e) + ")."; return Result::CannotTell; }
        Sleep(20);
    }
}

std::optional<RunningServer> running_server(const std::string& user_data) {
    const fs::path file = running_file(user_data);
    constexpr DWORD kAll = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // whoever may write to it proves that no server holds it
    const HANDLE w = CreateFileW(file.c_str(), GENERIC_WRITE, kAll, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (w != INVALID_HANDLE_VALUE) { CloseHandle(w); return std::nullopt; }
    if (GetLastError() != ERROR_SHARING_VIOLATION) return std::nullopt;
    const HANDLE r = CreateFileW(file.c_str(), GENERIC_READ, kAll, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (r == INVALID_HANDLE_VALUE) return std::nullopt;       // it has just ended
    const RunningServer s = told([r] {
        std::string t(kFileBytes, '\0');
        OVERLAPPED at{};
        DWORD n = 0;
        if (!ReadFile(r, t.data(), static_cast<DWORD>(t.size()), &n, &at)) n = 0;
        t.resize(n);
        return t;
    });
    CloseHandle(r);
    return s;
}

#else

struct OnlyServer::Impl {
    int file = -1;
    std::string path;
    void write(const RunningServer& s) const {
        const std::string t = file_text(s);
        if (::pwrite(file, t.data(), t.size(), 0) < 0) return;                                 // a full drive: it stays without a port, and the lock holds all the same
    }
};

OnlyServer::~OnlyServer() {
    if (p_->file < 0) return;
    ::unlink(p_->path.c_str());                               // while the lock is still held: whoever comes in this moment makes a new one
    ::close(p_->file);
}

OnlyServer::Result OnlyServer::become(const std::string& user_data, const RunningServer& me, double patience, RunningServer& other, std::string& err) {
    p_->path = running_file(user_data).string();
    const double begun = seconds_now();
    for (;;) {
        const int fd = ::open(p_->path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) { err = "'" + p_->path + "' cannot be written (" + std::strerror(errno) + ")."; return Result::CannotTell; }
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
            struct stat mine {}, there {};
            // the one before may have deleted the file between our opening it and our lock
            if (::fstat(fd, &mine) == 0 && ::stat(p_->path.c_str(), &there) == 0 && mine.st_ino == there.st_ino && mine.st_dev == there.st_dev) {
                p_->file = fd;
                p_->write(me);
                return Result::Yes;
            }
            ::close(fd);
            continue;
        }
        const int e = errno;
        ::close(fd);
        if (e != EWOULDBLOCK) { err = "'" + p_->path + "' cannot be locked (" + std::strerror(e) + ")."; return Result::CannotTell; }
        const std::optional<RunningServer> there = running_server(user_data);
        const double waited = seconds_now() - begun;
        if (there && waited >= patience) { other = *there; return Result::Another; }
        if (!there && waited >= std::max(patience, 2.0)) { err = "'" + p_->path + "' is locked by another program."; return Result::CannotTell; }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

std::optional<RunningServer> running_server(const std::string& user_data) {
    const int fd = ::open(running_file(user_data).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return std::nullopt;
    std::optional<RunningServer> r;
    if (::flock(fd, LOCK_SH | LOCK_NB) != 0 && errno == EWOULDBLOCK)
        r = told([fd] {
            std::string t(kFileBytes, '\0');
            const ssize_t n = ::pread(fd, t.data(), t.size(), 0);
            t.resize(n > 0 ? static_cast<size_t>(n) : 0);
            return t;
        });
    ::close(fd);
    return r;
}

#endif

OnlyServer::OnlyServer() : p_(std::make_unique<Impl>()) {}

void OnlyServer::tell(const RunningServer& me) {
#ifdef _WIN32
    if (p_->file != INVALID_HANDLE_VALUE) p_->write(me);
#else
    if (p_->file >= 0) p_->write(me);
#endif
}

}  // namespace bfuzed
