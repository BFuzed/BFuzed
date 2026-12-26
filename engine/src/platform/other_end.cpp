#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#endif
#include "platform/net.hpp"

#include "platform/other_end.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <optional>

#include "platform/ip.hpp"

#ifdef _WIN32
#include <iphlpapi.h>
#include <tlhelp32.h>
#pragma comment(lib, "iphlpapi.lib")
#else
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#endif

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
std::string text_of(const fs::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

#ifdef _WIN32

// One table of the system: every connection with the process that holds this end of it.
template <class Table, class Row>
uint32_t owner_of(ULONG family, std::vector<char>& buffer, const Row& is_it) {
    ULONG size = 32 * 1024;
    for (int tries = 0; tries < 8; ++tries) {                 // it grows between two calls
        buffer.resize(size);
        const DWORD r = GetExtendedTcpTable(buffer.data(), &size, FALSE, family, TCP_TABLE_OWNER_PID_CONNECTIONS, 0);
        if (r == NO_ERROR) {
            const auto* t = reinterpret_cast<const Table*>(buffer.data());
            for (DWORD i = 0; i < t->dwNumEntries; ++i)
                if (is_it(t->table[i])) return t->table[i].dwOwningPid;
            return 0;
        }
        if (r != ERROR_INSUFFICIENT_BUFFER) return 0;
        size += 16 * 1024;
    }
    return 0;
}

std::string name_of(uint32_t pid) {
    if (const HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)) {
        wchar_t name[2048];
        DWORD n = 2048;
        const bool ok = QueryFullProcessImageNameW(p, 0, name, &n) != 0;
        CloseHandle(p);
        if (ok) return text_of(fs::path(std::wstring(name, n)).filename());
    }
    // a service, or a program that was started as administrator: the list of processes has the bare name
    std::string found;
    const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (all == INVALID_HANDLE_VALUE) return found;
    PROCESSENTRY32W e{};
    e.dwSize = sizeof(e);
    for (BOOL more = Process32FirstW(all, &e); more && found.empty(); more = Process32NextW(all, &e))
        if (e.th32ProcessID == pid) found = text_of(e.szExeFile);
    CloseHandle(all);
    return found;
}

#else

struct Seat { uid_t account = 0; uint64_t inode = 0; };

// The other end's line in the system's list of connections: its local address is the one that this side sees as the remote one.
std::optional<Seat> seat_of(const Ip& ip, int port, int our_port) {
    std::ifstream f(ip.six ? "/proc/net/tcp6" : "/proc/net/tcp");
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::string number, local, remote, state, queues, timer, again, account, timeout, inode;
        if (!(in >> number >> local >> remote >> state >> queues >> timer >> again >> account >> timeout >> inode)) continue;
        const size_t colon = local.find(':'), other = remote.find(':');
        if (colon == std::string::npos || other == std::string::npos || std::strtol(local.c_str() + colon + 1, nullptr, 16) != port) continue;
        if (our_port && std::strtol(remote.c_str() + other + 1, nullptr, 16) != our_port) continue;
        Ip at;
        at.six = ip.six;
        for (size_t word = 0; word * 8 + 8 <= colon; ++word) {                                               // words of 32 bits as this processor has them in memory
            const uint32_t v = static_cast<uint32_t>(std::strtoul(local.substr(word * 8, 8).c_str(), nullptr, 16));
            std::memcpy(at.bytes.data() + word * 4, &v, 4);
        }
        if (at == ip) return Seat{static_cast<uid_t>(std::strtoul(account.c_str(), nullptr, 10)), std::strtoull(inode.c_str(), nullptr, 10)};
    }
    return std::nullopt;
}

std::string name_of(const fs::path& process) {
    std::error_code ec;
    std::string file = fs::read_symlink(process / "exe", ec).filename().string();
    if (const size_t gone = file.rfind(" (deleted)"); gone != std::string::npos) file.resize(gone);          // replaced by a newer one
    if (!file.empty()) return file;
    std::ifstream f(process / "comm");                        // everybody may read this one; 15 letters
    std::getline(f, file);
    return file;
}

template <class F>
void each_process(const F& f) {
    std::error_code ec;
    for (fs::directory_iterator p("/proc", ec), end; !ec && p != end; p.increment(ec)) {
        const std::string name = p->path().filename().string();
        if (!name.empty() && name[0] >= '0' && name[0] <= '9' && f(p->path(), static_cast<uint32_t>(std::strtoul(name.c_str(), nullptr, 10)))) return;
    }
}

// Under whose account it runs. (The owner of its folder in /proc is another thing: programs that guard themselves, like sshd and browsers, belong to root there.)
std::optional<uid_t> account_of(const fs::path& process) {
    std::ifstream f(process / "status");
    for (std::string line; std::getline(f, line);)
        if (line.rfind("Uid:", 0) == 0) return static_cast<uid_t>(std::strtoul(line.c_str() + 4, nullptr, 10));
    return std::nullopt;
}

// Accounts that belong to no person: root, and those that packages make for their services.
bool of_the_system(uid_t account) { return account < 1000 || account == 65534; }

#endif

}  // namespace

OtherEnd other_end(const std::string& address, int port, int our_port) {
    OtherEnd o;
    const std::optional<Ip> ip = read_ip(address);
    if (!ip || port <= 0) return o;
#ifdef _WIN32
    std::vector<char> buffer;
    const auto number = [](DWORD p) { return static_cast<int>(ntohs(static_cast<u_short>(p))); };
    if (ip->six) {
        o.pid = owner_of<MIB_TCP6TABLE_OWNER_PID>(AF_INET6, buffer, [&](const MIB_TCP6ROW_OWNER_PID& r) {
            return number(r.dwLocalPort) == port && (!our_port || number(r.dwRemotePort) == our_port) && std::memcmp(r.ucLocalAddr, ip->bytes.data(), 16) == 0;
        });
    } else {
        o.pid = owner_of<MIB_TCPTABLE_OWNER_PID>(AF_INET, buffer, [&](const MIB_TCPROW_OWNER_PID& r) {
            return number(r.dwLocalPort) == port && (!our_port || number(r.dwRemotePort) == our_port) && std::memcmp(&r.dwLocalAddr, ip->bytes.data(), 4) == 0;
        });
    }
    if (o.pid) o.program = name_of(o.pid);
#else
    const std::optional<Seat> seat = seat_of(*ip, port, our_port);
    if (!seat) return o;
    const std::string wanted = "socket:[" + std::to_string(seat->inode) + "]";
    if (seat->inode && (seat->account == ::geteuid() || ::geteuid() == 0)) {                                  // the open files of others are nobody's business
        each_process([&](const fs::path& process, uint32_t pid) {
            struct stat st {};
            if (::geteuid() != 0 && (::stat(process.c_str(), &st) != 0 || st.st_uid != ::geteuid())) return false;
            std::error_code ec;
            for (fs::directory_iterator f(process / "fd", ec), end; !ec && f != end; f.increment(ec)) {
                std::error_code ignored;
                if (fs::read_symlink(f->path(), ignored).string() != wanted) continue;
                o.pid = pid;
                o.program = name_of(process);
                return true;
            }
            return false;
        });
    }
    if (!o.pid && of_the_system(seat->account)) {
        each_process([&](const fs::path& process, uint32_t) {
            if (account_of(process) == seat->account)
                if (std::string name = name_of(process); !name.empty() && std::find(o.one_of.begin(), o.one_of.end(), name) == o.one_of.end()) o.one_of.push_back(std::move(name));
            return false;
        });
    }
#endif
    return o;
}

}  // namespace bfuzed
