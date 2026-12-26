#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>

#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <climits>
#include <cstdlib>
#endif
#include "serve/media_source.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#ifdef _MSC_VER
#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "ws2_32.lib")
#endif

namespace bfuzed {
namespace {
using Clock = std::chrono::steady_clock;

constexpr const char* kUserAgent = "local-server";
constexpr const char* kPolicy = "image source refused by server policy";
constexpr const char* kDataWorks = "A data: URL always works.";

// ---------------------------------------------------------------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------------------------------------------------------------
std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

std::string upper(std::string s) {
    for (char& c : s)
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    return s;
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; }

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && is_space(s[b])) ++b;
    while (e > b && is_space(s[e - 1])) --e;
    return s.substr(b, e - b);
}

bool starts_with(const std::string& s, const char* prefix) { return s.compare(0, std::strlen(prefix), prefix) == 0; }

bool is_digit(char c) { return c >= '0' && c <= '9'; }

bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), is_digit);
}

// Client-named text as one safe, short line: the first 200 characters as an escaped, quoted ASCII literal, so no line end or
// terminal escape gets through.
std::string shown(const std::string& text) {
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < text.size() && cps.size() < 200;) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t len = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        uint32_t cp = len == 1 ? c : len == 2 ? (c & 0x1Fu) : len == 3 ? (c & 0x0Fu) : (c & 0x07u);
        bool ok = len > 0 && i + len <= text.size();
        for (size_t k = 1; ok && k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(text[i + k]);
            if ((cc & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (ok) { cps.push_back(cp); i += len; }
        else { cps.push_back(0xDC00u + c); ++i; }        // an invalid byte, shown as a lone surrogate
    }
    const bool has_sq = std::find(cps.begin(), cps.end(), static_cast<uint32_t>('\'')) != cps.end();
    const bool has_dq = std::find(cps.begin(), cps.end(), static_cast<uint32_t>('"')) != cps.end();
    const char quote = has_sq && !has_dq ? '"' : '\'';
    std::string out(1, quote);
    char buf[16];
    for (const uint32_t cp : cps) {
        if (cp == static_cast<uint32_t>(quote) || cp == '\\') { out += '\\'; out += static_cast<char>(cp); }
        else if (cp == '\n') out += "\\n";
        else if (cp == '\r') out += "\\r";
        else if (cp == '\t') out += "\\t";
        else if (cp >= 0x20 && cp < 0x7F) out += static_cast<char>(cp);
        else if (cp < 0x100) { std::snprintf(buf, sizeof(buf), "\\x%02x", cp); out += buf; }
        else if (cp < 0x10000) { std::snprintf(buf, sizeof(buf), "\\u%04x", cp); out += buf; }
        else { std::snprintf(buf, sizeof(buf), "\\U%08x", cp); out += buf; }
    }
    out += quote;
    return out;
}

#ifdef _WIN32
bool to_wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return false;
    w.resize(static_cast<size_t>(n));
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), w.data(), n) == n;
}

std::string to_utf8(const std::wstring& w) {
    if (w.empty()) return std::string();
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(std::max(n, 0)), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::wstring widen_ascii(const std::string& s) { return std::wstring(s.begin(), s.end()); }

// Simple (length-preserving) upper-casing, the comparison form of a Windows path.
std::wstring upper_w(const std::wstring& w) {
    if (w.empty()) return w;
    std::wstring out(w.size(), L'\0');
    const int n = LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_UPPERCASE, w.data(), static_cast<int>(w.size()), out.data(), static_cast<int>(out.size()), nullptr, nullptr, 0);
    return n == static_cast<int>(w.size()) ? out : w;
}

// The system's (or WinHTTP's) text for an error code.
std::string win_error_text(DWORD code) {
    wchar_t buf[512];
    const DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_FROM_HMODULE | FORMAT_MESSAGE_IGNORE_INSERTS,
                                   GetModuleHandleW(L"winhttp.dll"), code, 0, buf, 512, nullptr);
    std::string text = n ? to_utf8(std::wstring(buf, n)) : "error " + std::to_string(code);
    while (!text.empty() && (is_space(text.back()) || text.back() == '.')) text.pop_back();
    return text;
}

void ensure_winsock() {
    static const bool started = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    (void)started;
}

#endif
// ---------------------------------------------------------------------------------------------------------------------------------
// IP addresses
// ---------------------------------------------------------------------------------------------------------------------------------
struct Ip {
    bool v6 = false;
    bool scoped = false;                    // "%scope" was present (and dropped)
    uint8_t b[16] = {};
};

// Strict dotted quad: four decimal parts, no leading zeros. Other spellings (127.1, 0x7f.1, 2130706433) are names, not addresses.
bool parse_ipv4(const std::string& s, uint8_t out[4]) {
    size_t i = 0;
    for (int part = 0; part < 4; ++part) {
        const size_t start = i;
        unsigned v = 0;
        while (i < s.size() && is_digit(s[i]) && i - start < 3) v = v * 10 + static_cast<unsigned>(s[i++] - '0');
        const size_t len = i - start;
        if (len == 0 || (len > 1 && s[start] == '0') || v > 255) return false;
        out[part] = static_cast<uint8_t>(v);
        if (part < 3) {
            if (i >= s.size() || s[i] != '.') return false;
            ++i;
        }
    }
    return i == s.size();
}

bool parse_ip(const std::string& text, Ip& ip) {
    ip = Ip();
    if (parse_ipv4(text, ip.b)) return true;
    std::string t = text;
    const size_t pct = t.find('%');
    if (pct != std::string::npos) {
        if (pct == 0 || pct + 1 == t.size()) return false;
        ip.scoped = true;
        t.resize(pct);
    }
    if (t.find(':') == std::string::npos) return false;
    in6_addr a{};
    if (inet_pton(AF_INET6, t.c_str(), &a) != 1) return false;
    std::memcpy(ip.b, &a, 16);
    ip.v6 = true;
    return true;
}

std::string ip_text(const Ip& ip) {
    char buf[64] = {};
    if (!ip.v6) {
        std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", ip.b[0], ip.b[1], ip.b[2], ip.b[3]);
        return buf;
    }
    in6_addr a{};
    std::memcpy(&a, ip.b, 16);
#ifdef _WIN32
    InetNtopA(AF_INET6, &a, buf, sizeof(buf));
#else
    inet_ntop(AF_INET6, &a, buf, sizeof(buf));
#endif
    return buf;
}

// An IP literal in its canonical spelling; any other name as it is.
std::string canonical_host(const std::string& host) {
    Ip ip;
    return parse_ip(host, ip) && !ip.scoped ? ip_text(ip) : host;
}

bool is_ip_literal(const std::string& host) {
    Ip ip;
    return parse_ip(host, ip);
}

// The public internet by this module's own tables, not the platform's notion of "global".
bool is_public_v4(const uint8_t b[4]) {
    struct Net { uint32_t net; int len; };
    static const Net kNotPublic[] = {
        {0x00000000u, 8},  {0x0A000000u, 8},  {0x64400000u, 10}, {0x7F000000u, 8},  {0xA9FE0000u, 16}, {0xAC100000u, 12},
        {0xC0000000u, 24}, {0xC0000200u, 24}, {0xC01FC400u, 24}, {0xC034C100u, 24}, {0xC0586300u, 24}, {0xC0A80000u, 16},
        {0xC0AF3000u, 24}, {0xC6120000u, 15}, {0xC6336400u, 24}, {0xCB007100u, 24}, {0xE0000000u, 4},  {0xF0000000u, 4}};
    const uint32_t a = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
    for (const Net& n : kNotPublic) {
        const uint32_t mask = ~0u << (32 - n.len);
        if ((a & mask) == n.net) return false;
    }
    return true;
}

// Global unicast 2000::/3 less the IETF block 2001::/23, documentation 2001:db8::/32 and 3fff::/20, 6to4 2002::/16 and the
// AS112 block 2620:4f:8000::/48. Everything else (mapped, link- and site-local, NAT64, ...) is special.
bool is_public_v6(const uint8_t b[16], bool scoped) {
    if (scoped || (b[0] & 0xE0) != 0x20) return false;
    if (b[0] == 0x20 && b[1] == 0x01 && (b[2] & 0xFE) == 0x00) return false;
    if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0D && b[3] == 0xB8) return false;
    if (b[0] == 0x20 && b[1] == 0x02) return false;
    if (b[0] == 0x26 && b[1] == 0x20 && b[2] == 0x00 && b[3] == 0x4F && b[4] == 0x80 && b[5] == 0x00) return false;
    if (b[0] == 0x3F && b[1] == 0xFF && (b[2] & 0xF0) == 0x00) return false;
    return true;
}

// 127.0.0.0/8, ::1 or an IPv4-mapped ::ffff:127.x; anything else, this machine's LAN address too, is not.
bool loopback_peer(const std::string& address) {
    Ip ip;
    if (address.empty() || !parse_ip(address, ip)) return false;
    if (!ip.v6) return ip.b[0] == 127;
    bool mapped = ip.b[10] == 0xFF && ip.b[11] == 0xFF;
    for (int i = 0; i < 10; ++i) mapped = mapped && ip.b[i] == 0;
    if (mapped) return ip.b[12] == 127;
    for (int i = 0; i < 15; ++i)
        if (ip.b[i] != 0) return false;
    return ip.b[15] == 1;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Where a request came from
// ---------------------------------------------------------------------------------------------------------------------------------
// The lower-case name of a Host header ("[::1]:8095" -> "::1"); "" when malformed.
std::string host_name(const std::string& value) {
    std::string v = lower(trim(value));
    if (!v.empty() && v[0] == '[') {
        const size_t e = v.find(']');
        if (e == std::string::npos) return std::string();
        const std::string rest = v.substr(e + 1);
        if (rest.empty() || (rest[0] == ':' && all_digits(rest.substr(1)))) return v.substr(1, e - 1);
        return std::string();
    }
    const size_t colons = static_cast<size_t>(std::count(v.begin(), v.end(), ':'));
    if (colons == 1) {
        const size_t c = v.find(':');
        if (!all_digits(v.substr(c + 1))) return std::string();
        v.resize(c);
    } else if (colons > 1) {
        return v;                                               // a bare IPv6 address
    }
    while (!v.empty() && v.back() == '.') v.pop_back();
    if (v.empty()) return v;
    for (const char c : v) {
        const bool alnum = (c >= 'a' && c <= 'z') || is_digit(c);
        if (!alnum && c != '-' && c != '.' && c != '_') return std::string();
    }
    return v;
}

// A Host value only a client of this machine sends. Any other name fails, which also covers a DNS-rebinding page.
bool loopback_host(const std::string& value) {
    const std::string name = host_name(value);
    return name == "localhost" || loopback_peer(name) || name == "0.0.0.0" || name == "::";
}

bool forwarding_header(const std::string& raw) {
    static const char* const kNames[] = {
        "forwarded", "via", "x-real-ip", "x-client-ip", "client-ip", "true-client-ip", "x-cluster-client-ip", "cf-connecting-ip",
        "fastly-client-ip", "x-originating-ip", "x-remote-ip", "x-remote-addr", "x-host", "x-proxyuser-ip", "wl-proxy-client-ip",
        "proxy-connection"};
    static const char* const kPrefixes[] = {"x-forwarded-", "x-original-", "x-envoy-", "x-amzn-", "x-azure-", "x-appengine-", "cf-", "tailscale-"};
    std::string name = lower(raw);
    std::replace(name.begin(), name.end(), '_', '-');
    for (const char* n : kNames)
        if (name == n) return true;
    for (const char* p : kPrefixes)
        if (starts_with(name, p)) return true;
    return false;
}

// "" when a request is provably from this machine, else why not.
std::string remote_reason(const std::string& peer, const std::map<std::string, std::string>& headers) {
    if (peer.empty()) return "no-peer";
    if (!loopback_peer(peer)) return "peer";
    for (const auto& kv : headers)
        if (forwarding_header(kv.first)) return "forwarded";
    const auto host = headers.find("host");
    if (host == headers.end() || !loopback_host(host->second)) return "host";
    if (headers.count("origin")) return "origin";
    const auto fetch_site = headers.find("sec-fetch-site");
    if (fetch_site != headers.end() && lower(trim(fetch_site->second)) != "none") return "origin";
    return std::string();
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The operator's settings
// ---------------------------------------------------------------------------------------------------------------------------------
bool is_host_char(char c) { return (c >= 'a' && c <= 'z') || is_digit(c) || c == '.' || c == '_' || c == '-'; }

bool parse_url_host_entry(const std::string& raw, std::string& host, int& port) {
    const std::string s = lower(trim(raw));
    size_t i = 0;
    bool bracket = false;
    std::string inner;
    if (!s.empty() && s[0] == '[') {
        const size_t e = s.find(']');
        if (e == std::string::npos || e == 1) return false;
        inner = s.substr(1, e - 1);
        for (const char c : inner)
            if (!(is_digit(c) || (c >= 'a' && c <= 'f') || c == ':' || c == '.')) return false;
        bracket = true;
        i = e + 1;
    } else {
        while (i < s.size() && is_host_char(s[i])) ++i;
        host = s.substr(0, i);
    }
    port = 0;
    if (i < s.size()) {
        const std::string digits = s.substr(i + 1);
        if (s[i] != ':' || digits.empty() || digits.size() > 5 || !all_digits(digits)) return false;
        port = std::stoi(digits);
        if (port <= 0 || port >= 65536) return false;
    }
    if (bracket) {
        Ip ip;
        if (!parse_ip(inner, ip) || !ip.v6 || ip.scoped) return false;
        host = ip_text(ip);
        return true;
    }
    if (host.empty() || host.front() == '.' || host.back() == '.' || host.find("..") != std::string::npos) return false;
    host = canonical_host(host);
    return true;
}

#ifdef _WIN32
// The resolved path of a directory (symlinks followed), or "" when it is not one.
std::wstring final_path(HANDLE h) {
    std::wstring buf(512, L'\0');
    for (;;) {
        const DWORD n = GetFinalPathNameByHandleW(h, buf.data(), static_cast<DWORD>(buf.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        if (n == 0) return std::wstring();
        if (n < buf.size()) { buf.resize(n); break; }
        buf.resize(static_cast<size_t>(n) + 1);
    }
    if (buf.compare(0, 8, L"\\\\?\\UNC\\") == 0) return L"\\\\" + buf.substr(8);
    if (buf.compare(0, 4, L"\\\\?\\") == 0) return buf.substr(4);
    return buf;
}

constexpr DWORD kShareAll = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

// A handle that can only query attributes: opening a device this way has no side effects.
HANDLE open_attributes(const std::wstring& path) {
    return CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, kShareAll, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
}

class FileHandle {
public:
    explicit FileHandle(HANDLE h = INVALID_HANDLE_VALUE) : h_(h) {}
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;
    ~FileHandle() { if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_); }
    bool ok() const { return h_ != INVALID_HANDLE_VALUE; }
    HANDLE get() const { return h_; }
private:
    HANDLE h_;
};

enum class FileClass { Regular, Other, Error };

// A regular file: on a disk, and not a directory.
FileClass classify(HANDLE h, BY_HANDLE_FILE_INFORMATION& info) {
    if (GetFileType(h) != FILE_TYPE_DISK) return FileClass::Other;
    if (!GetFileInformationByHandle(h, &info)) return FileClass::Error;
    return (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? FileClass::Other : FileClass::Regular;
}

bool same_file(const BY_HANDLE_FILE_INFORMATION& a, const BY_HANDLE_FILE_INFORMATION& b) {
    return a.dwVolumeSerialNumber == b.dwVolumeSerialNumber && a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow;
}

// `path` is `root` or lies below it; the comparison ignores case.
bool within(const std::wstring& path, const std::wstring& root) {
    const std::wstring p = upper_w(path);
    std::wstring r = upper_w(root);
    if (p == r) return true;
    while (!r.empty() && r.back() == L'\\') r.pop_back();
    return p.size() > r.size() && p.compare(0, r.size(), r) == 0 && p[r.size()] == L'\\';
}

#else
// POSIX: the resolved path of a file or directory (symlinks followed, `..` removed), or "" when it does not exist.
std::string real_path(const std::string& path) {
    char* r = realpath(path.c_str(), nullptr);
    if (!r) return std::string();
    std::string out(r);
    std::free(r);
    return out;
}

// `path` is `root` or lies below it.
bool within(const std::string& path, const std::string& root) {
    std::string r = root;
    while (r.size() > 1 && r.back() == '/') r.pop_back();
    if (path == r) return true;
    if (r == "/") return path.size() > 1 && path[0] == '/';
    return path.size() > r.size() && path.compare(0, r.size(), r) == 0 && path[r.size()] == '/';
}

#endif
}  // namespace

bool policy_add_url_host(MediaPolicy& policy, const std::string& text, std::string& err) {
    std::string host;
    int port = 0;
    if (!parse_url_host_entry(text, host, port)) {
        err = "expected HOST or HOST:PORT, not " + shown(text);
        return false;
    }
    const std::pair<std::string, int> entry(host, port);
    if (std::find(policy.url_hosts.begin(), policy.url_hosts.end(), entry) == policy.url_hosts.end()) policy.url_hosts.push_back(entry);
    return true;
}

#ifdef _WIN32
bool policy_add_dir(MediaPolicy& policy, const std::string& text, std::string& err) {
    err = "'" + text + "' is not a folder";
    std::wstring w;
    if (text.empty() || !to_wide(text, w)) return false;
    FileHandle h(open_attributes(w));
    if (!h.ok()) return false;
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(h.get(), &info) || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return false;
    const std::string real = to_utf8(final_path(h.get()));
    if (real.empty()) return false;
    if (std::find(policy.dirs.begin(), policy.dirs.end(), real) == policy.dirs.end()) policy.dirs.push_back(real);
    err.clear();
    return true;
}

#else
bool policy_add_dir(MediaPolicy& policy, const std::string& text, std::string& err) {
    err = "'" + text + "' is not a folder";
    if (text.empty()) return false;
    const std::string real = real_path(text);
    struct stat st{};
    if (real.empty() || ::stat(real.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    if (std::find(policy.dirs.begin(), policy.dirs.end(), real) == policy.dirs.end()) policy.dirs.push_back(real);
    err.clear();
    return true;
}

#endif
MediaOrigin media_origin(const std::string& peer, const std::map<std::string, std::string>& headers, const MediaPolicy& policy) {
    MediaOrigin o;
    o.peer = peer;
    o.why = policy.remote_only ? "remote-only" : remote_reason(peer, headers);
    o.local = o.why.empty();
    return o;
}

bool base64_decode(const std::string& text, std::vector<uint8_t>& out) {
    out.clear();
    const size_t n = text.size();
    if (n % 4 != 0) return false;
    size_t pad = 0;
    if (n > 0 && text[n - 1] == '=') ++pad;
    if (n > 1 && text[n - 1] == '=' && text[n - 2] == '=') ++pad;
    auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    const size_t body = n - pad;
    for (size_t i = 0; i < body; ++i)
        if (value(text[i]) < 0) return false;
    out.reserve(n / 4 * 3);
    for (size_t i = 0; i < n; i += 4) {
        const size_t have = std::min<size_t>(4, body - i);
        uint32_t acc = 0;
        for (size_t k = 0; k < have; ++k) acc = (acc << 6) | static_cast<uint32_t>(value(text[i + k]));
        acc <<= 6 * (4 - have);
        out.push_back(static_cast<uint8_t>(acc >> 16));
        if (have > 2) out.push_back(static_cast<uint8_t>(acc >> 8));
        if (have > 3) out.push_back(static_cast<uint8_t>(acc));
    }
    return true;
}

namespace {
// ---------------------------------------------------------------------------------------------------------------------------------
// One read: its context and its messages
// ---------------------------------------------------------------------------------------------------------------------------------
struct Ctx {
    std::string noun;
    std::string usage;
    uint64_t cap = 0;
    MediaPolicy policy;
    MediaOrigin origin;
    double read_seconds = 60.0;
};

struct Result {
    bool ok = false;
    std::vector<uint8_t> data;
    std::string client;
    std::string log;
};

std::string rstrip(std::string s) {
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

std::string too_big(const Ctx& c) { return "the " + c.noun + " is larger than " + std::to_string(c.cap >> 20) + " MiB"; }

// A malformed source: the same text for the client and the log.
Result plain(const std::string& message) {
    Result r;
    r.client = r.log = message;
    return r;
}

const char* why_text(const std::string& why) {
    if (why == "peer") return "this client is not on the server's machine";
    if (why == "forwarded") return "the request came through a proxy";
    if (why == "headers") return "the request's headers are malformed";
    if (why == "host") return "the request's Host is not a loopback name";
    if (why == "origin") return "the request came from a web page";
    if (why == "remote-only") return "the server treats every client as remote (--image-remote-only)";
    return "the client's address is unknown";
}

// The policy refused a remote client. The text says nothing about the file or host it named.
Result refused(const Ctx& c, const std::string& what, const std::string& detail = std::string()) {
    Result r;
    r.client = std::string(kPolicy) + ": " + why_text(c.origin.why) + ", " + what + ". " + kDataWorks;
    r.log = rstrip(std::string(kPolicy) + ": peer=" + shown(c.origin.peer) + " why=" + c.origin.why + " " + detail);
    return r;
}

// A failure a remote client may be told: no source text in it.
Result failed(const Ctx& c, const std::string& message, const std::string& detail = std::string()) {
    Result r;
    r.client = message;
    r.log = rstrip(message + ": peer=" + shown(c.origin.peer) + " " + detail);
    return r;
}

// A local client's specific error: it names the source and the reason. The log, which other clients may read, does not.
Result local_failed(const Ctx& c, const std::string& message, const std::string& source, const std::string& reason = std::string()) {
    Result r;
    r.client = (reason.empty() ? message : message + " (" + reason + ")") + ": " + shown(source);
    r.log = message + ": peer=" + shown(c.origin.peer);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// data: URLs
// ---------------------------------------------------------------------------------------------------------------------------------
Result read_data(const Ctx& c, const std::string& source) {
    const size_t comma = source.find(',');
    if (comma == std::string::npos) return plain("a data: URL needs a comma before its payload");
    if (lower(source.substr(0, comma)).find(";base64") == std::string::npos) return plain("a data: URL must be base64");
    std::string payload;                                            // line-wrapped base64 is common
    payload.reserve(source.size() - comma);
    for (size_t i = comma + 1; i < source.size(); ++i)
        if (!is_space(source[i])) payload += source[i];
    if (payload.empty()) return plain("a data: URL's payload is empty");
    if (payload.size() > (c.cap + 2) / 3 * 4) return plain(too_big(c));      // checked before anything is decoded
    Result r;
    if (!base64_decode(payload, r.data)) return plain("a data: URL's payload is not valid base64");
    r.ok = true;
    return r;
}

#ifdef _WIN32
// ---------------------------------------------------------------------------------------------------------------------------------
// Watching the connections of one read, so that the deadline can end them from another thread
// ---------------------------------------------------------------------------------------------------------------------------------
class Watch {
public:
    void add(HINTERNET h) {
        std::lock_guard<std::mutex> lk(m_);
        if (closed_) WinHttpCloseHandle(h);
        else handles_.push_back(h);
    }
    // Closes one handle unless abort() already did.
    void release(HINTERNET h) {
        std::lock_guard<std::mutex> lk(m_);
        const auto it = std::find(handles_.begin(), handles_.end(), h);
        if (it == handles_.end()) return;
        handles_.erase(it);
        WinHttpCloseHandle(h);
    }
    // Ends every open handle: a call blocked on one returns with an error.
    void abort() {
        std::lock_guard<std::mutex> lk(m_);
        closed_ = true;
        for (auto it = handles_.rbegin(); it != handles_.rend(); ++it) WinHttpCloseHandle(*it);
        handles_.clear();
    }
    bool aborted() const {
        std::lock_guard<std::mutex> lk(m_);
        return closed_;
    }
private:
    mutable std::mutex m_;
    std::vector<HINTERNET> handles_;
    bool closed_ = false;
};

class HttpHandle {
public:
    HttpHandle(Watch& w, HINTERNET h) : w_(w), h_(h) { if (h_) w_.add(h_); }
    HttpHandle(const HttpHandle&) = delete;
    HttpHandle& operator=(const HttpHandle&) = delete;
    ~HttpHandle() { if (h_) w_.release(h_); }
    HINTERNET get() const { return h_; }
    explicit operator bool() const { return h_ != nullptr; }
private:
    Watch& w_;
    HINTERNET h_;
};

#else
// Watching one read, so that the deadline can end it from another thread (the POSIX file read checks the flag between chunks).
class Watch {
public:
    void abort() { closed_.store(true); }
    bool aborted() const { return closed_.load(); }
private:
    std::atomic<bool> closed_{false};
};

#endif
// ---------------------------------------------------------------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------------------------------------------------------------
std::string unquote(const std::string& s) {
    auto hex = [](char c) -> int {
        if (is_digit(c)) return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() &&hex(s[i + 1]) >= 0 && hex(s[i + 2]) >= 0) {
            out += static_cast<char>(hex(s[i + 1]) * 16 + hex(s[i + 2]));
            i += 2;
        } else {
            out += s[i];
        }
    }
    return out;
}

bool drive_prefix(const std::string& s, size_t at = 0) {
    return s.size() >= at + 3 && ((s[at] >= 'A' && s[at] <= 'Z') || (s[at] >= 'a' && s[at] <= 'z')) && s[at + 1] == ':' &&
           (s[at + 2] == '\\' || s[at + 2] == '/');
}

// The path of a file: URL. `file://C:/x`, which harnesses build by joining strings, reads as the drive path. Any other host after
// `file://` makes it false, unless `relative` reads that as a relative path.
bool file_url_path(const std::string& source, bool relative, bool decode, std::string& path) {
    std::string rest = source.substr(5);
    if (starts_with(rest, "//")) {
        rest = rest.substr(2);
        if (lower(rest.substr(0, 10)) == "localhost/") rest = rest.substr(9);
        else if (rest.compare(0, 1, "/") != 0 && !drive_prefix(rest) && !relative) return false;
    }
    path = decode ? unquote(rest) : rest;
    if (path.size() >= 4 && path[0] == '/' && drive_prefix(path, 1)) path.erase(0, 1);
    return true;
}

#ifdef _WIN32
// Forms a remote request may not name: anything but a plain `C:\...` path. UNC and device paths, drive-relative paths, alternate data
// streams, reserved device names and names Windows would silently rewrite.
bool windows_path_refused(const std::string& path) {
    static const char* const kReserved[] = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"};
    if (!drive_prefix(path)) return true;
    size_t pos = 3;
    while (pos <= path.size()) {
        size_t end = path.find_first_of("\\/", pos);
        if (end == std::string::npos) end = path.size();
        const std::string part = path.substr(pos, end - pos);
        pos = end + 1;
        if (part.empty() || part == "." || part == "..") continue;
        for (const char ch : part)
            if (std::strchr(":*?\"<>|", ch) || static_cast<unsigned char>(ch) < 0x20) return true;
        if (part.back() == '.' || part.back() == ' ') return true;
        std::string stem = upper(part.substr(0, part.find('.')));
        while (!stem.empty() && stem.back() == ' ') stem.pop_back();
        for (const char* r : kReserved)
            if (stem == r) return true;
        for (const char* dev : {"COM", "LPT"}) {
            if (stem.compare(0, 3, dev) != 0) continue;
            const std::string tail = stem.substr(3);
            if ((tail.size() == 1 && is_digit(tail[0])) || tail == "\xC2\xB9" || tail == "\xC2\xB2" || tail == "\xC2\xB3") return true;
        }
    }
    return false;
}

enum class ReadStatus { Ok, TooBig, Failed, Aborted };

// The bytes of an open regular file, at most the cap. A file that grew or reports no size is caught by reading past the cap.
ReadStatus read_handle(HANDLE h, uint64_t cap, const Watch& watch, std::vector<uint8_t>& out, DWORD& err) {
    LARGE_INTEGER size{};
    if (GetFileSizeEx(h, &size) && static_cast<uint64_t>(size.QuadPart) > cap) return ReadStatus::TooBig;
    out.clear();
    if (size.QuadPart > 0) out.reserve(static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(size.QuadPart), cap)) + 1);
    constexpr uint64_t kChunk = 1u << 20;
    uint64_t have = 0;
    for (;;) {
        if (watch.aborted()) return ReadStatus::Aborted;
        const uint64_t chunk = std::min<uint64_t>(kChunk, cap + 1 - have);
        if (chunk == 0) break;
        out.resize(static_cast<size_t>(have + chunk));
        DWORD got = 0;
        if (!ReadFile(h, out.data() + have, static_cast<DWORD>(chunk), &got, nullptr)) {
            err = GetLastError();
            return ReadStatus::Failed;
        }
        have += got;
        if (got == 0) break;
    }
    out.resize(static_cast<size_t>(have));
    return have > cap ? ReadStatus::TooBig : ReadStatus::Ok;
}

bool path_exists(const std::string& path) {
    std::wstring w;
    return to_wide(path, w) && GetFileAttributesW(w.c_str()) != INVALID_FILE_ATTRIBUTES;
}

// A file a local client names: any file this process can read.
Result read_local_file(const Ctx& c, const std::string& source, const Watch& watch) {
    std::string path = source;
    if (lower(source.substr(0, 6)) == "file:/") {
        file_url_path(source, true, true, path);
        if (source.find('%') != std::string::npos) {
            // percent-decoded, as a URL is; a client that joined "file://" and a path means a `%` in a name literally
            std::string literal;
            file_url_path(source, true, false, literal);
            if (!path_exists(path) && path_exists(literal)) path = literal;
        }
    }
    if (path.empty()) return plain(c.usage);
    std::wstring w;
    if (path.find('\0') != std::string::npos) return local_failed(c, "the " + c.noun + " file could not be read", path, "embedded null byte");
    if (!to_wide(path, w)) return local_failed(c, "the " + c.noun + " file could not be read", path, "the name is not valid UTF-8");

    // the type is checked before the file is opened for reading: opening a device can have side effects
    FileHandle probe(open_attributes(w));
    if (!probe.ok()) {
        const DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return local_failed(c, "the " + c.noun + " file does not exist", path);
        return local_failed(c, "the " + c.noun + " file could not be read", path, win_error_text(e));
    }
    BY_HANDLE_FILE_INFORMATION before{};
    const FileClass cls = classify(probe.get(), before);
    if (cls == FileClass::Other) return local_failed(c, "the " + c.noun + " path is not a regular file", path);
    if (cls == FileClass::Error) return local_failed(c, "the " + c.noun + " file could not be read", path, win_error_text(GetLastError()));

    FileHandle file(CreateFileW(w.c_str(), GENERIC_READ, kShareAll, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
    if (!file.ok()) return local_failed(c, "the " + c.noun + " file could not be read", path, win_error_text(GetLastError()));
    BY_HANDLE_FILE_INFORMATION after{};
    if (classify(file.get(), after) != FileClass::Regular || !same_file(before, after))
        return local_failed(c, "the " + c.noun + " file could not be read", path, "the path changed while it was opened");
    Result r;
    DWORD err = 0;
    switch (read_handle(file.get(), c.cap, watch, r.data, err)) {
        case ReadStatus::Ok: r.ok = true; return r;
        case ReadStatus::TooBig: return local_failed(c, too_big(c), path);
        case ReadStatus::Aborted: return local_failed(c, "the " + c.noun + " file could not be read", path, "the read was ended");
        case ReadStatus::Failed: break;
    }
    return local_failed(c, "the " + c.noun + " file could not be read", path, win_error_text(err));
}

// A file a remote request names: it must resolve under an --image-dir. Every refusal reads the same, whether the file exists or not,
// and nothing outside the directories is opened for reading. The check is on the resolved path: the path as named may reach the
// directory through a link.
Result read_allowed_file(const Ctx& c, const std::string& source, const Watch& watch) {
    if (c.policy.dirs.empty()) return refused(c, "so a file path needs --image-dir on the server", "kind=path");
    const Result no = refused(c, "and the path is not a file under the directories allowed with --image-dir", "kind=path");
    std::string path = source;
    if (lower(source.substr(0, 6)) == "file:/" && !file_url_path(source, false, true, path)) return no;
    std::wstring w;
    if (path.find('\0') != std::string::npos || windows_path_refused(path) || !to_wide(path, w)) return no;

    // the real path, after links and `..`: of the attribute-only handle of the file itself
    std::wstring real;
    {
        FileHandle probe(open_attributes(w));
        if (!probe.ok()) return no;
        real = final_path(probe.get());
    }
    if (real.empty()) return no;
    const std::wstring* root = nullptr;
    std::vector<std::wstring> roots;
    for (const std::string& d : c.policy.dirs) {
        std::wstring rw;
        if (to_wide(d, rw)) roots.push_back(rw);
    }
    for (const std::wstring& r : roots)
        if (within(real, r)) { root = &r; break; }
    if (!root || upper_w(real) == upper_w(*root)) return no;

    // opened by the real path; a component swapped for a link since the check shows in the handle's own final path
    FileHandle file(CreateFileW(real.c_str(), GENERIC_READ, kShareAll, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
    if (!file.ok()) return no;
    BY_HANDLE_FILE_INFORMATION info{};
    if (classify(file.get(), info) != FileClass::Regular) return no;
    if (!within(final_path(file.get()), *root)) return no;
    Result r;
    DWORD err = 0;
    switch (read_handle(file.get(), c.cap, watch, r.data, err)) {
        case ReadStatus::Ok: r.ok = true; return r;
        case ReadStatus::TooBig: return failed(c, too_big(c), "kind=path");
        default: return no;
    }
}

#else
enum class ReadStatus { Ok, TooBig, Failed, Aborted };

// The bytes of an open regular file, at most the cap. A file that grew or reports no size is caught by reading past the cap.
ReadStatus read_fd(int fd, uint64_t cap, const Watch& watch, std::vector<uint8_t>& out, int& err) {
    struct stat st{};
    if (::fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) > cap) return ReadStatus::TooBig;
    out.clear();
    if (st.st_size > 0) out.reserve(static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(st.st_size), cap)) + 1);
    constexpr uint64_t kChunk = 1u << 20;
    uint64_t have = 0;
    for (;;) {
        if (watch.aborted()) return ReadStatus::Aborted;
        const uint64_t chunk = std::min<uint64_t>(kChunk, cap + 1 - have);
        if (chunk == 0) break;
        out.resize(static_cast<size_t>(have + chunk));
        const ssize_t got = ::read(fd, out.data() + have, static_cast<size_t>(chunk));
        if (got < 0) {
            if (errno == EINTR) continue;
            err = errno;
            return ReadStatus::Failed;
        }
        have += static_cast<uint64_t>(got);
        if (got == 0) break;
    }
    out.resize(static_cast<size_t>(have));
    return have > cap ? ReadStatus::TooBig : ReadStatus::Ok;
}

bool path_exists(const std::string& path) { return ::access(path.c_str(), F_OK) == 0; }

// Opens a regular file for reading without side effects: a device or a pipe is refused before it is opened for reading (O_NONBLOCK, so a
// FIFO does not block the open), and the file read is the one that was checked (device and inode compared after the open).
int open_regular(const std::string& path, int& err, bool& not_regular) {
    not_regular = false;
    err = 0;
    struct stat before{};
    if (::stat(path.c_str(), &before) != 0) { err = errno; return -1; }
    if (!S_ISREG(before.st_mode)) { not_regular = true; return -1; }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) { err = errno; return -1; }
    struct stat after{};
    if (::fstat(fd, &after) != 0 || !S_ISREG(after.st_mode) || after.st_dev != before.st_dev || after.st_ino != before.st_ino) {
        ::close(fd);
        err = EAGAIN;
        return -1;
    }
    return fd;
}

// A file a local client names: any file this process can read.
Result read_local_file(const Ctx& c, const std::string& source, const Watch& watch) {
    std::string path = source;
    if (lower(source.substr(0, 6)) == "file:/") {
        file_url_path(source, true, true, path);
        if (source.find('%') != std::string::npos) {
            // percent-decoded, as a URL is; a client that joined "file://" and a path means a `%` in a name literally
            std::string literal;
            file_url_path(source, true, false, literal);
            if (!path_exists(path) && path_exists(literal)) path = literal;
        }
    }
    if (path.empty()) return plain(c.usage);
    if (path.find('\0') != std::string::npos) return local_failed(c, "the " + c.noun + " file could not be read", path, "embedded null byte");
    int e = 0;
    bool other = false;
    const int fd = open_regular(path, e, other);
    if (fd < 0) {
        if (other) return local_failed(c, "the " + c.noun + " path is not a regular file", path);
        if (e == ENOENT || e == ENOTDIR) return local_failed(c, "the " + c.noun + " file does not exist", path);
        return local_failed(c, "the " + c.noun + " file could not be read", path, e == EAGAIN ? std::string("the path changed while it was opened") : std::string(std::strerror(e)));
    }
    Result r;
    int err = 0;
    const ReadStatus st = read_fd(fd, c.cap, watch, r.data, err);
    ::close(fd);
    switch (st) {
        case ReadStatus::Ok: r.ok = true; return r;
        case ReadStatus::TooBig: return local_failed(c, too_big(c), path);
        case ReadStatus::Aborted: return local_failed(c, "the " + c.noun + " file could not be read", path, "the read was ended");
        case ReadStatus::Failed: break;
    }
    return local_failed(c, "the " + c.noun + " file could not be read", path, std::strerror(err));
}

// A file a remote request names: it must resolve under an --image-dir. Every refusal reads the same, whether the file exists or not,
// and nothing outside the directories is opened for reading. The check is on the resolved path (links and `..` followed).
Result read_allowed_file(const Ctx& c, const std::string& source, const Watch& watch) {
    if (c.policy.dirs.empty()) return refused(c, "so a file path needs --image-dir on the server", "kind=path");
    const Result no = refused(c, "and the path is not a file under the directories allowed with --image-dir", "kind=path");
    std::string path = source;
    if (lower(source.substr(0, 6)) == "file:/" && !file_url_path(source, false, true, path)) return no;
    if (path.empty() || path.find('\0') != std::string::npos) return no;
    const std::string real = real_path(path);
    if (real.empty()) return no;
    const std::string* root = nullptr;
    for (const std::string& d : c.policy.dirs)
        if (within(real, d)) { root = &d; break; }
    if (!root || real == *root) return no;
    int e = 0;
    bool other = false;
    const int fd = open_regular(real, e, other);   // opened by the real path
    if (fd < 0) return no;
    Result r;
    int err = 0;
    const ReadStatus st = read_fd(fd, c.cap, watch, r.data, err);
    ::close(fd);
    switch (st) {
        case ReadStatus::Ok: r.ok = true; return r;
        case ReadStatus::TooBig: return failed(c, too_big(c), "kind=path");
        default: return no;
    }
}

#endif
#ifdef _WIN32
// ---------------------------------------------------------------------------------------------------------------------------------
// http(s) URLs
// ---------------------------------------------------------------------------------------------------------------------------------
struct Outcome {
    enum Kind { Ok, Failed, Status, TooBig, Incomplete, NotPublic } kind = Failed;
    DWORD err = 0;
    int status = 0;
    bool reached = false;                   // a response arrived, so another address would not help
};

int ms_left(Clock::time_point deadline) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    return static_cast<int>(std::clamp<long long>(left, 1, 24 * 3600 * 1000));
}

// WinHTTP cannot be told which address to use for a name. An https fetch of a name therefore checks, once the response has begun,
// that the connection went to a public address (a name that re-resolved to a private one after the lookup leaks no data); the
// request itself has then been sent.
bool connected_to_public(HINTERNET req) {
    WINHTTP_CONNECTION_INFO info{};
    info.cbSize = sizeof(info);
    DWORD size = sizeof(info);
    if (!WinHttpQueryOption(req, WINHTTP_OPTION_CONNECTION_INFO, &info, &size)) return false;
    const auto* sa = reinterpret_cast<const sockaddr*>(&info.RemoteAddress);
    if (sa->sa_family == AF_INET) return is_public_v4(reinterpret_cast<const uint8_t*>(&reinterpret_cast<const sockaddr_in*>(sa)->sin_addr));
    if (sa->sa_family == AF_INET6) {
        const auto* a6 = reinterpret_cast<const sockaddr_in6*>(sa);
        return is_public_v6(a6->sin6_addr.u.Byte, a6->sin6_scope_id != 0);
    }
    return false;
}

struct GetOptions {
    bool remote = false;                    // no redirect, no cookies, no authentication, the target sent as written
    bool check_public = false;              // see connected_to_public
    std::wstring host_header;               // sent as the Host header when not empty
};

// One GET of `target` on `server`:`port`. The body goes to `body`, at most `cap` bytes.
Outcome http_get(Watch& watch, HINTERNET session, const std::wstring& server, int port, bool secure, const std::wstring& target,
                 const GetOptions& opt, uint64_t cap, Clock::time_point deadline, std::vector<uint8_t>& body) {
    Outcome out;
    HttpHandle conn(watch, WinHttpConnect(session, server.c_str(), static_cast<INTERNET_PORT>(port), 0));
    if (!conn) { out.err = GetLastError(); return out; }
    DWORD flags = secure ? WINHTTP_FLAG_SECURE : 0;
    if (opt.remote) flags |= WINHTTP_FLAG_ESCAPE_DISABLE | WINHTTP_FLAG_ESCAPE_DISABLE_QUERY;
    HttpHandle req(watch, WinHttpOpenRequest(conn.get(), L"GET", target.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags));
    if (!req) { out.err = GetLastError(); return out; }
    DWORD policy = opt.remote ? WINHTTP_OPTION_REDIRECT_POLICY_NEVER : WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(req.get(), WINHTTP_OPTION_REDIRECT_POLICY, &policy, sizeof(policy));
    if (opt.remote) {
        DWORD off = WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_AUTHENTICATION;
        WinHttpSetOption(req.get(), WINHTTP_OPTION_DISABLE_FEATURE, &off, sizeof(off));
    }
    const int t = ms_left(deadline);
    WinHttpSetTimeouts(req.get(), t, t, t, t);
    if (!opt.host_header.empty()) {
        const std::wstring line = L"Host: " + opt.host_header;
        WinHttpAddRequestHeaders(req.get(), line.c_str(), static_cast<DWORD>(line.size()), WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }
    if (!WinHttpSendRequest(req.get(), WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(req.get(), nullptr)) {
        out.err = GetLastError();
        return out;
    }
    out.reached = true;
    if (opt.check_public && !connected_to_public(req.get())) { out.kind = Outcome::NotPublic; return out; }
    DWORD status = 0, size = sizeof(status);
    if (!WinHttpQueryHeaders(req.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX)) {
        out.err = GetLastError();
        return out;
    }
    out.status = static_cast<int>(status);
    if (status < 200 || status > 299) { out.kind = Outcome::Status; return out; }

    bool has_length = false;
    uint64_t length = 0;
    wchar_t lenbuf[32] = {};
    size = sizeof(lenbuf);
    if (WinHttpQueryHeaders(req.get(), WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX, lenbuf, &size, WINHTTP_NO_HEADER_INDEX)) {
        has_length = true;
        length = std::wcstoull(lenbuf, nullptr, 10);
        if (length > cap) { out.kind = Outcome::TooBig; return out; }
    }
    body.clear();
    uint8_t buf[1 << 16];
    for (;;) {
        DWORD got = 0;
        if (!WinHttpReadData(req.get(), buf, sizeof(buf), &got)) { out.err = GetLastError(); return out; }
        if (got == 0) break;
        if (body.size() + got > cap) { out.kind = Outcome::TooBig; return out; }
        body.insert(body.end(), buf, buf + got);
    }
    if (has_length && body.size() != length) { out.kind = Outcome::Incomplete; return out; }
    out.kind = Outcome::Ok;
    return out;
}

// WinHTTP takes an IPv6 address in brackets, as in a URL.
std::wstring server_name(const std::string& host) { return widen_ascii(host.find(':') != std::string::npos ? "[" + host + "]" : host); }

bool loopback_name(const std::string& host) { return lower(host) == "localhost" || loopback_peer(host); }

// A URL a local client names: any host, redirects followed.
Result read_local_url(const Ctx& c, const std::string& source, Watch& watch, Clock::time_point deadline) {
    const std::string what = "the " + c.noun + " URL could not be read";
    std::wstring w;
    if (!to_wide(source.substr(0, source.find('#')), w)) return local_failed(c, what, source, "the URL is not valid UTF-8");
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwSchemeLength = uc.dwHostNameLength = uc.dwUserNameLength = uc.dwPasswordLength = uc.dwUrlPathLength = uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(w.c_str(), static_cast<DWORD>(w.size()), 0, &uc) || uc.dwHostNameLength == 0)
        return local_failed(c, what, source, "invalid URL");
    const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring target(uc.lpszUrlPath, uc.dwUrlPathLength);
    target.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (target.empty()) target = L"/";

    // the system's proxy settings, except for this machine's own names
    const bool direct = loopback_name(to_utf8(host));
    HINTERNET s = WinHttpOpen(widen_ascii(kUserAgent).c_str(), direct ? WINHTTP_ACCESS_TYPE_NO_PROXY : WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                              WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!s && !direct) s = WinHttpOpen(widen_ascii(kUserAgent).c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    HttpHandle session(watch, s);
    if (!session) return local_failed(c, what, source, win_error_text(GetLastError()));
    Result r;
    const Outcome o = http_get(watch, session.get(), host, uc.nPort, uc.nScheme == INTERNET_SCHEME_HTTPS, target, GetOptions(), c.cap, deadline, r.data);
    switch (o.kind) {
        case Outcome::Ok: r.ok = true; return r;
        case Outcome::TooBig: return local_failed(c, too_big(c), source);
        case Outcome::Status: return local_failed(c, "the " + c.noun + " URL answered HTTP " + std::to_string(o.status), source);
        case Outcome::Incomplete: return local_failed(c, what, source, "the response body was cut short");
        default: return local_failed(c, what, source, win_error_text(o.err));
    }
}

struct Addr {
    std::string text;
    bool is_public = false;
};

// The name's addresses, each once, in the resolver's order. False with the resolver's code in `err`.
bool resolve_host(const std::string& host, int port, std::vector<Addr>& out, int& err) {
    ensure_winsock();
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    err = getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res);
    if (err != 0) return false;
    for (const addrinfo* p = res; p; p = p->ai_next) {
        Addr a;
        if (p->ai_family == AF_INET) {
            const auto* sa = reinterpret_cast<const sockaddr_in*>(p->ai_addr);
            Ip ip;
            std::memcpy(ip.b, &sa->sin_addr, 4);
            a.text = ip_text(ip);
            a.is_public = is_public_v4(ip.b);
        } else if (p->ai_family == AF_INET6) {
            const auto* sa = reinterpret_cast<const sockaddr_in6*>(p->ai_addr);
            Ip ip;
            ip.v6 = true;
            std::memcpy(ip.b, &sa->sin6_addr, 16);
            a.text = ip_text(ip);
            a.is_public = is_public_v6(ip.b, sa->sin6_scope_id != 0);
        } else {
            continue;
        }
        const bool dup = std::any_of(out.begin(), out.end(), [&](const Addr& x) { return x.text == a.text; });
        if (!dup) out.push_back(a);
    }
    freeaddrinfo(res);
    return true;
}

// scheme://[userinfo@]host[:port][/path][?query][#fragment] as far as the policy needs it. False for a form the policy refuses.
struct ParsedUrl {
    bool secure = false;
    bool has_userinfo = false;
    std::string host;                       // lower case, without brackets
    int port = 0;                           // 0 = none given
    std::string target;                     // path and query, as written
};

bool parse_remote_url(const std::string& source, ParsedUrl& u) {
    const bool https = lower(source.substr(0, 8)) == "https://";
    u.secure = https;
    const std::string rest = source.substr(https ? 8 : 7);
    const size_t net_end = rest.find_first_of("/?#");
    const std::string netloc = rest.substr(0, net_end);
    std::string tail = net_end == std::string::npos ? std::string() : rest.substr(net_end);
    tail = tail.substr(0, tail.find('#'));
    u.target = tail.empty() ? "/" : tail[0] == '?' ? "/" + tail : tail;
    const size_t at = netloc.rfind('@');
    u.has_userinfo = at != std::string::npos;
    const std::string info = at == std::string::npos ? netloc : netloc.substr(at + 1);
    std::string port_text;
    if (info.find('[') != std::string::npos || info.find(']') != std::string::npos) {
        const size_t close = info.find(']');
        if (info[0] != '[' || close == std::string::npos) return false;
        u.host = lower(info.substr(1, close - 1));
        const std::string after = info.substr(close + 1);
        if (!after.empty()) {
            if (after[0] != ':') return false;
            port_text = after.substr(1);
        }
    } else {
        const size_t colon = info.find(':');
        u.host = lower(info.substr(0, colon));
        if (colon != std::string::npos) port_text = info.substr(colon + 1);
    }
    if (!port_text.empty()) {
        if (!all_digits(port_text) || port_text.size() > 5) return false;
        u.port = std::stoi(port_text);
        if (u.port <= 0 || u.port > 65535) return false;
    }
    return true;
}

// Why the system did not do it: its number, which stays in the clean copy of the log, and its words.
std::string reason_of(DWORD code) { return " OS error " + std::to_string(code) + " reason=" + shown(win_error_text(code)); }

// A URL a remote request names: exactly an allowed host and port. A name must resolve to public addresses only, and an http
// connection goes to those addresses, with the name in the Host header. An IP literal the operator named is taken as written. No
// proxy, no redirect, no credentials.
//
// Limit: WinHTTP cannot pin a TLS connection to an address while keeping the host name for SNI and the certificate check, so an https
// fetch of a name connects through WinHTTP's own lookup. A name that answers differently the second time (DNS rebinding) can have the
// request sent to a private address; the response is then dropped unread (connected_to_public), the request is not undone.
Result read_allowed_url(const Ctx& c, const std::string& source, Watch& watch, Clock::time_point deadline) {
    ParsedUrl u;
    const bool parsed = parse_remote_url(source, u);
    const std::string host_log = parsed ? shown(u.host) : "''";
    const Result no = refused(c, c.policy.url_hosts.empty() ? "so an http(s) URL needs --image-url-host HOST on the server"
                                                              : "and the URL's host and port are not among those allowed with --image-url-host",
                              "kind=url host=" + host_log);
    for (const char ch : source)
        if (static_cast<unsigned char>(ch) < 0x21 || static_cast<unsigned char>(ch) > 0x7E || ch == '\\') return no;
    if (!parsed || u.has_userinfo || u.host.empty()) return no;
    const std::string host = canonical_host(u.host);
    const int def = u.secure ? 443 : 80;
    const int port = u.port ? u.port : def;
    const bool allowed = std::any_of(c.policy.url_hosts.begin(), c.policy.url_hosts.end(),
                                     [&](const std::pair<std::string, int>& e) { return e.first == host && (e.second ? e.second : def) == port; });
    if (!allowed) return no;

    Result fetch_failed = failed(c, "the " + c.noun + " URL could not be fetched", "host=" + shown(host));
    std::vector<Addr> addresses;
    const bool literal = is_ip_literal(host);
    if (literal) {
        addresses.push_back(Addr{host, true});
    } else {
        int err = 0;
        if (!resolve_host(host, port, addresses, err)) {
            fetch_failed.log += reason_of(static_cast<DWORD>(err));
            return fetch_failed;
        }
        const bool all_public = !addresses.empty() && std::all_of(addresses.begin(), addresses.end(), [](const Addr& a) { return a.is_public; });
        if (!all_public) {
            Result r;
            r.client = std::string(kPolicy) + ": the allowed host " + shown(host) + " resolves to a non-public address; name the address itself in "
                       "--image-url-host to allow it. " + kDataWorks;
            r.log = std::string(kPolicy) + ": peer=" + shown(c.origin.peer) + " host=" + shown(host) + " non-public";
            return r;
        }
    }

    GetOptions opt;
    opt.remote = true;
    opt.host_header = server_name(host) + (port == def ? L"" : L":" + std::to_wstring(port));
    const std::wstring target = widen_ascii(u.target);
    HttpHandle session(watch, WinHttpOpen(widen_ascii(kUserAgent).c_str(), WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session) {
        fetch_failed.log += reason_of(GetLastError());
        return fetch_failed;
    }
    Result r;
    Outcome o;
    if (u.secure) {
        opt.check_public = !literal;
        o = http_get(watch, session.get(), server_name(host), port, true, target, opt, c.cap, deadline, r.data);
    } else {
        for (const Addr& a : addresses) {                           // the checked addresses only, each tried until one answers
            o = http_get(watch, session.get(), server_name(a.text), port, false, target, opt, c.cap, deadline, r.data);
            if (o.reached || watch.aborted() || Clock::now() >= deadline) break;
        }
    }
    switch (o.kind) {
        case Outcome::Ok: r.ok = true; return r;
        case Outcome::TooBig: return failed(c, too_big(c), "host=" + shown(host));
        case Outcome::NotPublic: {
            Result n;
            n.client = std::string(kPolicy) + ": the allowed host " + shown(host) + " resolves to a non-public address; name the address itself in "
                       "--image-url-host to allow it. " + kDataWorks;
            n.log = std::string(kPolicy) + ": peer=" + shown(c.origin.peer) + " host=" + shown(host) + " non-public";
            return n;
        }
        case Outcome::Status:
            if (o.status >= 300 && o.status < 400) {
                Result n;
                n.client = std::string(kPolicy) + ": the " + c.noun + " URL redirected, and redirects are not followed for this client; name the "
                           "final URL's host with --image-url-host on the server. " + kDataWorks;
                n.log = std::string(kPolicy) + ": peer=" + shown(c.origin.peer) + " redirect=" + std::to_string(o.status) + " host=" + shown(host);
                return n;
            }
            return failed(c, "the " + c.noun + " URL answered HTTP " + std::to_string(o.status), "host=" + shown(host));
        case Outcome::Incomplete:
            fetch_failed.log += " reason=" + shown("the response body was cut short");
            return fetch_failed;
        default:
            fetch_failed.log += reason_of(o.err);
            return fetch_failed;
    }
}

#else
// http(s) sources: not available in the Linux build (the Windows build fetches them with WinHTTP). data: URLs and files work.
Result read_local_url(const Ctx& c, const std::string& source, Watch&, Clock::time_point) {
    return local_failed(c, "the " + c.noun + " could not be fetched", source, "http(s) sources are not supported on this platform; use a data: URL or a file path");
}

Result read_allowed_url(const Ctx& c, const std::string&, Watch&, Clock::time_point) {
    return refused(c, "and http(s) sources are not supported on this platform", "kind=url");
}

#endif
// ---------------------------------------------------------------------------------------------------------------------------------
// The one entry
// ---------------------------------------------------------------------------------------------------------------------------------
using ReadFn = std::function<Result(Watch&, Clock::time_point)>;

// `read` on its own thread with a deadline, whatever blocks it. A slow host's connection is ended at the deadline, so its thread ends
// too. A name lookup or a dead network mount cannot be ended: that thread stays until the system gives up, and the request goes on.
Result bounded(const Ctx& c, const std::string& source, ReadFn read) {
    struct State {
        std::mutex m;
        std::condition_variable cv;
        bool done = false;
        Result res;
        Watch watch;
    };
    const auto st = std::make_shared<State>();
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(c.read_seconds));
    const std::string noun = c.noun;
    std::thread([st, read, deadline, noun] {
        Result r;
        try {
            r = read(st->watch, deadline);
        } catch (...) {
            r = plain("the " + noun + " could not be read");
        }
        st->watch.abort();
        {
            std::lock_guard<std::mutex> lk(st->m);
            st->res = std::move(r);
            st->done = true;
        }
        st->cv.notify_all();
    }).detach();
    std::unique_lock<std::mutex> lk(st->m);
    if (st->cv.wait_until(lk, deadline, [&] { return st->done; })) return std::move(st->res);
    lk.unlock();
    st->watch.abort();
    char secs[32];
    std::snprintf(secs, sizeof(secs), "%.0f", c.read_seconds);
    const std::string message = "the " + c.noun + " source did not answer within " + secs + " s";
    Result r;
    r.client = c.origin.local ? message + ": " + shown(source) : message;
    r.log = message + ": peer=" + shown(c.origin.peer);
    return r;
}

// A scheme of two letters at least followed by `://` (`c://x` is a drive).
bool scheme_like(const std::string& low) {
    if (low.empty() || !(low[0] >= 'a' && low[0] <= 'z')) return false;
    size_t i = 1;
    while (i < low.size() && ((low[i] >= 'a' && low[i] <= 'z') || is_digit(low[i]) || low[i] == '+' || low[i] == '.' || low[i] == '-')) ++i;
    return i >= 2 && low.compare(i, 3, "://") == 0;
}

Result dispatch(const Ctx& c, const std::string& source) {
    if (source.empty()) return plain(c.usage);
    const std::string low = lower(source.substr(0, 32));
    if (starts_with(low, "data:")) return read_data(c, source);
    if (starts_with(low, "http://") || starts_with(low, "https://")) {
        if (c.origin.local) return bounded(c, source, [c, source](Watch& w, Clock::time_point d) { return read_local_url(c, source, w, d); });
        return bounded(c, source, [c, source](Watch& w, Clock::time_point d) { return read_allowed_url(c, source, w, d); });
    }
    if (scheme_like(low) && !starts_with(low, "file://")) return plain(c.usage);
    if (c.origin.local) return bounded(c, source, [c, source](Watch& w, Clock::time_point) { return read_local_file(c, source, w); });
    return bounded(c, source, [c, source](Watch& w, Clock::time_point) { return read_allowed_file(c, source, w); });
}

}  // namespace

bool read_media_source(const std::string& source, MediaKind kind, const MediaPolicy& policy, const MediaOrigin& origin,
                       const MediaLimits& limits, std::vector<uint8_t>& out, std::string& err_client, std::string& err_log) {
    Ctx c;
    c.noun = kind == MediaKind::Image ? "image" : "video";
    c.usage = "a" + std::string(kind == MediaKind::Image ? "n image" : " video") + " must be a data: URL, an http(s) URL or a local file path";
    c.cap = kind == MediaKind::Image ? limits.max_bytes_image : limits.max_bytes_video;
    c.policy = policy;
    c.origin = origin;
    c.read_seconds = limits.read_seconds;
    Result r = dispatch(c, source);
    if (r.ok) {
        out = std::move(r.data);
        err_client.clear();
        err_log.clear();
        return true;
    }
    out.clear();
    err_client = std::move(r.client);
    err_log = std::move(r.log);
    return false;
}

}  // namespace bfuzed
