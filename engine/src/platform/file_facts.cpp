#include "platform/file_facts.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>

#ifdef _WIN32
#include "platform/os.hpp"
#include <shellapi.h>
#include <winioctl.h>
#pragma comment(lib, "shell32.lib")
#else
#include <cctype>
#include <cerrno>
#include <csignal>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <pwd.h>
#include <spawn.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/wait.h>
#include <ctime>
#include <unistd.h>
#endif

namespace bfuzed::files {
namespace fs = std::filesystem;

namespace {
fs::path path_of(std::string_view text) { return fs::path(std::u8string(text.begin(), text.end())); }
std::string text_of(const fs::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

#ifdef _WIN32
constexpr char kSlash = '\\';
bool slash(char c) { return c == '\\' || c == '/'; }

std::wstring wide(std::string_view s) {
    std::wstring w(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
    return w;
}
std::string narrow(std::wstring_view w) {
    std::string s(static_cast<size_t>(WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), static_cast<int>(s.size()), nullptr, nullptr);
    return s;
}
std::wstring name_for(const std::string& path) { return wide(for_system(path)); }

struct Handle {
    HANDLE h = INVALID_HANDLE_VALUE;
    explicit Handle(HANDLE x) : h(x) {}
    ~Handle() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    explicit operator bool() const { return h != INVALID_HANDLE_VALUE; }
};
constexpr DWORD kShareAll = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
constexpr DWORD kCloud = FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_OFFLINE;

uint64_t both(DWORD high, DWORD low) { return (uint64_t{high} << 32) | low; }

bool drive_is_there(const std::string& path) {
    return path.size() < 2 || path[1] != ':' || GetDriveTypeW(wide(path.substr(0, 2) + "\\").c_str()) != DRIVE_NO_ROOT_DIR;
}

Trouble trouble_of(DWORD e, const std::string& path) {
    switch (e) {
        case ERROR_SUCCESS: return Trouble::None;
        case ERROR_FILE_NOT_FOUND: case ERROR_PATH_NOT_FOUND: case ERROR_INVALID_NAME: case ERROR_BAD_PATHNAME: case ERROR_DIRECTORY: case ERROR_BAD_NET_NAME: case ERROR_FILENAME_EXCED_RANGE:
            return drive_is_there(path) ? Trouble::NotThere : Trouble::Away;
        case ERROR_INVALID_DRIVE: case ERROR_NOT_READY: case ERROR_WRONG_DISK: case ERROR_DEV_NOT_EXIST: case ERROR_NO_SUCH_DEVICE: case ERROR_NO_MEDIA_IN_DRIVE: case ERROR_DEVICE_NOT_CONNECTED:
        case ERROR_UNRECOGNIZED_VOLUME: case ERROR_FILE_INVALID: case ERROR_DEVICE_REMOVED: case ERROR_UNRECOGNIZED_MEDIA: case ERROR_GEN_FAILURE: case 0x80310000u:             // the last one: locked by BitLocker
            return Trouble::Away;
        case ERROR_BAD_NETPATH: case ERROR_REM_NOT_LIST: case ERROR_NETWORK_BUSY: case ERROR_UNEXP_NET_ERR: case ERROR_NETNAME_DELETED: case ERROR_SEM_TIMEOUT: case ERROR_NO_NET_OR_BAD_PATH:
        case ERROR_NETWORK_UNREACHABLE: case ERROR_HOST_UNREACHABLE: case ERROR_PORT_UNREACHABLE: case ERROR_CONNECTION_REFUSED: case ERROR_NO_NETWORK: case ERROR_CONNECTION_UNAVAIL: case ERROR_OPERATION_ABORTED:
        case ERROR_CONNECTION_ABORTED: case ERROR_BAD_NET_RESP: case ERROR_REQUEST_ABORTED: case ERROR_HOST_DOWN: case ERROR_TIMEOUT:
            return Trouble::NoAnswer;
        case ERROR_ACCESS_DENIED: case ERROR_NETWORK_ACCESS_DENIED: case ERROR_LOGON_FAILURE: case ERROR_ACCOUNT_RESTRICTION: case ERROR_PASSWORD_EXPIRED: case ERROR_INVALID_PASSWORD: case ERROR_SESSION_CREDENTIAL_CONFLICT:
        case ERROR_LOGON_TYPE_NOT_GRANTED: case ERROR_NO_SUCH_USER: case ERROR_PRIVILEGE_NOT_HELD:
            return Trouble::NoRight;
        case ERROR_SHARING_VIOLATION: case ERROR_LOCK_VIOLATION: case ERROR_USER_MAPPED_FILE: return Trouble::Held;
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_DISK_QUOTA_EXCEEDED: return Trouble::Full;
        default: return Trouble::Other;
    }
}

bool leads_on(DWORD attributes, DWORD tag) { return (attributes & FILE_ATTRIBUTE_REPARSE_POINT) && IsReparseTagNameSurrogate(tag); }      // links and mounted drives; not files that are packed or kept in a cloud
#else
constexpr char kSlash = '/';
bool slash(char c) { return c == '/'; }

const std::string& sys(const std::string& path) { return path; }                            // as the system finds it: every name is good as it is

Trouble trouble_of(int e) {
    switch (e) {
        case 0: return Trouble::None;
        case ENOENT: case ENOTDIR: case ELOOP: case ENAMETOOLONG: return Trouble::NotThere;
        case EACCES: case EPERM: case EROFS: return Trouble::NoRight;
        case ENODEV: case ENXIO: case ENOMEDIUM: return Trouble::Away;
        case ENOTCONN: case ESTALE: case EHOSTDOWN: case EHOSTUNREACH: case ETIMEDOUT: case ECONNREFUSED: case ECONNABORTED: case ENETUNREACH: case EREMOTEIO: return Trouble::NoAnswer;
        case ETXTBSY: case EBUSY: case EAGAIN: return Trouble::Held;
        case ENOSPC: case EDQUOT: return Trouble::Full;
        default: return Trouble::Other;
    }
}

struct Mount { std::string at, system, source, id; };
std::string plain(const std::string& s) {                     // the table of the mounts writes blanks as \040
    std::string r;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 3 < s.size()) r += static_cast<char>((s[i + 1] - '0') * 64 + (s[i + 2] - '0') * 8 + (s[i + 3] - '0')), i += 3;
        else r += s[i];
    }
    return r;
}
std::vector<Mount> mounts() {
    std::vector<Mount> all;
    std::ifstream f("/proc/self/mountinfo");
    for (std::string line; std::getline(f, line);) {
        std::istringstream in(line);
        std::string number, parent, device, root, at, x;
        in >> number >> parent >> device >> root >> at;
        while (in >> x && x != "-") {}
        Mount m;
        in >> m.system >> m.source;
        m.at = plain(at);
        m.source = plain(m.source);
        m.id = device;
        all.push_back(std::move(m));
    }
    return all;
}
const Mount* mount_of(const std::vector<Mount>& all, const std::string& path) {
    const Mount* best = nullptr;
    for (const Mount& m : all)                                // of two on the same place the later one is on top
        if (inside(path, m.at) && (!best || m.at.size() >= best->at.size())) best = &m;
    return best;
}
bool network_system(const std::string& s) {
    static constexpr std::string_view kNames[] = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "fuse.rclone", "fuse.s3fs", "fuse.glusterfs", "ceph", "glusterfs", "afs", "ncpfs", "davfs", "fuse.davfs2", "afpfs", "lustre", "gfs2", "ocfs2"};
    return std::find(std::begin(kNames), std::end(kNames), s) != std::end(kNames);
}
#endif

std::string blanks_off(std::string s) {
    const auto blank = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && blank(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t i = 0;
    while (i < s.size() && blank(static_cast<unsigned char>(s[i]))) ++i;
    return s.substr(i);
}

std::string percent_off(const std::string& s) {               // of an address: %20
    const auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
    std::string r;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && digit(s[i + 1]) >= 0 && digit(s[i + 2]) >= 0) r += static_cast<char>(digit(s[i + 1]) * 16 + digit(s[i + 2])), i += 2;
        else r += s[i];
    }
    return r;
}

std::string user_home() {
#ifdef _WIN32
    std::wstring v(GetEnvironmentVariableW(L"USERPROFILE", nullptr, 0), L'\0');
    v.resize(v.empty() ? 0 : GetEnvironmentVariableW(L"USERPROFILE", v.data(), static_cast<DWORD>(v.size())));
    return narrow(v);
#else
    if (const char* h = std::getenv("HOME"); h && *h) return h;
    const passwd* p = ::getpwuid(::getuid());
    return p && p->pw_dir ? p->pw_dir : "";
#endif
}

// How long the part of a path is that names its drive: "D:\" 3, "\\nas\ai" 8, "/" 1.
size_t root_length(const std::string& p) {
#ifdef _WIN32
    if (p.size() > 2 && slash(p[0]) && slash(p[1])) {
        const size_t server = p.find('\\', 2), share = server == std::string::npos ? server : p.find('\\', server + 1);
        return std::min(share, p.size());
    }
    return p.size() > 2 && p[1] == ':' && slash(p[2]) ? 3 : p.size() == 2 && p[1] == ':' ? 2 : 0;
#else
    return !p.empty() && p[0] == '/' ? 1 : 0;
#endif
}

}  // namespace

Trouble last_trouble() {
#ifdef _WIN32
    return trouble_of(GetLastError(), {});
#else
    return trouble_of(errno);
#endif
}

#ifdef _WIN32
static std::string words_of(DWORD e) {
    wchar_t* text = nullptr;
    const DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, e, MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US), reinterpret_cast<wchar_t*>(&text), 0, nullptr);
    std::string s = n ? narrow(std::wstring_view(text, n)) : std::string();
    if (text) LocalFree(text);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s;
}
#endif

std::string last_words() {
#ifdef _WIN32
    const DWORD e = GetLastError();
    const std::string s = words_of(e);
    return (s.empty() ? "error" : s) + " (" + std::to_string(e) + ")";
#else
    const int e = errno;
    return std::string(std::strerror(e)) + " (" + std::to_string(e) + ")";
#endif
}

std::string system_error(const std::error_code& error) {
#ifdef _WIN32
    const std::string words = error.category() == std::system_category() ? words_of(static_cast<DWORD>(error.value())) : error.message();
#else
    const std::string words = error.message();
#endif
    return "error " + std::to_string(error.value()) + (words.empty() ? "" : ": " + words);
}

std::string for_system(const std::string& path) {
#ifdef _WIN32
    if (path.compare(0, 4, "\\\\?\\") == 0 || path.compare(0, 4, "\\\\.\\") == 0) return path;
    if (path.size() < 248 || wide(path).size() < 248) return path;                          // a folder needs room for a short name behind it
    const std::string p = text_of(path_of(path).lexically_normal().make_preferred());
    return p.compare(0, 2, "\\\\") == 0 ? "\\\\?\\UNC" + p.substr(1) : "\\\\?\\" + p;
#else
    return path;
#endif
}

std::string current_folder() {
    std::error_code ec;
    return text_of(fs::current_path(ec));
}

std::string understood(std::string_view typed, const std::string& from) {
    std::string s = blanks_off(std::string(typed));
    for (const auto& [open, close] : {std::pair<std::string_view, std::string_view>{"\"", "\""}, {"'", "'"}, {"\u201c", "\u201d"}})
        if (s.size() > open.size() + close.size() && s.compare(0, open.size(), open) == 0 && s.compare(s.size() - close.size(), close.size(), close) == 0) s = blanks_off(s.substr(open.size(), s.size() - open.size() - close.size()));
    if (s.compare(0, 7, "file://") == 0) {
        s = percent_off(s.substr(7));
#ifdef _WIN32
        if (s.size() > 2 && s[0] == '/' && s[2] == ':') s.erase(0, 1);                      // file:///D:/x
        else if (!s.empty() && s[0] != '/') s = "//" + s;                                   // file://nas/ai/x
#endif
    }
    if (s == "~" || s.compare(0, 2, "~/") == 0 || s.compare(0, 2, "~\\") == 0) s = user_home() + s.substr(1);
#ifdef _WIN32
    if (s.find('%') != std::string::npos) {                   // %USERPROFILE%\models
        const std::wstring w = wide(s);
        std::wstring v(ExpandEnvironmentStringsW(w.c_str(), nullptr, 0), L'\0');
        const DWORD n = v.empty() ? 0 : ExpandEnvironmentStringsW(w.c_str(), v.data(), static_cast<DWORD>(v.size()));
        if (n > 1 && n <= v.size()) s = narrow(std::wstring_view(v.data(), n - 1));
    }
    if (s.compare(0, 8, "\\\\?\\UNC\\") == 0) s = "\\\\" + s.substr(8);
    else if (s.compare(0, 4, "\\\\?\\") == 0) s.erase(0, 4);
    if (s.size() == 2 && s[1] == ':') s += '\\';
#endif
    if (s.empty() || s.find('\0') != std::string::npos) return {};
    fs::path p = path_of(s);
    if (!from.empty() && !p.is_absolute()) p = path_of(from) / p;
    if (!p.is_absolute()) return {};
    s = text_of(p.lexically_normal().make_preferred());
    while (s.size() > root_length(s) && slash(s.back())) s.pop_back();
#ifdef _WIN32
    if (s.size() > 1 && s[1] == ':' && s[0] >= 'a' && s[0] <= 'z') s[0] = static_cast<char>(s[0] - 'a' + 'A');
#endif
    return s;
}

std::string folder_of(const std::string& path) {
    const size_t root = root_length(path), at = path.find_last_of(kSlash);
    if (path.size() <= root || at == std::string::npos) return {};
    return path.substr(0, at < root ? root : at);
}
std::string name_of(const std::string& path) {
    const size_t at = path.find_last_of(kSlash);
    return at == std::string::npos ? path : path.substr(at + 1);
}
std::string join(const std::string& folder, const std::string& name) { return folder.empty() || slash(folder.back()) ? folder + name : folder + kSlash + name; }

bool same_path(const std::string& a, const std::string& b) {
#ifdef _WIN32
    const auto low = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; };
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && !((a[i] | b[i]) & 0x80)) {                // plain letters need no help
        if (low(a[i]) != low(b[i])) return false;
        ++i;
    }
    if (i == n) return a.size() == b.size();
    const std::wstring x = wide(std::string_view(a).substr(i)), y = wide(std::string_view(b).substr(i));                  // the system knows which of the others belong together
    return CompareStringOrdinal(x.c_str(), static_cast<int>(x.size()), y.c_str(), static_cast<int>(y.size()), TRUE) == CSTR_EQUAL;
#else
    return a == b;
#endif
}

bool inside(const std::string& path, const std::string& folder) {
    if (folder.empty() || path.size() < folder.size()) return false;
    if (path.size() > folder.size() && !slash(folder.back()) && !slash(path[folder.size()])) return false;
    return path.compare(0, folder.size(), folder) == 0 || same_path(path.substr(0, folder.size()), folder);
}

std::string link_between(const std::string& folder, const std::string& path) {
    if (!inside(path, folder)) return {};
    for (size_t at = folder.size() + 1; at < path.size();) {
        const size_t next = std::min(path.find(kSlash, at), path.size());
        const std::string here = path.substr(0, next);
        if (is_link(here)) return here;
        at = next + 1;
    }
    return {};
}

Trouble make_folder(const std::string& path) {
    std::error_code ec;
#ifdef _WIN32
    fs::create_directories(name_for(path), ec);
#else
    fs::create_directories(path_of(sys(path)), ec);
#endif
    Facts f;
    const Trouble t = facts(path, f);
    return t != Trouble::None ? t : f.folder ? Trouble::None : Trouble::Other;
}

// ---------------------------------------------------------------------------------------------------------------------
#ifdef _WIN32

Trouble facts(const std::string& path, Facts& out) {
    out = {};
    const std::wstring name = name_for(path);
    WIN32_FILE_ATTRIBUTE_DATA a{};
    if (!GetFileAttributesExW(name.c_str(), GetFileExInfoStandard, &a) && GetLastError() != ERROR_SHARING_VIOLATION) return trouble_of(GetLastError(), path);
    out.cloud = (a.dwFileAttributes & kCloud) != 0;
    const Handle f(CreateFileW(name.c_str(), FILE_READ_ATTRIBUTES, kShareAll, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | (out.cloud ? FILE_FLAG_OPEN_REPARSE_POINT : 0), nullptr));
    if (!f) return trouble_of(GetLastError(), path);
    BY_HANDLE_FILE_INFORMATION i{};
    if (!GetFileInformationByHandle(f.h, &i)) return trouble_of(GetLastError(), path);
    out.folder = (i.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    out.file = !out.folder;
    out.read_only = (i.dwFileAttributes & FILE_ATTRIBUTE_READONLY) != 0;
    out.bytes = both(i.nFileSizeHigh, i.nFileSizeLow);
    out.time = both(i.ftLastWriteTime.dwHighDateTime, i.ftLastWriteTime.dwLowDateTime);
    out.names = std::max<DWORD>(1, i.nNumberOfLinks);
    FILE_ID_INFO id{};
    if (GetFileInformationByHandleEx(f.h, FileIdInfo, &id, sizeof id)) {
        out.data.volume = id.VolumeSerialNumber;
        std::memcpy(out.data.id.data(), id.FileId.Identifier, 16);
    } else {                                                  // FAT, some servers
        out.data.volume = i.dwVolumeSerialNumber;
        const uint64_t index = both(i.nFileIndexHigh, i.nFileIndexLow);
        std::memcpy(out.data.id.data(), &index, 8);
    }
    return Trouble::None;
}

bool is_link(const std::string& path) {
    WIN32_FIND_DATAW d{};
    const HANDLE h = FindFirstFileW(name_for(path).c_str(), &d);
    if (h == INVALID_HANDLE_VALUE) return false;
    FindClose(h);
    return leads_on(d.dwFileAttributes, d.dwReserved0);
}

std::string real_path(const std::string& path) {
    const Handle f(CreateFileW(name_for(path).c_str(), FILE_READ_ATTRIBUTES, kShareAll, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    if (!f) return {};
    std::wstring w(1024, L'\0');
    DWORD n = GetFinalPathNameByHandleW(f.h, w.data(), static_cast<DWORD>(w.size()), 0);
    if (n >= w.size()) w.resize(n + 1), n = GetFinalPathNameByHandleW(f.h, w.data(), static_cast<DWORD>(w.size()), 0);
    return n ? understood(narrow(std::wstring_view(w.data(), n))) : std::string();
}

double seconds_since(uint64_t time) {
    FILETIME now{};
    GetSystemTimeAsFileTime(&now);
    return (static_cast<double>(both(now.dwHighDateTime, now.dwLowDateTime)) - static_cast<double>(time)) / 1e7;
}

Trouble list(const std::string& folder, std::vector<Entry>& out) {
    out.clear();
    WIN32_FIND_DATAW d{};
    std::wstring name = name_for(folder);
    if (name.back() != L'\\') name += L'\\';
    const HANDLE h = FindFirstFileExW((name + L'*').c_str(), FindExInfoBasic, &d, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        return e == ERROR_FILE_NOT_FOUND && drive_is_there(folder) ? Trouble::None : trouble_of(e, folder);                // the root of an empty drive has not even "."
    }
    DWORD e = ERROR_SUCCESS;
    do {
        if (d.cFileName[0] == L'.' && (d.cFileName[1] == 0 || (d.cFileName[1] == L'.' && d.cFileName[2] == 0))) continue;
        Entry x;
        x.name = narrow(d.cFileName);
        x.folder = (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        x.link = leads_on(d.dwFileAttributes, d.dwReserved0);
        x.hidden = (d.dwFileAttributes & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM)) || x.name[0] == '.' || x.name[0] == '$';
        x.cloud = (d.dwFileAttributes & kCloud) != 0;
        if (!x.link) x.bytes = both(d.nFileSizeHigh, d.nFileSizeLow), x.time = both(d.ftLastWriteTime.dwHighDateTime, d.ftLastWriteTime.dwLowDateTime);
        out.push_back(std::move(x));
    } while (FindNextFileW(h, &d) || ((e = GetLastError()), false));
    FindClose(h);
    return e == ERROR_NO_MORE_FILES || e == ERROR_SUCCESS ? Trouble::None : trouble_of(e, folder);
}

Trouble Reader::open(const std::string& path) {
    close();
    const HANDLE h = CreateFileW(name_for(path).c_str(), GENERIC_READ, kShareAll, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return trouble_of(GetLastError(), path);
    h_ = h;
    return Trouble::None;
}
bool Reader::read(uint64_t at, void* to, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(to);
    while (n) {
        OVERLAPPED o{};
        o.Offset = static_cast<DWORD>(at);
        o.OffsetHigh = static_cast<DWORD>(at >> 32);
        DWORD got = 0;
        if (!h_ || !ReadFile(h_, p, static_cast<DWORD>(std::min<size_t>(n, 16u << 20)), &got, &o) || !got) return false;
        p += got, at += got, n -= got;
    }
    return true;
}
void Reader::close() {
    if (h_) CloseHandle(h_);
    h_ = nullptr;
}

Writer writer(const std::string& path) {
    // others may go on renaming and deleting it in this moment; only whoever writes stands in the way of "reading alone"
    const Handle f(CreateFileW(name_for(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr));
    return f ? Writer::Nobody : GetLastError() == ERROR_SHARING_VIOLATION ? Writer::Somebody : Writer::Unknown;
}

uint64_t written(const std::string& path, uint64_t bytes) {
    const std::wstring name = name_for(path);
    const Handle f(CreateFileW(name.c_str(), FILE_READ_ATTRIBUTES, kShareAll, nullptr, OPEN_EXISTING, 0, nullptr));       // this right never meets the lock of a program that copies
    if (!f || !bytes) return f ? 0 : bytes;
    alignas(8) uint8_t buffer[8192];
    DWORD n = 0;
    FILE_REGION_INPUT in{};
    in.Length = static_cast<LONGLONG>(bytes);
    in.DesiredUsage = FILE_REGION_USAGE_VALID_CACHED_DATA;
    uint64_t there = bytes;
    if (DeviceIoControl(f.h, FSCTL_QUERY_FILE_REGIONS, &in, sizeof in, buffer, sizeof buffer, &n, nullptr) && n >= sizeof(FILE_REGION_OUTPUT)) {
        const auto* o = reinterpret_cast<const FILE_REGION_OUTPUT*>(buffer);
        there = 0;
        for (DWORD i = 0; i < o->RegionEntryCount; ++i)
            if (o->Region[i].Usage & FILE_REGION_USAGE_VALID_CACHED_DATA) there += static_cast<uint64_t>(o->Region[i].Length);
        there = std::min(there, bytes);
    }
    BY_HANDLE_FILE_INFORMATION a{};
    if (!GetFileInformationByHandle(f.h, &a) || !(a.dwFileAttributes & FILE_ATTRIBUTE_SPARSE_FILE)) return there;
    const Handle r(CreateFileW(name.c_str(), GENERIC_READ, kShareAll, nullptr, OPEN_EXISTING, 0, nullptr));               // a file with holes, as some downloaders make it
    if (!r) return there;
    FILE_ALLOCATED_RANGE_BUFFER ask{}, got[256];
    ask.Length.QuadPart = static_cast<LONGLONG>(bytes);
    uint64_t filled = 0;
    for (;;) {
        const BOOL ok = DeviceIoControl(r.h, FSCTL_QUERY_ALLOCATED_RANGES, &ask, sizeof ask, got, sizeof got, &n, nullptr);
        if (!ok && GetLastError() != ERROR_MORE_DATA) return there;
        const DWORD count = n / sizeof got[0];
        for (DWORD i = 0; i < count; ++i) filled += static_cast<uint64_t>(got[i].Length.QuadPart);
        if (ok || !count) break;
        ask.FileOffset.QuadPart = got[count - 1].FileOffset.QuadPart + got[count - 1].Length.QuadPart;
        ask.Length.QuadPart = static_cast<LONGLONG>(bytes) - ask.FileOffset.QuadPart;
    }
    return std::min(there, filled);
}

// ---- what changes something

Trouble erase(const std::vector<std::string>& paths, const std::vector<DataId>& data, std::string& which) {
    // Every file is opened first, alone and with the right to delete it; only when all of them are ours one after the other goes.
    std::vector<std::unique_ptr<Handle>> open;
    for (size_t i = 0; i < paths.size(); ++i) {
        which = paths[i];
        open.push_back(std::make_unique<Handle>(CreateFileW(name_for(paths[i]).c_str(), DELETE | FILE_READ_ATTRIBUTES, 0, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr)));
        const HANDLE h = open.back()->h;
        if (h == INVALID_HANDLE_VALUE) return trouble_of(GetLastError(), paths[i]);
        BY_HANDLE_FILE_INFORMATION a{};
        FILE_ATTRIBUTE_TAG_INFO tag{};
        if (!GetFileInformationByHandle(h, &a) || !GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof tag)) return trouble_of(GetLastError(), paths[i]);
        if ((a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || leads_on(tag.FileAttributes, tag.ReparseTag)) return Trouble::Other;
        if (a.dwFileAttributes & FILE_ATTRIBUTE_READONLY) return Trouble::NoRight;
        if (i >= data.size() || !data[i]) continue;
        FILE_ID_INFO id{};
        if (!GetFileInformationByHandleEx(h, FileIdInfo, &id, sizeof id)) continue;
        if (id.VolumeSerialNumber != data[i].volume || std::memcmp(id.FileId.Identifier, data[i].id.data(), 16) != 0) return Trouble::NotThere;
    }
    for (size_t i = 0; i < paths.size(); ++i) {
        FILE_DISPOSITION_INFO go{TRUE};
        if (SetFileInformationByHandle(open[i]->h, FileDispositionInfo, &go, sizeof go)) continue;
        const DWORD e = GetLastError();
        which = paths[i];
        go.DeleteFile = FALSE;                                // nothing is gone before its handle is closed: so all of them can still stay
        for (size_t k = 0; k < i; ++k) SetFileInformationByHandle(open[k]->h, FileDispositionInfo, &go, sizeof go);
        return trouble_of(e, paths[i]);
    }
    which.clear();
    return Trouble::None;
}

Trouble erase_empty(const std::string& folder) { return RemoveDirectoryW(name_for(folder).c_str()) ? Trouble::None : trouble_of(GetLastError(), folder); }

Renamed rename(const std::string& from, const std::string& to, Trouble& t) {
    t = Trouble::None;
    if (MoveFileExW(name_for(from).c_str(), name_for(to).c_str(), MOVEFILE_WRITE_THROUGH)) return Renamed::Yes;
    const DWORD e = GetLastError();
    if (e == ERROR_NOT_SAME_DEVICE) return Renamed::OtherDrive;
    if (e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS) return Renamed::Exists;
    t = trouble_of(e, from);
    return Renamed::No;
}

Trouble RawFile::open(const std::string& path) {
    close();
    const HANDLE h = CreateFileW(name_for(path).c_str(), GENERIC_READ, kShareAll, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return trouble_of(GetLastError(), path);
    h_ = h;
    return Trouble::None;
}
Trouble RawFile::change(const std::string& path, bool fresh) {
    close();
    const HANDLE h = CreateFileW(name_for(path).c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, fresh ? CREATE_ALWAYS : OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return trouble_of(GetLastError(), path);
    h_ = h;
    return Trouble::None;
}
bool RawFile::read(uint64_t at, void* to, size_t n, size_t& got) {
    OVERLAPPED o{};
    o.Offset = static_cast<DWORD>(at);
    o.OffsetHigh = static_cast<DWORD>(at >> 32);
    DWORD g = 0;
    const BOOL ok = ReadFile(h_, to, static_cast<DWORD>((n + 4095) / 4096 * 4096), &g, &o);
    got = std::min<size_t>(g, n);
    return ok || GetLastError() == ERROR_HANDLE_EOF;
}
bool RawFile::write(uint64_t at, const void* from, size_t n) {
    OVERLAPPED o{};
    o.Offset = static_cast<DWORD>(at);
    o.OffsetHigh = static_cast<DWORD>(at >> 32);
    const DWORD whole = static_cast<DWORD>((n + 4095) / 4096 * 4096);                       // size() cuts off what is too much
    DWORD done = 0;
    return WriteFile(h_, from, whole, &done, &o) && done == whole;
}
bool RawFile::size(uint64_t bytes) {
    FILE_END_OF_FILE_INFO e{};
    e.EndOfFile.QuadPart = static_cast<LONGLONG>(bytes);
    return SetFileInformationByHandle(h_, FileEndOfFileInfo, &e, sizeof e);
}
bool RawFile::flush() { return FlushFileBuffers(h_); }
void RawFile::close() {
    if (h_) CloseHandle(h_);
    h_ = nullptr;
}
uint8_t* RawFile::memory(size_t n) { return static_cast<uint8_t*>(VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)); }
void RawFile::give_back(uint8_t* p) { if (p) VirtualFree(p, 0, MEM_RELEASE); }

bool show(const std::string& path) {
    Facts f;
    if (facts(path, f) != Trouble::None) return false;
    const std::wstring words = f.folder ? L"\"" + wide(path) + L"\"" : L"/select,\"" + wide(path) + L"\"";
    return reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", L"explorer.exe", words.c_str(), nullptr, SW_SHOWNORMAL)) > 32;
}

// ---- drives

std::string drive_root(const std::string& path) {
    std::string r = path.substr(0, root_length(path));
    if (!r.empty() && r.back() != '\\') r += '\\';
    return r;
}

bool on_another_computer(const std::string& path) {
    return path.compare(0, 2, "\\\\") == 0 || GetDriveTypeW(wide(drive_root(path)).c_str()) == DRIVE_REMOTE;
}

DriveKind drive_kind(const std::string& path) {
    const std::string root = drive_root(path);
    if (root.size() != 3 || on_another_computer(path)) return DriveKind::Unknown;
    const Handle d(CreateFileW(wide("\\\\.\\" + root.substr(0, 2)).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr));                 // asks only for what it is
    if (!d) return DriveKind::Unknown;
    STORAGE_PROPERTY_QUERY q{};
    q.QueryType = PropertyStandardQuery;
    DWORD n = 0;
    q.PropertyId = StorageDeviceSeekPenaltyProperty;
    DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
    if (!DeviceIoControl(d.h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, &seek, sizeof seek, &n, nullptr)) return DriveKind::Unknown;
    if (seek.IncursSeekPenalty) return DriveKind::Disk;
    q.PropertyId = StorageDeviceProperty;
    alignas(8) uint8_t buffer[1024];
    if (DeviceIoControl(d.h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buffer, sizeof buffer, &n, nullptr) && reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(buffer)->BusType == BusTypeNvme) return DriveKind::Nvme;
    return DriveKind::Ssd;
}

Trouble drive(const std::string& path, Drive& out) {
    out = {};
    std::wstring at = name_for(path), volume(at.size() + 8, L'\0');                         // a drive may be mounted in a folder
    if (at.back() != L'\\') at += L'\\';
    out.root = GetVolumePathNameW(at.c_str(), volume.data(), static_cast<DWORD>(volume.size())) ? narrow(volume.c_str()) : drive_root(path);
    if (out.root.compare(0, 8, "\\\\?\\UNC\\") == 0) out.root = "\\\\" + out.root.substr(8);
    else if (out.root.compare(0, 4, "\\\\?\\") == 0) out.root.erase(0, 4);
    out.name = out.root;
    while (!out.name.empty() && out.name.back() == '\\') out.name.pop_back();
    const std::wstring root = wide(out.root);
    const UINT kind = GetDriveTypeW(root.c_str());
    if (kind == DRIVE_NO_ROOT_DIR) return Trouble::Away;
    out.network = kind == DRIVE_REMOTE;
    out.tells = !out.network;
    DWORD serial = 0, longest = 0, flags = 0;
    wchar_t system[64] = {};
    if (!GetVolumeInformationW(root.c_str(), nullptr, 0, &serial, &longest, &flags, system, 64)) return trouble_of(GetLastError(), path);
    out.system = narrow(system);
    char b[16];
    std::snprintf(b, sizeof b, "%08lx", static_cast<unsigned long>(serial));
    out.id = b;
    if (out.system == "FAT32") out.largest = 0xffffffffull;
    else if (out.system == "FAT") out.largest = 0x7fffffffull;
    ULARGE_INTEGER mine{}, total{}, all{};
    if (GetDiskFreeSpaceExW(at.c_str(), &mine, &total, &all) || GetDiskFreeSpaceExW(root.c_str(), &mine, &total, &all)) out.free = mine.QuadPart, out.total = total.QuadPart;
    return Trouble::None;
}

std::vector<std::string> drive_roots(bool here_only) {
    std::vector<std::string> all;
    const DWORD letters = GetLogicalDrives();
    for (int i = 0; i < 26; ++i) {
        const wchar_t root[] = {static_cast<wchar_t>(L'A' + i), L':', L'\\', 0};
        if ((letters & (1u << i)) && !(here_only && GetDriveTypeW(root) == DRIVE_REMOTE)) all.push_back(std::string(1, static_cast<char>('A' + i)) + ":\\");
    }
    return all;
}

// ---------------------------------------------------------------------------------------------------------------------
#else

Trouble facts(const std::string& path, Facts& out) {
    out = {};
    struct stat s{};
    if (::stat(sys(path).c_str(), &s) != 0) return trouble_of(errno);
    out.folder = S_ISDIR(s.st_mode);
    out.file = S_ISREG(s.st_mode);
    out.read_only = (s.st_mode & 0222) == 0;
    out.bytes = static_cast<uint64_t>(s.st_size);
    out.time = static_cast<uint64_t>(s.st_mtim.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(s.st_mtim.tv_nsec);
    out.names = static_cast<uint32_t>(s.st_nlink);
    out.data.volume = static_cast<uint64_t>(s.st_dev);
    const uint64_t inode = static_cast<uint64_t>(s.st_ino);
    std::memcpy(out.data.id.data(), &inode, 8);
    return Trouble::None;
}

bool is_link(const std::string& path) {
    struct stat s{};
    return ::lstat(sys(path).c_str(), &s) == 0 && S_ISLNK(s.st_mode);
}

std::string real_path(const std::string& path) {
    char* const p = ::realpath(sys(path).c_str(), nullptr);
    std::string r = p ? p : "";
    std::free(p);
    return r;
}

double seconds_since(uint64_t time) {
    timespec now{};
    ::clock_gettime(CLOCK_REALTIME, &now);
    return static_cast<double>(now.tv_sec) + static_cast<double>(now.tv_nsec) / 1e9 - static_cast<double>(time) / 1e9;
}

Trouble list(const std::string& folder, std::vector<Entry>& out) {
    out.clear();
    DIR* const d = ::opendir(sys(folder).c_str());
    if (!d) return trouble_of(errno);
    int e = 0;
    for (;;) {
        errno = 0;
        const dirent* const x = ::readdir(d);
        if (!x) { e = errno; break; }
        const std::string_view name(x->d_name);
        if (name == "." || name == "..") continue;
        struct stat s{};
        if (::fstatat(::dirfd(d), x->d_name, &s, AT_SYMLINK_NOFOLLOW) != 0) continue;       // it has gone in this moment
        Entry f;
        f.name = name;
        f.link = S_ISLNK(s.st_mode);
        f.folder = S_ISDIR(s.st_mode);
        f.hidden = name[0] == '.';
        if (!f.link && !f.folder && !S_ISREG(s.st_mode)) continue;                          // sockets, devices
        if (S_ISREG(s.st_mode)) f.bytes = static_cast<uint64_t>(s.st_size), f.time = static_cast<uint64_t>(s.st_mtim.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(s.st_mtim.tv_nsec);
        out.push_back(std::move(f));
    }
    ::closedir(d);
    return trouble_of(e);
}

Trouble Reader::open(const std::string& path) {
    close();
    fd_ = ::open(sys(path).c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);                     // (a pipe with this name must not hold us)
    return fd_ < 0 ? trouble_of(errno) : Trouble::None;
}
bool Reader::read(uint64_t at, void* to, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(to);
    while (n) {
        const ssize_t got = fd_ < 0 ? -1 : ::pread(fd_, p, std::min<size_t>(n, 16u << 20), static_cast<off_t>(at));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        p += got, at += static_cast<uint64_t>(got), n -= static_cast<size_t>(got);
    }
    return true;
}
void Reader::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

Writer writer(const std::string& path) {
    // A lease for reading is given only while nobody has the file open for writing, and only to its owner. It is given back in the same breath; should somebody open the file just then, the signal is one that is ignored.
    const std::vector<Mount> all = mounts();
    const Mount* const m = mount_of(all, path);
    if (!m || network_system(m->system) || m->system == "9p" || m->system.compare(0, 4, "fuse") == 0) return Writer::Unknown;
    const int fd = ::open(sys(path).c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return Writer::Unknown;
    Writer w = Writer::Unknown;
    if (::fcntl(fd, F_SETSIG, SIGURG) == 0) {
        if (::fcntl(fd, F_SETLEASE, F_RDLCK) == 0) {
            ::fcntl(fd, F_SETLEASE, F_UNLCK);
            w = Writer::Nobody;
        } else if (errno == EAGAIN) {
            w = Writer::Somebody;
        }
    }
    ::close(fd);
    return w;
}

uint64_t written(const std::string& path, uint64_t bytes) {
    const int fd = ::open(sys(path).c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return bytes;
    uint64_t there = 0;
    off_t at = 0;
    for (int i = 0; i < 100000 && static_cast<uint64_t>(at) < bytes; ++i) {
        const off_t data = ::lseek(fd, at, SEEK_DATA);
        if (data < 0) {
            if (errno != ENXIO) there = bytes;                // the system cannot say; else: only a hole is left
            break;
        }
        const off_t hole = ::lseek(fd, data, SEEK_HOLE);
        if (hole < 0) { there = bytes; break; }
        there += static_cast<uint64_t>(hole - data);
        at = hole;
    }
    ::close(fd);
    return std::min(there, bytes);
}

// ---- what changes something

Trouble erase(const std::vector<std::string>& paths, const std::vector<DataId>& data, std::string& which) {
    // Whoever may give a file another name may delete it: so all of them get one first, and when one of them cannot, the others get theirs back.
    std::vector<std::string> aside;
    const auto back = [&](Trouble t) {
        for (size_t k = 0; k < aside.size(); ++k) ::rename(sys(aside[k]).c_str(), sys(paths[k]).c_str());
        return t;
    };
    for (size_t i = 0; i < paths.size(); ++i) {
        which = paths[i];
        struct stat s{};
        if (::lstat(sys(paths[i]).c_str(), &s) != 0) return back(trouble_of(errno));
        if (!S_ISREG(s.st_mode)) return back(Trouble::Other);
        const uint64_t inode = static_cast<uint64_t>(s.st_ino);
        uint64_t volume = static_cast<uint64_t>(s.st_dev);
        if (i < data.size() && data[i] && (data[i].volume != volume || std::memcmp(data[i].id.data(), &inode, 8) != 0)) return back(Trouble::NotThere);
        const std::string other = join(folder_of(paths[i]), "." + name_of(paths[i]) + ".deleting");
        if (::rename(sys(paths[i]).c_str(), sys(other).c_str()) != 0) return back(trouble_of(errno));
        aside.push_back(other);
    }
    for (const std::string& a : aside) ::unlink(sys(a).c_str());
    which.clear();
    return Trouble::None;
}

Trouble erase_empty(const std::string& folder) { return ::rmdir(sys(folder).c_str()) == 0 ? Trouble::None : trouble_of(errno); }

Renamed rename(const std::string& one, const std::string& other, Trouble& t) {
    t = Trouble::None;
    const std::string from = sys(one), to = sys(other);
    if (::renameat2(AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE) == 0) return Renamed::Yes;
    if (errno == EINVAL || errno == ENOSYS) {                 // a file system that cannot promise it: looked at before
        struct stat s{};
        if (::lstat(to.c_str(), &s) == 0) return Renamed::Exists;
        if (::rename(from.c_str(), to.c_str()) == 0) return Renamed::Yes;
    }
    if (errno == EXDEV) return Renamed::OtherDrive;
    if (errno == EEXIST) return Renamed::Exists;
    t = trouble_of(errno);
    return Renamed::No;
}

Trouble RawFile::open(const std::string& name) {
    close();
    const std::string path = sys(name);
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd_ < 0 && errno == EINVAL) fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);       // not every file system reads around the cache
    return fd_ < 0 ? trouble_of(errno) : Trouble::None;
}
Trouble RawFile::change(const std::string& name, bool fresh) {
    close();
    const std::string path = sys(name);
    const int how = O_RDWR | O_CLOEXEC | (fresh ? O_CREAT | O_TRUNC : 0);
    fd_ = ::open(path.c_str(), how | O_DIRECT, 0666);
    if (fd_ < 0 && errno == EINVAL) fd_ = ::open(path.c_str(), how, 0666);
    return fd_ < 0 ? trouble_of(errno) : Trouble::None;
}
bool RawFile::read(uint64_t at, void* to, size_t n, size_t& got) {
    got = 0;
    const size_t whole = (n + 4095) / 4096 * 4096;
    while (got < n) {
        const ssize_t g = ::pread(fd_, static_cast<uint8_t*>(to) + got, whole - got, static_cast<off_t>(at + got));
        if (g < 0 && errno == EINTR) continue;
        if (g < 0) return false;
        got += static_cast<size_t>(g);
        if (g == 0 || g % 4096) break;
    }
    got = std::min(got, n);
    return true;
}
bool RawFile::write(uint64_t at, const void* from, size_t n) {
    const size_t whole = (n + 4095) / 4096 * 4096;
    for (size_t done = 0; done < whole;) {
        const ssize_t w = ::pwrite(fd_, static_cast<const uint8_t*>(from) + done, whole - done, static_cast<off_t>(at + done));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}
bool RawFile::size(uint64_t bytes) { return ::ftruncate(fd_, static_cast<off_t>(bytes)) == 0; }
bool RawFile::flush() { return ::fdatasync(fd_) == 0; }
void RawFile::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}
uint8_t* RawFile::memory(size_t n) { return static_cast<uint8_t*>(std::aligned_alloc(4096, (n + 4095) / 4096 * 4096)); }
void RawFile::give_back(uint8_t* p) { std::free(p); }

bool show(const std::string& path) {
    Facts f;
    if (facts(path, f) != Trouble::None || (!std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY"))) return false;
    // the file manager is asked to mark the file; one that does not know how opens the folder
    std::string address = "file://";
    static constexpr char kDigits[] = "0123456789ABCDEF";
    for (const unsigned char c : path) {
        if (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.' || c == '~') address += static_cast<char>(c);
        else address += '%', address += kDigits[c >> 4], address += kDigits[c & 15];
    }
    const auto run = [](std::vector<std::string> words) {
        std::vector<char*> argv;
        for (std::string& w : words) argv.push_back(w.data());
        argv.push_back(nullptr);
        pid_t pid = 0;
        posix_spawn_file_actions_t quiet;
        ::posix_spawn_file_actions_init(&quiet);
        for (const int fd : {0, 1, 2}) ::posix_spawn_file_actions_addopen(&quiet, fd, "/dev/null", O_RDWR, 0);
        const int e = ::posix_spawnp(&pid, argv[0], &quiet, nullptr, argv.data(), environ);
        ::posix_spawn_file_actions_destroy(&quiet);
        int status = 0;
        return e == 0 && ::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    };
    if (f.file && run({"dbus-send", "--session", "--print-reply", "--reply-timeout=3000", "--dest=org.freedesktop.FileManager1", "/org/freedesktop/FileManager1", "org.freedesktop.FileManager1.ShowItems", "array:string:" + address, "string:"})) return true;
    return run({"xdg-open", f.folder ? path : folder_of(path)});
}

// ---- drives

std::string drive_root(const std::string& path) {
    const std::vector<Mount> all = mounts();
    const Mount* const m = mount_of(all, path);
    return m ? m->at : "/";
}

bool on_another_computer(const std::string& path) {
    const std::vector<Mount> all = mounts();
    const Mount* const m = mount_of(all, path);
    return m && network_system(m->system);
}

DriveKind drive_kind(const std::string& path) {
    const std::vector<Mount> all = mounts();
    const Mount* const m = mount_of(all, path);
    if (!m || m->source.compare(0, 5, "/dev/") != 0) return DriveKind::Unknown;
    std::error_code ec;
    const std::string device = fs::path(m->source).filename().string();
    fs::path at = fs::canonical("/sys/class/block/" + device, ec);
    if (ec) return DriveKind::Unknown;
    if (!fs::exists(at / "queue", ec)) at = at.parent_path();  // of a part: the whole drive
    std::ifstream f(at / "queue" / "rotational");
    int turns = -1;
    if (!(f >> turns)) return DriveKind::Unknown;
    return turns ? DriveKind::Disk : device.compare(0, 4, "nvme") == 0 ? DriveKind::Nvme : DriveKind::Ssd;
}

Trouble drive(const std::string& path, Drive& out) {
    out = {};
    const std::vector<Mount> all = mounts();
    const Mount* const m = mount_of(all, path);
    out.root = out.name = m ? m->at : "/";
    if (m) {
        out.system = m->system;
        out.id = m->source;
        out.network = network_system(m->system);
        out.tells = !out.network && m->system != "9p" && m->system != "virtiofs" && m->system != "vboxsf" && m->system != "fuse.vmhgfs-fuse";                               // the last ones: folders of the computer around this one
        if (m->system == "vfat" || m->system == "msdos") out.largest = 0xffffffffull;
    }
    struct statfs s{};
    if (::statfs(sys(path).c_str(), &s) != 0 && ::statfs(out.root.c_str(), &s) != 0) return trouble_of(errno);
    out.free = static_cast<uint64_t>(s.f_bavail) * static_cast<uint64_t>(s.f_bsize);
    out.total = static_cast<uint64_t>(s.f_blocks) * static_cast<uint64_t>(s.f_bsize);
    return Trouble::None;
}

std::vector<std::string> drive_roots(bool here_only) {
    static constexpr std::string_view kSystems[] = {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "bcachefs", "ntfs", "ntfs3", "fuseblk", "vfat", "exfat", "hfsplus", "apfs", "9p", "virtiofs", "overlay"};
    std::vector<std::string> roots{"/"};
    for (const Mount& m : mounts()) {
        const bool real = std::find(std::begin(kSystems), std::end(kSystems), m.system) != std::end(kSystems) || (!here_only && network_system(m.system));
        const bool ours = !inside(m.at, "/boot") && !inside(m.at, "/snap") && !inside(m.at, "/var") && !inside(m.at, "/usr") && !inside(m.at, "/run/user") && !inside(m.at, "/etc") && !inside(m.at, "/init") && !inside(m.at, "/tmp");
        if (real && ours && std::find(roots.begin(), roots.end(), m.at) == roots.end()) roots.push_back(m.at);
    }
    return roots;
}

#endif

}  // namespace bfuzed::files
