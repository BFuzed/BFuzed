#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif
#include "platform/disk.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <system_error>
#include <thread>

namespace bfuzed::disk {
namespace fs = std::filesystem;

namespace {
bool fail(Error& e, Trouble t, std::string detail) {
    e.trouble = t;
    e.detail = std::move(detail);
    return false;
}

fs::path native(const std::string& utf8) { return fs::path(std::u8string(utf8.begin(), utf8.end())); }
std::string utf8(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

#ifdef _WIN32

// For the functions of Windows: full, and with the mark that lifts the limit of 260 characters when it is that long.
std::wstring wide(const std::string& path) {
    std::error_code ec;
    fs::path p = fs::absolute(native(path), ec).lexically_normal();
    if (ec) p = native(path);
    std::wstring w = p.make_preferred().wstring();
    if (w.size() >= MAX_PATH - 12 && w.rfind(L"\\\\?\\", 0) != 0) w = w.rfind(L"\\\\", 0) == 0 ? L"\\\\?\\UNC\\" + w.substr(2) : L"\\\\?\\" + w;
    return w;
}

std::string narrow(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 1 ? static_cast<size_t>(n - 1) : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

using Code = DWORD;
Trouble trouble_of(Code code) {
    switch (code) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND: return Trouble::NotThere;
        case ERROR_DISK_FULL:
        case ERROR_HANDLE_DISK_FULL:
        case ERROR_DISK_QUOTA_EXCEEDED: return Trouble::Full;
        case ERROR_ACCESS_DENIED:
        case ERROR_WRITE_PROTECT:
        case ERROR_PRIVILEGE_NOT_HELD: return Trouble::NoRight;
        case ERROR_SHARING_VIOLATION:
        case ERROR_LOCK_VIOLATION:
        case ERROR_USER_MAPPED_FILE: return Trouble::InUse;
        case ERROR_FILE_EXISTS:
        case ERROR_ALREADY_EXISTS: return Trouble::Exists;
        case ERROR_FILE_TOO_LARGE: return Trouble::TooLarge;
        case ERROR_INVALID_NAME:
        case ERROR_FILENAME_EXCED_RANGE:
        case ERROR_BAD_PATHNAME:
        case ERROR_DIRECTORY: return Trouble::Name;
        case ERROR_INVALID_DRIVE:
        case ERROR_NOT_READY:
        case ERROR_WRONG_DISK:
        case ERROR_BAD_UNIT:
        case ERROR_IO_DEVICE:
        case ERROR_BAD_NETPATH:
        case ERROR_BAD_NET_NAME:
        case ERROR_NETNAME_DELETED:
        case ERROR_DEV_NOT_EXIST:
        case ERROR_UNEXP_NET_ERR:
        case ERROR_SEM_TIMEOUT:
        case ERROR_NO_SUCH_DEVICE:
        case ERROR_FILE_INVALID:
        case ERROR_UNRECOGNIZED_VOLUME:
        case ERROR_DEVICE_NOT_CONNECTED:
        case ERROR_DEVICE_REMOVED:
        case ERROR_NETWORK_UNREACHABLE:
        case ERROR_HOST_UNREACHABLE:
        case ERROR_NO_NET_OR_BAD_PATH:
        case ERROR_NOT_CONNECTED:
        case ERROR_CONNECTION_ABORTED: return Trouble::DriveGone;
        default: return Trouble::Other;
    }
}

bool system_error(Error& e, Code code = GetLastError()) {
    wchar_t text[400] = {};
    const DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US), text, 400, nullptr);
    std::string s = n ? narrow(text) : "";
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == '.' || s.back() == ' ')) s.pop_back();
    return fail(e, trouble_of(code), s + (s.empty() ? "" : " ") + "(Windows " + std::to_string(code) + ")");
}

HANDLE handle(intptr_t h) { return reinterpret_cast<HANDLE>(h); }

#else

using Code = int;
Trouble trouble_of(Code code) {
    switch (code) {
        case ENOENT:
        case ENOTDIR: return Trouble::NotThere;
        case ENOSPC:
        case EDQUOT: return Trouble::Full;
        case EACCES:
        case EPERM:
        case ELOOP:
        case EROFS: return Trouble::NoRight;
        case EBUSY:
        case ETXTBSY:
        case EWOULDBLOCK: return Trouble::InUse;
        case EEXIST: return Trouble::Exists;
        case EFBIG: return Trouble::TooLarge;
        case ENAMETOOLONG:
        case EILSEQ: return Trouble::Name;
        case EIO:
        case ENODEV:
        case ENXIO:
        case ESTALE:
        case ENOTCONN:
        case ETIMEDOUT:
        case EHOSTDOWN:
        case EHOSTUNREACH:
        case ESHUTDOWN: return Trouble::DriveGone;
        default: return Trouble::Other;
    }
}

bool system_error(Error& e, Code code = errno) { return fail(e, trouble_of(code), std::string(std::strerror(code)) + " (errno " + std::to_string(code) + ")"); }

bool flush_folder(const std::string& file) {                  // a new name is on the drive when its folder is
    const std::string folder = utf8(native(file).parent_path());
    const int d = ::open(folder.empty() ? "." : folder.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (d < 0) return false;
    const bool ok = ::fsync(d) == 0;
    ::close(d);
    return ok;
}

#endif

}  // namespace

void FreePages::operator()(uint8_t* p) const {
#ifdef _WIN32
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

Pages pages(size_t bytes) {
    bytes = (bytes + kPage - 1) / kPage * kPage;
#ifdef _WIN32
    return Pages(static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)));
#else
    return Pages(static_cast<uint8_t*>(std::aligned_alloc(kPage, bytes)));
#endif
}

std::string full_path(const std::string& path) {
    std::error_code ec;
    fs::path p = fs::absolute(native(path), ec);
    if (ec) p = native(path);
    return utf8(p.lexically_normal().make_preferred());
}
std::string join(const std::string& folder, const std::string& name) { return utf8((native(folder) / native(name)).make_preferred()); }
std::string parent(const std::string& path) { return utf8(native(path).parent_path()); }

// ---------------------------------------------------------------------------------------------------------------------
#ifdef _WIN32

size_t longest_path() {
    using Enabled = BOOLEAN(NTAPI*)();
    const HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    const auto enabled = nt ? reinterpret_cast<Enabled>(reinterpret_cast<void*>(GetProcAddress(nt, "RtlAreLongPathsEnabled"))) : nullptr;
    return enabled && enabled() ? 32000 : MAX_PATH - 1;
}

bool File::open(const std::string& path, Mode mode, Error& e) {
    close();
    const bool change = mode != Mode::Read;
    const DWORD access = change ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ, share = change ? FILE_SHARE_READ : FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    const DWORD how = mode == Mode::Create ? CREATE_NEW : OPEN_EXISTING, flags = change ? FILE_FLAG_OPEN_REPARSE_POINT : 0;
    const std::wstring w = wide(path);
    HANDLE h = CreateFileW(w.c_str(), access, share, nullptr, how, flags | FILE_FLAG_NO_BUFFERING, nullptr);
    if (h == INVALID_HANDLE_VALUE && (GetLastError() == ERROR_INVALID_PARAMETER || GetLastError() == ERROR_NOT_SUPPORTED))
        h = CreateFileW(w.c_str(), access, share, nullptr, how, flags, nullptr);              // a file system that has only the cache
    if (h == INVALID_HANDLE_VALUE) return system_error(e);
    FILE_ATTRIBUTE_TAG_INFO info{};
    if (change && GetFileInformationByHandleEx(h, FileAttributeTagInfo, &info, sizeof(info)) && (info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
        (info.ReparseTag == IO_REPARSE_TAG_SYMLINK || info.ReparseTag == IO_REPARSE_TAG_MOUNT_POINT)) {
        CloseHandle(h);
        return fail(e, Trouble::NoRight, "it is a link, not a file");
    }
    handle_ = reinterpret_cast<intptr_t>(h);
    return true;
}

void File::close() {
    if (handle_ != kNone) CloseHandle(handle(handle_));
    handle_ = kNone;
}

bool File::size(uint64_t& bytes, Error& e) const {
    LARGE_INTEGER n{};
    if (!GetFileSizeEx(handle(handle_), &n)) return system_error(e);
    bytes = static_cast<uint64_t>(n.QuadPart);
    return true;
}

bool File::set_size(uint64_t bytes, Error& e) {
    FILE_END_OF_FILE_INFO end{};
    end.EndOfFile.QuadPart = static_cast<LONGLONG>(bytes);
    return SetFileInformationByHandle(handle(handle_), FileEndOfFileInfo, &end, sizeof(end)) || system_error(e);
}

bool File::write(uint64_t at, const void* data, size_t n, Error& e) {
    for (const uint8_t* p = static_cast<const uint8_t*>(data); n;) {
        OVERLAPPED place{};
        place.Offset = static_cast<DWORD>(at), place.OffsetHigh = static_cast<DWORD>(at >> 32);
        DWORD done = 0;
        if (!WriteFile(handle(handle_), p, static_cast<DWORD>(std::min<size_t>(n, 64u << 20)), &done, &place)) return system_error(e);
        if (!done) return fail(e, Trouble::Other, "nothing was written");
        p += done, at += done, n -= done;
    }
    return true;
}

bool File::read(uint64_t at, void* to, size_t n, size_t& got, Error& e) const {
    got = 0;
    while (got < n) {
        OVERLAPPED place{};
        place.Offset = static_cast<DWORD>(at + got), place.OffsetHigh = static_cast<DWORD>((at + got) >> 32);
        DWORD done = 0;
        if (!ReadFile(handle(handle_), static_cast<uint8_t*>(to) + got, static_cast<DWORD>(std::min<size_t>(n - got, 64u << 20)), &done, &place)) return GetLastError() == ERROR_HANDLE_EOF || system_error(e);
        got += done;
        if (!done || got % kPage) return true;                // the end of the file
    }
    return true;
}

bool File::flush(Error& e) { return FlushFileBuffers(handle(handle_)) || system_error(e); }

bool drive_of(const std::string& path, Drive& d, Error& e) {
    d = {};
    fs::path p = native(full_path(path));
    std::error_code ec;
    while (!p.empty() && p != p.root_path() && !fs::is_directory(p, ec)) p = p.parent_path();
    std::wstring at = p.wstring();
    if (at.empty()) return fail(e, Trouble::Name, "no full path");
    if (at.back() != L'\\') at += L'\\';
    std::wstring root(std::max<size_t>(at.size() + 1, MAX_PATH), L'\0');
    if (!GetVolumePathNameW(at.c_str(), root.data(), static_cast<DWORD>(root.size()))) return system_error(e);
    root.resize(wcslen(root.c_str()));
    ULARGE_INTEGER free{}, total{};
    if (!GetDiskFreeSpaceExW(at.c_str(), &free, &total, nullptr)) {
        const DWORD code = GetLastError();
        system_error(e, code);
        if (e.trouble == Trouble::NotThere) e.trouble = Trouble::DriveGone;                    // a letter without a drive
        return false;
    }
    wchar_t system[64] = {}, volume[64] = {};
    DWORD serial = 0;
    GetVolumeInformationW(root.c_str(), nullptr, 0, &serial, nullptr, nullptr, system, 64);
    d.root = narrow(root.c_str());
    d.system = narrow(system);
    d.network = GetDriveTypeW(root.c_str()) == DRIVE_REMOTE;
    d.total = total.QuadPart, d.free = free.QuadPart;
    d.id = d.mark = GetVolumeNameForVolumeMountPointW(root.c_str(), volume, 64) ? narrow(volume) : d.root + "#" + std::to_string(serial);
    if (d.system == "FAT32" || d.system == "FAT") d.largest_file = (1ull << 32) - 1;
    return true;
}

bool file_info(const std::string& path, uint64_t& bytes, uint64_t& changed, Error& e) {
    WIN32_FILE_ATTRIBUTE_DATA a{};
    if (!GetFileAttributesExW(wide(path).c_str(), GetFileExInfoStandard, &a)) return system_error(e);
    if (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return fail(e, Trouble::Exists, "it is a folder");
    if (a.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {  // of a link these are its own: ask the file behind it
        const HANDLE h = CreateFileW(wide(path).c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
        BY_HANDLE_FILE_INFORMATION i{};
        const bool ok = h != INVALID_HANDLE_VALUE && GetFileInformationByHandle(h, &i);
        const DWORD code = GetLastError();
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        if (!ok) return system_error(e, code);
        a.nFileSizeHigh = i.nFileSizeHigh, a.nFileSizeLow = i.nFileSizeLow, a.ftLastWriteTime = i.ftLastWriteTime;
    }
    bytes = static_cast<uint64_t>(a.nFileSizeHigh) << 32 | a.nFileSizeLow;
    changed = static_cast<uint64_t>(a.ftLastWriteTime.dwHighDateTime) << 32 | a.ftLastWriteTime.dwLowDateTime;
    return true;
}

bool there(const std::string& path) { return GetFileAttributesW(wide(path).c_str()) != INVALID_FILE_ATTRIBUTES; }

bool remove(const std::string& path, Error& e) {
    const std::wstring w = wide(path);
    for (int i = 0;; ++i) {
        if (DeleteFileW(w.c_str())) return true;
        const DWORD code = GetLastError();
        if (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND) return true;
        if (i == 10 || code != ERROR_SHARING_VIOLATION) return system_error(e, code);         // a virus scanner looks into every new file for a moment
        Sleep(50);
    }
}

bool rename(const std::string& from, const std::string& to, bool replace, Error& e) {
    const std::wstring a = wide(from), b = wide(to);
    for (int i = 0;; ++i) {
        if (MoveFileExW(a.c_str(), b.c_str(), (replace ? MOVEFILE_REPLACE_EXISTING : 0) | MOVEFILE_WRITE_THROUGH)) return true;
        const DWORD code = GetLastError();
        const bool may_pass = code == ERROR_SHARING_VIOLATION || code == ERROR_ACCESS_DENIED;
        if (!may_pass || i == 20) {
            system_error(e, code);
            if (code == ERROR_ACCESS_DENIED && replace && there(to)) e.trouble = Trouble::InUse;                               // Windows says so of a file that is mapped or runs
            return false;
        }
        Sleep(50);
    }
}

bool link(const std::string& there, const std::string& also, Error& e) { return CreateHardLinkW(wide(also).c_str(), wide(there).c_str(), nullptr) || system_error(e); }

namespace {
bool write_small(const std::wstring& path, DWORD how, std::string_view text, Error& e) {
    const HANDLE h = CreateFileW(path.c_str(), how == CREATE_ALWAYS ? GENERIC_WRITE : FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, how, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return system_error(e);
    DWORD done = 0;
    const bool ok = WriteFile(h, text.data(), static_cast<DWORD>(text.size()), &done, nullptr) && done == text.size() && FlushFileBuffers(h);
    const DWORD code = GetLastError();
    CloseHandle(h);
    return ok || system_error(e, code ? code : ERROR_DISK_FULL);
}
}  // namespace

bool append(const std::string& path, std::string_view text, Error& e) { return write_small(wide(path), OPEN_ALWAYS, text, e); }

bool save(const std::string& path, std::string_view text, Error& e) {
    const std::string next = path + ".new";
    if (write_small(wide(next), CREATE_ALWAYS, text, e) && rename(next, path, true, e)) return true;
    DeleteFileW(wide(next).c_str());
    return false;
}

bool load(const std::string& path, size_t most, std::string& text, Error& e) {
    text.clear();
    const HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return system_error(e);
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(h, &size) != 0;
    if (ok && static_cast<uint64_t>(size.QuadPart) > most) {
        CloseHandle(h);
        return fail(e, Trouble::TooLarge, "larger than " + std::to_string(most) + " bytes");
    }
    text.resize(static_cast<size_t>(size.QuadPart));
    DWORD got = 0;
    ok = ok && ReadFile(h, text.data(), static_cast<DWORD>(text.size()), &got, nullptr);
    const DWORD code = GetLastError();
    CloseHandle(h);
    if (!ok) return system_error(e, code);
    text.resize(got);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
#else

size_t longest_path() { return 4095; }

bool File::open(const std::string& path, Mode mode, Error& e) {
    close();
    const int how = O_CLOEXEC | (mode == Mode::Read ? O_RDONLY : O_RDWR | O_NOFOLLOW) | (mode == Mode::Create ? O_CREAT | O_EXCL : 0);
    int f = ::open(path.c_str(), how | O_DIRECT, 0644);
    if (f < 0 && errno == EINVAL) f = ::open(path.c_str(), how & ~O_EXCL, 0644);              // a file system that has only the cache; the first try may have made the file
    if (f < 0) return system_error(e);
    if (mode != Mode::Read && ::flock(f, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK) {
        ::close(f);
        return fail(e, Trouble::InUse, "another program writes it");
    }
    handle_ = f;
    return true;
}

void File::close() {
    if (handle_ != kNone) ::close(static_cast<int>(handle_));
    handle_ = kNone;
}

bool File::size(uint64_t& bytes, Error& e) const {
    struct stat s{};
    if (::fstat(static_cast<int>(handle_), &s) != 0) return system_error(e);
    bytes = static_cast<uint64_t>(s.st_size);
    return true;
}

bool File::set_size(uint64_t bytes, Error& e) {
    const int f = static_cast<int>(handle_);
    if (::ftruncate(f, static_cast<off_t>(bytes)) != 0) return system_error(e);
    if (bytes && ::fallocate(f, 0, 0, static_cast<off_t>(bytes)) != 0 && errno != EOPNOTSUPP && errno != ENOSYS && errno != EINVAL) return system_error(e);
    return true;
}

bool File::write(uint64_t at, const void* data, size_t n, Error& e) {
    for (const uint8_t* p = static_cast<const uint8_t*>(data); n;) {
        const ssize_t done = ::pwrite(static_cast<int>(handle_), p, std::min<size_t>(n, 64u << 20), static_cast<off_t>(at));
        if (done < 0 && errno == EINTR) continue;
        if (done < 0) return system_error(e);
        if (!done) return fail(e, Trouble::Other, "nothing was written");
        p += done, at += static_cast<uint64_t>(done), n -= static_cast<size_t>(done);
    }
    return true;
}

bool File::read(uint64_t at, void* to, size_t n, size_t& got, Error& e) const {
    got = 0;
    while (got < n) {
        const ssize_t done = ::pread(static_cast<int>(handle_), static_cast<uint8_t*>(to) + got, std::min<size_t>(n - got, 64u << 20), static_cast<off_t>(at + got));
        if (done < 0 && errno == EINTR) continue;
        if (done < 0) return system_error(e);
        got += static_cast<size_t>(done);
        if (!done || got % kPage) return true;                // the end of the file
    }
    return true;
}

bool File::flush(Error& e) { return ::fdatasync(static_cast<int>(handle_)) == 0 || system_error(e); }

bool drive_of(const std::string& path, Drive& d, Error& e) {
    d = {};
    fs::path p = native(full_path(path));
    std::error_code ec;
    while (!p.empty() && p != p.root_path() && !fs::is_directory(p, ec)) p = p.parent_path();
    const std::string at = utf8(p);
    struct statvfs v{};
    struct statfs k{};
    struct stat s{};
    if (::statvfs(at.c_str(), &v) != 0 || ::statfs(at.c_str(), &k) != 0 || ::stat(at.c_str(), &s) != 0) return system_error(e);
    d.total = static_cast<uint64_t>(v.f_blocks) * v.f_frsize, d.free = static_cast<uint64_t>(v.f_bavail) * v.f_frsize;
    d.id = std::to_string(s.st_dev);
    for (fs::path up = p.parent_path(); p != up; p = up, up = p.parent_path()) {               // where the drive begins
        struct stat o{};
        if (::stat(utf8(up).c_str(), &o) != 0 || o.st_dev != s.st_dev) break;
    }
    d.root = utf8(p);
    struct Known { uint32_t type; const char* name; bool network; };
    static constexpr Known known[] = {{0xEF53, "ext4", false}, {0x58465342, "XFS", false}, {0x9123683E, "Btrfs", false}, {0x2FC12FC1, "ZFS", false}, {0xF2F52010, "F2FS", false}, {0x01021994, "tmpfs", false},
                                      {0x794C7630, "overlay", false}, {0x4D44, "FAT32", false}, {0x2011BAB0, "exFAT", false}, {0x5346544E, "NTFS", false}, {0x7366746E, "NTFS", false}, {0x65735546, "FUSE", false},
                                      {0x6969, "NFS", true}, {0xFF534D42, "SMB", true}, {0xFE534D42, "SMB", true}, {0x517B, "SMB", true}, {0x01021997, "9P", false}, {0xCAFE4A11, "BPF", false}};
    d.system = "other";
    for (const Known& x : known)
        if (static_cast<uint32_t>(k.f_type) == x.type) d.system = x.name, d.network = x.network;
    if (d.system == "FAT32") d.largest_file = (1ull << 32) - 1;
    if (d.system == "ext4" || d.system == "Btrfs" || d.system == "ZFS") {                      // made from the number the drive was given when it was formatted; elsewhere from where it is plugged in
        static_assert(sizeof(k.f_fsid) == 8);
        uint64_t n = 0;
        std::memcpy(&n, &k.f_fsid, sizeof(n));
        if (n) d.mark = std::to_string(n);
    }
    return true;
}

bool file_info(const std::string& path, uint64_t& bytes, uint64_t& changed, Error& e) {
    struct stat s{};
    if (::stat(path.c_str(), &s) != 0) return system_error(e);
    if (!S_ISREG(s.st_mode)) return fail(e, Trouble::Exists, "it is not a file");
    bytes = static_cast<uint64_t>(s.st_size);
    changed = static_cast<uint64_t>(s.st_mtim.tv_sec) * 1000000000ull + static_cast<uint64_t>(s.st_mtim.tv_nsec);
    return true;
}

bool there(const std::string& path) {
    struct stat s{};
    return ::lstat(path.c_str(), &s) == 0;
}

bool remove(const std::string& path, Error& e) { return ::unlink(path.c_str()) == 0 || errno == ENOENT || errno == ENOTDIR || system_error(e); }

bool rename(const std::string& from, const std::string& to, bool replace, Error& e) {
    if (!replace) {
        // link() never takes the place of anything; where a file system has no second names, a look before has to do
        if (::link(from.c_str(), to.c_str()) == 0) {
            if (::unlink(from.c_str()) != 0) return system_error(e);
            flush_folder(to);
            return true;
        }
        if (errno == EEXIST) return system_error(e);
        if (there(to)) return fail(e, Trouble::Exists, "a file of this name is there");
    }
    if (::rename(from.c_str(), to.c_str()) != 0) return system_error(e);
    flush_folder(to);
    return true;
}

bool link(const std::string& there, const std::string& also, Error& e) { return ::link(there.c_str(), also.c_str()) == 0 || system_error(e); }

namespace {
bool write_small(const std::string& path, int how, std::string_view text, Error& e) {
    const int f = ::open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW | how, 0644);
    if (f < 0) return system_error(e);
    size_t at = 0;
    while (at < text.size()) {
        const ssize_t done = ::write(f, text.data() + at, text.size() - at);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) break;
        at += static_cast<size_t>(done);
    }
    const bool ok = at == text.size() && ::fsync(f) == 0;
    const int code = errno;
    ::close(f);
    return ok || system_error(e, code ? code : ENOSPC);
}
}  // namespace

bool append(const std::string& path, std::string_view text, Error& e) { return write_small(path, O_APPEND, text, e); }

bool save(const std::string& path, std::string_view text, Error& e) {
    const std::string next = path + ".new";
    if (write_small(next, O_TRUNC, text, e) && rename(next, path, true, e)) return true;
    ::unlink(next.c_str());
    return false;
}

bool load(const std::string& path, size_t most, std::string& text, Error& e) {
    text.clear();
    const int f = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f < 0) return system_error(e);
    struct stat s{};
    if (::fstat(f, &s) == 0 && static_cast<uint64_t>(s.st_size) > most) {
        ::close(f);
        return fail(e, Trouble::TooLarge, "larger than " + std::to_string(most) + " bytes");
    }
    char part[65536];
    for (;;) {
        const ssize_t n = ::read(f, part, sizeof(part));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) {
            const int code = errno;
            ::close(f);
            return system_error(e, code);
        }
        if (!n) break;
        text.append(part, static_cast<size_t>(n));
    }
    ::close(f);
    return true;
}

#endif
// ---------------------------------------------------------------------------------------------------------------------

bool make_folder(const std::string& path, Error& e) {
    std::error_code ec;
#ifdef _WIN32
    const fs::path p = wide(path);
#else
    const fs::path p = native(path);
#endif
    fs::create_directories(p, ec);
    if (!ec || fs::is_directory(p, ec)) return true;
    return system_error(e, static_cast<Code>(ec.value()));
}

}  // namespace bfuzed::disk
