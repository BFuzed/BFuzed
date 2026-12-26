#include "util/whole_file.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
constexpr int kTries = 40;                                    // a virus scanner or a backup has a file open for a moment: a second in all
constexpr std::chrono::milliseconds kBetween{25};

std::string file_of(const std::string& path) { return path.substr(path.find_last_of("/\\") + 1); }

#ifdef _WIN32
std::wstring wide(const std::string& s) { return fs::path(reinterpret_cast<const char8_t*>(s.c_str())).wstring(); }

std::string reason(DWORD e) {
    if (e == ERROR_DISK_FULL || e == ERROR_HANDLE_DISK_FULL) return "the drive is full";
    if (e == ERROR_ACCESS_DENIED || e == ERROR_WRITE_PROTECT) return "Windows does not allow it";
    if (e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION) return "another program has it open";
    return "Windows error " + std::to_string(e);
}
bool passes(DWORD e) { return e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION || e == ERROR_ACCESS_DENIED || e == ERROR_UNABLE_TO_REMOVE_REPLACED; }

bool write_new(const std::string& path, std::string_view text, bool, std::string& err) {
    const HANDLE f = CreateFileW(wide(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return err = reason(GetLastError()), false;
    DWORD put = 0;
    const bool ok = WriteFile(f, text.data(), static_cast<DWORD>(text.size()), &put, nullptr) && put == text.size() && FlushFileBuffers(f);
    if (!ok) err = reason(GetLastError());
    CloseHandle(f);
    if (!ok) DeleteFileW(wide(path).c_str());
    return ok;
}
bool take_place(const std::string& fresh, const std::string& path, std::string& err) {
    const std::wstring from = wide(fresh), to = wide(path), old = wide(path + ".old");
    DWORD e = 0;
    for (int i = 0; i < kTries; ++i) {
        if (ReplaceFileW(to.c_str(), from.c_str(), old.c_str(), REPLACEFILE_IGNORE_MERGE_ERRORS | REPLACEFILE_IGNORE_ACL_ERRORS, nullptr, nullptr)) return true;
        e = GetLastError();
        // there was none, or the old one has its new name already, or this drive cannot do it in one call
        if (!passes(e) && MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
        if (!passes(e) && !passes(e = GetLastError())) break;
        std::this_thread::sleep_for(kBetween);
    }
    err = reason(e);
    return false;
}
#else
std::string reason(int e) { return e == ENOSPC || e == EDQUOT ? "the drive is full" : e == EACCES || e == EPERM || e == EROFS ? "this user may not write there" : std::strerror(e); }

bool write_new(const std::string& path, std::string_view text, bool secret, std::string& err) {
    ::unlink(path.c_str());
    const int f = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, secret ? 0600 : 0644);
    if (f < 0) return err = reason(errno), false;
    bool ok = true;
    for (size_t at = 0; ok && at < text.size();) {
        const ssize_t n = ::write(f, text.data() + at, text.size() - at);
        ok = n > 0 || (n < 0 && errno == EINTR);
        at += n > 0 ? static_cast<size_t>(n) : 0;
    }
    ok = ok && ::fsync(f) == 0;
    if (!ok) err = reason(errno);
    ::close(f);
    if (!ok) ::unlink(path.c_str());
    return ok;
}
bool take_place(const std::string& fresh, const std::string& path, std::string& err) {
    const std::string old = path + ".old";
    ::unlink(old.c_str());
    if (::link(path.c_str(), old.c_str()) != 0 && errno != ENOENT) {                                      // a drive without second names: a copy, which may fail without harm
        std::error_code ec;
        fs::copy_file(path, old, fs::copy_options::overwrite_existing, ec);
    }
    if (::rename(fresh.c_str(), path.c_str()) != 0) return err = reason(errno), false;
    const std::string folder = fs::path(path).parent_path().string();
    if (const int d = ::open(folder.empty() ? "." : folder.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC); d >= 0) ::fsync(d), ::close(d);
    return true;
}
#endif

}  // namespace

bool write_whole(const std::string& path, std::string_view text, std::string& err, bool secret) {
    static std::atomic<unsigned> count{0};
    std::error_code ec;
    fs::create_directories(fs::path(reinterpret_cast<const char8_t*>(path.c_str())).parent_path(), ec);
    const std::string fresh = path + ".new" + std::to_string(count.fetch_add(1) % 16);                    // two threads never write into the same one
    std::string why;
    if (write_new(fresh, text, secret, why)) {
        static std::mutex one;                                // two of ours that take the same place at once would each find it half changed by the other
        const std::lock_guard<std::mutex> lock(one);
        if (take_place(fresh, path, why)) return true;
    }
    fs::remove(fs::path(reinterpret_cast<const char8_t*>(fresh.c_str())), ec);
    err = file_of(path) + " could not be saved: " + why + ".";
    return false;
}

FileRead read_whole(const std::string& path, std::string& text, std::string& err) {
    text.clear();
#ifdef _WIN32
    HANDLE f = INVALID_HANDLE_VALUE;
    DWORD e = 0;
    for (int i = 0; i < kTries && f == INVALID_HANDLE_VALUE; ++i) {
        f = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f != INVALID_HANDLE_VALUE) break;
        e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return FileRead::NotThere;
        if (!passes(e)) break;
        std::this_thread::sleep_for(kBetween);
    }
    if (f == INVALID_HANDLE_VALUE) return err = file_of(path) + " cannot be read: " + reason(e) + ".", FileRead::Failed;
    char piece[16384];
    DWORD n = 0;
    bool ok = true;
    while ((ok = ::ReadFile(f, piece, sizeof(piece), &n, nullptr) != 0) && n > 0) text.append(piece, n);
    if (!ok) err = file_of(path) + " cannot be read: " + reason(GetLastError()) + ".";
    CloseHandle(f);
    return ok ? FileRead::Yes : FileRead::Failed;
#else
    const int f = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f < 0) {
        if (errno == ENOENT || errno == ENOTDIR) return FileRead::NotThere;
        return err = file_of(path) + " cannot be read: " + reason(errno) + ".", FileRead::Failed;
    }
    char piece[16384];
    ssize_t n = 0;
    while ((n = ::read(f, piece, sizeof(piece))) > 0 || (n < 0 && errno == EINTR))
        if (n > 0) text.append(piece, static_cast<size_t>(n));
    if (n < 0) err = file_of(path) + " cannot be read: " + reason(errno) + ".";
    ::close(f);
    return n < 0 ? FileRead::Failed : FileRead::Yes;
#endif
}

Json read_own_json(const std::string& path, std::string& note) {
    const auto object = [](const std::string& text, Json& j, std::string& err) {
        const size_t mark = text.compare(0, 3, "\xEF\xBB\xBF") == 0 ? 3 : 0;                               // some editors put it there
        if (!json_parse(text.substr(mark), j, err)) return false;
        if (j.type != Json::Obj) err = "it holds no JSON object";
        return j.type == Json::Obj;
    };
    std::string text, err;
    Json j;
    const FileRead r = read_whole(path, text, err);
    if (r == FileRead::Yes && object(text, j, err)) return j;
    if (r == FileRead::NotThere) return {};                   // also when somebody has deleted it to begin anew
    if (r == FileRead::Yes) {                                 // what somebody has written there is not thrown away
        std::error_code ec;
        const fs::path from(reinterpret_cast<const char8_t*>(path.c_str())), aside(reinterpret_cast<const char8_t*>((path + ".bad").c_str()));
        fs::copy_file(from, aside, fs::copy_options::overwrite_existing, ec);
    }
    std::string before, ignored;
    Json old;
    const bool have = read_whole(path + ".old", before, ignored) == FileRead::Yes && object(before, old, ignored);
    const std::string what = r == FileRead::Yes ? file_of(path) + " cannot be read (" + err + "); it is kept as " + file_of(path) + ".bad." : err;
    note = what + (have ? " The one before it is used." : " BFuzed goes on without it.");
    return have ? old : Json();
}

}  // namespace bfuzed
