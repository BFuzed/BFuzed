// POSIX implementation of the Win32 subset in win32_shim.hpp. Empty on Windows.
#ifndef _WIN32

#include "platform/win32_shim.hpp"

#include <cerrno>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <unordered_map>

#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
// A file HANDLE is fd + 1 (0 stays "no handle"); a mapping HANDLE is a heap record. Small values are file handles.
constexpr uintptr_t kMaxFileHandle = 1u << 24;

struct Mapping {
    int fd = -1;        // duplicate of the file descriptor
    size_t bytes = 0;
};

bool is_file_handle(HANDLE h) { return reinterpret_cast<uintptr_t>(h) != 0 && reinterpret_cast<uintptr_t>(h) < kMaxFileHandle; }
HANDLE from_fd(int fd) { return reinterpret_cast<HANDLE>(static_cast<uintptr_t>(fd) + 1); }
int to_fd(HANDLE h) { return static_cast<int>(reinterpret_cast<uintptr_t>(h)) - 1; }

// base address -> length, for VirtualFree and UnmapViewOfFile (which, like munmap, need the size)
std::mutex g_reg_mu;
std::unordered_map<const void*, size_t> g_regions;
void reg_add(const void* p, size_t n) { std::lock_guard<std::mutex> g(g_reg_mu); g_regions[p] = n; }
size_t reg_take(const void* p) {
    std::lock_guard<std::mutex> g(g_reg_mu);
    auto it = g_regions.find(p);
    if (it == g_regions.end()) return 0;
    const size_t n = it->second;
    g_regions.erase(it);
    return n;
}

int64_t overlapped_offset(const OVERLAPPED* ov) { return static_cast<int64_t>((static_cast<uint64_t>(ov->OffsetHigh) << 32) | ov->Offset); }

}  // namespace

HANDLE CreateFileA(const char* path, DWORD access, DWORD /*share*/, void* /*security*/, DWORD disposition, DWORD flags, HANDLE /*templ*/) {
    int of = O_CLOEXEC;
    const bool rd = (access & GENERIC_READ) != 0, wr = (access & GENERIC_WRITE) != 0;
    of |= (rd && wr) ? O_RDWR : (wr ? O_WRONLY : O_RDONLY);
    switch (disposition) {
        case CREATE_NEW: of |= O_CREAT | O_EXCL; break;
        case CREATE_ALWAYS: of |= O_CREAT | O_TRUNC; break;
        case OPEN_ALWAYS: of |= O_CREAT; break;
        default: break;   // OPEN_EXISTING
    }
    int fd = -1;
    if (flags & FILE_FLAG_NO_BUFFERING) {
        fd = ::open(path, of | O_DIRECT, 0644);
        if (fd < 0 && errno == EINVAL) fd = ::open(path, of, 0644);   // the file system has no direct I/O (tmpfs, 9p / drvfs under WSL): buffered reads, same contract
    } else {
        fd = ::open(path, of, 0644);
    }
    if (fd < 0) return INVALID_HANDLE_VALUE;
#ifdef POSIX_FADV_SEQUENTIAL
    if (flags & FILE_FLAG_SEQUENTIAL_SCAN) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    else if (flags & FILE_FLAG_RANDOM_ACCESS) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    return from_fd(fd);
}

BOOL ReadFile(HANDLE h, void* dst, DWORD n, DWORD* got, OVERLAPPED* ov) {
    if (!is_file_handle(h)) { errno = EBADF; return FALSE; }
    ssize_t r;
    do {
        r = ov ? ::pread(to_fd(h), dst, n, overlapped_offset(ov)) : ::read(to_fd(h), dst, n);
    } while (r < 0 && errno == EINTR);
    if (r < 0) { if (got) *got = 0; return FALSE; }
    if (got) *got = static_cast<DWORD>(r);
    return TRUE;
}

int file_descriptor(HANDLE h) { return is_file_handle(h) ? to_fd(h) : -1; }

BOOL WriteFile(HANDLE h, const void* src, DWORD n, DWORD* done, OVERLAPPED* ov) {
    if (!is_file_handle(h)) { errno = EBADF; return FALSE; }
    ssize_t r;
    do {
        r = ov ? ::pwrite(to_fd(h), src, n, overlapped_offset(ov)) : ::write(to_fd(h), src, n);
    } while (r < 0 && errno == EINTR);
    if (r < 0) { if (done) *done = 0; return FALSE; }
    if (done) *done = static_cast<DWORD>(r);
    return TRUE;
}

BOOL SetFilePointerEx(HANDLE h, LARGE_INTEGER dist, LARGE_INTEGER* now, DWORD method) {
    if (!is_file_handle(h)) { errno = EBADF; return FALSE; }
    const int wh = method == FILE_CURRENT ? SEEK_CUR : (method == FILE_END ? SEEK_END : SEEK_SET);
    const off_t r = ::lseek(to_fd(h), static_cast<off_t>(dist.QuadPart), wh);
    if (r < 0) return FALSE;
    if (now) now->QuadPart = r;
    return TRUE;
}

BOOL SetEndOfFile(HANDLE h) {
    if (!is_file_handle(h)) { errno = EBADF; return FALSE; }
    const off_t at = ::lseek(to_fd(h), 0, SEEK_CUR);
    return at >= 0 && ::ftruncate(to_fd(h), at) == 0;
}

BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER* size) {
    struct stat st{};
    if (!is_file_handle(h) || ::fstat(to_fd(h), &st) != 0) return FALSE;
    size->QuadPart = static_cast<int64_t>(st.st_size);
    return TRUE;
}

BOOL FlushFileBuffers(HANDLE h) { return is_file_handle(h) && ::fsync(to_fd(h)) == 0; }
BOOL DeleteFileA(const char* path) { return ::unlink(path) == 0; }
BOOL MoveFileExA(const char* from, const char* to, DWORD flags) {
    if (!(flags & MOVEFILE_REPLACE_EXISTING) && ::access(to, F_OK) == 0) { errno = EEXIST; return FALSE; }
    return ::rename(from, to) == 0;
}

BOOL CloseHandle(HANDLE h) {
    if (is_file_handle(h)) return ::close(to_fd(h)) == 0;
    if (h == nullptr || h == INVALID_HANDLE_VALUE) return FALSE;
    auto* m = static_cast<Mapping*>(h);
    ::close(m->fd);
    delete m;
    return TRUE;
}

DWORD GetLastError() { return static_cast<DWORD>(errno); }
void SetLastError(DWORD e) { errno = static_cast<int>(e); }

HANDLE CreateFileMappingA(HANDLE file, void*, DWORD, DWORD, DWORD, const char*) {
    struct stat st{};
    if (!is_file_handle(file) || ::fstat(to_fd(file), &st) != 0) return nullptr;
    const int fd = ::fcntl(to_fd(file), F_DUPFD_CLOEXEC, 0);
    if (fd < 0) return nullptr;
    auto* m = new Mapping;
    m->fd = fd;
    m->bytes = static_cast<size_t>(st.st_size);
    return m;
}

void* MapViewOfFile(HANDLE mapping, DWORD, DWORD, DWORD, size_t) {
    if (!mapping || is_file_handle(mapping)) return nullptr;
    auto* m = static_cast<Mapping*>(mapping);
    void* p = ::mmap(nullptr, m->bytes, PROT_READ, MAP_SHARED, m->fd, 0);
    if (p == MAP_FAILED) return nullptr;
    reg_add(p, m->bytes);
    return p;
}

BOOL UnmapViewOfFile(const void* base) {
    const size_t n = reg_take(base);
    return n != 0 && ::munmap(const_cast<void*>(base), n) == 0;
}

void* VirtualAlloc(void*, size_t bytes, DWORD, DWORD) {
    if (bytes == 0) return nullptr;
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    reg_add(p, bytes);
    return p;
}

BOOL VirtualFree(void* p, size_t, DWORD) {
    const size_t n = reg_take(p);
    return n != 0 && ::munmap(p, n) == 0;
}

void Sleep(DWORD ms) {
    timespec ts{static_cast<time_t>(ms / 1000), static_cast<long>(ms % 1000) * 1000000l};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}
BOOL SwitchToThread() { return sched_yield() == 0; }

namespace {
pid_t this_tid() { return static_cast<pid_t>(::syscall(SYS_gettid)); }
}

HANDLE GetCurrentThread() { return reinterpret_cast<HANDLE>(static_cast<uintptr_t>(1)); }   // pseudo handle: always "the calling thread"
HANDLE GetCurrentProcess() { return INVALID_HANDLE_VALUE; }   // pseudo handle (-1), as on Windows

int GetThreadPriority(HANDLE) {
    errno = 0;
    const int nice = getpriority(PRIO_PROCESS, static_cast<id_t>(this_tid()));
    if (errno != 0) return THREAD_PRIORITY_ERROR_RETURN;
    return nice <= -5 ? THREAD_PRIORITY_HIGHEST : nice < 0 ? THREAD_PRIORITY_ABOVE_NORMAL : nice == 0 ? THREAD_PRIORITY_NORMAL : nice < 10 ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_IDLE;
}

BOOL SetThreadPriority(HANDLE, int level) {
    int nice = 0;
    if (level == THREAD_MODE_BACKGROUND_BEGIN) nice = 10;
    else if (level == THREAD_MODE_BACKGROUND_END) nice = 0;
    else if (level <= THREAD_PRIORITY_IDLE) nice = 19;
    else if (level < THREAD_PRIORITY_NORMAL) nice = level <= THREAD_PRIORITY_LOWEST ? 10 : 5;
    else if (level == THREAD_PRIORITY_ABOVE_NORMAL) nice = -2;
    else if (level >= THREAD_PRIORITY_HIGHEST) nice = -5;
    // lowering the priority always works; raising it needs CAP_SYS_NICE or RLIMIT_NICE: refused quietly, the thread keeps its priority
    return setpriority(PRIO_PROCESS, static_cast<id_t>(this_tid()), nice) == 0;
}

ULONG_PTR SetThreadAffinityMask(HANDLE, ULONG_PTR mask) {
    cpu_set_t prev, set;
    CPU_ZERO(&prev);
    CPU_ZERO(&set);
    if (sched_getaffinity(this_tid(), sizeof(prev), &prev) != 0) return 0;
    for (unsigned b = 0; b < 8 * sizeof(mask) && b < CPU_SETSIZE; ++b)
        if (mask & (static_cast<ULONG_PTR>(1) << b)) CPU_SET(b, &set);
    if (sched_setaffinity(this_tid(), sizeof(set), &set) != 0) return 0;
    ULONG_PTR old = 0;
    for (unsigned b = 0; b < 8 * sizeof(old) && b < CPU_SETSIZE; ++b)
        if (CPU_ISSET(b, &prev)) old |= static_cast<ULONG_PTR>(1) << b;
    return old;
}

DWORD GetModuleFileNameA(void*, char* buf, DWORD size) {
    const ssize_t n = ::readlink("/proc/self/exe", buf, size);
    if (n < 0) return 0;
    if (static_cast<DWORD>(n) >= size) { buf[size - 1] = 0; return size; }
    buf[n] = 0;
    return static_cast<DWORD>(n);
}

DWORD GetCurrentProcessId() { return static_cast<DWORD>(::getpid()); }

DWORD GetTempPathA(DWORD size, char* buf) {
    const char* t = "/tmp/";
    const DWORD n = 5;
    if (size <= n) return n + 1;
    for (DWORD i = 0; i <= n; ++i) buf[i] = t[i];
    return n;
}

#endif  // !_WIN32
