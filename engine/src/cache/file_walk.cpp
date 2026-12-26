// A model file, read by several threads at once (cache/file_walk.hpp).
#include "cache/file_walk.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <mutex>
#include <semaphore>
#include <thread>

#include "cache/load_progress.hpp"
#include "memory/memory_now.hpp"
#include "platform/file_facts.hpp"
#include "util/console.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <memoryapi.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#endif

namespace bfuzed {
namespace {
constexpr uint32_t kStep = 1u << 20;                          // of a kept file: handed over in runs that still lie in the processor's cache when they are used
constexpr uint32_t kWindow = 256u << 10;                      // and copied in the runs that Windows' own cache has: larger ones, and smaller ones, take twice the time
constexpr int kCopies = 4;                                    // threads that copy out of it at a time: more of them only wait for one another in the system, and take everybody's processor time doing so
constexpr double kSilence = 120;                              // seconds without a byte from a drive that threads are waiting for
constexpr double kThere = 2e-3;                               // seconds in which the first run of a piece comes when it lies in memory, also beside the reads of the other threads. From a drive it takes longer

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string no_file(const std::string& path, long long code) { return "the file '" + path + "' cannot be opened (OS error " + std::to_string(code) + ")"; }
std::string no_read(uint64_t at, long long code) { return "reading failed at " + std::to_string(at) + ", OS error " + std::to_string(code); }

bool turns(const std::string& path) { return files::drive_kind(path) == files::DriveKind::Disk; }

}  // namespace

#ifdef _WIN32

struct WalkFile::Impl {
    std::string name;
    std::wstring path;
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    uint64_t bytes = 0;
    bool keep = false;

    HANDLE handle() const {
        return CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | (keep ? 0 : FILE_FLAG_NO_BUFFERING), nullptr);
    }
    bool refuses_pages() const {                              // some file systems open a file around the memory and say no to the first read
        alignas(kPage) uint8_t page[kPage];
        OVERLAPPED ov{};
        DWORD n = 0;
        return !ReadFile(file, page, kPage, &n, &ov) && GetLastError() == ERROR_INVALID_PARAMETER;
    }
};

struct WalkFile::Reader::Impl {
    const WalkFile::Impl& f;
    HANDLE file;                                              // its own: Windows does the reads through one handle one after the other
    DWORD error;                                              // why there is none
    void* view = nullptr;                                     // of what was asked for: the system fetches it for a view
};

WalkFile::WalkFile() : p_(new Impl) {}
WalkFile::~WalkFile() {
    if (p_->map) CloseHandle(p_->map);
    if (p_->file != INVALID_HANDLE_VALUE) CloseHandle(p_->file);
}

bool WalkFile::open(const std::string& path, bool keep, std::string& err) {
    Impl& m = *p_;
    m.name = path;
    const int n = MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0);
    m.path.resize(static_cast<size_t>(n));
    MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), m.path.data(), n);
    m.keep = keep;
    m.file = m.handle();
    if (!keep && (m.file == INVALID_HANDLE_VALUE || m.refuses_pages())) {
        if (m.file != INVALID_HANDLE_VALUE) CloseHandle(m.file);
        m.keep = true, m.file = m.handle();
    }
    LARGE_INTEGER size{};
    if (m.file == INVALID_HANDLE_VALUE || !GetFileSizeEx(m.file, &size)) { err = no_file(path, GetLastError()); return false; }
    m.bytes = static_cast<uint64_t>(size.QuadPart);
    if (m.keep && m.bytes) m.map = CreateFileMappingW(m.file, nullptr, PAGE_READONLY, 0, 0, nullptr);         // without it the reads come without asking, slower
    return true;
}

WalkFile::Reader::Reader(const WalkFile& f) : p_(new Impl{*f.p_, f.p_->handle(), GetLastError()}) {}
WalkFile::Reader::~Reader() {
    if (p_->view) UnmapViewOfFile(p_->view);
    if (p_->file != INVALID_HANDLE_VALUE) CloseHandle(p_->file);
}

void WalkFile::Reader::ask(uint64_t at, uint32_t bytes) {
    if (!p_->f.map || !bytes || at >= p_->f.bytes) return;
    constexpr uint64_t kGrain = 65536;                        // where a view may begin
    const uint64_t from = at / kGrain * kGrain;
    const size_t n = static_cast<size_t>(std::min<uint64_t>(at + bytes, p_->f.bytes) - from);
    if (p_->view) UnmapViewOfFile(p_->view);
    p_->view = MapViewOfFile(p_->f.map, FILE_MAP_READ, static_cast<DWORD>(from >> 32), static_cast<DWORD>(from), n);
    if (!p_->view) return;
    WIN32_MEMORY_RANGE_ENTRY range{p_->view, n};
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
}

bool WalkFile::Reader::read(uint64_t at, void* to, uint32_t bytes, uint32_t& got, std::string& err) {
    got = 0;
    if (p_->file == INVALID_HANDLE_VALUE) { err = no_file(p_->f.name, p_->error); return false; }
    while (got < bytes) {
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(at + got);
        ov.OffsetHigh = static_cast<DWORD>((at + got) >> 32);
        DWORD n = 0;
        if (!ReadFile(p_->file, static_cast<uint8_t*>(to) + got, p_->f.keep ? std::min(bytes - got, kWindow) : bytes - got, &n, &ov)) {
            if (GetLastError() == ERROR_HANDLE_EOF) return true;
            err = no_read(at + got, GetLastError());
            return false;
        }
        got += n;
        if (n == 0 || (!p_->f.keep && got % kPage)) return true;                                            // the end of the file
    }
    return true;
}

namespace {
// The thread's read ends now, with an error. False: this system has no way to do it.
bool end_read(std::thread& t) { CancelSynchronousIo(static_cast<HANDLE>(t.native_handle())); return true; }

// Bytes of RAM that hold nothing, not even a file that somebody may read again. A little less than there are: the system's own working set counts as used.
uint64_t unused_ram() {
    PERFORMANCE_INFORMATION p{};
    if (!GetPerformanceInfo(&p, sizeof p) || p.PhysicalAvailable <= p.SystemCache) return 0;
    return static_cast<uint64_t>(p.PhysicalAvailable - p.SystemCache) * p.PageSize;
}

// Whether nearly all of the file lies in memory: some pages of it, far apart, answer at once.
bool lies_there(const WalkFile& file) {
    constexpr int kPages = 40, kMissing = 4;
    constexpr double kAtOnce = 40e-6;                         // seconds. A drive takes at least twice as long
    WalkFile::Reader r(file);
    alignas(WalkFile::kPage) uint8_t page[WalkFile::kPage];
    int missing = 0;
    for (int i = 0; i < kPages && missing <= kMissing; ++i) {
        uint32_t got = 0;
        std::string none;
        const double t0 = now();
        if (!r.read(file.size() / kPages * static_cast<uint64_t>(i) / WalkFile::kPage * WalkFile::kPage, page, WalkFile::kPage, got, none)) return false;
        missing += now() - t0 > kAtOnce;
    }
    return missing <= kMissing;
}
}  // namespace

#else

struct WalkFile::Impl {
    int file = -1;
    uint64_t bytes = 0;
    bool keep = false;

    bool refuses_pages() const {                              // some file systems open a file around the memory and say no to the first read
        alignas(kPage) uint8_t page[kPage];
        return ::pread(file, page, kPage, 0) < 0 && errno == EINVAL;
    }
};

struct WalkFile::Reader::Impl { const WalkFile::Impl& f; };

WalkFile::WalkFile() : p_(new Impl) {}
WalkFile::~WalkFile() {
    if (p_->file >= 0) ::close(p_->file);
}

bool WalkFile::open(const std::string& path, bool keep, std::string& err) {
    Impl& m = *p_;
    m.keep = keep;
    m.file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (keep ? 0 : O_DIRECT));
    if (!keep && (m.file < 0 ? errno == EINVAL : m.refuses_pages())) {
        if (m.file >= 0) ::close(m.file);
        m.keep = true, m.file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    struct stat st{};
    if (m.file < 0 || ::fstat(m.file, &st) != 0) { err = no_file(path, errno); return false; }
    m.bytes = static_cast<uint64_t>(st.st_size);
    return true;
}

WalkFile::Reader::Reader(const WalkFile& f) : p_(new Impl{*f.p_}) {}
WalkFile::Reader::~Reader() = default;

void WalkFile::Reader::ask(uint64_t at, uint32_t bytes) {
    if (!p_->f.keep) return;
    constexpr uint32_t kOnce = 512u << 10;                    // the kernel takes no more of one request
    for (uint64_t from = at; from < at + bytes; from += kOnce) ::posix_fadvise(p_->f.file, static_cast<off_t>(from), kOnce, POSIX_FADV_WILLNEED);
}

bool WalkFile::Reader::read(uint64_t at, void* to, uint32_t bytes, uint32_t& got, std::string& err) {
    got = 0;
    while (got < bytes) {
        const ssize_t n = ::pread(p_->f.file, static_cast<uint8_t*>(to) + got, bytes - got, static_cast<off_t>(at + got));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { err = no_read(at + got, errno); return false; }
        got += static_cast<uint32_t>(n);
        if (n == 0 || (!p_->f.keep && got % kPage)) return true;                                            // the end of the file
    }
    return true;
}

namespace {
bool end_read(std::thread&) { return false; }

uint64_t unused_ram() {
    std::ifstream f("/proc/meminfo");
    for (std::string line; std::getline(f, line);)
        if (line.compare(0, 8, "MemFree:") == 0) return std::strtoull(line.c_str() + 8, nullptr, 10) << 10;
    return 0;
}

bool lies_there(const std::string& path) {
    const int f = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (f < 0 || ::fstat(f, &st) != 0 || st.st_size <= 0) { if (f >= 0) ::close(f); return false; }
    const size_t bytes = static_cast<size_t>(st.st_size), pages = (bytes + WalkFile::kPage - 1) / WalkFile::kPage;
    void* const at = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, f, 0);
    ::close(f);
    if (at == MAP_FAILED) return false;
    std::vector<unsigned char> there(pages);                  // the system knows it of every page
    const bool known = ::mincore(at, bytes, there.data()) == 0;
    ::munmap(at, bytes);
    return known && static_cast<double>(std::count_if(there.begin(), there.end(), [](unsigned char c) { return c & 1; })) > 0.9 * static_cast<double>(pages);
}
}  // namespace

#endif

bool worth_keeping(const std::string& path, uint64_t bytes, uint64_t ram) {
    constexpr uint64_t kSpare = 4ull << 30;
    if (host_available_now() <= bytes + ram + kSpare) return false;
    if (files::drive_kind(path) != files::DriveKind::Nvme || unused_ram() > bytes + ram) return true;
#ifdef _WIN32
    WalkFile file;
    std::string none;
    return file.open(path, true, none) && lies_there(file);
#else
    return lies_there(path);
#endif
}

void fetch_program() {
#ifdef _WIN32
    std::thread([] {                                          // as it is mapped: Windows keeps a program's pages apart from those of the same file
        auto* const me = reinterpret_cast<uint8_t*>(GetModuleHandleW(nullptr));
        const auto* const head = reinterpret_cast<const IMAGE_NT_HEADERS*>(me + reinterpret_cast<const IMAGE_DOS_HEADER*>(me)->e_lfanew);
        WIN32_MEMORY_RANGE_ENTRY range{me, head->OptionalHeader.SizeOfImage};
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
    }).detach();
#else
    fetch_ahead("/proc/self/exe");
#endif
}

void fetch_ahead(const std::string& path) {
    std::thread([path] {
        try {
            if (turns(path)) return;
            std::error_code none;
            std::vector<std::string> files;
            if (std::filesystem::is_directory(path, none)) {
                for (std::filesystem::directory_iterator it(path, none), end; !none && it != end; it.increment(none))
                    if (it->is_regular_file(none) && it->file_size(none) > (1u << 20)) files.push_back(it->path().string());
            } else {
                files.push_back(path);
            }
            for (const std::string& f : files) {
                WalkFile file;
                std::string err;
                if (!file.open(f, true, err)) continue;
                WalkFile::Reader r(file);
                for (uint64_t at = 0; at < file.size() && !load_progress::given_up(); at += kWalkPiece) r.ask(at, kWalkPiece);
            }
        } catch (const std::exception&) {                     // whoever reads it says what is wrong with it
        }
    }).detach();
}

uint64_t WalkFile::size() const { return p_->bytes; }
bool WalkFile::keeps() const { return p_->keep; }

bool walk_file(const std::string& path, bool keep, const std::vector<FileStretch>& stretch, int threads, const WalkHands& hands, std::string& err) {
    constexpr uint64_t kPage = WalkFile::kPage;
    std::vector<FileStretch> piece;
    for (const FileStretch& s : stretch)
        for (uint64_t at = s.at, end = s.at + s.bytes; at < end;) {
            const uint64_t to = std::min(end, at / kPage * kPage + kWalkPiece);
            piece.push_back({at, to - at});
            at = to;
        }
    if (piece.empty()) return true;
    WalkFile file;
    if (!file.open(path, keep, err)) return false;
    const size_t n = std::min(static_cast<size_t>(std::clamp(threads, 1, turns(path) ? 2 : 256)), piece.size());

    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::counting_semaphore<> copies(kCopies);
    std::mutex mu;
    std::condition_variable over;
    size_t ended = 0;                                         // threads
    std::atomic<uint64_t> moved{0};                           // reads that have ended
    const std::unique_ptr<std::atomic<bool>[]> waits(new std::atomic<bool>[n]());                          // the thread waits for a read
    const auto fail = [&](const std::string& why) {
        const std::lock_guard<std::mutex> lock(mu);
        if (!stop.exchange(true)) err = why;
    };
    const auto work = [&](int thread) {
        try {
            WalkFile::Reader r(file);
            const auto read = [&](uint64_t at, void* to, uint32_t bytes, uint32_t& got, std::string& why) {
                waits[static_cast<size_t>(thread)] = true;
                const bool ok = r.read(at, to, bytes, got, why);
                waits[static_cast<size_t>(thread)] = false;
                ++moved;
                return ok;
            };
            bool there = false;                               // whether the last piece lay in memory: then the next one is taken as it is, for asking costs as much as copying
            for (size_t i; !stop && (i = next.fetch_add(1)) < piece.size();) {
                if (load_progress::given_up()) return fail("the start was stopped");
                std::string why;
                uint8_t* const room = hands.room(thread, why);
                if (!room) return fail(why);
                const FileStretch& p = piece[i];
                const uint64_t from = p.at / kPage * kPage;
                const uint32_t skip = static_cast<uint32_t>(p.at - from), step = file.keeps() ? kStep : kWalkRoom;
                const double t0 = now();
                if (!there) r.ask(p.at, static_cast<uint32_t>(p.bytes));
                for (uint32_t done = 0; done < p.bytes;) {
                    const uint32_t want = std::min(step, static_cast<uint32_t>(p.bytes) - done);
                    uint32_t got = 0;
                    if (file.keeps()) {
                        const bool few = there;
                        if (few) copies.acquire();
                        const bool ok = read(p.at + done, room + skip + done, want, got, why);
                        if (few) copies.release();
                        if (!ok) return fail(why);
                    } else {
                        if (!read(from, room, static_cast<uint32_t>((skip + p.bytes + kPage - 1) / kPage * kPage), got, why)) return fail(why);
                        got = got > skip ? std::min(got - skip, want) : 0;
                    }
                    if (got < want) return fail("the file is not complete. Download it again");
                    if (!done && file.keeps()) {
                        const bool quick = now() - t0 < (there ? 1.0 : 1.5) * kThere * std::max(0.3, static_cast<double>(want) / kStep);
                        if (there && !quick) r.ask(p.at + want, static_cast<uint32_t>(p.bytes) - want);
                        there = quick;
                    }
                    if (!hands.take({p.at + done, want, room + skip + done, thread}, why)) return fail(why);
                    done += want;
                }
                load_progress::read(p.bytes);
            }
        } catch (const std::exception& e) {
            fail(e.what());
        }
    };
    std::vector<std::thread> t;
    try {
        t.reserve(n);
        for (size_t i = 0; i < n; ++i)
            t.emplace_back([&, i] {
                work(static_cast<int>(i));
                {
                    const std::lock_guard<std::mutex> lock(mu);
                    ++ended;
                }
                over.notify_one();
            });
    } catch (const std::exception& e) {                       // no more threads: those that there are do it
        if (t.empty()) fail(e.what());
    }
    {   // A drive may stop answering, or the computer in the network that has the file. A read would wait for it as long as the system does, and with it a start that nobody wants any more.
        std::unique_lock<std::mutex> lock(mu);
        uint64_t last = 0;
        double heard = now();
        bool told = false;
        while (!over.wait_for(lock, std::chrono::milliseconds(200), [&] { return ended == t.size(); })) {
            const uint64_t m = moved;
            if (m != last || std::none_of(waits.get(), waits.get() + n, [](const std::atomic<bool>& w) { return w.load(); })) last = m, heard = now();
            const bool silent = now() - heard > kSilence, unwanted = load_progress::given_up();
            if ((silent || unwanted) && !stop.exchange(true)) err = unwanted ? "the start was stopped" : "the drive has not answered for two minutes";
            if (!stop) continue;
            bool can = true;
            for (size_t i = 0; i < t.size(); ++i)
                if (waits[i]) can = end_read(t[i]) && can;
            if (silent && !can && !told) told = true, console::warn("No answer from the drive with '%s' (%.1f GB) for 2 minutes; the start ends as soon as it answers\n", path.c_str(), static_cast<double>(file.size()) / 1e9);
        }
    }
    for (std::thread& x : t) x.join();
    return !stop;
}

}  // namespace bfuzed
