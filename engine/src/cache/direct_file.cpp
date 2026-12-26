// Unbuffered asynchronous file reads (direct_file.hpp).
//
// Windows: the file is opened overlapped and without buffering (or through the cache when it is also mapped elsewhere), associated with its own I/O
// completion port, and reads are started by issuing threads (private, or a process-wide pool). POSIX: O_DIRECT and blocking pread in worker threads.
#include "cache/direct_file.hpp"
#include "cache/load_progress.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#endif

namespace bfuzed {
double now_us() {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()) / 1000.0;
}

namespace {
std::mutex g_cached_mu;
std::vector<std::string> g_cached_paths;   // the files read through the OS file cache
#ifdef _WIN32
std::vector<HANDLE> g_cached_held;         // each of them, open through it: as long as that is so nobody makes Windows drop its pages by opening it around them
std::wstring widen(const std::string& s);
#endif
}  // namespace

void set_cached_reads(const std::vector<std::string>& paths) {
    std::lock_guard<std::mutex> lk(g_cached_mu);
#ifdef _WIN32
    std::vector<HANDLE> held;
    for (const std::string& p : paths)
        if (const HANDLE h = CreateFileW(widen(p).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr); h != INVALID_HANDLE_VALUE) held.push_back(h);
    std::swap(held, g_cached_held);        // the new ones first: a file that stays on the list is never closed in between
    for (const HANDLE h : held) CloseHandle(h);
#endif
    g_cached_paths = paths;
}
void set_cached_reads(const std::string& path) { set_cached_reads(path.empty() ? std::vector<std::string>{} : std::vector<std::string>{path}); }

bool cached_reads_for(const std::string& path) {
    std::lock_guard<std::mutex> lk(g_cached_mu);
    return std::find(g_cached_paths.begin(), g_cached_paths.end(), path) != g_cached_paths.end();
}

namespace {
constexpr uint64_t kAlign = DirectFile::alignment();
constexpr int kMaxWorkers = 256;
constexpr int kSharedThreads = 16;

uint16_t clamp16(uint64_t v) { return static_cast<uint16_t>(v > 65535 ? 65535 : v); }

// What wait() hands out.
int counted(const Completion* c, int n) {
    uint64_t bytes = 0;
    for (int i = 0; i < n; ++i) bytes += c[i].bytes;
    if (bytes) load_progress::read(bytes);
    return n;
}

// one queued read
struct Job {
    uint64_t offset = 0;   // absolute (the section offset is already added)
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

}  // namespace

#ifdef _WIN32
// =====================================================================================================================
// Windows
// =====================================================================================================================
namespace {
constexpr ULONG_PTR kKeyWake = 1;     // posted by wake()
constexpr ULONG_PTR kKeyNudge = 2;    // posted after an immediate completion was buffered
constexpr DWORD kDefaultWorkers = 16;
constexpr LONG kStatusEndOfFile = static_cast<LONG>(0xC0000011);

// The kernel owns this record from ReadFile until its packet is taken from the port. OVERLAPPED comes first: the packet carries its address.
struct Request {
    OVERLAPPED ov;
    uint64_t tag;
};

}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    std::atomic<bool> opened{false};
    bool unbuffered = false;
    bool shared = false;
    uint64_t file_size = 0;

    std::atomic<long long> in_flight{0};   // reads the kernel took and whose packet has not been taken yet

    std::mutex req_mu;
    std::vector<Request*> req_free;
    std::vector<Request*> req_all;

    std::mutex buf_mu;
    std::deque<Completion> buffered;   // completions waiting for the next wait()

    // private issuing threads
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<Job> queue;
    std::vector<std::thread> threads;
    bool q_stop = false;

    // shared pool bookkeeping of this file
    std::atomic<int> shared_jobs{0};
    std::mutex sj_mu;
    std::condition_variable sj_cv;
    std::atomic<bool> closing{false};

    ~Impl() {
        for (Request* r : req_all) delete r;
    }

    Request* take_request() {
        {
            std::lock_guard<std::mutex> lk(req_mu);
            if (!req_free.empty()) {
                Request* r = req_free.back();
                req_free.pop_back();
                return r;
            }
        }
        Request* r = new Request{};
        std::lock_guard<std::mutex> lk(req_mu);
        req_all.push_back(r);
        return r;
    }
    void return_request(Request* r) {
        std::lock_guard<std::mutex> lk(req_mu);
        req_free.push_back(r);
    }

    // Starts one read. The in-flight count goes up BEFORE the read starts: a read that completes at once can have its packet taken by a waiter before
    // this thread would record it, and a count below zero would make close() wait for a packet that was already taken.
    void issue(const Job& j) {
        Request* r = take_request();
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = static_cast<DWORD>(j.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = static_cast<DWORD>(j.offset >> 32);
        r->tag = j.tag;
        in_flight.fetch_add(1);
        if (ReadFile(file, j.buffer, j.length, nullptr, &r->ov)) return;   // a packet is on its way even for a synchronous success
        const DWORD e = GetLastError();
        if (e == ERROR_IO_PENDING) return;
        // the kernel did not take the read: no packet will come
        return_request(r);
        in_flight.fetch_sub(1);
        Completion c;
        c.tag = j.tag;
        c.bytes = 0;
        c.ok = (e == ERROR_HANDLE_EOF);
        c.os_error = c.ok ? 0 : clamp16(e);
        {
            std::lock_guard<std::mutex> lk(buf_mu);
            buffered.push_back(c);
        }
        PostQueuedCompletionStatus(port, 0, kKeyNudge, nullptr);   // wakes a waiter blocked on the port
    }

    void private_worker() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [this] { return q_stop || !queue.empty(); });
                if (q_stop) return;
                j = queue.front();
                queue.pop_front();
            }
            issue(j);
        }
    }

    // The count drops under the mutex close() waits on: once close() sees zero nothing of this object is touched any more (no use after free).
    void shared_job_done() {
        std::lock_guard<std::mutex> lk(sj_mu);
        if (shared_jobs.fetch_sub(1) == 1) sj_cv.notify_all();
    }
};

namespace {
// The process-wide pool that starts the reads of every file opened with shared issuers. Created at first use, never destroyed.
class SharedIssuers {
public:
    static SharedIssuers& get() {
        static SharedIssuers* pool = new SharedIssuers();
        return *pool;
    }
    void post(DirectFile::Impl* f, const Job& j);
    size_t queued() {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size();
    }

private:
    SharedIssuers();
    struct Item {
        DirectFile::Impl* file;
        Job job;
    };
    void run();
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::vector<std::thread> threads_;
};

SharedIssuers::SharedIssuers() {
    threads_.reserve(kSharedThreads);
    for (int i = 0; i < kSharedThreads; ++i) threads_.emplace_back([this] { run(); });
}

void SharedIssuers::post(DirectFile::Impl* f, const Job& j) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        q_.push_back(Item{f, j});
    }
    cv_.notify_one();
}

void SharedIssuers::run() {
    for (;;) {
        Item it;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return !q_.empty(); });
            it = q_.front();
            q_.pop_front();
        }
        if (!it.file->closing.load()) it.file->issue(it.job);
        it.file->shared_job_done();
    }
}

std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

}  // namespace

DirectFile::DirectFile() : p_(new Impl()) {}
DirectFile::~DirectFile() { close(); }

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere, bool shared_issuers) {
    close();
    Impl& m = *p_;
    if (cached_reads_for(path)) mapped_elsewhere = true;   // this start reads the file through the cache (set_cached_reads)
    if (workers != 0 && (workers < 1 || workers > kMaxWorkers)) {
        err = "DirectFile: workers must be 0 (default) or 1..256";
        return false;
    }
    // Without buffering the cache manager never holds the pages. With a mapped view or cached reads on the same file NTFS serialises unbuffered
    // reads, so a file that is mapped elsewhere is read through the cache (same alignment rules). Random access turns read-ahead off; overlapped
    // allows many reads in flight.
    DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (!mapped_elsewhere) flags |= FILE_FLAG_NO_BUFFERING;
    m.file = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (m.file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: '" + path + "' cannot be opened (OS error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    const auto abandon = [&m]() {
        if (m.port) CloseHandle(m.port);
        if (m.file != INVALID_HANDLE_VALUE) CloseHandle(m.file);
        m.port = nullptr;
        m.file = INVALID_HANDLE_VALUE;
        m.file_size = 0;
    };
    m.unbuffered = !mapped_elsewhere;
    if (m.unbuffered) {
        FILE_STORAGE_INFO info{};
        if (GetFileInformationByHandleEx(m.file, FileStorageInfo, &info, sizeof info) && info.LogicalBytesPerSector != 0 &&
            kAlign % info.LogicalBytesPerSector != 0) {
            err = "DirectFile: '" + path + "' is on a drive with " + std::to_string(info.LogicalBytesPerSector) +
                  "-byte sectors; unbuffered reads are aligned to 4096 bytes";
            abandon();
            return false;
        }
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(m.file, &sz)) {
        err = "DirectFile: the size of '" + path + "' cannot be read";
        abandon();
        return false;
    }
    m.file_size = static_cast<uint64_t>(sz.QuadPart);
    m.port = CreateIoCompletionPort(m.file, nullptr, 0, 1);
    if (m.port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        abandon();
        return false;
    }
    m.shared = shared_issuers;
    m.closing = false;
    m.shared_jobs = 0;
    m.in_flight = 0;
    if (!shared_issuers) {
        try {
            const DWORD n = workers == 0 ? kDefaultWorkers : static_cast<DWORD>(workers);
            m.q_stop = false;
            m.threads.reserve(n);
            for (DWORD i = 0; i < n; ++i) m.threads.emplace_back([&m] { m.private_worker(); });
        } catch (const std::exception& ex) {
            err = std::string("DirectFile: cannot start issuing threads: ") + ex.what();
            {
                std::lock_guard<std::mutex> lk(m.q_mu);
                m.q_stop = true;
            }
            m.q_cv.notify_all();
            for (auto& t : m.threads) t.join();
            m.threads.clear();
            abandon();
            return false;
        }
    } else {
        try {
            SharedIssuers::get();   // starts the pool now, so a failure shows here
        } catch (const std::exception& ex) {
            err = std::string("DirectFile: cannot start issuing threads: ") + ex.what();
            abandon();
            return false;
        }
    }
    m.opened = true;
    return true;
}

void DirectFile::close() {
    Impl& m = *p_;
    if (!m.opened) {
        if (m.file != INVALID_HANDLE_VALUE || m.port) {   // an open that failed half-way never gets here, but be safe
            if (m.port) CloseHandle(m.port);
            if (m.file != INVALID_HANDLE_VALUE) CloseHandle(m.file);
            m.port = nullptr;
            m.file = INVALID_HANDLE_VALUE;
        }
        return;
    }
    // 1. stop issuing. Reads that were queued but never started are dropped.
    m.opened = false;
    if (!m.shared) {
        {
            std::lock_guard<std::mutex> lk(m.q_mu);
            m.q_stop = true;
            m.queue.clear();
        }
        m.q_cv.notify_all();
        for (auto& t : m.threads) t.join();
        m.threads.clear();
    } else {
        m.closing = true;
        std::unique_lock<std::mutex> lk(m.sj_mu);
        m.sj_cv.wait(lk, [&m] { return m.shared_jobs.load() == 0; });
    }
    // 2. drain: cancel everything outstanding, then take packets until every started read has delivered its own. A packet exists only once the kernel
    //    has stopped writing the caller's buffer, so afterwards nothing can land in memory the caller releases.
    CancelIoEx(m.file, nullptr);
    while (m.in_flight.load() > 0) {
        OVERLAPPED_ENTRY ent[64];
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(m.port, ent, 64, &got, INFINITE, FALSE)) break;
        for (ULONG i = 0; i < got; ++i) {
            if (ent[i].lpOverlapped == nullptr) continue;   // wake / nudge
            m.return_request(reinterpret_cast<Request*>(ent[i].lpOverlapped));
            m.in_flight.fetch_sub(1);
        }
    }
    // 3. release
    CloseHandle(m.port);
    CloseHandle(m.file);
    m.port = nullptr;
    m.file = INVALID_HANDLE_VALUE;
    m.file_size = 0;
    m.in_flight = 0;
    m.closing = false;
    {
        std::lock_guard<std::mutex> lk(m.buf_mu);
        m.buffered.clear();
    }
}

bool DirectFile::is_open() const { return p_->opened; }
bool DirectFile::bypasses_cache() const { return p_->opened && p_->unbuffered; }
uint64_t DirectFile::size() const { return p_->opened ? p_->file_size : 0; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    Impl& m = *p_;
    if (!m.opened) {
        err = "DirectFile: not open";
        return false;
    }
    if (load_progress::given_up()) {
        err = "the start was stopped";
        return false;
    }
    if (offset % kAlign != 0 || length % kAlign != 0 || reinterpret_cast<uintptr_t>(buffer) % kAlign != 0 || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
    Job j;
    j.offset = offset;
    j.buffer = buffer;
    j.length = length;
    j.tag = tag;
    if (!m.shared) {
        {
            std::lock_guard<std::mutex> lk(m.q_mu);
            m.queue.push_back(j);
        }
        m.q_cv.notify_one();
        return true;
    }
    m.shared_jobs.fetch_add(1);
    try {
        SharedIssuers::get().post(&m, j);
    } catch (const std::exception& ex) {
        m.shared_job_done();
        err = std::string("DirectFile: cannot queue shared read: ") + ex.what();
        return false;
    }
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    Impl& m = *p_;
    if (max <= 0) return 0;
    const bool forever = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(forever ? 0 : timeout_ms);
    int n = 0;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(m.buf_mu);
            while (n < max && !m.buffered.empty()) {
                out[n++] = m.buffered.front();
                m.buffered.pop_front();
            }
        }
        if (n > 0 || !m.opened) return counted(out, n);

        DWORD ms = INFINITE;
        if (!forever) {
            const auto left = std::chrono::duration_cast<std::chrono::microseconds>(deadline - std::chrono::steady_clock::now()).count();
            ms = left <= 0 ? 0 : static_cast<DWORD>((left + 999) / 1000);
        }
        OVERLAPPED_ENTRY ent[64];   // up to 64 packets at once whatever `max` is; the surplus waits in the buffer
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(m.port, ent, 64, &got, ms, FALSE)) return counted(out, n);
        for (ULONG i = 0; i < got; ++i) {
            Completion c;
            if (ent[i].lpOverlapped == nullptr) {
                if (ent[i].lpCompletionKey != kKeyWake) continue;   // a nudge: the buffered completion it announces is already there
                c.tag = WAKE_TAG;
                c.bytes = 0;
                c.ok = true;
                c.os_error = 0;
            } else {
                Request* r = reinterpret_cast<Request*>(ent[i].lpOverlapped);
                const LONG status = static_cast<LONG>(r->ov.Internal);
                c.tag = r->tag;
                c.bytes = ent[i].dwNumberOfBytesTransferred;
                c.ok = status == 0 || status == kStatusEndOfFile;   // a short read at the last page is legal
                c.os_error = 0;
                if (!c.ok) {
                    DWORD moved = 0;
                    if (!GetOverlappedResult(m.file, &r->ov, &moved, FALSE)) c.os_error = clamp16(GetLastError());
                }
                m.return_request(r);
                m.in_flight.fetch_sub(1);
            }
            if (n < max) {
                out[n++] = c;
            } else {
                std::lock_guard<std::mutex> lk(m.buf_mu);
                m.buffered.push_back(c);
            }
        }
        if (n > 0) return counted(out, n);
        // only nudges: keep waiting for the rest of the time instead of returning an empty result with time left
        if (!forever && std::chrono::steady_clock::now() >= deadline) {
            std::lock_guard<std::mutex> lk(m.buf_mu);   // a nudge may have raced with the buffer check above
            while (n < max && !m.buffered.empty()) {
                out[n++] = m.buffered.front();
                m.buffered.pop_front();
            }
            return n;
        }
    }
}

void DirectFile::wake() {
    Impl& m = *p_;
    if (m.opened && m.port) PostQueuedCompletionStatus(m.port, 0, kKeyWake, nullptr);
}

std::string DirectFile::pending_report() const {
    Impl& m = *p_;
    size_t buffered = 0;
    {
        std::lock_guard<std::mutex> lk(m.buf_mu);
        buffered = m.buffered.size();
    }
    const std::string tail = " IOCP_unreaped=" + std::to_string(m.in_flight.load()) + " buffered=" + std::to_string(buffered);
    if (m.shared) {
        return "shared_pool_queue=" + std::to_string(SharedIssuers::get().queued()) + " file_issuers_pending=" + std::to_string(m.shared_jobs.load()) + tail;
    }
    size_t queued = 0;
    {
        std::lock_guard<std::mutex> lk(m.q_mu);
        queued = m.queue.size();
    }
    return "file_queue=" + std::to_string(queued) + tail;
}

void* DirectFile::alloc_aligned(size_t bytes) {
    if (bytes == 0) return nullptr;
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);   // starts on an allocation-granularity boundary
}
void DirectFile::free_aligned(void* p) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}

#else
// =====================================================================================================================
// POSIX: the same behaviour
// =====================================================================================================================
struct DirectFile::Impl {
    int fd = -1;
    std::atomic<bool> opened{false};
    bool shared = false;
    uint64_t file_size = 0;

    std::mutex mu;                       // guards queue, done and the counters below
    std::condition_variable q_cv;        // workers: a job is queued, or stop
    std::condition_variable d_cv;        // waiters: a completion is ready
    std::deque<Job> queue;
    std::deque<Completion> done;
    std::vector<std::thread> threads;
    bool stopping = false;
    int active = 0;                      // preads running now (private workers)
    std::atomic<int> shared_active{0};   // shared-pool preads of this file running now
    std::atomic<int> shared_jobs{0};
    std::mutex sj_mu;
    std::condition_variable sj_cv;
    std::atomic<bool> closing{false};

    void pread_job(const Job& j) {
        ssize_t r;
        do {
            r = ::pread(fd, j.buffer, j.length, static_cast<off_t>(j.offset));
        } while (r < 0 && errno == EINTR);
        Completion c;
        c.tag = j.tag;
        c.ok = r >= 0;
        c.bytes = r > 0 ? static_cast<uint32_t>(r) : 0;
        c.os_error = r >= 0 ? 0 : clamp16(static_cast<uint64_t>(errno));
        {
            std::lock_guard<std::mutex> lk(mu);
            done.push_back(c);
        }
        d_cv.notify_all();
    }
    void private_worker() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                q_cv.wait(lk, [this] { return stopping || !queue.empty(); });
                if (stopping && queue.empty()) return;
                j = queue.front();
                queue.pop_front();
                ++active;
            }
            pread_job(j);
            std::lock_guard<std::mutex> lk(mu);
            --active;
        }
    }
    // The count drops under the mutex close() waits on: once close() sees zero nothing of this object is touched any more (no use after free).
    void shared_job_done() {
        std::lock_guard<std::mutex> lk(sj_mu);
        if (shared_jobs.fetch_sub(1) == 1) sj_cv.notify_all();
    }
};

namespace {
class SharedPreads {
public:
    static SharedPreads& get() {
        static SharedPreads* pool = new SharedPreads();
        return *pool;
    }
    void post(DirectFile::Impl* f, const Job& j) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(Item{f, j});
        }
        cv_.notify_one();
    }
    size_t queued() {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size();
    }

private:
    SharedPreads() {
        for (int i = 0; i < kSharedThreads; ++i) threads_.emplace_back([this] { run(); });
    }
    struct Item {
        DirectFile::Impl* file;
        Job job;
    };
    void run() {
        for (;;) {
            Item it;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return !q_.empty(); });
                it = q_.front();
                q_.pop_front();
            }
            if (!it.file->closing.load()) {
                it.file->shared_active.fetch_add(1);
                it.file->pread_job(it.job);
                it.file->shared_active.fetch_sub(1);
            }
            it.file->shared_job_done();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::vector<std::thread> threads_;
};
}  // namespace

DirectFile::DirectFile() : p_(new Impl()) {}
DirectFile::~DirectFile() { close(); }

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool /*mapped_elsewhere*/, bool shared_issuers) {
    close();
    Impl& m = *p_;
    if (workers != 0 && (workers < 1 || workers > kMaxWorkers)) {
        err = "DirectFile: workers must be 0 (default) or 1..256";
        return false;
    }
    m.fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (m.fd < 0) {
        err = "DirectFile: '" + path + "' cannot be opened (OS error " + std::to_string(errno) + ")";
        return false;
    }
    struct stat st;
    if (::fstat(m.fd, &st) != 0) {
        err = "DirectFile: the size of '" + path + "' cannot be read";
        ::close(m.fd);
        m.fd = -1;
        return false;
    }
    m.file_size = static_cast<uint64_t>(st.st_size);
    m.shared = shared_issuers;
    m.closing = false;
    m.stopping = false;
    m.shared_jobs = 0;
    if (!shared_issuers) {
        try {
            const int n = workers == 0 ? 256 : workers;
            for (int i = 0; i < n; ++i) m.threads.emplace_back([&m] { m.private_worker(); });
        } catch (const std::exception& ex) {
            err = std::string("DirectFile: cannot start issuing threads: ") + ex.what();
            {
                std::lock_guard<std::mutex> lk(m.mu);
                m.stopping = true;
            }
            m.q_cv.notify_all();
            for (auto& t : m.threads) t.join();
            m.threads.clear();
            ::close(m.fd);
            m.fd = -1;
            return false;
        }
    } else {
        try {
            SharedPreads::get();
        } catch (const std::exception& ex) {
            err = std::string("DirectFile: cannot start issuing threads: ") + ex.what();
            ::close(m.fd);
            m.fd = -1;
            return false;
        }
    }
    m.opened = true;
    return true;
}

void DirectFile::close() {
    Impl& m = *p_;
    if (!m.opened) return;
    m.opened = false;
    if (!m.shared) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stopping = true;
            m.queue.clear();
        }
        m.q_cv.notify_all();
        for (auto& t : m.threads) t.join();   // a running pread finishes before the thread ends: nothing lands afterwards
        m.threads.clear();
    } else {
        m.closing = true;
        std::unique_lock<std::mutex> lk(m.sj_mu);
        m.sj_cv.wait(lk, [&m] { return m.shared_jobs.load() == 0; });
    }
    ::close(m.fd);
    m.fd = -1;
    m.file_size = 0;
    std::lock_guard<std::mutex> lk(m.mu);
    m.done.clear();
    m.queue.clear();
}

bool DirectFile::is_open() const { return p_->opened; }
bool DirectFile::bypasses_cache() const { return p_->opened; }
uint64_t DirectFile::size() const { return p_->opened ? p_->file_size : 0; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    Impl& m = *p_;
    if (!m.opened) {
        err = "DirectFile: not open";
        return false;
    }
    if (load_progress::given_up()) {
        err = "the start was stopped";
        return false;
    }
    if (offset % kAlign != 0 || length % kAlign != 0 || reinterpret_cast<uintptr_t>(buffer) % kAlign != 0 || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
    Job j;
    j.offset = offset;
    j.buffer = buffer;
    j.length = length;
    j.tag = tag;
    if (!m.shared) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.queue.push_back(j);
        }
        m.q_cv.notify_one();
        return true;
    }
    m.shared_jobs.fetch_add(1);
    try {
        SharedPreads::get().post(&m, j);
    } catch (const std::exception& ex) {
        m.shared_job_done();
        err = std::string("DirectFile: cannot queue shared read: ") + ex.what();
        return false;
    }
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    Impl& m = *p_;
    if (max <= 0) return 0;
    std::unique_lock<std::mutex> lk(m.mu);
    if (timeout_ms < 0) m.d_cv.wait(lk, [&m] { return !m.done.empty() || !m.opened; });
    else if (timeout_ms > 0) m.d_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&m] { return !m.done.empty() || !m.opened; });
    int n = 0;
    while (n < max && !m.done.empty()) {
        out[n++] = m.done.front();
        m.done.pop_front();
    }
    return counted(out, n);
}

void DirectFile::wake() {
    Impl& m = *p_;
    if (!m.opened) return;
    Completion c;
    c.tag = WAKE_TAG;
    c.ok = true;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.done.push_back(c);
    }
    m.d_cv.notify_all();
}

std::string DirectFile::pending_report() const {
    Impl& m = *p_;
    std::lock_guard<std::mutex> lk(m.mu);
    const std::string tail = " completed_unreaped=" + std::to_string(m.done.size());
    if (m.shared)
        return "shared_pool_queue=" + std::to_string(SharedPreads::get().queued()) + " file_issuers_pending=" + std::to_string(m.shared_jobs.load()) +
               " file_preads_active=" + std::to_string(m.shared_active.load()) + tail;
    return "file_queue=" + std::to_string(m.queue.size()) + " file_preads_pending=" + std::to_string(m.queue.size()) + " file_preads_active=" +
           std::to_string(m.active) + tail;
}

void* DirectFile::alloc_aligned(size_t bytes) {
    void* p = nullptr;
    return posix_memalign(&p, kAlign, bytes) == 0 ? p : nullptr;
}
void DirectFile::free_aligned(void* p) { std::free(p); }

#endif

}  // namespace bfuzed
