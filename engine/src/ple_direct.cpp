// See ple_direct.hpp. Windows: overlapped reads and an I/O completion port. Linux: the kernel's asynchronous reads (io_submit) on an O_DIRECT
// descriptor, every slot in flight, taken in by the reaper with io_getevents. A drive answers one random read in 0.1 to 0.2 ms, so what counts is how
// many are under way: 16 threads with a blocking pread each got 58,000 reads a second out of a drive that gives 730,000 at 256 in flight. Where the
// kernel refuses (io_setup), the issuer threads read with pread and hand the finished reads to the reaper through a queue.
//
// Threads: `issuers` (a few) pop planned reads off a queue and call ReadFile; one `reaper` thread drains the I/O
// completion port, converts finished rows into the caller's FP32 buffer and retires tickets. Each in-flight read owns
// a fixed slot (an OVERLAPPED plus a sector buffer), so no per-read allocation happens anywhere.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/os.hpp"

#include "ple_direct.hpp"
#include "ple_reader.hpp"
#include "config/engine_config.hpp"
#include "weights/f16sum.hpp"   // crc32c: shadow checksum of every cached row (integrity scrub)

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include "host_priority.hpp"
#include <unordered_map>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <ctime>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace {
constexpr uint32_t kSlotStride = 4096;           // bytes of buffer per slot (a read is one granule <= this)
constexpr uint32_t kCacheWays = 8;
constexpr uint32_t kNoRow = 0xFFFFFFFFu;
constexpr int kSubmitBatch = 32;                 // reads handed to the kernel in one call (Linux)
constexpr ULONG_PTR kKeyRead = 0;                // completion key of real reads (and synthetic failures)
constexpr ULONG_PTR kKeyWake = 1;                // posted just to wake the reaper
constexpr uint32_t kNtEndOfFile = 0xC0000011u;   // a short read at the end of the file is not a failure
constexpr uint32_t kNtSubmitFailed = 0xC0000001u;

double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

// BF16 -> FP32 is a 16-bit left shift of the raw bits.
inline void widen_row(const uint8_t* src, float* dst) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    for (int i = 0; i < kPleHeadDim; ++i) d[i] = static_cast<uint32_t>(s[i]) << 16;
}

// ---- RAM cache of raw rows: 8-way set associative, round-robin victim per set ------------------------------------
class RowCache {
public:
    void reset(uint64_t rows) {
        sets_ = rows / kCacheWays;
        tag_.assign(sets_ * kCacheWays, kNoRow);
        bytes_.assign(sets_ * kCacheWays * kPleRowBytes, 0);
        victim_.assign(sets_, 0);
        crc_.assign(sets_ * kCacheWays, 0);
    }
    size_t capacity() const { return tag_.size(); }
    // Integrity scrub: 0 = empty slot, 1 = row verified, 2 = row damaged (dropped: the next lookup re-reads it from the file).
    // The shadow CRC was taken in put(), from the bytes the SSD read returned. Call under the owner's lock.
    // On 2 the expected CRC and the damaged bytes are copied out (optional) so the scrub can name the flipped bits.
    int check(size_t slot, uint32_t* row, uint32_t* crc_expected, uint8_t* damaged) {
        if (slot >= tag_.size() || tag_[slot] == kNoRow) return 0;
        *row = tag_[slot];
        if (crc32c(&bytes_[slot * kPleRowBytes], kPleRowBytes) == crc_[slot]) return 1;
        if (crc_expected) *crc_expected = crc_[slot];
        if (damaged) std::memcpy(damaged, &bytes_[slot * kPleRowBytes], kPleRowBytes);
        tag_[slot] = kNoRow;
        return 2;
    }
    const uint8_t* find(uint32_t row) const {
        if (!sets_) return nullptr;
        const size_t base = set_of(row) * kCacheWays;
        for (uint32_t w = 0; w < kCacheWays; ++w)
            if (tag_[base + w] == row) return &bytes_[(base + w) * kPleRowBytes];
        return nullptr;
    }
    void put(uint32_t row, const uint8_t* src) {
        if (!sets_ || find(row)) return;
        const size_t set = set_of(row);
        const size_t at = set * kCacheWays + victim_[set];
        victim_[set] = static_cast<uint8_t>((victim_[set] + 1) % kCacheWays);
        tag_[at] = row;
        std::memcpy(&bytes_[at * kPleRowBytes], src, kPleRowBytes);
        crc_[at] = crc32c(src, kPleRowBytes);
    }

private:
    size_t set_of(uint32_t row) const {
        uint64_t h = static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ull;
        return static_cast<size_t>((h ^ (h >> 29)) % sets_);
    }
    uint64_t sets_ = 0;
    std::vector<uint32_t> tag_;
    std::vector<uint8_t> bytes_;
    std::vector<uint8_t> victim_;
    std::vector<uint32_t> crc_;
};

// One row wanted from a read: where it sits inside the read and where it goes.
struct Want {
    uint32_t row;
    uint32_t in_read;
    float* dst;
};
// One read: a granule-aligned file offset plus every row of one request that lives inside it.
struct ReadJob {
    uint64_t offset = 0;
    uint32_t ticket = 0;
    std::vector<Want> wants;
};
// Per-slot OVERLAPPED. Must stay a plain struct whose first member is the OVERLAPPED (the reaper casts back).
struct SlotOv {
    OVERLAPPED ov;
    uint32_t index;
};
struct InFlight {
    ReadJob job;
    double submitted_us = 0;
};
struct Ticket {
    uint32_t pending = 0;     // reads not yet retired
    bool ready = false;
    volatile int32_t* flag = nullptr;
    int32_t flag_val = 0;
    double t_issue = 0, t_done = 0;
    double t_pushed = 0, t_pop_first = 0, t_pop_last = 0, t_deq = 0;   // stages of the request
};
struct Reaped {               // a completion taken off the port
    uint32_t slot;
    uint32_t bytes;
    bool ok;
};

}  // namespace

struct DirectPle::Impl {
    // file / port
    HANDLE file = INVALID_HANDLE_VALUE;
#ifdef _WIN32
    HANDLE port = nullptr;
#else
    // finished reads, in completion order (the counterpart of the completion port)
    std::mutex cq_mu;
    std::condition_variable cq_cv;
    std::vector<Reaped> cq;
    std::atomic<uint32_t> cq_n{0};
    bool cq_wake = false;
    aio_context_t aio = 0;              // the kernel's queue of asynchronous reads; 0: none, the issuers read by themselves
    std::vector<iocb> iocbs;            // one a slot
#endif
    uint64_t file_size = 0;
    uint32_t sector = 4096;
    uint32_t granule = 512;
    uint64_t table_offset = 0, n_rows = 0;

    // slots
    uint8_t* slab = nullptr;
    std::vector<SlotOv> ovs;
    std::vector<InFlight> slots;
    std::vector<uint32_t> free_slots;

    // shared state (guarded by mu)
    std::mutex mu;
    std::condition_variable cv_issue;   // work for issuers: queue non-empty and a slot free
    std::condition_variable cv_done;    // a ticket became ready or an error was recorded
    std::deque<ReadJob> queue;
    std::unordered_map<uint32_t, Ticket> tickets;
    uint32_t next_ticket = 1;
    uint32_t outstanding = 0;           // reads handed to the OS, not yet retired
    RowCache cache;
    DirectPleStats st;
    std::string error;
    bool stopping = false;
    std::atomic<bool> failed{false};    // mirrors !error.empty() for lock-free checks
    std::atomic<uint32_t> expect{0};    // reads queued or in flight (the polling reaper stays awake while this is > 0)

    std::vector<std::thread> issuers;
    std::thread reaper;

    uint8_t* buf(uint32_t slot) const { return slab + static_cast<size_t>(slot) * kSlotStride; }

    void record_error_locked(const char* msg) {
        if (error.empty()) error = msg;
        failed.store(true, std::memory_order_release);
        queue.clear();
        cv_done.notify_all();
    }

    // ---- issuer threads ----------------------------------------------------------------------------------------
    void issuer_main() {
        host_prio_apply_thread();
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_issue.wait(lk, [&] { return stopping || (!queue.empty() && !free_slots.empty()); });
            if (stopping) return;
#ifndef _WIN32
            if (aio != 0) {   // several reads a call: fewer locks and calls for a prompt's thousands of rows
                uint32_t batch[kSubmitBatch];
                int n = 0;
                const double tp = now_us();
                while (n < kSubmitBatch && !queue.empty() && !free_slots.empty()) {
                    const uint32_t s = batch[n++] = free_slots.back();
                    free_slots.pop_back();
                    slots[s].job = std::move(queue.front());
                    queue.pop_front();
                    if (auto it = tickets.find(slots[s].job.ticket); it != tickets.end()) {
                        if (it->second.t_pop_first == 0) it->second.t_pop_first = tp;
                        it->second.t_pop_last = tp;
                    }
                }
                outstanding += static_cast<uint32_t>(n);
                st.reads += static_cast<uint64_t>(n);
                lk.unlock();
                for (int i = submit_async(batch, n); i < n; ++i) submit_read(batch[i]);   // what the kernel did not take
                lk.lock();
                continue;
            }
#endif
            const uint32_t slot = free_slots.back();
            free_slots.pop_back();
            slots[slot].job = std::move(queue.front());
            queue.pop_front();
            ++outstanding;
            ++st.reads;
            const ReadJob& job = slots[slot].job;
            if (auto it = tickets.find(job.ticket); it != tickets.end()) {
                const double tp = now_us();
                if (it->second.t_pop_first == 0) it->second.t_pop_first = tp;
                it->second.t_pop_last = tp;
            }
            lk.unlock();
            submit_read(slot);
            lk.lock();
        }
    }

#ifndef _WIN32
    // Hands the reads of these slots to the kernel in one call; returns how many it took (the first ones).
    int submit_async(const uint32_t* slot, int n) {
        iocb* list[kSubmitBatch];
        n = std::min(n, kSubmitBatch);
        const double t = now_us();
        for (int i = 0; i < n; ++i) {
            iocb& c = iocbs[slot[i]];
            c = iocb{};
            c.aio_data = slot[i];
            c.aio_lio_opcode = IOCB_CMD_PREAD;
            c.aio_fildes = static_cast<uint32_t>(file_descriptor(file));
            c.aio_buf = reinterpret_cast<uint64_t>(buf(slot[i]));
            c.aio_nbytes = granule;
            c.aio_offset = static_cast<int64_t>(slots[slot[i]].job.offset);
            slots[slot[i]].submitted_us = t;
            list[i] = &c;
        }
        int done = 0;
        while (done < n) {
            const long r = syscall(SYS_io_submit, aio, static_cast<long>(n - done), list + done);
            if (r > 0) done += static_cast<int>(r);
            else if (r < 0 && errno == EINTR) continue;
            else break;
        }
        return done;
    }
#endif

    // Hand one read (its job already sits in slots[slot]) to the OS. Called without the lock, by an issuer or by the requesting thread.
    void submit_read(uint32_t slot) {
        const uint64_t offset = slots[slot].job.offset;
        slots[slot].submitted_us = now_us();
        SlotOv& o = ovs[slot];
        std::memset(&o.ov, 0, sizeof o.ov);
        o.ov.Offset = static_cast<DWORD>(offset);
        o.ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
#ifdef _WIN32
        if (!ReadFile(file, buf(slot), granule, nullptr, &o.ov) && GetLastError() != ERROR_IO_PENDING) {
            // Report the failure through the port so the reaper retires the slot like any other read.
            o.ov.Internal = kNtSubmitFailed;
            PostQueuedCompletionStatus(port, 0, kKeyRead, &o.ov);
        }
#else
        if (aio != 0 && submit_async(&slot, 1) == 1) return;
        DWORD got = 0;
        const bool ok = ReadFile(file, buf(slot), granule, &got, &o.ov) != 0;   // a short read at the end of the file is not a failure
        {
            std::lock_guard<std::mutex> g(cq_mu);
            cq.push_back(Reaped{slot, ok ? got : 0u, ok});
            cq_n.fetch_add(1, std::memory_order_release);
        }
        cq_cv.notify_one();
#endif
    }

    // ---- reaper thread -----------------------------------------------------------------------------------------
    // Retire a batch of finished reads: widen rows (no lock), then update tickets / cache / slots under the lock.
    void retire(const std::vector<Reaped>& batch, double dequeued_us) {
        const bool poisoned = failed.load(std::memory_order_acquire);
        std::vector<char> good(batch.size(), 0);
        for (size_t i = 0; i < batch.size(); ++i) {
            const Reaped& r = batch[i];
            const ReadJob& job = slots[r.slot].job;
            bool ok = r.ok;
            for (const Want& w : job.wants) ok = ok && (w.in_read + kPleRowBytes <= r.bytes);
            if (ok && !poisoned)
                for (const Want& w : job.wants) widen_row(buf(r.slot) + w.in_read, w.dst);
            good[i] = ok;
        }
        const double t = now_us();
        std::lock_guard<std::mutex> lk(mu);
        bool any_ready = false;
        for (size_t i = 0; i < batch.size(); ++i) {
            const Reaped& r = batch[i];
            InFlight& f = slots[r.slot];
            if (!good[i]) {
                record_error_locked("PLE direct: a table read failed or came back short");
            } else if (!poisoned && error.empty()) {
                st.bytes += r.bytes;
                st.read_us_sum += t - f.submitted_us;
                for (const Want& w : f.job.wants) cache.put(w.row, buf(r.slot) + w.in_read);
                auto it = tickets.find(f.job.ticket);
                if (it != tickets.end() && --it->second.pending == 0) {
                    Ticket& tk = it->second;
                    tk.t_done = t;
                    tk.t_deq = dequeued_us;
                    st.n_read_tickets += 1;
                    st.t_issue_call += tk.t_pushed - tk.t_issue;
                    st.t_wake += tk.t_pop_first - tk.t_pushed;
                    st.t_spread += tk.t_pop_last - tk.t_pop_first;
                    st.t_device += tk.t_deq - tk.t_pop_last;
                    st.t_post += tk.t_done - tk.t_deq;
                    if (tk.flag) {
                        std::atomic_thread_fence(std::memory_order_release);
                        *tk.flag = tk.flag_val;
                    }
                    tk.ready = true;
                    any_ready = true;
                }
            }
            f.job.wants.clear();
            free_slots.push_back(r.slot);
            --outstanding;
        }
        expect.fetch_sub(static_cast<uint32_t>(batch.size()), std::memory_order_release);
        if (any_ready) cv_done.notify_all();
        if (!queue.empty()) cv_issue.notify_all();
    }

    void reaper_main() {
        host_prio_apply_thread();
        std::vector<Reaped> batch;
#ifdef _WIN32
        OVERLAPPED_ENTRY entries[64];
#else
        std::vector<Reaped> taken;
        std::vector<io_event> events(256);
        auto take_async = [&](long least, long timeout_ns) {
            timespec ts{timeout_ns / 1000000000, timeout_ns % 1000000000};
            const long n = syscall(SYS_io_getevents, aio, least, static_cast<long>(events.size()), events.data(), &ts);
            for (long i = 0; i < n; ++i) {
                const io_event& e = events[static_cast<size_t>(i)];
                taken.push_back(Reaped{static_cast<uint32_t>(e.data), e.res >= 0 ? static_cast<uint32_t>(e.res) : 0u, e.res >= 0});
            }
        };
#endif
        for (;;) {
#ifdef _WIN32
            ULONG got = 0;
            const int spin_us = ple_tuning().reaper_spin_us.load(std::memory_order_relaxed);
            bool polled = false;
            if (spin_us > 0 && expect.load(std::memory_order_acquire) > 0) {
                // Reads are in flight: poll the port instead of sleeping on it (a sleeping completion thread adds its wake-up latency
                // to every request). Bounded: a read that never completes falls through to the blocking wait below.
                const double until = now_us() + spin_us;
                do {
                    if (GetQueuedCompletionStatusEx(port, entries, 64, &got, 0, FALSE) && got > 0) { polled = true; break; }
                    got = 0;
                    _mm_pause();
                } while (now_us() < until && expect.load(std::memory_order_acquire) > 0);
            }
            DWORD sleep_ms = INFINITE;
            if (!polled && !GetQueuedCompletionStatusEx(port, entries, 64, &got, sleep_ms, FALSE)) got = 0;
            batch.clear();
            const double after = now_us();
            bool stop_now;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_now = stopping;
            }
            for (ULONG i = 0; i < got; ++i) {
                if (!entries[i].lpOverlapped) continue;   // wake-up packet
                const SlotOv* o = reinterpret_cast<const SlotOv*>(entries[i].lpOverlapped);
                const uint32_t status = static_cast<uint32_t>(o->ov.Internal);
                Reaped r{o->index, entries[i].dwNumberOfBytesTransferred, status == 0 || status == kNtEndOfFile};
                batch.push_back(r);
            }
#else
            const int spin_us = ple_tuning().reaper_spin_us.load(std::memory_order_relaxed);
            taken.clear();
            auto take_all = [&] {
                std::lock_guard<std::mutex> g(cq_mu);
                taken.insert(taken.end(), cq.begin(), cq.end());
                cq_n.fetch_sub(static_cast<uint32_t>(cq.size()), std::memory_order_release);
                cq.clear();
            };
            bool polled = false;
            if (spin_us > 0 && expect.load(std::memory_order_acquire) > 0) {
                // Reads are in flight: poll instead of sleeping (a sleeping completion thread adds its wake-up latency to every request).
                const double until = now_us() + spin_us;
                do {
                    if (aio != 0) { take_async(0, 0); polled = !taken.empty(); if (polled) break; }
                    if (cq_n.load(std::memory_order_acquire) > 0) { take_all(); polled = !taken.empty(); if (polled) break; }
                    _mm_pause();
                } while (now_us() < until && expect.load(std::memory_order_acquire) > 0);
            }
            if (!polled && aio != 0 && expect.load(std::memory_order_acquire) > 0) {   // asleep in the kernel until a read lands; a millisecond at most, for what comes by the queue
                take_async(1, 1000000);
                if (cq_n.load(std::memory_order_acquire) > 0) take_all();
                polled = true;
            }
            if (!polled) {
                std::unique_lock<std::mutex> g(cq_mu);
                const auto something = [&] { return !cq.empty() || cq_wake; };
                cq_cv.wait(g, something);
                cq_wake = false;
                taken.swap(cq);
                cq_n.fetch_sub(static_cast<uint32_t>(taken.size()), std::memory_order_release);
            }
            batch.clear();
            const double after = now_us();
            bool stop_now;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_now = stopping;
            }
            for (const Reaped& r : taken) {
                batch.push_back(r);
            }
#endif
            if (!batch.empty()) retire(batch, after);
            if (stop_now) {
                std::lock_guard<std::mutex> lk(mu);
                if (outstanding == 0) return;
            }
        }
    }

    // ---- planning ----------------------------------------------------------------------------------------------
    // Fixed-seed shuffle of read order (a drive services scattered reads faster than one ascending sweep).
    static void scatter(std::vector<uint32_t>& v) {
        uint64_t state = 0x9E3779B97F4A7C15ull;
        for (size_t i = v.size(); i > 1; --i) {
            state += 0x9E3779B97F4A7C15ull;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z ^= z >> 31;
            std::swap(v[i - 1], v[static_cast<size_t>(z % i)]);
        }
    }
};

DirectPle::DirectPle() : impl_(new Impl) {}
DirectPle::~DirectPle() { close(); delete impl_; }
bool DirectPle::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint32_t DirectPle::read_bytes() const { return impl_->granule; }
size_t DirectPle::cache_capacity() const { return impl_->cache.capacity(); }
int DirectPle::cache_check(size_t slot, uint32_t* row, uint32_t* crc_expected, uint8_t* damaged256) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->cache.check(slot, row, crc_expected, damaged256);
}

bool DirectPle::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err) {
    close();
    Impl& m = *impl_;
    if (max_inflight == 0 || max_inflight > 1024) { err = "PLE direct: inflight must be 1..1024"; return false; }
    // All issuer threads exist from the start (parked); PleTuning::wake says how many a request wakes.
    const int n_issuers = kPleMaxIssuers;
    ple_tuning().wake.store(std::min(8, kPleMaxIssuers));

    m.file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (m.file == INVALID_HANDLE_VALUE) {
        err = "PLE direct: '" + path + "' cannot be opened (OS error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    auto fail = [&](const std::string& why) {
        err = why;
        m.error.clear();
#ifdef _WIN32
        if (m.port) { CloseHandle(m.port); m.port = nullptr; }
#else
        if (m.aio != 0) { syscall(SYS_io_destroy, m.aio); m.aio = 0; }
#endif
        if (m.slab) { VirtualFree(m.slab, 0, MEM_RELEASE); m.slab = nullptr; }
        CloseHandle(m.file);
        m.file = INVALID_HANDLE_VALUE;
        return false;
    };

    m.sector = 4096;
#ifdef _WIN32
    FILE_STORAGE_INFO info{};
    if (GetFileInformationByHandleEx(m.file, FileStorageInfo, &info, sizeof info) && info.LogicalBytesPerSector != 0)
        m.sector = info.LogicalBytesPerSector;
#endif
    if (m.sector > kSlotStride || kSlotStride % m.sector) return fail("PLE direct: unsupported sector size " + std::to_string(m.sector));
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m.file, &sz)) return fail("PLE direct: the size of '" + path + "' cannot be read");
    m.file_size = static_cast<uint64_t>(sz.QuadPart);
    if (table_offset % m.sector || table_offset + n_rows * kPleRowBytes > m.file_size)
        return fail("PLE direct: the table does not fit (or is misaligned) in '" + path + "'");

    // One sector per read. Rows are 256 B and the table is sector aligned, so no row straddles a read.
    m.granule = m.sector;
#ifdef _WIN32
    m.port = CreateIoCompletionPort(m.file, nullptr, kKeyRead, 1);
    if (!m.port) return fail("PLE direct: CreateIoCompletionPort failed");
#else
    m.cq.clear();
    m.cq_n = 0;
    m.cq_wake = false;
    m.iocbs.assign(max_inflight, iocb{});
    m.aio = 0;
    if (ple_tuning().blocking == 0 && syscall(SYS_io_setup, static_cast<unsigned>(max_inflight), &m.aio) != 0) m.aio = 0;
    if (m.aio == 0) ple_tuning().wake.store(kPleMaxIssuers);   // every issuer waits for a read of its own
#endif
    m.slab = static_cast<uint8_t*>(VirtualAlloc(nullptr, static_cast<size_t>(max_inflight) * kSlotStride,
                                                MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!m.slab) return fail("PLE direct: cannot allocate read buffers");

    m.table_offset = table_offset;
    m.n_rows = n_rows;
    m.ovs.assign(max_inflight, SlotOv{});
    for (uint32_t s = 0; s < max_inflight; ++s) m.ovs[s].index = s;
    m.slots.assign(max_inflight, InFlight{});
    m.free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) m.free_slots.push_back(s);
    m.cache.reset(cache_rows);
    m.st = DirectPleStats{};
    m.error.clear();
    m.failed = false;
    m.stopping = false;
    m.outstanding = 0;
    try {
        m.reaper = std::thread([&m] { m.reaper_main(); });
        for (int i = 0; i < n_issuers; ++i) m.issuers.emplace_back([&m] { m.issuer_main(); });
    } catch (...) {
        close();
        err = "PLE direct: cannot start I/O threads";
        return false;
    }
    return true;
}

void DirectPle::close() {
    Impl& m = *impl_;
    if (m.file == INVALID_HANDLE_VALUE) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.stopping = true;
        m.queue.clear();
    }
    m.cv_issue.notify_all();
    m.cv_done.notify_all();
    for (auto& t : m.issuers) t.join();
    m.issuers.clear();
#ifdef _WIN32
    CancelIoEx(m.file, nullptr);                 // abort whatever the drive still owes us
#endif
    if (m.reaper.joinable()) {
#ifdef _WIN32
        PostQueuedCompletionStatus(m.port, 0, kKeyWake, nullptr);
#else
        { std::lock_guard<std::mutex> g(m.cq_mu); m.cq_wake = true; }
        m.cq_cv.notify_all();
#endif
        m.reaper.join();                         // returns once every read has been reaped: buffers are idle again
    }
#ifdef _WIN32
    CloseHandle(m.port);
    m.port = nullptr;
#else
    if (m.aio != 0) syscall(SYS_io_destroy, m.aio);
    m.aio = 0;
#endif
    CloseHandle(m.file);
    m.file = INVALID_HANDLE_VALUE;
    VirtualFree(m.slab, 0, MEM_RELEASE);
    m.slab = nullptr;
    m.ovs.clear();
    m.slots.clear();
    m.free_slots.clear();
    m.tickets.clear();
    m.cache.reset(0);
    m.stopping = false;
}

uint32_t DirectPle::issue(const uint32_t* rows, size_t n, float* out_f32, volatile int32_t* flag, int32_t flag_val) {
    Impl& m = *impl_;
    struct Miss { uint64_t page; uint32_t in_page; uint32_t row; float* dst; };
    std::vector<Miss> miss;
    miss.reserve(n);

    // Pass 1 (locked): register the ticket, fill zero rows and cache hits, list what must come from the drive.
    uint32_t id;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        id = m.next_ticket++;
        if (m.next_ticket == 0) m.next_ticket = 1;
        Ticket& tk = m.tickets[id];
        tk.flag = flag;
        tk.flag_val = flag_val;
        tk.t_issue = now_us();
        m.st.requests += n;
        for (size_t i = 0; i < n; ++i) {
            float* dst = out_f32 + i * kPleHeadDim;
            if (rows[i] >= m.n_rows) { std::memset(dst, 0, kPleHeadDim * sizeof(float)); continue; }
            if (const uint8_t* hit = m.cache.find(rows[i])) {
                widen_row(hit, dst);
                ++m.st.cache_hits;
                continue;
            }
            const uint64_t at = m.table_offset + static_cast<uint64_t>(rows[i]) * kPleRowBytes;
            const uint64_t page = at - at % m.granule;
            miss.push_back(Miss{page, static_cast<uint32_t>(at - page), rows[i], dst});
        }
    }

    // Pass 2 (unlocked): group misses by read, shuffle the read order.
    std::sort(miss.begin(), miss.end(), [](const Miss& a, const Miss& b) { return a.page < b.page; });
    std::vector<uint32_t> first;    // index of the first miss of each distinct page
    for (size_t i = 0; i < miss.size(); ++i)
        if (i == 0 || miss[i].page != miss[i - 1].page) first.push_back(static_cast<uint32_t>(i));
    const size_t reads = first.size();
    first.push_back(static_cast<uint32_t>(miss.size()));
    std::vector<uint32_t> order(reads);
    for (size_t i = 0; i < reads; ++i) order[i] = static_cast<uint32_t>(i);
    Impl::scatter(order);
    std::vector<ReadJob> jobs(reads);
    for (size_t k = 0; k < reads; ++k) {
        ReadJob& j = jobs[k];
        const uint32_t a = first[order[k]], b = first[order[k] + 1];
        j.offset = miss[a].page;
        j.ticket = id;
        j.wants.reserve(b - a);
        for (uint32_t i = a; i < b; ++i) j.wants.push_back(Want{miss[i].row, miss[i].in_page, miss[i].dst});
    }

    // Pass 3 (locked): publish. A request with nothing to read is ready at once.
    size_t n_queued = 0;
    std::vector<uint32_t> self;       // reads this thread submits itself (assist)
    bool wake_reaper = false;
    const int wake = std::clamp(ple_tuning().wake.load(std::memory_order_relaxed), 1, std::max<int>(1, static_cast<int>(m.issuers.size())));
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.st.dedup_rows += miss.size() - reads;
        auto it = m.tickets.find(id);
        if (it != m.tickets.end() && m.error.empty()) {
            Ticket& tk = it->second;
            tk.pending = static_cast<uint32_t>(reads);
            tk.t_pushed = now_us();
            if (reads == 0) {
                m.st.n_zero_tickets += 1;
                tk.t_done = tk.t_pushed;
                if (tk.flag) {
                    std::atomic_thread_fence(std::memory_order_release);
                    *tk.flag = tk.flag_val;
                }
                tk.ready = true;
                m.cv_done.notify_all();
            } else {
                // assist: this thread (already running, no wake-up) takes its share of the reads: 1 of every wake + 1 (capped)
                size_t n_self = 0;
                if (ple_tuning().assist.load(std::memory_order_relaxed)) n_self = std::min<size_t>((reads + wake) / (wake + 1), 16);
                wake_reaper = m.expect.fetch_add(static_cast<uint32_t>(reads), std::memory_order_acq_rel) == 0;
                size_t k = 0;
                const double tp = now_us();
                for (; k < n_self && !m.free_slots.empty(); ++k) {
                    const uint32_t slot = m.free_slots.back();
                    m.free_slots.pop_back();
                    m.slots[slot].job = std::move(jobs[k]);
                    ++m.outstanding;
                    ++m.st.reads;
                    self.push_back(slot);
                    if (tk.t_pop_first == 0) tk.t_pop_first = tp;
                    tk.t_pop_last = tp;
                }
                for (; k < reads; ++k) m.queue.push_back(std::move(jobs[k]));
                n_queued = reads - self.size();
            }
        }
    }
#ifdef _WIN32
    if (wake_reaper && ple_tuning().reaper_spin_us.load(std::memory_order_relaxed) > 0) PostQueuedCompletionStatus(m.port, 0, kKeyWake, nullptr);
#else
    if (wake_reaper && (m.aio != 0 || ple_tuning().reaper_spin_us.load(std::memory_order_relaxed) > 0)) {
        { std::lock_guard<std::mutex> g(m.cq_mu); m.cq_wake = true; }
        m.cq_cv.notify_one();
    }
#endif
    for (size_t i = 0, w = std::min<size_t>(n_queued, static_cast<size_t>(wake)); i < w; ++i) m.cv_issue.notify_one();
    size_t sent = 0;
#ifndef _WIN32
    if (m.aio != 0 && !self.empty()) sent = static_cast<size_t>(m.submit_async(self.data(), static_cast<int>(self.size())));
#endif
    for (; sent < self.size(); ++sent) m.submit_read(self[sent]);
    return id;
}

bool DirectPle::finish(uint32_t ticket, std::string& err, double* latency_us) {
    if (ticket == 0) return true;
    Impl& m = *impl_;
    const double t0 = now_us();
    std::unique_lock<std::mutex> lk(m.mu);
    auto it = m.tickets.find(ticket);
    if (it == m.tickets.end()) { err = "PLE direct: unknown ticket"; return false; }
    const Ticket& tk = it->second;   // node references survive rehashing (iterators do not)
    m.cv_done.wait(lk, [&] { return tk.ready || !m.error.empty(); });
    m.st.wait_us += now_us() - t0;
    const bool ok = tk.ready;
    if (ok) {
        if (latency_us) *latency_us = tk.t_done - tk.t_issue;
    } else {
        err = m.error;
    }
    m.tickets.erase(ticket);
    return ok;
}

DirectPleStats DirectPle::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->st;
}

}  // namespace bfuzed
