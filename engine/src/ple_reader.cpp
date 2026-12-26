#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/os.hpp"

#include "ple_reader.hpp"
#include "config/engine_config.hpp"
#include "bfuzed_format.hpp"
#include "ple_direct.hpp"
#include "util/console.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace {
inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

#ifdef _WIN32
using PrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);

PrefetchVirtualMemoryFn get_prefetch_fn() {
    static PrefetchVirtualMemoryFn fn = []() -> PrefetchVirtualMemoryFn {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (!k32) return nullptr;
        return reinterpret_cast<PrefetchVirtualMemoryFn>(GetProcAddress(k32, "PrefetchVirtualMemory"));
    }();
    return fn;
}

#else
// Linux: the batched page-in request is madvise(WILLNEED) on the pages of every row.
struct WIN32_MEMORY_RANGE_ENTRY {
    void* VirtualAddress;
    size_t NumberOfBytes;
};
using PrefetchVirtualMemoryFn = BOOL (*)(HANDLE, ULONG_PTR, WIN32_MEMORY_RANGE_ENTRY*, ULONG);

BOOL posix_prefetch(HANDLE, ULONG_PTR n, WIN32_MEMORY_RANGE_ENTRY* ranges, ULONG) {
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    for (ULONG_PTR i = 0; i < n; ++i) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(ranges[i].VirtualAddress) & ~(page - 1);
        const uintptr_t e = (reinterpret_cast<uintptr_t>(ranges[i].VirtualAddress) + ranges[i].NumberOfBytes + page - 1) & ~(page - 1);
        madvise(reinterpret_cast<void*>(a), e - a, MADV_WILLNEED);
    }
    return TRUE;
}

PrefetchVirtualMemoryFn get_prefetch_fn() { return &posix_prefetch; }
#endif

}  // namespace

PleOptions& ple_options() {
    static PleOptions o;
    return o;
}

PleTuning& ple_tuning() {
    static PleTuning t;
    return t;
}

struct PleReader::Impl {
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map = nullptr;
    const uint8_t* mapped_base = nullptr;
    uint64_t table_offset = 4096;
    uint64_t n_rows = 0;
    PleConsts consts{};

    // Direct-mapped RAM row cache (power-of-two slots, multiplicative hash, row id kept as the tag): no allocation or
    // map bookkeeping per row, so a multi-hundred-MiB cache stays cheap on the per-token path.
    size_t cache_cap = 0;
    unsigned cache_shift = 32;
    std::vector<uint8_t> cache_data;
    std::vector<uint32_t> slot_row_id;
    uint32_t slot_of(uint32_t r) const { return (r * 0x9E3779B1u) >> cache_shift; }
    bool cache_lookup(uint32_t r, const uint8_t*& row) const {
        if (cache_cap == 0) return false;
        const uint32_t s = slot_of(r);
        if (slot_row_id[s] != r) return false;
        row = cache_data.data() + static_cast<size_t>(s) * kPleRowBytes;
        return true;
    }

    std::atomic<uint64_t> st_req{0};
    std::atomic<uint64_t> st_hit{0};
    std::atomic<uint64_t> st_disk{0};

    bool fetch_rows_internal(const uint32_t rows[kPleNumHeads], float* out_f32, std::string& err) {
        (void)err;
        st_req.fetch_add(kPleNumHeads, std::memory_order_relaxed);

        int miss_idx[kPleNumHeads];
        uint32_t miss_rows[kPleNumHeads];
        WIN32_MEMORY_RANGE_ENTRY ranges[kPleNumHeads];
        int n_miss = 0;

        for (int h = 0; h < kPleNumHeads; ++h) {
            uint32_t r = rows[h];
            if (r >= n_rows) {
                std::memset(out_f32 + h * kPleHeadDim, 0, kPleHeadDim * sizeof(float));
                continue;
            }
            if (const uint8_t* crow = nullptr; cache_lookup(r, crow)) {
                st_hit.fetch_add(1, std::memory_order_relaxed);
                const uint16_t* src = reinterpret_cast<const uint16_t*>(crow);
                float* dst = out_f32 + h * kPleHeadDim;
                for (int d = 0; d < kPleHeadDim; ++d) dst[d] = bf16_to_f32(src[d]);
                continue;
            }
            uint64_t byte_off = table_offset + static_cast<uint64_t>(r) * kPleRowBytes;
            miss_idx[n_miss] = h;
            miss_rows[n_miss] = r;
            ranges[n_miss].VirtualAddress = const_cast<uint8_t*>(mapped_base + byte_off);
            ranges[n_miss].NumberOfBytes = kPleRowBytes;
            n_miss++;
        }

        if (n_miss == 0) return true;

        // Issue ALL missing rows in ONE batched asynchronous OS page-in request!
        if (auto pfn = get_prefetch_fn()) {
            pfn(GetCurrentProcess(), static_cast<ULONG_PTR>(n_miss), ranges, 0);
        }
        st_disk.fetch_add(static_cast<uint64_t>(n_miss), std::memory_order_relaxed);

        for (int m = 0; m < n_miss; ++m) {
            int h = miss_idx[m];
            uint32_t r = miss_rows[m];
            uint64_t byte_off = table_offset + static_cast<uint64_t>(r) * kPleRowBytes;
            const uint8_t* row_ptr = mapped_base + byte_off;

            const uint16_t* src = reinterpret_cast<const uint16_t*>(row_ptr);
            float* dst = out_f32 + h * kPleHeadDim;
            for (int d = 0; d < kPleHeadDim; ++d) dst[d] = bf16_to_f32(src[d]);

            if (cache_cap > 0) {
                const uint32_t slot = slot_of(r);
                slot_row_id[slot] = r;
                std::memcpy(cache_data.data() + static_cast<size_t>(slot) * kPleRowBytes, row_ptr, kPleRowBytes);
            }
        }
        return true;
    }

};

PleReader::PleReader() = default;
PleReader::~PleReader() { close(); }

bool PleReader::open(const std::string& ple_path, const PleConsts& consts, size_t cache_rows, std::string& err) {
    close();
    auto* im = new Impl();
    im->consts = consts;

    im->h_file = CreateFileA(ple_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (im->h_file == INVALID_HANDLE_VALUE) {
        err = "the PLE table '" + ple_path + "' cannot be opened (OS error " + std::to_string(GetLastError()) + ")";
        delete im;
        return false;
    }

    BFuzedPleHeader hdr{};
    DWORD got = 0;
    if (!ReadFile(im->h_file, &hdr, sizeof(hdr), &got, nullptr) || got != sizeof(hdr)) {
        CloseHandle(im->h_file);
        err = "the PLE table '" + ple_path + "' cannot be read";
        delete im;
        return false;
    }
    if (std::memcmp(hdr.magic, "F16PLE01", 8) != 0 || hdr.version != kFormatVersion ||
        hdr.row_bytes != kPleRowBytes || (hdr.table_offset & 4095ull) != 0) {
        CloseHandle(im->h_file);
        err = "'" + ple_path + "' is not the PLE table of this model, or its download is not complete.";
        delete im;
        return false;
    }
    im->table_offset = hdr.table_offset;
    im->n_rows = hdr.n_rows;

    if (ple_options().io != PleIo::Mmap) {
        auto* ds = new DirectPle();
        std::string derr;
        if (ds->open(ple_path, im->table_offset, im->n_rows, ple_options().inflight, cache_rows, derr)) {
            CloseHandle(im->h_file);
            im->h_file = INVALID_HANDLE_VALUE;
            direct_ = ds;
            impl_ = im;
            ple_path_ = ple_path;
            n_rows_ = im->n_rows;
            console::detail("  [ple] io=direct (unbuffered, %u B reads, %u in flight, row cache %zu rows)\n",
                         ds->read_bytes(), ple_options().inflight, cache_rows);
            return true;
        }
        delete ds;
        if (ple_options().io == PleIo::Direct) {
            CloseHandle(im->h_file);
            err = derr;
            delete im;
            return false;
        }
        console::detail("  [ple] direct open failed (%s); falling back to mmap\n", console::reason(derr));
    }
    console::detail("  [ple] io=mmap (row cache %zu rows)\n", cache_rows);

    im->h_map = CreateFileMappingA(im->h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!im->h_map) {
        CloseHandle(im->h_file);
        err = "the PLE table '" + ple_path + "' cannot be mapped (OS error " + std::to_string(GetLastError()) + ")";
        delete im;
        return false;
    }
    im->mapped_base = static_cast<const uint8_t*>(MapViewOfFile(im->h_map, FILE_MAP_READ, 0, 0, 0));
    if (!im->mapped_base) {
        CloseHandle(im->h_map);
        CloseHandle(im->h_file);
        err = "MapViewOfFile failed for '" + ple_path + "': GetLastError=" + std::to_string(GetLastError());
        delete im;
        return false;
    }

    if (cache_rows > 0) {
        unsigned bits = 1;
        while (bits < 31 && (size_t{1} << (bits + 1)) <= cache_rows) ++bits;   // largest power of two <= cache_rows
        im->cache_cap = size_t{1} << bits;
        im->cache_shift = 32 - bits;
        im->cache_data.resize(im->cache_cap * kPleRowBytes);
        im->slot_row_id.assign(im->cache_cap, UINT32_MAX);
    }

    impl_ = im;
    return true;
}

void PleReader::close() {
    if (!impl_) return;
    if (direct_) {
        direct_->close();
        delete direct_;
        direct_ = nullptr;
    }
    if (impl_->mapped_base) UnmapViewOfFile(impl_->mapped_base);
    if (impl_->h_map) CloseHandle(impl_->h_map);
    if (impl_->h_file != INVALID_HANDLE_VALUE) CloseHandle(impl_->h_file);
    delete impl_;
    impl_ = nullptr;
}

bool PleReader::is_open() const { return impl_ != nullptr; }

void PleReader::compute_rows(int32_t token, int32_t prev0, int32_t prev1, uint32_t out_rows[kPleNumHeads]) const {
    const auto& c = impl_->consts;
    int64_t ctx[kPleNgramSize];
    ctx[0] = token;
    int32_t hist[2] = {prev1, prev0};
    bool cut = false;
    for (int s = 1; s < kPleNgramSize; ++s) {
        int32_t t = cut ? -1 : hist[s - 1];
        cut = cut || t < 0 || t == kPleEosTokenId;
        ctx[s] = cut ? kPleEosTokenId : t;
    }
    for (int n = 2; n <= kPleNgramSize; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * c.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * c.mult[j];
        int base = (n - 2) * kPleHeadsPerNgram;
        for (int g = 0; g < kPleHeadsPerNgram; ++g) {
            int h = base + g;
            out_rows[h] = static_cast<uint32_t>(mixed % c.vocab[h] + c.offset[h]);
        }
    }
}

bool PleReader::fetch_sync(int32_t token, int32_t prev0, int32_t prev1, float* out_f32, std::string& err) {
    uint32_t rows[kPleNumHeads];
    compute_rows(token, prev0, prev1, rows);
    if (direct_) return direct_->finish(direct_->issue(rows, kPleNumHeads, out_f32, nullptr, 0), err);
    return impl_->fetch_rows_internal(rows, out_f32, err);
}

uint32_t PleReader::issue_rows(int32_t token, int32_t prev0, int32_t prev1, float* out_f32, volatile int32_t* flag,
                               int32_t flag_val, std::string& err) {
    uint32_t rows[kPleNumHeads];
    compute_rows(token, prev0, prev1, rows);
    if (direct_) return direct_->issue(rows, kPleNumHeads, out_f32, flag, flag_val);
    if (!impl_->fetch_rows_internal(rows, out_f32, err)) return 0;
    if (flag) {
        std::atomic_thread_fence(std::memory_order_release);
        *flag = flag_val;
    }
    return 0;
}

bool PleReader::finish_rows(uint32_t ticket, std::string& err, double* latency_us) {
    if (!direct_ || ticket == 0) return true;
    return direct_->finish(ticket, err, latency_us);
}

uint32_t PleReader::issue_batch(const int32_t* tokens, int n_tokens, int32_t init_prev0, int32_t init_prev1, float* out_f32,
                                volatile int32_t* flag, int32_t flag_val, std::string& err) {
    if (n_tokens <= 0) return 0;
    if (direct_) {
        std::vector<uint32_t> rows(static_cast<size_t>(n_tokens) * kPleNumHeads);
        for (int t = 0; t < n_tokens; ++t) {
            const int32_t p0 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? init_prev1 : init_prev0);
            const int32_t p1 = (t >= 1) ? tokens[t - 1] : init_prev1;
            compute_rows(tokens[t], p0, p1, rows.data() + static_cast<size_t>(t) * kPleNumHeads);
        }
        return direct_->issue(rows.data(), rows.size(), out_f32, flag, flag_val);
    }
    if (!fetch_batch_sync(tokens, n_tokens, init_prev0, init_prev1, out_f32, err)) return 0;
    if (flag) {
        std::atomic_thread_fence(std::memory_order_release);
        *flag = flag_val;
    }
    return 0;
}

uint32_t PleReader::issue_rows_n(const int32_t* tokens, const int32_t* prev0, const int32_t* prev1, int n, float* out_f32, volatile int32_t* flag,
                                 int32_t flag_val, std::string& err) {
    if (n <= 0) return 0;
    if (direct_) {
        std::vector<uint32_t> rows(static_cast<size_t>(n) * kPleNumHeads);
        for (int t = 0; t < n; ++t) compute_rows(tokens[t], prev0[t], prev1[t], rows.data() + static_cast<size_t>(t) * kPleNumHeads);
        return direct_->issue(rows.data(), rows.size(), out_f32, flag, flag_val);
    }
    for (int t = 0; t < n; ++t)
        if (!fetch_sync(tokens[t], prev0[t], prev1[t], out_f32 + static_cast<size_t>(t) * kPleEmbedDim, err)) return 0;
    if (flag) {
        std::atomic_thread_fence(std::memory_order_release);
        *flag = flag_val;
    }
    return 0;
}

bool PleReader::fetch_batch_sync(const int32_t* tokens, int n_tokens, int32_t init_prev0, int32_t init_prev1,
                                 float* out_f32, std::string& err) {
    (void)err;
    if (n_tokens <= 0) return true;
    if (direct_) {
        std::vector<uint32_t> rows(static_cast<size_t>(n_tokens) * kPleNumHeads);
        for (int t = 0; t < n_tokens; ++t) {
            int32_t p0 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? init_prev1 : init_prev0);
            int32_t p1 = (t >= 1) ? tokens[t - 1] : init_prev1;
            compute_rows(tokens[t], p0, p1, rows.data() + static_cast<size_t>(t) * kPleNumHeads);
        }
        return direct_->finish(direct_->issue(rows.data(), rows.size(), out_f32, nullptr, 0), err);
    }
    std::vector<uint32_t> all_rows(static_cast<size_t>(n_tokens) * kPleNumHeads);
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    ranges.reserve(all_rows.size());

    for (int t = 0; t < n_tokens; ++t) {
        int32_t p0 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? init_prev1 : init_prev0);
        int32_t p1 = (t >= 1) ? tokens[t - 1] : init_prev1;
        uint32_t* dst_r = all_rows.data() + static_cast<size_t>(t) * kPleNumHeads;
        compute_rows(tokens[t], p0, p1, dst_r);
        for (int h = 0; h < kPleNumHeads; ++h) {
            uint32_t r = dst_r[h];
            const uint8_t* crow = nullptr;
            if (r < impl_->n_rows && !impl_->cache_lookup(r, crow)) {
                uint64_t byte_off = impl_->table_offset + static_cast<uint64_t>(r) * kPleRowBytes;
                WIN32_MEMORY_RANGE_ENTRY e;
                e.VirtualAddress = const_cast<uint8_t*>(impl_->mapped_base + byte_off);
                e.NumberOfBytes = kPleRowBytes;
                ranges.push_back(e);
            }
        }
    }
    if (!ranges.empty()) {
        if (auto pfn = get_prefetch_fn()) {
            pfn(GetCurrentProcess(), static_cast<ULONG_PTR>(ranges.size()), ranges.data(), 0);
        }
    }
    for (int t = 0; t < n_tokens; ++t) {
        if (!impl_->fetch_rows_internal(all_rows.data() + static_cast<size_t>(t) * kPleNumHeads,
                                        out_f32 + static_cast<size_t>(t) * kPleEmbedDim, err)) {
            return false;
        }
    }
    return true;
}

size_t PleReader::cache_capacity() const { return direct_ ? direct_->cache_capacity() : 0; }
int PleReader::cache_check(size_t slot, uint32_t* row, uint32_t* crc_expected, uint8_t* damaged256) {
    return direct_ ? direct_->cache_check(slot, row, crc_expected, damaged256) : 0;
}

PleStats PleReader::stats() const {
    if (!impl_) return {};
    if (direct_) {
        const DirectPleStats d = direct_->stats();
        return {d.requests, d.cache_hits, d.reads};
    }
    return {impl_->st_req.load(), impl_->st_hit.load(), impl_->st_disk.load()};
}

}  // namespace bfuzed
