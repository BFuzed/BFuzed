#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/os.hpp"
#ifdef _WIN32
#include <bcrypt.h>
#else
#include "platform/sha256.hpp"
#endif
#include <nmmintrin.h>

#include "f16sum.hpp"
#include "cache/record_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#ifndef _WIN32
#include <sys/stat.h>
#endif

#ifdef _MSC_VER
#pragma comment(lib, "bcrypt.lib")
#endif

namespace bfuzed {
// ------------------------------------------------------------------------------------------------ CRC32C
namespace {
constexpr size_t kLane = 4096;   // bytes per interleaved lane

// shift[k][b] = effect of appending kLane zero bytes on a CRC register holding b << (8 k). CRC is linear over GF(2),
// so three lanes can run as independent chains (hiding the 3-cycle crc32 latency) and be combined afterwards.
struct ShiftTable {
    uint32_t t[4][256];
    ShiftTable() {
        for (int k = 0; k < 4; ++k) {
            for (uint32_t b = 0; b < 256; ++b) {
                uint64_t c = static_cast<uint64_t>(b) << (8 * k);
                for (size_t i = 0; i < kLane / 8; ++i) c = _mm_crc32_u64(c, 0);
                t[k][b] = static_cast<uint32_t>(c);
            }
        }
    }
    uint32_t apply(uint32_t c) const { return t[0][c & 255] ^ t[1][(c >> 8) & 255] ^ t[2][(c >> 16) & 255] ^ t[3][c >> 24]; }
};

}  // namespace

uint32_t crc32c(const void* data, size_t len, uint32_t crc) {
    static const ShiftTable shift;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t c = static_cast<uint32_t>(~crc);
    while (len >= 3 * kLane) {
        uint64_t a = c, b = 0, d = 0;
        for (size_t i = 0; i < kLane; i += 8) {
            uint64_t x, y, z;
            std::memcpy(&x, p + i, 8);
            std::memcpy(&y, p + kLane + i, 8);
            std::memcpy(&z, p + 2 * kLane + i, 8);
            a = _mm_crc32_u64(a, x);
            b = _mm_crc32_u64(b, y);
            d = _mm_crc32_u64(d, z);
        }
        c = shift.apply(shift.apply(static_cast<uint32_t>(a)) ^ static_cast<uint32_t>(b)) ^ static_cast<uint32_t>(d);
        p += 3 * kLane;
        len -= 3 * kLane;
    }
    while (len >= 8) {
        uint64_t x;
        std::memcpy(&x, p, 8);
        c = _mm_crc32_u64(c, x);
        p += 8;
        len -= 8;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    while (len--) c32 = _mm_crc32_u8(c32, *p++);
    return ~c32;
}

void sha256(const void* data, size_t len, uint8_t out[32]) {
#ifndef _WIN32
    platform::sha256_portable(data, len, out);
#else
    const NTSTATUS st = BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                                   const_cast<PUCHAR>(static_cast<const UCHAR*>(data)), static_cast<ULONG>(len), out, 32);
    if (st < 0) { std::fprintf(stderr, "FATAL: BCryptHash(SHA256) failed\n"); std::abort(); }
#endif
}

// ------------------------------------------------------------------------------------------------ files
namespace {
bool read_at(HANDLE h, uint64_t offset, void* dst, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(offset);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD got = 0;
        if (!ReadFile(h, p, static_cast<DWORD>(std::min<size_t>(len, 32u << 20)), &got, &ov) || got == 0) return false;
        p += got;
        offset += got;
        len -= got;
    }
    return true;
}

// A file with several names (hard links) is written where it lies, so that all of them lead to the new bytes; any other one is replaced as a whole.
bool write_whole(const std::string& path, const std::vector<uint8_t>& bytes, std::string& err) {
    std::error_code ec;
    const std::uintmax_t names = std::filesystem::hard_link_count(path, ec);
    const bool in_place = !ec && names > 1;
    const std::string tmp = in_place ? path : path + ".tmp";
    HANDLE h = CreateFileA(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "cannot create '" + tmp + "'"; return false; }
    DWORD written = 0;
    const bool ok = WriteFile(h, bytes.data(), static_cast<DWORD>(bytes.size()), &written, nullptr) && written == bytes.size() &&
                    FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok || (!in_place && !MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))) {
        if (!in_place) DeleteFileA(tmp.c_str());
        err = "cannot write '" + path + "'";
        return false;
    }
    return true;
}

bool read_whole(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    bool ok = GetFileSizeEx(h, &sz) && sz.QuadPart >= 0 && static_cast<uint64_t>(sz.QuadPart) <= max_bytes;
    if (ok) {
        out.resize(static_cast<size_t>(sz.QuadPart));
        ok = out.empty() || read_at(h, 0, out.data(), out.size());
    }
    CloseHandle(h);
    return ok;
}

struct FreeAligned { void operator()(uint8_t* p) const { DirectFile::free_aligned(p); } };
using Pages = std::unique_ptr<uint8_t, FreeAligned>;

// Bytes of a model file, around the file cache like every other read of it (cache/record_reader.hpp).
bool read_model(const std::string& path, uint64_t at, void* to, size_t n, std::string& err) {
    RecordReader rr({path}, 1, false);
    const Pages page(static_cast<uint8_t*>(DirectFile::alloc_aligned(RecordReader::span(at, static_cast<uint32_t>(n)))));
    if (!page) { err = "no memory"; return false; }
    const RecordReader::Job job{0, at, static_cast<uint32_t>(n), page.get()};
    if (!rr.read(&job, 1, nullptr, err)) return false;
    std::memcpy(to, page.get() + (at & 4095), n);
    return true;
}
bool read_header(const std::string& path, BFuzedHeader& h) {   // false: not a model file
    std::string none;
    return read_model(path, 0, &h, sizeof(h), none) && std::memcmp(h.magic, "FUSED16\0", 8) == 0;
}

constexpr size_t kMostSums = 64u << 20;                     // bytes of a .f16sum or a block

}  // namespace

bool f16_file_identity(const std::string& path, uint64_t& bytes, uint64_t& mtime) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA a{};
    if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &a)) return false;
    bytes = (static_cast<uint64_t>(a.nFileSizeHigh) << 32) | a.nFileSizeLow;
    mtime = (static_cast<uint64_t>(a.ftLastWriteTime.dwHighDateTime) << 32) | a.ftLastWriteTime.dwLowDateTime;
    return true;
#else
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    bytes = static_cast<uint64_t>(st.st_size);
    // the Windows FILETIME unit (100 ns since 1601), so a stamp means the same thing on both systems
    mtime = static_cast<uint64_t>(st.st_mtim.tv_sec) * 10000000ull + static_cast<uint64_t>(st.st_mtim.tv_nsec) / 100 + 116444736000000000ull;
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ the checksums of a file
void F16Sums::set_identity(const BFuzedHeader& h, const std::vector<BFuzedExpertEntry>& et,
                           const std::vector<BFuzedDenseEntry>& dt, uint64_t model_bytes) {
    hdr = F16SumHeader{};
    std::memcpy(hdr.magic, "F16SUM01", 8);
    hdr.version = 1;
    hdr.n_dense = static_cast<uint32_t>(dt.size());
    hdr.n_experts = static_cast<uint32_t>(et.size());
    hdr.header_crc = crc32c(&h, sizeof(h));
    hdr.expert_table_crc = crc32c(et.data(), et.size() * sizeof(BFuzedExpertEntry));
    hdr.dense_table_crc = crc32c(dt.data(), dt.size() * sizeof(BFuzedDenseEntry));
    hdr.model_bytes = model_bytes;
    dense.assign(dt.size(), 0u);
    experts.assign(et.size(), 0u);
    padding.clear();
    inside = false;
}

bool F16Sums::matches(const BFuzedHeader& h, const std::vector<BFuzedExpertEntry>& et,
                      const std::vector<BFuzedDenseEntry>& dt, uint64_t model_bytes, std::string& err) const {
    F16Sums want;
    want.set_identity(h, et, dt, model_bytes);
    const char* what = nullptr;
    if (hdr.model_bytes != want.hdr.model_bytes) what = "model file size";
    else if (hdr.header_crc != want.hdr.header_crc) what = "model header";
    else if (hdr.n_experts != want.hdr.n_experts || hdr.expert_table_crc != want.hdr.expert_table_crc) what = "expert table";
    else if (hdr.n_dense != want.hdr.n_dense || hdr.dense_table_crc != want.hdr.dense_table_crc) what = "dense table";
    if (!what) return true;
    err = std::string("integrity: ") + what + (inside ? " does not match the checksums in the file (corrupted file)"
                                                       : " does not match the .f16sum sidecar (corrupted file, or the sidecar belongs to another file)");
    return false;
}

std::vector<uint8_t> F16Sums::bytes() {
    std::vector<uint8_t> b(sizeof(hdr) + (dense.size() + experts.size()) * 4 + 32);
    uint8_t* p = b.data();
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);
    std::memcpy(p, dense.data(), dense.size() * 4);
    p += dense.size() * 4;
    std::memcpy(p, experts.data(), experts.size() * 4);
    p += experts.size() * 4;
    sha256(b.data(), b.size() - 32, manifest);
    std::memcpy(p, manifest, 32);
    return b;
}

bool F16Sums::save(const std::string& path, std::string& err) { return write_whole(path, bytes(), err); }

// `name`: what the bytes are, for the messages.
bool F16Sums::parse(const uint8_t* b, size_t n, const std::string& name, std::string& err) {
    if (n < sizeof(F16SumHeader) + 32) { err = "integrity: " + name + " is truncated"; return false; }
    uint8_t got[32];
    sha256(b, n - 32, got);
    if (std::memcmp(got, b + n - 32, 32) != 0) { err = "integrity: manifest hash mismatch, " + name + " is damaged. Download the file again."; return false; }
    std::memcpy(&hdr, b, sizeof(hdr));
    const size_t want = sizeof(hdr) + (static_cast<size_t>(hdr.n_dense) + hdr.n_experts) * 4 + 32;
    if (std::memcmp(hdr.magic, "F16SUM01", 8) != 0 || hdr.version != 1 || n != want) {
        err = "integrity: " + name + " is not a version-1 .f16sum file";
        return false;
    }
    dense.resize(hdr.n_dense);
    experts.resize(hdr.n_experts);
    std::memcpy(dense.data(), b + sizeof(hdr), dense.size() * 4);
    std::memcpy(experts.data(), b + sizeof(hdr) + dense.size() * 4, experts.size() * 4);
    std::memcpy(manifest, got, 32);
    return true;
}

bool F16Sums::load(const std::string& path, std::string& err) {
    BFuzedHeader h;
    std::vector<uint8_t> b;
    padding.clear();
    inside = read_header(path, h);
    if (!inside) {
        if (read_whole(path, b, kMostSums)) return parse(b.data(), b.size(), "'" + path + "'", err);
        err = "integrity: checksum sidecar '" + path + "' is missing or unreadable (--no-checksums starts without it)";
        return false;
    }
    const std::string name = "the checksum block of '" + path + "'";
    uint64_t size = 0, mtime = 0;
    f16_file_identity(path, size, mtime);
    if (!h.sums_offset && !h.sums_bytes) { err = "integrity: '" + path + "' carries no checksums"; return false; }
    if (h.sums_offset % 4096 || h.sums_offset > size || h.sums_bytes != size - h.sums_offset || h.sums_bytes > kMostSums || h.sums_bytes < sizeof(F16SumHeader) + 32) {
        err = "integrity: '" + path + "' has " + std::to_string(size) + " bytes, its header names checksums from " + std::to_string(h.sums_offset) + " to " + std::to_string(h.sums_offset + h.sums_bytes) + " (a part of the file is missing, or it is corrupted)";
        return false;
    }
    b.resize(static_cast<size_t>(h.sums_bytes));
    if (!read_model(path, h.sums_offset, b.data(), b.size(), err)) { err = "integrity: cannot read " + name + ": " + err; return false; }
    F16SumHeader s;
    std::memcpy(&s, b.data(), sizeof(s));
    const uint64_t sums = sizeof(s) + (static_cast<uint64_t>(s.n_dense) + s.n_experts) * 4 + 32;
    uint8_t got[32];
    sha256(b.data(), b.size() - 32, got);                   // the last thing in it, with experts or without
    if (b.size() != sums + (s.n_experts ? s.n_experts + 32ull : 0) || std::memcmp(got, b.data() + b.size() - 32, 32) != 0) {
        err = "integrity: manifest hash mismatch, " + name + " is corrupted";
        return false;
    }
    if (!parse(b.data(), static_cast<size_t>(sums), name, err)) return false;
    padding.assign(b.begin() + static_cast<std::ptrdiff_t>(sums), b.begin() + static_cast<std::ptrdiff_t>(sums) + s.n_experts);
    return true;
}

bool f16sum_inside(const std::string& model_path) {
    BFuzedHeader h;
    return read_header(model_path, h) && (h.sums_offset || h.sums_bytes);
}

uint8_t f16_padding(const BFuzedExpertEntry& e, const uint8_t* slot) {
    for (uint64_t i = static_cast<uint64_t>(e.dn_offset) + e.dn_bytes; i < e.total_bytes; ++i)
        if (slot[i]) return 2;
    return 1;
}

// ------------------------------------------------------------------------------------------------ into the model file, and out of it
namespace {
HANDLE open_alone(const std::string& path, std::string& err) {   // to change it: nobody else has it open meanwhile
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) err = "cannot open '" + path + "' to change it (error " + std::to_string(GetLastError()) + "): does a program use it?";
    return f;
}

bool write_at(HANDLE f, uint64_t at, const void* data, size_t n) {   // and on to the disk
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(at);
    ov.OffsetHigh = static_cast<DWORD>(at >> 32);
    DWORD done = 0;
    return WriteFile(f, data, static_cast<DWORD>(n), &done, &ov) && done == n && FlushFileBuffers(f);
}

bool write_undo(const std::string& model, uint64_t bytes, const BFuzedHeader& h, const std::string& sum_path, const std::vector<uint8_t>& sums, std::string& err) {
    HANDLE f = open_alone(model, err);                      // before anything is written
    if (f == INVALID_HANDLE_VALUE) return false;
    CloseHandle(f);
    const std::string path = sum_path.empty() ? "" : std::filesystem::absolute(sum_path).string();
    F16Undo u{};
    std::memcpy(u.magic, "F16UNDO1", 8);
    u.model_bytes = bytes;
    u.path_bytes = static_cast<uint32_t>(path.size());
    u.sums_bytes = static_cast<uint32_t>(sums.size());
    u.header = h;
    std::vector<uint8_t> b(sizeof(u) + path.size() + sums.size() + 32);
    std::memcpy(b.data(), &u, sizeof(u));
    std::copy(path.begin(), path.end(), b.begin() + sizeof(u));
    std::copy(sums.begin(), sums.end(), b.begin() + static_cast<std::ptrdiff_t>(sizeof(u) + path.size()));
    sha256(b.data(), b.size() - 32, b.data() + b.size() - 32);
    return write_whole(f16sum_undo_path(model), b, err);
}

// The model file gets the header and the size that "<model>.undo" names, its .f16sum what it held; then that record goes.
bool go_back(const std::string& model, std::string& err) {
    const std::string record = f16sum_undo_path(model);
    std::vector<uint8_t> b;
    F16Undo u{};
    uint8_t hash[32]{};
    if (!read_whole(record, b, kMostSums + (1u << 20)) || b.size() < sizeof(u) + 32) { err = "cannot read '" + record + "'"; return false; }
    std::memcpy(&u, b.data(), sizeof(u));
    sha256(b.data(), b.size() - 32, hash);
    if (std::memcmp(u.magic, "F16UNDO1", 8) != 0 || b.size() != sizeof(u) + u.path_bytes + static_cast<uint64_t>(u.sums_bytes) + 32 || std::memcmp(hash, b.data() + b.size() - 32, 32) != 0) {
        err = "'" + record + "' is corrupted";
        return false;
    }
    const auto path_at = b.begin() + sizeof(u), sums_at = path_at + u.path_bytes;
    const std::string path(path_at, sums_at);
    const std::vector<uint8_t> sums(sums_at, sums_at + u.sums_bytes);

    HANDLE f = open_alone(model, err);
    if (f == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{}, end{};
    end.QuadPart = static_cast<LONGLONG>(u.model_bytes);
    const bool ok = GetFileSizeEx(f, &size) && size.QuadPart >= end.QuadPart && write_at(f, 0, &u.header, sizeof(u.header)) &&
                    SetFilePointerEx(f, end, nullptr, FILE_BEGIN) && SetEndOfFile(f) && FlushFileBuffers(f);
    CloseHandle(f);
    BFuzedHeader h;
    uint64_t bytes = 0, mtime = 0;
    if (!ok || !read_header(model, h) || std::memcmp(&h, &u.header, sizeof(h)) != 0 || !f16_file_identity(model, bytes, mtime) || bytes != u.model_bytes) {
        err = "cannot bring '" + model + "' back to what it was";
        return false;
    }
    if (!path.empty() && !sums.empty() && !write_whole(path, sums, err)) return false;
    if (!path.empty() && sums.empty()) DeleteFileA(path.c_str());
    DeleteFileA(record.c_str());
    return true;
}

}  // namespace

bool f16sum_attach(const std::string& model, F16Sums& sums, const std::string& sum_path, std::string& err) {
    BFuzedHeader was, h;
    uint64_t bytes = 0, mtime = 0;
    if (!read_header(model, was) || !f16_file_identity(model, bytes, mtime)) { err = "cannot read the header of '" + model + "'"; return false; }
    if (was.sums_offset || was.sums_bytes) { err = "'" + model + "' carries checksums already"; return false; }
    if (sums.hdr.model_bytes != bytes || sums.hdr.header_crc != crc32c(&was, sizeof(was)) || sums.padding.size() != sums.experts.size()) { err = "these are not the checksums of '" + model + "'"; return false; }

    F16Sums now = sums;
    now.inside = true;
    const uint64_t n_exp = now.experts.size();
    h = was;
    h.sums_offset = align4k(bytes);
    h.sums_bytes = sizeof(F16SumHeader) + (now.dense.size() + n_exp) * 4 + 32 + (n_exp ? n_exp + 32 : 0);
    now.hdr.header_crc = crc32c(&h, sizeof(h));
    now.hdr.model_bytes = h.sums_offset + h.sums_bytes;
    now.hdr.bare_bytes = bytes;
    std::vector<uint8_t> block = now.bytes();
    if (n_exp) {
        block.insert(block.end(), now.padding.begin(), now.padding.end());
        uint8_t hash[32];
        sha256(block.data(), block.size(), hash);
        block.insert(block.end(), hash, hash + 32);
    }
    block.insert(block.begin(), static_cast<size_t>(h.sums_offset - bytes), uint8_t{0});

    std::vector<uint8_t> old;
    std::error_code ec;
    if (!sum_path.empty() && std::filesystem::exists(sum_path, ec) && !read_whole(sum_path, old, kMostSums)) { err = "cannot read '" + sum_path + "'"; return false; }
    if (!write_undo(model, bytes, was, sum_path, old, err)) return false;
    HANDLE f = open_alone(model, err);
    if (f == INVALID_HANDLE_VALUE) { DeleteFileA(f16sum_undo_path(model).c_str()); return false; }
    bool ok = write_at(f, bytes, block.data(), block.size()) && write_at(f, 0, &h, sizeof(h));
    CloseHandle(f);
    if (!ok) err = "cannot write '" + model + "'";
    F16Sums back;
    BFuzedHeader seen;
    if (ok && (!read_header(model, seen) || std::memcmp(&seen, &h, sizeof(h)) != 0 || !back.load(model, err) || std::memcmp(back.manifest, now.manifest, 32) != 0 || back.padding != now.padding)) {
        ok = false;
        err = "what was written to '" + model + "' does not read back";
    }
    if (ok && !sum_path.empty()) ok = now.save(sum_path, err);
    if (!ok) {
        std::string why;
        err += go_back(model, why) ? "; the file is as it was" : "; and the way back failed: " + why + " ('" + f16sum_undo_path(model) + "' has the old header and size)";
        return false;
    }
    DeleteFileA(f16sum_undo_path(model).c_str());
    sums = std::move(now);
    return true;
}

// ------------------------------------------------------------------------------------------------ streaming verification
std::string f16_range_label(const F16Range& r, const std::vector<BFuzedDenseEntry>& dt) {
    if (r.expert) return "expert L" + std::to_string(r.index / 256) + " E" + std::to_string(r.index % 256);
    if (r.index < dt.size()) return std::string("dense tensor '") + std::string(dt[r.index].name, strnlen(dt[r.index].name, 128)) + "'";
    return "dense tensor #" + std::to_string(r.index);
}

bool f16_verify_ranges(const std::string& path, const std::vector<F16Range>& ranges, const std::vector<BFuzedDenseEntry>& dt,
                       int threads, std::string& err) {
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex mu;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lk(mu);
        if (!failed.exchange(true)) err = m;
    };
    auto work = [&]() {
        // Around the OS file cache, straight into page-aligned memory (cache/record_reader): even the first load of a new file version leaves no
        // page of the model file in the system's standby list. A piece is read as the pages that hold it, so nothing beyond them is read.
        constexpr size_t kPiece = 8u << 20;
        RecordReader rr({path}, 1, false);
        const Pages buf(static_cast<uint8_t*>(DirectFile::alloc_aligned(kPiece + 8192)));
        if (!buf) { fail("integrity: no memory to read '" + path + "'"); return; }
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t i = next.fetch_add(1);
            if (i >= ranges.size()) break;
            const F16Range& r = ranges[i];
            uint32_t crc = 0;
            for (uint64_t done = 0; done < r.bytes;) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kPiece, r.bytes - done));
                const RecordReader::Job job{0, r.offset + done, static_cast<uint32_t>(n), buf.get()};
                std::string rerr;
                if (!rr.read(&job, 1, nullptr, rerr)) { fail("integrity: read error in " + f16_range_label(r, dt) + ": " + rerr); break; }
                crc = crc32c(buf.get() + ((r.offset + done) & 4095), n, crc);
                done += n;
            }
            if (!failed.load(std::memory_order_relaxed) && crc != r.crc)
                fail("the model file '" + path + "' is damaged: " + f16_range_label(r, dt) + " does not match its checksum. Download the file again.");
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < std::max(1, threads); ++t) th.emplace_back(work);
    for (auto& t : th) t.join();
    return !failed.load();
}

// ------------------------------------------------------------------------------------------------ verified stamp
namespace {
F16Stamp make_stamp(uint64_t bytes, uint64_t mtime, const F16Sums& s) {
    F16Stamp st{};
    std::memcpy(st.magic, "F16OK001", 8);
    st.model_bytes = bytes;
    st.model_mtime = mtime;
    st.header_crc = s.hdr.header_crc;
    std::memcpy(st.manifest, s.manifest, 32);
    return st;
}
}  // namespace

bool f16_stamp_valid(const std::string& stamp_path, uint64_t model_bytes, uint64_t mtime, const F16Sums& sums) {
    std::vector<uint8_t> b;
    if (!read_whole(stamp_path, b, sizeof(F16Stamp)) || b.size() != sizeof(F16Stamp)) return false;
    const F16Stamp want = make_stamp(model_bytes, mtime, sums);
    return std::memcmp(b.data(), &want, sizeof(want)) == 0;
}

bool f16_stamp_write(const std::string& stamp_path, uint64_t model_bytes, uint64_t mtime, const F16Sums& sums) {
    const F16Stamp st = make_stamp(model_bytes, mtime, sums);
    std::vector<uint8_t> b(sizeof(st));
    std::memcpy(b.data(), &st, sizeof(st));
    std::string err;
    return write_whole(stamp_path, b, err);
}

}  // namespace bfuzed
