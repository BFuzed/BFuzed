#pragma once
// Full content verification of a .bfuzed file, from the DISK (unbuffered reads), for every dense and expert entry it:
//   1. computes the CRC32C of the stored bytes (-> sidecar), and compares it with the CRC the writer computed in memory;
//   2. decodes lossless entries and compares SHA-256 with `sha256_raw`, the hash of the SOURCE tensor taken at pack time. Entries of codec 5
//      (the quantized levels) get step 1 only; their decode is verified where the level is made.
// Step 2 is what makes a sidecar trustworthy: a file that is already corrupt cannot get one.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "../engine/src/platform/os.hpp"

#include "dense16_codec.hpp"
#include "../engine/src/dense/planes_codec.hpp"
#include "../engine/src/weights/f16sum.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace f16verify {
using bfuzed::F16Sums;
using bfuzed::BFuzedDenseEntry;
using bfuzed::BFuzedExpertEntry;
using bfuzed::BFuzedHeader;

// Reader that bypasses the OS file cache (sector-aligned reads), so it sees what is on the disk.
class DiskReader {
public:
    explicit DiskReader(const std::string& path) {
        h_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    }
    ~DiskReader() {
        if (buf_) VirtualFree(buf_, 0, MEM_RELEASE);
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
    }
    bool ok() const { return h_ != INVALID_HANDLE_VALUE; }
    // Returns a pointer to the `len` bytes at `offset` (valid until the next call), or nullptr.
    const uint8_t* read(uint64_t offset, uint64_t len) {
        constexpr uint64_t kSec = 4096;
        const uint64_t a = offset & ~(kSec - 1);
        const uint64_t need = (offset - a + len + kSec - 1) & ~(kSec - 1);
        if (need > cap_) {
            if (buf_) VirtualFree(buf_, 0, MEM_RELEASE);
            cap_ = std::max<uint64_t>(need, 8ull << 20);
            buf_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, cap_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!buf_) { cap_ = 0; return nullptr; }
        }
        uint64_t done = 0;
        while (done < offset - a + len) {
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(a + done);
            ov.OffsetHigh = static_cast<DWORD>((a + done) >> 32);
            DWORD got = 0;
            const DWORD want = static_cast<DWORD>(std::min<uint64_t>(need - done, 32ull << 20));
            if (!ReadFile(h_, buf_ + done, want, &got, &ov) || got == 0) return nullptr;
            done += got;
            if (got < want) break;   // end of file
        }
        return done >= offset - a + len ? buf_ + (offset - a) : nullptr;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    uint8_t* buf_ = nullptr;
    uint64_t cap_ = 0;
};

struct Report {
    uint64_t dense_content_ok = 0, expert_content_ok = 0, expert_lossy = 0, dense_lossy = 0;
    std::vector<std::string> bad;
};

struct Tables {
    BFuzedHeader hdr{};
    std::vector<BFuzedExpertEntry> et;
    std::vector<BFuzedDenseEntry> dt;
    uint64_t bytes = 0;          // of the file
};
inline bool read_tables(const std::string& path, Tables& t, std::string& err) {
    uint64_t mtime = 0;
    if (!bfuzed::f16_file_identity(path, t.bytes, mtime)) { err = "cannot stat '" + path + "'"; return false; }
    DiskReader r(path);
    if (!r.ok()) { err = "cannot open '" + path + "'"; return false; }
    const uint8_t* p = r.read(0, sizeof(t.hdr));
    if (!p) { err = "cannot read the header"; return false; }
    std::memcpy(&t.hdr, p, sizeof(t.hdr));
    if (std::memcmp(t.hdr.magic, "FUSED16\0", 8) != 0) { err = "bad magic in '" + path + "'"; return false; }
    t.et.resize(static_cast<size_t>(t.hdr.n_expert_layers) * t.hdr.n_experts_per_layer);
    t.dt.resize(t.hdr.n_dense_tensors);
    p = r.read(t.hdr.expert_table_offset, t.et.size() * sizeof(t.et[0]));
    if (!p) { err = "cannot read the expert table"; return false; }
    std::memcpy(t.et.data(), p, t.et.size() * sizeof(t.et[0]));
    p = r.read(t.hdr.dense_table_offset, t.dt.size() * sizeof(t.dt[0]));
    if (!p) { err = "cannot read the dense table"; return false; }
    std::memcpy(t.dt.data(), p, t.dt.size() * sizeof(t.dt[0]));
    return true;
}

// `written` (optional): CRCs the writer computed from its in-memory buffers; `written_experts` false = expert CRCs unknown
// (repack copies the experts verbatim). `out` receives the identity, the CRCs and the paddings of what is on disk.
// `stop` (optional): true as soon as nobody waits for the answer any more.
inline bool verify_model(const std::string& path, int threads, const F16Sums* written, bool written_experts,
                         F16Sums& out, Report& rep, std::string& err, bool (*stop)() = nullptr) {
    Tables tables;
    if (!read_tables(path, tables, err)) return false;
    const std::vector<BFuzedExpertEntry>& et = tables.et;
    const std::vector<BFuzedDenseEntry>& dt = tables.dt;
    out.set_identity(tables.hdr, et, dt, tables.bytes);
    out.padding.assign(et.size(), uint8_t{0});
    if (written && (written->dense.size() != dt.size() || (written_experts && written->experts.size() != et.size()))) { err = "the checksums are of a file with other tables"; return false; }

    const size_t n_dense = dt.size(), total = n_dense + et.size();
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> d_ok{0}, e_ok{0}, e_lossy{0}, d_lossy{0};
    std::mutex mu;
    auto bad = [&](const std::string& what) {
        std::lock_guard<std::mutex> lk(mu);
        rep.bad.push_back(what);
    };
    auto work = [&]() {
        DiskReader r(path);
        if (!r.ok()) { bad("reader: cannot open the file"); return; }
        std::vector<uint16_t> raw;
        uint8_t sha[32];
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= total) break;
            if (stop && stop()) { bad("stopped"); break; }
            if (i < n_dense) {
                const BFuzedDenseEntry& de = dt[i];
                const std::string name(de.name, strnlen(de.name, sizeof(de.name)));
                const uint8_t* p = r.read(de.file_offset, de.byte_len);
                if (!p) { bad(name + ": read failed"); continue; }
                out.dense[i] = bfuzed::crc32c(p, de.byte_len);
                if (written && written->dense[i] != out.dense[i]) bad(name + ": bytes on disk differ from the bytes the packer wrote");
                if (de.codec_id == bfuzed::kCodecBFuzedQ) {
                    ++d_lossy;   // a coded matrix of a lossy level: only the stored bytes are checked here (its sha256_raw is of the decoded BF16)
                    continue;
                } else if (de.codec_id == bfuzed::kCodecRawBf16) {
                    bfuzed::sha256(p, de.byte_len, sha);
                } else if (de.codec_id == bfuzed::kCodecTensorDict3B) {
                    raw.resize(de.raw_byte_len / 2);
                    if (!d16codec::decode_tensor_dict_3b(p, de.byte_len, raw.size(), raw.data())) { bad(name + ": undecodable blob"); continue; }
                    bfuzed::sha256(raw.data(), de.raw_byte_len, sha);
                } else if (de.codec_id == bfuzed::kCodecPlanes16x64) {
                    raw.resize(de.raw_byte_len / 2);
                    const uint32_t rows = static_cast<uint32_t>(de.shape[0]), cols = static_cast<uint32_t>(de.shape[1]);
                    const bfuzed::planes::PlanesHeader* h = bfuzed::planes::header_of(p, de.byte_len);
                    if (!h || raw.size() != static_cast<size_t>(rows) * cols || !bfuzed::planes::decode(p, de.byte_len, rows, cols, raw.data(), bfuzed::planes::Serial{})) { bad(name + ": undecodable blob"); continue; }
                    if (h->crc_high != bfuzed::crc32c(p + sizeof(*h), h->off_low - sizeof(*h)) || h->crc_low != bfuzed::crc32c(p + h->off_low, h->blob_bytes - h->off_low)) { bad(name + ": checksum of a plane"); continue; }
                    bfuzed::sha256(raw.data(), de.raw_byte_len, sha);
                } else {
                    bad(name + ": unknown dense codec");
                    continue;
                }
                if (std::memcmp(sha, de.sha256_raw, 32) != 0) bad(name + ": content differs from the source tensor (sha256_raw)");
                else ++d_ok;
            } else {
                const size_t g = i - n_dense;
                const BFuzedExpertEntry& e = et[g];
                const std::string name = "expert L" + std::to_string(g / 256) + " E" + std::to_string(g % 256);
                const uint8_t* p = r.read(e.file_offset, e.total_bytes);
                if (!p) { bad(name + ": read failed"); continue; }
                out.experts[g] = bfuzed::crc32c(p, e.total_bytes);
                out.padding[g] = bfuzed::f16_padding(e, p);
                if (written && written_experts && written->experts[g] != out.experts[g])
                    bad(name + ": bytes on disk differ from the bytes the packer wrote");
                if (e.codec_id != bfuzed::kCodecTensorDict3B) { ++e_lossy; continue; }
                if (static_cast<uint64_t>(e.gu_offset) + e.gu_bytes > e.total_bytes ||
                    static_cast<uint64_t>(e.dn_offset) + e.dn_bytes > e.total_bytes) { bad(name + ": entry out of bounds"); continue; }
                raw.resize((static_cast<size_t>(e.raw_gu_bytes) + e.raw_dn_bytes) / 2);
                if (!d16codec::decode_tensor_dict_3b(p + e.gu_offset, e.gu_bytes, e.raw_gu_bytes / 2, raw.data()) ||
                    !d16codec::decode_tensor_dict_3b(p + e.dn_offset, e.dn_bytes, e.raw_dn_bytes / 2, raw.data() + e.raw_gu_bytes / 2)) {
                    bad(name + ": undecodable blob");
                    continue;
                }
                bfuzed::sha256(raw.data(), raw.size() * 2, sha);
                if (std::memcmp(sha, e.sha256_raw, 32) != 0) bad(name + ": content differs from the source tensor (sha256_raw)");
                else ++e_ok;
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < std::max(1, threads); ++t) th.emplace_back(work);
    for (auto& t : th) t.join();
    rep.dense_content_ok = d_ok;
    rep.expert_content_ok = e_ok;
    rep.expert_lossy = e_lossy;
    rep.dense_lossy = d_lossy;
    if (!rep.bad.empty()) {
        std::sort(rep.bad.begin(), rep.bad.end());
        err = std::to_string(rep.bad.size()) + " entries failed verification; first: " + rep.bad.front();
        return false;
    }
    return true;
}

}  // namespace f16verify
