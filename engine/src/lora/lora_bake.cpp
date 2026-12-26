#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/os.hpp"
#ifndef _WIN32
#include <sys/statvfs.h>
#endif

#include "lora/lora_bake.hpp"

#include "cache/load_progress.hpp"
#include "lora/lora_merge.hpp"
#include "../../../packer/f16sum_verify.hpp"
#include "weights/f16sum.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

namespace bfuzed::lora {
namespace {
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class InFile {
public:
    explicit InFile(const std::string& path) {
        h_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    }
    ~InFile() { if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_); }
    InFile(const InFile&) = delete;
    InFile& operator=(const InFile&) = delete;
    bool ok() const { return h_ != INVALID_HANDLE_VALUE; }
    bool read_at(uint64_t off, void* dst, size_t len) const {
        LARGE_INTEGER li;
        li.QuadPart = static_cast<LONGLONG>(off);
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (len > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len, 32u << 20));
            DWORD got = 0;
            if (!ReadFile(h_, p, chunk, &got, nullptr) || got == 0) return false;
            p += got;
            len -= got;
        }
        return true;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
};

class OutFile {
public:
    explicit OutFile(const std::string& path) : buf_(32u << 20) {
        h_ = CreateFileA(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    }
    ~OutFile() { if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_); }
    OutFile(const OutFile&) = delete;
    OutFile& operator=(const OutFile&) = delete;
    bool ok() const { return h_ != INVALID_HANDLE_VALUE && !failed_; }
    uint64_t pos() const { return pos_; }
    void write(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        pos_ += len;
        while (len > 0) {
            const size_t take = std::min(len, buf_.size() - used_);
            std::memcpy(buf_.data() + used_, p, take);
            used_ += take;
            p += take;
            len -= take;
            if (used_ == buf_.size()) flush();
        }
    }
    void zeros(size_t len) {
        static const uint8_t kZero[4096] = {};
        while (len > 0) {
            const size_t take = std::min(len, sizeof(kZero));
            write(kZero, take);
            len -= take;
        }
    }
    void flush() {
        size_t off = 0;
        while (off < used_ && !failed_) {
            DWORD done = 0;
            if (!WriteFile(h_, buf_.data() + off, static_cast<DWORD>(used_ - off), &done, nullptr) || done == 0) failed_ = true;
            off += done;
        }
        used_ = 0;
    }
    void pwrite_at(uint64_t off, const void* data, size_t len) {
        flush();
        LARGE_INTEGER li;
        li.QuadPart = static_cast<LONGLONG>(off);
        DWORD done = 0;
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN) || !WriteFile(h_, data, static_cast<DWORD>(len), &done, nullptr) || done != len) failed_ = true;
    }
    bool close() {
        flush();
        const bool ok = !failed_ && FlushFileBuffers(h_);
        CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    std::vector<uint8_t> buf_;
    size_t used_ = 0;
    uint64_t pos_ = 0;
    bool failed_ = false;
};

// What is there of a file that has not got its name yet goes when the writing ends without it.
struct Unfinished {
    std::string path;
    ~Unfinished() { if (!path.empty()) DeleteFileA(path.c_str()); }
};

}  // namespace

std::string bake_key(const std::string& src, const std::vector<Adapter>& adapters, std::string& err) {
    uint64_t bytes = 0, mtime = 0;
    if (!f16_file_identity(src, bytes, mtime)) { err = "cannot stat '" + src + "'"; return {}; }
    uint32_t h1 = 0x13579BDFu, h2 = 0x2468ACE0u;
    auto mix = [&](const void* d, size_t n) {
        h1 = crc32c(d, n, h1);
        h2 = crc32c(d, n, h2 ^ 0x9E3779B9u);
    };
    mix(&bytes, sizeof(bytes));
    mix(&mtime, sizeof(mtime));
    for (const Adapter& a : adapters) {   // what the adapters hold, not how they are stored: PEFT, GGUF and BFuzed files of one adapter share a pack
        const std::string k = a.content_key();
        mix(k.data(), k.size());
        mix(&a.user_scale, sizeof(a.user_scale));
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%08x%08x", h1, h2);
    return buf;
}

std::string cached_pack_path(const std::string& model_path, const std::string& cache_dir, const std::vector<Adapter>& adapters, std::string& err) {
    const std::string key = bake_key(model_path, adapters, err);
    if (key.empty()) return {};
    const std::filesystem::path dir = cache_dir.empty() ? std::filesystem::path(model_path).parent_path() / "lora_cache" : std::filesystem::path(cache_dir);
    return (dir / (std::filesystem::path(model_path).stem().string() + ".lora-" + key + ".bfuzed")).string();
}

bool bake_pack(const std::string& src, const std::string& dst, const std::vector<Adapter>& adapters, bool progress, BakeReport& rep, std::string& err,
               const std::string& src_sidecar) {
    const double t0 = now_s();
    rep = BakeReport{};
    InFile in(src);
    if (!in.ok()) { err = "cannot open the model file '" + src + "'"; return false; }
    BFuzedHeader hdr{};
    if (!in.read_at(0, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, "FUSED16\0", 8) != 0) { err = "'" + src + "' is not a .bfuzed file"; return false; }
    std::vector<BFuzedExpertEntry> et(static_cast<size_t>(hdr.n_expert_layers) * hdr.n_experts_per_layer);
    std::vector<BFuzedDenseEntry> dt(hdr.n_dense_tensors);
    if (!in.read_at(hdr.expert_table_offset, et.data(), et.size() * sizeof(et[0])) || !in.read_at(hdr.dense_table_offset, dt.data(), dt.size() * sizeof(dt[0]))) {
        err = "cannot read the tables of '" + src + "'";
        return false;
    }
    uint64_t src_bytes = 0, src_mtime = 0;
    f16_file_identity(src, src_bytes, src_mtime);
    F16Sums sums;
    if (!sums.load(src_sidecar.empty() ? f16sum_path(src) : src_sidecar, err) || !sums.matches(hdr, et, dt, src_bytes, err)) { err += " (the source pack needs its checksums)"; return false; }

    MergePlan plan;
    if (!plan.build(adapters, dt, hdr.n_expert_layers, err)) return false;
    if (plan.empty()) { err = "the adapters change no tensor"; return false; }

    // The layout the writer relies on: experts in table order from the data start, then the dense tensors.
    uint64_t exp_end = hdr.data_start_offset;
    for (size_t g = 0; g < et.size(); ++g) {
        if (et[g].file_offset < exp_end || (et[g].file_offset & 4095u)) { err = "unexpected expert layout in '" + src + "'"; return false; }
        exp_end = et[g].file_offset + et[g].total_bytes;
    }
    std::vector<size_t> order(dt.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return dt[a].file_offset < dt[b].file_offset; });
    if (!order.empty() && dt[order[0]].file_offset < exp_end) { err = "unexpected dense layout in '" + src + "'"; return false; }

    {   // room for the new file
        std::filesystem::path dir = std::filesystem::absolute(dst).parent_path();
#ifdef _WIN32
        ULARGE_INTEGER avail{};
        const bool known = GetDiskFreeSpaceExA(dir.string().c_str(), &avail, nullptr, nullptr) != 0;
        const uint64_t avail_bytes = avail.QuadPart;
#else
        struct statvfs vfs{};
        const bool known = statvfs(dir.string().c_str(), &vfs) == 0;
        const uint64_t avail_bytes = static_cast<uint64_t>(vfs.f_bavail) * vfs.f_frsize;
#endif
        if (known && avail_bytes < src_bytes + (1ull << 30)) {
            err = "not enough free space for the merged pack in '" + dir.string() + "' (" + std::to_string(src_bytes >> 30) + " GiB needed)";
            return false;
        }
    }

    const std::string tmp = dst + ".tmp";
    Unfinished unfinished{tmp};
    OutFile out(tmp);
    const auto goes_on = [&] {                                // somebody still waits for the copy, and the drive takes it
        err = load_progress::given_up() ? "the start was stopped" : out.ok() ? "" : "The merged copy of the model could not be written; the drive may be full.";
        return err.empty();
    };
    if (!out.ok()) { err = "cannot create '" + tmp + "'"; return false; }
    F16Sums written;
    written.dense.assign(dt.size(), 0u);
    written.experts.assign(et.size(), 0u);
    out.zeros(static_cast<size_t>(hdr.data_start_offset));

    const unsigned threads = std::min(12u, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<BFuzedExpertEntry> new_et = et;
    uint64_t comp_bytes = 0;
    constexpr size_t kBatch = 64;
    if (progress) console::detail("  [lora] writing %s (%zu experts to merge, %zu dense tensors)\n", dst.c_str(), plan.expert_slots(), plan.dense_tensors());

    for (size_t g0 = 0; g0 < et.size(); g0 += kBatch) {
        if (!goes_on()) return false;
        const size_t g1 = std::min(et.size(), g0 + kBatch);
        std::vector<std::vector<uint8_t>> slots(g1 - g0), merged(g1 - g0);
        std::vector<BFuzedExpertEntry> ents(g1 - g0);
        for (size_t g = g0; g < g1; ++g) {
            slots[g - g0].resize(et[g].total_bytes);
            if (!in.read_at(et[g].file_offset, slots[g - g0].data(), et[g].total_bytes)) { err = "read failed at expert " + std::to_string(g); return false; }
            load_progress::read(et[g].total_bytes);
            if (crc32c(slots[g - g0].data(), et[g].total_bytes) != sums.experts[g]) { err = "the source pack is damaged: checksum mismatch in expert " + std::to_string(g); return false; }
        }
        std::atomic<size_t> next{g0};
        std::atomic<bool> failed{false};
        std::string first_err;
        std::mutex mu;
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t) pool.emplace_back([&] {
            for (;;) {
                const size_t g = next.fetch_add(1);
                if (g >= g1 || failed.load()) break;
                const ExpertPieces* ep = plan.expert_pieces(static_cast<int>(g));
                if (!ep) continue;
                std::string e;
                if (!merge_expert_slot(et[g], slots[g - g0].data(), *ep, merged[g - g0], ents[g - g0], e)) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!failed.exchange(true)) first_err = e;
                }
            }
        });
        for (auto& th : pool) th.join();
        if (failed.load()) { err = first_err; return false; }
        for (size_t g = g0; g < g1; ++g) {
            const bool patched = !merged[g - g0].empty();
            const std::vector<uint8_t>& bytes = patched ? merged[g - g0] : slots[g - g0];
            BFuzedExpertEntry ne = patched ? ents[g - g0] : et[g];
            ne.file_offset = out.pos();
            out.write(bytes.data(), bytes.size());
            written.experts[g] = crc32c(bytes.data(), bytes.size());
            new_et[g] = ne;
            comp_bytes += ne.total_bytes;
            if (patched) ++rep.experts_merged;
        }
        if (progress && (g1 % (kBatch * 32) == 0 || g1 == et.size())) console::detail("  [lora] experts %zu / %zu, %.0f s\n", g1, et.size(), now_s() - t0);
    }

    std::vector<BFuzedDenseEntry> new_dt = dt;
    uint64_t dense_bytes = 0;
    for (size_t k = 0; k < order.size(); ++k) {
        const size_t i = order[k];
        BFuzedDenseEntry de = dt[i];
        if (!goes_on()) return false;
        load_progress::read(de.byte_len);
        std::vector<uint8_t> stored(de.byte_len);
        if (!in.read_at(de.file_offset, stored.data(), stored.size())) { err = std::string("read failed at tensor ") + de.name; return false; }
        if (crc32c(stored.data(), stored.size()) != sums.dense[i]) { err = std::string("the source pack is damaged: checksum mismatch in tensor ") + de.name; return false; }
        const std::vector<Piece>* pieces = plan.dense_pieces(de.name);
        std::vector<uint8_t> merged_stored;
        if (pieces) {
            std::vector<uint16_t> raw;
            if (!merge_dense_tensor(de, stored.data(), *pieces, threads, merged_stored, &raw, err)) return false;
            de.byte_len = merged_stored.size();
            if (de.codec_id == kCodecRawBf16) de.raw_byte_len = de.byte_len;
            sha256(raw.data(), raw.size() * 2, de.sha256_raw);
            ++rep.dense_merged;
        }
        const std::vector<uint8_t>& bytes = pieces ? merged_stored : stored;
        const uint64_t cur = out.pos(), aligned = align64(cur);
        if (aligned > cur) out.zeros(static_cast<size_t>(aligned - cur));
        de.file_offset = aligned;
        out.write(bytes.data(), bytes.size());
        written.dense[i] = crc32c(bytes.data(), bytes.size());
        new_dt[i] = de;
        dense_bytes += de.byte_len;
    }
    if (progress) console::detail("  [lora] dense tensors done, %.0f s\n", now_s() - t0);

    BFuzedHeader nh = hdr;
    nh.sums_offset = nh.sums_bytes = 0;                       // the new file gets its own below
    nh.total_comp_expert_bytes = comp_bytes;
    nh.total_dense_bytes = dense_bytes;
    out.pwrite_at(0, &nh, sizeof(nh));
    out.pwrite_at(hdr.expert_table_offset, new_et.data(), new_et.size() * sizeof(new_et[0]));
    out.pwrite_at(hdr.dense_table_offset, new_dt.data(), new_dt.size() * sizeof(new_dt[0]));
    rep.bytes_written = out.pos();
    if (!out.close()) { goes_on(); return false; }

    // Re-read from the disk: every stored byte against what was written, every decoded tensor against its SHA-256.
    F16Sums disk;
    f16verify::Report vrep;
    const int vthreads = static_cast<int>(std::min(16u, std::max(1u, std::thread::hardware_concurrency())));
    static std::atomic<uint64_t> piece{0};                    // of the bar, for each tensor and expert
    piece = rep.bytes_written / std::max<size_t>(1, et.size() + dt.size());
    load_progress::up_to(0.8);
    const auto stopped = [] { load_progress::read(piece.load(std::memory_order_relaxed)); return load_progress::given_up(); };
    if (!f16verify::verify_model(tmp, vthreads, &written, true, disk, vrep, err, +stopped)) {
        if (load_progress::given_up()) return goes_on();
        for (size_t i = 0; i < vrep.bad.size() && i < 10; ++i) console::detail("  BAD %s\n", console::reason(vrep.bad[i]));
        err = "verification of the merged pack failed: " + err;
        return false;
    }
    if (!f16sum_attach(tmp, disk, "", err)) return false;
    const std::string sum_path = f16sum_default_path(dst);    // for engines that look for the checksums beside the file
    DeleteFileA(f16sum_stamp_path(sum_path).c_str());
    DeleteFileA(sum_path.c_str());
    if (!MoveFileExA(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING)) { err = "cannot rename '" + tmp + "' to '" + dst + "'"; return false; }
    unfinished.path.clear();
    if (!disk.save(sum_path, err)) return false;
    rep.seconds = now_s() - t0;
    return true;
}

}  // namespace bfuzed::lora
