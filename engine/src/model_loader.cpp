#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <map>
#include <cctype>
#include "platform/os.hpp"

#include "model_loader.hpp"
#include "cache/direct_file.hpp"
#include "cache/range_reader.hpp"
#include "cache/tensor_walk.hpp"
#include "product.hpp"
#include "config/engine_config.hpp"
#include "weights/dense16.hpp"
#include "weights/hcc_access.hpp"
#include "weights/weight_matrix.hpp"
#include "weights/bq_transcode.hpp"
#include "window/window_ops.hpp"
#include "util/console.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bfuzed {
namespace {
// The model file is read around the OS file cache (cache/range_reader.hpp): no page of it is left in the system's standby list, where it
// would double the RAM the file takes and make NTFS complete the SSD tier's unbuffered reads one at a time. Same bytes as a cached read.
bool read_exact_at(RangeReader& f, uint64_t offset, void* dst, size_t len, std::string& err) { return f.read(offset, dst, len, err); }

// Opens the model file for read_exact_at (an error names the file).
bool open_model_file(RangeReader& f, const std::string& path, std::string& err) {
    std::string why;
    if (f.open(path, why)) return true;
    err = "the model file '" + path + "' cannot be opened: " + why;
    return false;
}

// Direct unbuffered disk read (bypasses the OS Standby page cache to recover from non-ECC host RAM bit flips in cached file pages).
bool read_exact_unbuffered(const std::string& path, uint64_t offset, void* dst, size_t len, std::string& err) {
    if (len == 0) return true;
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "unbuffered CreateFileA failed: GetLastError=" + std::to_string(GetLastError());
        return false;
    }
    constexpr uint64_t kAlign = 4096ull;
    const uint64_t aligned_off = offset & ~(kAlign - 1ull);
    const size_t head = static_cast<size_t>(offset - aligned_off);
    const size_t aligned_len = static_cast<size_t>((static_cast<uint64_t>(head) + len + (kAlign - 1ull)) & ~(kAlign - 1ull));
    void* tmp = VirtualAlloc(nullptr, aligned_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!tmp) {
        CloseHandle(h);
        err = "unbuffered VirtualAlloc failed";
        return false;
    }
    LARGE_INTEGER li;
    li.QuadPart = static_cast<LONGLONG>(aligned_off);
    bool ok = SetFilePointerEx(h, li, nullptr, FILE_BEGIN) != 0;
    size_t total_got = 0;
    while (ok && total_got < head + len) {
        const size_t rem_aligned = aligned_len - total_got;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem_aligned, 16ull * 1024ull * 1024ull));
        DWORD got = 0;
        if (!ReadFile(h, static_cast<uint8_t*>(tmp) + total_got, chunk, &got, nullptr) || got == 0) {
            ok = false;
            err = "unbuffered ReadFile failed: GetLastError=" + std::to_string(GetLastError());
            break;
        }
        total_got += got;
    }
    if (ok && total_got >= head + len) {
        std::memcpy(dst, static_cast<const uint8_t*>(tmp) + head, len);
    } else if (ok) {
        ok = false;
        err = "unbuffered ReadFile short read";
    }
    VirtualFree(tmp, 0, MEM_RELEASE);
    CloseHandle(h);
    return ok;
}

constexpr const char* kEmbedTokensName = "model.language_model.embed_tokens.weight";

bool should_upload_to_vram(const std::string& name, bool load_mtp) {
    if (name.rfind("model.visual.", 0) == 0) return false;
    if (name.rfind("mtp.", 0) == 0) return load_mtp;
    if (name == kEmbedTokensName) return false;
    if (name.find(".ple_embedding.") != std::string::npos) return false;
    return true;
}

// Dense tensors that have a compressed-weight kernel (the Dense16 tile loader of weights/codec_tiles.cuh). Every other codec-2 tensor (hyper-connection
// matrices, MTP head, ...) is decompressed into the raw arena at load time.
bool dense16_kernel_supported(const std::string& name) {
    if (name.rfind("mtp.", 0) == 0) return false;
    static const char* kSuffix[] = {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
                                    "linear_attn.out_proj.weight",    "self_attn.q_proj.weight",
                                    "self_attn.k_proj.weight",        "self_attn.v_proj.weight",
                                    "self_attn.o_proj.weight",        "indexer.index_qk_proj.weight",
                                    "mlp.gate.weight",                "mlp.shared_expert.gate_proj.weight",
                                    "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
                                    "ple.key_proj.weight",            "ple.value_proj.weight"};
    if (name == "lm_head.weight") return true;
    for (const char* s : kSuffix) {
        const size_t n = std::strlen(s);
        if (name.size() >= n && name.compare(name.size() - n, n, s) == 0) return true;
    }
    return false;
}

// Raw-BF16 dense matrices that the production model_d16 file stores compressed run through the raw twins of the d16 kernels
// (same summation order), so raw and compressed models give bit-identical logits. Matrices decompressed from a d16 file
// follow the file's own codec decision; raw files follow a size rule: 4 Mi elements, the threshold of the lossless file.
bool raworder_wanted(const BFuzedDenseEntry& de) {
    if (de.ndim != 2 || !dense16_kernel_supported(de.name)) return false;
    const uint64_t rows = de.shape[0], cols = de.shape[1];
    if (!(cols % 1024 == 0 || cols == 256 || cols == 512) || (cols >= 1024 && cols / 1024 > 8) || (cols < 1024 && (rows * cols) % 1024)) return false;
    if (de.codec_id == kCodecTensorDict3B) return true;
    constexpr uint64_t kMinElems = 4ull * 1024ull * 1024ull;
    return rows * cols >= kMinElems;
}

// Dense roles that have a codec-5 (BFuzedQ) kernel and are big enough to be worth keeping coded in VRAM: the GDN projections qkv / z /
// out_proj, the full-attention q_proj / o_proj and the LM head (each >= 4 Mi elements, the pack threshold of the lossless file). Every other
// codec-5 dense tensor (small projections, hyper-connection matrices, MTP) is decoded once at load to the exact BF16 values the file's
// sha256_raw covers and then takes the paths of the lossless file's raw tensors: their kernels (router, HC, sensitive FP32 ops, fused ops)
// are built for raw / RawOrder / Hcc13 storage, and they are a small share of the bytes per token.
constexpr uint64_t kBfuzedqKeepMinElems = 4ull * 1024ull * 1024ull;

bool bfuzedq_kernel_role(const std::string& name) {
    if (name.rfind("mtp.", 0) == 0) return false;
    if (name == "lm_head.weight") return true;
    static const char* kSuffix[] = {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight",
                                    "self_attn.q_proj.weight", "self_attn.o_proj.weight"};
    for (const char* s : kSuffix) {
        const size_t n = std::strlen(s);
        if (name.size() >= n && name.compare(name.size() - n, n, s) == 0) return true;
    }
    return false;
}

// Codec-5 dense tensors whose blob is the first-generation form (header `form` 0, Huffman pages: the dense matrices of the EXL3 level files): no window kernel reads
// them coded, wm_decompress decodes them at load (weights/bq_legacy.cuh). Filled by load() from the blob headers before any size is computed.
std::unordered_set<std::string>& legacy_q_dense() {
    static std::unordered_set<std::string> s;
    return s;
}

// A first-generation (form 0) codec-5 matrix of a kernel role is not decoded to raw BF16 at load but transcoded on the GPU to the form-4 dense envelope
// (weights/bq_transcode.cu, the same q / rowstep / colscale values, bit for bit): it stays coded in VRAM and the window kernels read it
// coded (about 45% fewer bytes per token for the LM head and the projections).
bool transcode_wanted(const BFuzedDenseEntry& de, bool dense_raw) {
    if (dense_raw || de.ndim != 2 || de.codec_id != kCodecBFuzedQ || !legacy_q_dense().count(de.name)) return false;
    // the GDN out_proj stays a raw twin: on a matrix this small its 8-row tile kernel reads the raw matrix faster than the pages of form 4 are decoded
    static const char kOutProj[] = "linear_attn.out_proj.weight";
    const size_t n = sizeof(kOutProj) - 1;
    if (std::strlen(de.name) >= n && std::strcmp(de.name + std::strlen(de.name) - n, kOutProj) == 0) return false;
    return bfuzedq_kernel_role(de.name) && de.shape[0] * de.shape[1] >= kBfuzedqKeepMinElems;
}

bool keep_dense_compressed(const BFuzedDenseEntry& de, bool dense_raw) {
    if (dense_raw || de.ndim != 2) return false;
    if (de.codec_id == kCodecBFuzedQ && legacy_q_dense().count(de.name)) return false;
    if (de.codec_id == kCodecTensorDict3B) return dense16_kernel_supported(de.name);
    if (de.codec_id == kCodecBFuzedQ) return bfuzedq_kernel_role(de.name) && de.shape[0] * de.shape[1] >= kBfuzedqKeepMinElems;
    return false;
}

// VRAM bytes a dense tensor occupies in the arena (stored blob when kept compressed, raw BF16 otherwise).
size_t dense_arena_bytes(const BFuzedDenseEntry& de, bool dense_raw) {
    if (transcode_wanted(de, dense_raw)) return 0;   // its form-4 blob is its own allocation (size known after the transcode)
    if ((de.codec_id == kCodecTensorDict3B || de.codec_id == kCodecBFuzedQ) && !keep_dense_compressed(de, dense_raw)) {
        return static_cast<size_t>(de.raw_byte_len);
    }
    return static_cast<size_t>(de.byte_len);
}

// What load() does with one dense tensor (the load plan prints it).
enum class DenseAction { Raw, D16Keep, D16Decode, QKeep, QDecode, QTranscode };
DenseAction dense_action(const BFuzedDenseEntry& de, bool dense_raw) {
    const bool keep = keep_dense_compressed(de, dense_raw);
    if (de.codec_id == kCodecTensorDict3B) return keep ? DenseAction::D16Keep : DenseAction::D16Decode;
    if (de.codec_id == kCodecBFuzedQ) return keep ? DenseAction::QKeep : (transcode_wanted(de, dense_raw) ? DenseAction::QTranscode : DenseAction::QDecode);
    return DenseAction::Raw;
}

// The codec-5 dense matrices kept compressed in VRAM: device pointer -> stored bytes (typed_view reads it, like the Dense16 registry).
std::unordered_map<const void*, BFuzedQDense>& bfuzedq_registry() {
    static std::unordered_map<const void*, BFuzedQDense> r;
    return r;
}

// A coded tensor (codec 2 or 5) from RAM as raw BF16 at `dst`, decoded by the engine's own decoders on the GPU.
bool decode_dense(const BFuzedDenseEntry& de, Codec stored, const void* host_blob, uint8_t* dst, BqScratch& scratch, std::string& err) {
    const size_t n = static_cast<size_t>(de.byte_len);
    uint8_t* const blob = scratch.blob(n + 4096);
    if (!blob) { err = "dense decode: the card has no memory for the blob"; return false; }
    cudaError_t ce = cudaMemcpyAsync(blob, host_blob, n, cudaMemcpyHostToDevice, scratch.stream);
    if (ce == cudaSuccess) {
        if (stored == Codec::Dense16)
            launch_dense16_decompress(blob, reinterpret_cast<uint16_t*>(dst), static_cast<int>(de.shape[0]), static_cast<int>(de.shape[1]), scratch.stream);
        else
            wm_decompress(WeightMatrix(blob, static_cast<uint32_t>(de.shape[0]), static_cast<uint32_t>(de.shape[1]), stored, n), reinterpret_cast<uint16_t*>(dst), scratch.stream);
        ce = cudaStreamSynchronize(scratch.stream);
    }
    if (ce != cudaSuccess) { err = std::string("dense decode failed: ") + cudaGetErrorString(ce); return false; }
    return true;
}

// Threads that turn matrices into the form the card uses, each as soon as it has come, while others are still read. Every thread has a stream and working memory of its own.
class Turners {
public:
    using Work = std::function<bool(int entry, BqScratch& scratch, std::string& err)>;
    // `stop`: set when one of them fails, for those who read (TensorWalk::stop).
    Turners(Work work, std::atomic<bool>& stop) : work_(std::move(work)), stop_(stop) {
        cudaGetDevice(&device_);
        try {
            for (int i = 0; i < kThreads; ++i) thread_.emplace_back([this] { turn(); });
        } catch (const std::exception&) {                     // no more threads: end() does what is left
        }
    }
    ~Turners() { end(); }
    void add(int entry) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            queue_.push_back(entry);
        }
        cv_.notify_one();
    }
    // No more come: helps with those that are left, and waits for the last one. False: `why()`.
    bool end() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            last_ = true;
        }
        cv_.notify_all();
        turn();
        for (std::thread& t : thread_) t.join();
        thread_.clear();
        return !failed_;
    }
    const std::string& why() const { return why_; }

private:
    static constexpr int kThreads = 3;

    void turn() {
        cudaSetDevice(device_);
        cudaStream_t stream = nullptr;
        std::string why;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return fail("the card gives no stream");
        {
            BqScratch scratch(stream);
            for (int entry; next(entry);) {
                bool ok = false;
                try {
                    ok = work_(entry, scratch, why);
                } catch (const std::exception& e) {
                    why = e.what();
                }
                if (!ok) fail(why);
            }
        }
        cudaStreamDestroy(stream);
    }
    bool next(int& entry) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return last_ || !queue_.empty(); });
        if (queue_.empty() || stop_) return false;
        entry = queue_.front();
        queue_.pop_front();
        return true;
    }
    void fail(const std::string& why) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!failed_) why_ = why;
        failed_ = true;
        stop_ = true;
    }

    const Work work_;
    std::atomic<bool>& stop_;
    int device_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int> queue_;
    bool last_ = false, failed_ = false;
    std::string why_;
    std::vector<std::thread> thread_;
};

double wall_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Format -> codec dispatch. A dense tensor's pack-file codec id maps to the Codec it is stored as; an id this build cannot read
// is a load error (it used to fall through to a raw upload, i.e. a compressed blob read as BF16). A new codec adds its id to
// kCodecTable (weights/weight_matrix.hpp) and its branch to the upload loop in load().
bool dense_stored_codec(const BFuzedDenseEntry& de, Codec& out, std::string& err) {
    if (dense_codec_from_file_id(de.codec_id, &out)) return true;
    err = std::string("dense tensor '") + de.name + "' uses pack codec id " + std::to_string(de.codec_id) +
          " that this engine cannot decode";
    return false;
}

// The routed-expert codec of the file: the header and every expert table entry must carry a codec id this build decodes, and the same one.
bool resolve_expert_codec(const BFuzedHeader& hd, const std::vector<BFuzedExpertEntry>& table, ExpertCodec& out, std::string& err) {
    if (!expert_codec_from_file_id(hd.codec_id, &out)) {
        err = "expert codec id " + std::to_string(hd.codec_id) + " (header) is not supported by this engine";
        return false;
    }
    for (size_t i = 0; i < table.size(); ++i) {
        ExpertCodec c;
        if (!expert_codec_from_file_id(table[i].codec_id, &c) || c != out) {
            err = "expert table entry " + std::to_string(i) + " has codec id " + std::to_string(table[i].codec_id) +
                  ", the header says " + expert_codec_name(out);
            return false;
        }
    }
    return true;
}

// Typed view of the matrix currently at `p`: the codec is whatever the loader (or the HCC build) registered for it.
WeightMatrix typed_view(const uint16_t* p, uint32_t rows, uint32_t cols) {
    const void* hcc_blob = nullptr;
    int hcc_base = 0;
    if (hc_comp_lookup(p, &hcc_blob, &hcc_base)) {
        return WeightMatrix(hcc_blob, rows, cols, Codec::Hcc13, static_cast<uint64_t>(rows) * (cols / kHccElemsPerGroup) * kHccBytesPerGroup,
                            reinterpret_cast<const void*>(static_cast<uintptr_t>(hcc_base)));
    }
    if (const Dense16Info* di = dense16_find(p)) return WeightMatrix(p, rows, cols, Codec::Dense16, di->comp_bytes);
    if (const auto it = bfuzedq_registry().find(p); it != bfuzedq_registry().end()) return WeightMatrix(p, rows, cols, Codec::BFuzedQ, it->second.bytes);
    const uint64_t raw_bytes = static_cast<uint64_t>(rows) * cols * 2ull;
    if (dense16_find_raworder(p)) return WeightMatrix(p, rows, cols, Codec::RawOrderBf16, raw_bytes);
    return WeightMatrix(p, rows, cols, Codec::RawBf16, raw_bytes);
}

}  // namespace

const BFuzedQDense* bfuzedq_dense_find(const void* p) {
    const auto it = bfuzedq_registry().find(p);
    return it == bfuzedq_registry().end() ? nullptr : &it->second;
}

size_t bfuzedq_dense_max_raw_bytes(size_t limit) {
    size_t m = 0;
    for (const auto& kv : bfuzedq_registry()) {
        const size_t b = static_cast<size_t>(kv.second.rows) * kv.second.cols * 2ull;
        if (b <= limit && b > m) m = b;
    }
    return m;
}

LoadedModel::~LoadedModel() { release(); }

void LoadedModel::refresh_weights() {
    for (WeightBinding& b : weight_bindings) *b.twin = typed_view(*b.raw, b.rows, b.cols);
}

void LoadedModel::free_hc_raw() {
    if (!hc_raw_arena) return;
    // The only place where raw HC matrices die. Re-derive the twins (HCC copies become Hcc13, private raw copies the
    // engine made stay raw); a twin that would still be a view into the arena has no data left and becomes invalid.
    refresh_weights();
    const uint8_t* lo = static_cast<const uint8_t*>(hc_raw_arena);
    const uint8_t* hi = lo + hc_raw_bytes;
    for (WeightBinding& b : weight_bindings) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(b.twin->raw_bf16());
        if (p && p >= lo && p < hi) *b.twin = WeightMatrix();
    }
    cudaFree(hc_raw_arena);
    hc_raw_arena = nullptr;
    hc_raw_bytes = 0;
}

bool LoadedModel::check_expert_blob(int gid, const void* slot, std::string& err) const {
    if (!verify_integrity) return true;
    if (gid < 0 || static_cast<size_t>(gid) >= sums.experts.size() || static_cast<size_t>(gid) >= expert_table.size()) {
        err = "integrity: no checksum for expert " + std::to_string(gid);
        return false;
    }
    if (crc32c(slot, expert_table[gid].total_bytes) == sums.experts[gid]) return true;
    console::detail("  [integrity] expert %d of layer %d does not match its checksum\n", gid % kNumExperts, gid / kNumExperts);
    err = "the model file is damaged";
    return false;
}

bool LoadedModel::check_or_heal_expert_blob(int gid, void* slot, std::string& err) const {
    if (check_expert_blob(gid, slot, err)) return true;
    if (model_path.empty() || gid < 0 || static_cast<size_t>(gid) >= expert_table.size()) return false;
    std::string io_err;
    if (read_exact_unbuffered(model_path, expert_table[gid].file_offset, slot, expert_table[gid].total_bytes, io_err) &&
        crc32c(slot, expert_table[gid].total_bytes) == sums.experts[gid]) {
        err.clear();
        console::detail("  [integrity] read again: layer %d, expert %d\n", gid / kNumExperts, gid % kNumExperts);
        console::warn("A read error in the model file was corrected; if it repeats, test the RAM\n");
        return true;
    }
    return false;
}

void LoadedModel::release() {
    free_hc_raw();
    for (void* b : transcoded_dense_blobs) bq_transcode_free(b);
    transcoded_dense_blobs.clear();
    transcoded_dense_bytes = 0;
    if (dense_vram_arena) {
        dense16_clear();
        bfuzedq_registry().clear();
        cudaFree(dense_vram_arena);
        dense_vram_arena = nullptr;
        dense_vram_bytes = 0;
    }
    wm = ModelWM();   // no twin may outlive the arena
    weight_bindings.clear();
    sums = F16Sums();
    mtp = {};
    embed_tokens_host.clear();
    expert_table.clear();
}

bool LoadedModel::load(const std::string& path, std::string& err, bool load_mtp) {
    release();
    err.clear();   // the binding step below treats a non-empty `err` as its own failure
    model_path = path;
    has_dense_codec = false;
    dense_comp_tensors = 0;
    dense_comp_saved_bytes = 0;
    verify_seconds = 0.0;
    experts_verified_by_stamp = false;

    uint64_t file_bytes = 0, file_mtime = 0;
    f16_file_identity(path, file_bytes, file_mtime);   // taken before reading: a later change invalidates the stamp

    RangeReader h;   // the walk through the tables and the dense tensors reads ahead, as a sequential cached handle would
    if (!open_model_file(h, path, err)) return false;

    if (!read_exact_at(h, 0, &header, sizeof(header), err)) {
        h.close();
        return false;
    }
    ExpertCodec header_codec;
    if (std::memcmp(header.magic, "FUSED16\0", 8) != 0 || header.version != kFormatVersion ||
        !expert_codec_from_file_id(header.codec_id, &header_codec) || header.n_expert_layers < kNumLayers ||
        header.n_experts_per_layer != kNumExperts) {
        h.close();
        err = "'" + path + "' is not a BFuzed model file, or it was made for another version of this program.";
        return false;
    }

    has_dense_codec = (header.reserved & 1u) != 0;
    const size_t total_exp_slots = static_cast<size_t>(header.n_expert_layers) * header.n_experts_per_layer;
    expert_table.resize(total_exp_slots);
    if (!read_exact_at(h, header.expert_table_offset, expert_table.data(),
                       total_exp_slots * sizeof(BFuzedExpertEntry), err)) {
        h.close();
        return false;
    }

    ExpertCodec file_expert_codec = ExpertCodec::Dict3B;
    if (!resolve_expert_codec(header, expert_table, file_expert_codec, err)) {
        h.close();
        err += " in '" + path + "'";
        return false;
    }
    // the two role headers of every expert: small reads at scattered places of the file, read together, while the dense tensors come
    std::vector<uint32_t> role_hdr;
    std::string role_err;
    std::future<bool> role_there;
    if (file_expert_codec == ExpertCodec::BFuzedQ) {
        role_hdr.assign(expert_table.size() * 4, 0);
        role_there = std::async(std::launch::async, [&] {
            try {
                std::vector<RangeReader::Piece> pieces;
                pieces.reserve(expert_table.size() * 2);
                for (size_t i = 0; i < expert_table.size(); ++i)
                    for (int role = 0; role < 2; ++role)
                        pieces.push_back(RangeReader::Piece{expert_table[i].file_offset + (role == 0 ? expert_table[i].gu_offset : expert_table[i].dn_offset),
                                                            &role_hdr[i * 4 + static_cast<size_t>(role) * 2], 2 * sizeof(uint32_t)});
                RangeReader r;
                return open_model_file(r, path, role_err) && r.read_many(pieces.data(), pieces.size(), role_err);
            } catch (const std::exception& e) {
                role_err = e.what();
                return false;
            }
        });
    }
    const auto expert_roles = [&]() -> bool {
        if (!role_there.valid()) return true;
        if (!role_there.get()) {
            err = role_err + " (the blob headers of the experts)";
            return false;
        }
        // A codec-5 file holds, per expert role, a coded-page blob (mode 1), a lossless blob (mode 2) or an EXL3 blob (mode 3); the role's blob header says
        // which (u32 at byte 4, magic at byte 0). The window kernels are chosen per FILE from the modes present, so a file without EXL3 roles keeps the
        // codec-5 kernels alone and a pure EXL3 file launches no codec-5 kernel at all.
        uint64_t n_roles = 0, n_exl3 = 0;
        layer_role_mask.assign(header.n_expert_layers, 0);
        for (const BFuzedExpertEntry& e : expert_table) {
            for (int role = 0; role < 2; ++role) {
                const uint32_t* hdr = &role_hdr[static_cast<size_t>(&e - expert_table.data()) * 4 + static_cast<size_t>(role) * 2];
                ++n_roles;
                const bool is_exl3 = hdr[0] == 0x334C5845u && hdr[1] == 3u;
                if (e.layer_id < layer_role_mask.size())
                    layer_role_mask[e.layer_id] |= static_cast<uint8_t>(role == 0 ? (is_exl3 ? kExpertRoleGuExl3 : kExpertRoleGuCoded)
                                                                                  : (is_exl3 ? kExpertRoleDnExl3 : kExpertRoleDnCoded));
                if (is_exl3) ++n_exl3;
                else if (hdr[0] != 0x4D384642u || (hdr[1] != 1u && hdr[1] != 2u)) {   // "BF8M" + mode 1 / 2
                    err = "expert " + std::to_string(e.layer_id) + "/" + std::to_string(e.expert_id) + (role == 0 ? " gate_up" : " down") +
                          " has an unknown blob header (magic " + std::to_string(hdr[0]) + ", mode " + std::to_string(hdr[1]) + ") in '" + path + "'";
                    return false;
                }
            }
        }
        if (n_exl3 > 0) file_expert_codec = (n_exl3 == n_roles) ? ExpertCodec::BFuzedExl3 : ExpertCodec::BFuzedExl3Mix;
        return true;
    };

    std::vector<BFuzedDenseEntry> dense_table(header.n_dense_tensors);
    if (!read_exact_at(h, header.dense_table_offset, dense_table.data(),
                       dense_table.size() * sizeof(BFuzedDenseEntry), err)) {
        h.close();
        return false;
    }

    legacy_q_dense().clear();
    {   // blob generation of every codec-5 dense matrix (header word 12 = form, word 1 = mode); the headers are read together
        std::vector<uint32_t> hd(dense_table.size() * 16, 0);
        std::vector<RangeReader::Piece> pieces;
        for (size_t i = 0; i < dense_table.size(); ++i)
            if (dense_table[i].codec_id == kCodecBFuzedQ) pieces.push_back(RangeReader::Piece{dense_table[i].file_offset, &hd[i * 16], 16 * sizeof(uint32_t)});
        if (!h.read_many(pieces.data(), pieces.size(), err)) {
            h.close();
            err += " (the blob headers of the codec-5 dense tensors)";
            return false;
        }
        for (size_t i = 0; i < dense_table.size(); ++i)
            if (dense_table[i].codec_id == kCodecBFuzedQ && hd[i * 16 + 1] == 1u && hd[i * 16 + 12] == 0u) legacy_q_dense().insert(std::string(dense_table[i].name));
    }

    const std::string sidecar = sum_path.empty() ? f16sum_path(path) : sum_path;
    if (verify_integrity) {
        const double t0 = wall_seconds();
        if (!sums.load(sidecar, err) || !sums.matches(header, expert_table, dense_table, file_bytes, err)) {
            h.close();
            return false;
        }
        verify_seconds += wall_seconds() - t0;
    }
    std::vector<char> dense_checked(dense_table.size(), 0);
    // `buf` holds the stored bytes of `de` exactly as they will be used. On a buffered mismatch, retry unbuffered directly
    // from NVMe so a transient non-ECC RAM bit flip inside the OS Standby page cache heals automatically.
    auto check_dense = [&](const BFuzedDenseEntry& de, void* buf) -> bool {
        if (!verify_integrity) return true;
        const size_t i = static_cast<size_t>(&de - dense_table.data());
        const double t0 = wall_seconds();
        bool ok = crc32c(buf, static_cast<size_t>(de.byte_len)) == sums.dense[i];
        if (!ok) {
            std::string io_err;
            if (read_exact_unbuffered(path, de.file_offset, buf, static_cast<size_t>(de.byte_len), io_err) &&
                crc32c(buf, static_cast<size_t>(de.byte_len)) == sums.dense[i]) {
                ok = true;
                console::detail("  [integrity] read again: '%s'\n", console::ours(de.name));
                console::warn("A read error in the model file was corrected; if it repeats, test the RAM\n");
            }
        }
        verify_seconds += wall_seconds() - t0;
        dense_checked[i] = 1;
        if (!ok) err = "the model file '" + path + "' is damaged: '" + std::string(de.name) + "' does not match its checksum. Download the file again.";
        return ok;
    };

    // LoRA: the targeted dense tensors are merged now (read, verified, merged, encoded again in their own codec), so the layout below
    // sees their final stored sizes. A raw or Dense16 tensor keeps its codec; only a Dense16 blob changes size.
    std::unordered_map<std::string, std::vector<uint8_t>> lora_merged;
    lora_tensors = 0;
    lora_seconds = 0.0;
    if (lora_plan && !lora_plan->dense().empty()) {
        const double t_lora = wall_seconds();
        size_t not_loaded = 0;
        std::vector<uint8_t> stored;
        for (const auto& de : dense_table) {
            const std::vector<lora::Piece>* pieces = lora_plan->dense_pieces(de.name);
            if (!pieces) continue;
            if (!should_upload_to_vram(de.name, load_mtp) && std::string(de.name) != kEmbedTokensName) { ++not_loaded; continue; }
            stored.resize(static_cast<size_t>(de.byte_len));
            if (!read_exact_at(h, de.file_offset, stored.data(), stored.size(), err) || !check_dense(de, stored.data())) {
                h.close();
                return false;
            }
            std::vector<uint8_t> merged;
            if (!lora::merge_dense_tensor(de, stored.data(), *pieces, 0, merged, nullptr, err)) {
                h.close();
                return false;
            }
            lora_merged.emplace(de.name, std::move(merged));
        }
        lora_tensors = lora_merged.size();
        lora_seconds = wall_seconds() - t_lora;
        console::detail("  [lora] merged %llu dense tensors into the weights in %.2f s%s\n", static_cast<unsigned long long>(lora_tensors), lora_seconds,
                     console::ours(not_loaded ? (" (" + std::to_string(not_loaded) + " adapted tensors of blocks that are not loaded were skipped)").c_str() : ""));
    }
    // The entry as it is stored once merged: only the stored size of a changed tensor differs.
    auto effective = [&](const BFuzedDenseEntry& de) {
        BFuzedDenseEntry e = de;
        const auto it = lora_merged.find(std::string(de.name));
        if (it != lora_merged.end()) e.byte_len = it->second.size();
        return e;
    };

    // 1. Compute VRAM arena size for text dense weights
    size_t vram_cursor = 0;
    std::unordered_map<std::string, size_t> vram_offsets;
    vram_offsets.reserve(dense_table.size());

    // The MTP layer's HC matrices ("mtp.*", read raw by the MTP graph) stay in the dense arena; only the main model's are split off and compressed.
    const bool split_hc = hc_split;
    auto is_hc_raw = [&](const std::string& n) {
        return split_hc && n.rfind("mtp.", 0) != 0 && (n.find("input_mix_weight_down.weight") != std::string::npos || n.find("input_mix_weight_up.weight") != std::string::npos ||
                            n.find("block_inject_weight.weight") != std::string::npos);
    };
    size_t hc_cursor = 0;
    const BFuzedDenseEntry* embed_ent = nullptr;
    const BFuzedDenseEntry* ple_mult_ent = nullptr;
    const BFuzedDenseEntry* ple_off_ent = nullptr;
    const BFuzedDenseEntry* ple_voc_ent = nullptr;

    for (const auto& de : dense_table) {
        std::string name(de.name);
        if (name == kEmbedTokensName) {
            embed_ent = &de;
        } else if (name == "model.language_model.layers.1.ple.ple_embedding.layer_multipliers") {
            ple_mult_ent = &de;
        } else if (name == "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets") {
            ple_off_ent = &de;
        } else if (name == "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes") {
            ple_voc_ent = &de;
        } else if (should_upload_to_vram(name, load_mtp) && is_hc_raw(name)) {
            hc_cursor = static_cast<size_t>(align64(hc_cursor));
            vram_offsets.emplace(name, hc_cursor);
            hc_cursor += dense_arena_bytes(effective(de), dense_raw);
        } else if (should_upload_to_vram(name, load_mtp)) {
            vram_cursor = static_cast<size_t>(align64(vram_cursor));
            vram_offsets.emplace(name, vram_cursor);
            vram_cursor += dense_arena_bytes(effective(de), dense_raw);
        }
    }
    if (!embed_ent || !ple_mult_ent || !ple_off_ent || !ple_voc_ent) {
        h.close();
        err = "'" + path + "' is not a complete model file (its word table or its PLE tables are missing). Download it again.";
        return false;
    }

    // Allocate single contiguous VRAM arena for dense text weights and stream-upload via staging buffer
    dense_vram_bytes = static_cast<size_t>(align64(vram_cursor));
    // +4 KiB slack: compressed-page kernels read a few bytes past the last page's exception list.
    cudaError_t ce = cudaMalloc(&dense_vram_arena, dense_vram_bytes + 4096);
    if (ce != cudaSuccess) {
        h.close();
        err = std::string("cudaMalloc dense VRAM arena failed: ") + cudaGetErrorString(ce);
        return false;
    }

    if (hc_cursor > 0) {
        hc_raw_bytes = static_cast<size_t>(align64(hc_cursor));
        ce = cudaMalloc(&hc_raw_arena, hc_raw_bytes + 4096);
        if (ce != cudaSuccess) {
            h.close();
            err = std::string("cudaMalloc HC raw arena failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    auto base_of = [&](const std::string& n) { return static_cast<uint8_t*>(is_hc_raw(n) ? hc_raw_arena : dense_vram_arena); };

    // The bytes of the file come in one walk of several threads (cache/tensor_walk.hpp): what the card uses as it is stored goes to its place there, the word table and the PLE's constants to RAM, and what is
    // decoded or transcoded waits in RAM for the loop below.
    int64_t mult[3]{}, offs[16]{}, vocs[16]{};
    if (ple_mult_ent->byte_len != sizeof(mult) || ple_off_ent->byte_len != sizeof(offs) || ple_voc_ent->byte_len != sizeof(vocs)) {
        h.close();
        err = "Unexpected PLE metadata size";
        return false;
    }
    embed_tokens_host.resize(static_cast<size_t>(embed_ent->byte_len / 2));
    std::vector<size_t> waits_at(dense_table.size(), ~size_t{0});
    size_t waits_bytes = 0;
    std::vector<TensorPlace> place;
    const auto comes = [&](const BFuzedDenseEntry& de, uint8_t* card, void* ram) {
        const int i = static_cast<int>(&de - dense_table.data());
        place.push_back({i, de.file_offset, de.byte_len, card, static_cast<uint8_t*>(ram)});
        dense_checked[static_cast<size_t>(i)] = verify_integrity;
    };
    comes(*ple_mult_ent, nullptr, mult);
    comes(*ple_off_ent, nullptr, offs);
    comes(*ple_voc_ent, nullptr, vocs);
    if (const auto emb_merged = lora_merged.find(kEmbedTokensName); emb_merged != lora_merged.end()) {   // LoRA: merged above (read and verified there)
        std::memcpy(embed_tokens_host.data(), emb_merged->second.data(), embed_tokens_host.size() * 2);
        lora_merged.erase(emb_merged);
    } else {
        comes(*embed_ent, nullptr, embed_tokens_host.data());
    }
    for (const auto& de : dense_table) {
        const std::string name(de.name);
        const auto it = vram_offsets.find(name);
        if (it == vram_offsets.end() || lora_merged.count(name)) continue;
        const DenseAction a = dense_action(de, dense_raw);
        if (a == DenseAction::Raw || a == DenseAction::D16Keep || a == DenseAction::QKeep) { comes(de, base_of(name) + it->second, nullptr); continue; }
        waits_at[static_cast<size_t>(&de - dense_table.data())] = waits_bytes;
        waits_bytes += static_cast<size_t>(align64(de.byte_len));
    }
    RawVector<uint8_t> waits(waits_bytes);
    for (size_t i = 0; i < dense_table.size(); ++i)
        if (waits_at[i] != ~size_t{0}) comes(dense_table[i], nullptr, waits.data() + waits_at[i]);
    struct Turned { void* f4 = nullptr; size_t bytes = 0; };
    std::vector<Turned> turned(dense_table.size());           // [entry] of those that are transcoded
    {
        const double t0 = wall_seconds();
        std::atomic<bool> stop{false};
        const auto turn = [&](int i, BqScratch& scratch, std::string& why) {
            const BFuzedDenseEntry& de = dense_table[static_cast<size_t>(i)];
            const uint8_t* const blob = waits.data() + waits_at[static_cast<size_t>(i)];
            if (!transcode_wanted(de, dense_raw)) {
                const std::string at(de.name);
                return decode_dense(de, de.codec_id == kCodecTensorDict3B ? Codec::Dense16 : Codec::BFuzedQ, blob, base_of(at) + vram_offsets.at(at), scratch, why);
            }
            Turned& t = turned[static_cast<size_t>(i)];
            if (bq_transcode_f0_to_f4_alloc(blob, static_cast<size_t>(de.byte_len), &t.f4, &t.bytes, scratch, why)) return true;
            why = "transcoding dense tensor '" + std::string(de.name) + "' to form 4 failed: " + why;
            return false;
        };
        Turners turners(turn, stop);
        const auto name = [&](int i) { return "'" + std::string(dense_table[static_cast<size_t>(i)].name) + "'"; };
        const bool read = TensorWalk{path, verify_integrity ? sums.dense.data() : nullptr, name, cached_reads_for(path), kWalkThreads, &stop}.run(
            place, err, -1, [&](int i) { if (waits_at[static_cast<size_t>(i)] != ~size_t{0}) turners.add(i); });
        const bool all = turners.end();
        for (const Turned& t : turned)
            if (t.f4) transcoded_dense_blobs.push_back(t.f4);
        if (!all) err = turners.why();
        if (!read || !all) {
            h.close();
            return false;
        }
        verify_seconds += wall_seconds() - t0;
    }
    if (!expert_roles()) {
        h.close();
        return false;
    }
    wm.expert_codec = file_expert_codec;
    wm.mtp.expert_codec = file_expert_codec;
    for (int i = 0; i < 3; ++i) ple_consts.mult[i] = static_cast<uint64_t>(mult[i]);
    for (int i = 0; i < 16; ++i) {
        ple_consts.offset[i] = static_cast<uint64_t>(offs[i]);
        ple_consts.vocab[i] = static_cast<uint64_t>(vocs[i]);
    }

    std::unordered_map<std::string, void*> transcoded_ptr;   // name -> form-4 blob of a transcoded matrix (its arena slot is empty)
    for (const auto& de : dense_table) {
        std::string name(de.name);
        auto it = vram_offsets.find(name);
        if (it == vram_offsets.end()) continue;
        const BFuzedDenseEntry de_stored = effective(de);
        const auto merged_it = lora_merged.find(name);
        const bool was_merged = merged_it != lora_merged.end();
        const uint8_t* const stored_blob = was_merged ? merged_it->second.data() : nullptr;             // null: it lies in its place already, in the form it has there
        Codec stored = Codec::RawBf16;
        if (!dense_stored_codec(de, stored, err)) {
            h.close();
            return false;
        }
        if (stored == Codec::BFuzedQ && transcode_wanted(de_stored, dense_raw)) {
            if (was_merged) {
                h.close();
                err = "--lora: the adapter changes '" + name + "', which this level of the model keeps compressed. Use it with BFuzed16.";
                return false;
            }
            void* const f4 = turned[static_cast<size_t>(&de - dense_table.data())].f4;
            const size_t f4_bytes = turned[static_cast<size_t>(&de - dense_table.data())].bytes;
            transcoded_ptr[name] = f4;
            transcoded_dense_bytes += f4_bytes;
            bfuzedq_registry()[f4] = BFuzedQDense{static_cast<uint32_t>(de.shape[0]), static_cast<uint32_t>(de.shape[1]), f4_bytes, true};
            ++dense_comp_tensors;
            dense_comp_saved_bytes += de_stored.raw_byte_len > f4_bytes ? de_stored.raw_byte_len - f4_bytes : 0;
            continue;
        }
        const bool coded = stored == Codec::BFuzedQ || stored == Codec::Dense16, keep = coded && keep_dense_compressed(de, dense_raw);
        uint8_t* const at = base_of(name) + it->second;
        if (stored_blob && coded && !keep) {
            BqScratch scratch(nullptr);
            if (!decode_dense(de_stored, stored, stored_blob, at, scratch, err)) {
                h.close();
                return false;
            }
        } else if (stored_blob && (ce = cudaMemcpy(at, stored_blob, static_cast<size_t>(de_stored.byte_len), cudaMemcpyHostToDevice)) != cudaSuccess) {
            h.close();
            err = std::string("cudaMemcpy dense tensor '") + name + "' failed: " + cudaGetErrorString(ce);
            return false;
        }
        if (stored == Codec::BFuzedQ) {
            if (keep) {
                bfuzedq_registry()[at] = BFuzedQDense{static_cast<uint32_t>(de.shape[0]), static_cast<uint32_t>(de.shape[1]), de_stored.byte_len};
                ++dense_comp_tensors;
                dense_comp_saved_bytes += de_stored.raw_byte_len - de_stored.byte_len;
            } else if (raworder_wanted(de)) {
                dense16_register_raworder(base_of(name) + it->second, static_cast<uint32_t>(de.shape[0]), static_cast<uint32_t>(de.shape[1]));
            }
            continue;
        }
        if (stored == Codec::Dense16) {
            if (keep) {
                dense16_register(at, static_cast<uint32_t>(de.shape[0]), static_cast<uint32_t>(de.shape[1]), de_stored.byte_len);
                ++dense_comp_tensors;
                dense_comp_saved_bytes += de_stored.raw_byte_len - de_stored.byte_len;
            } else if (raworder_wanted(de)) {
                dense16_register_raworder(base_of(name) + it->second, static_cast<uint32_t>(de.shape[0]), static_cast<uint32_t>(de.shape[1]));
            }
            continue;
        }
        if (raworder_wanted(de)) {
            dense16_register_raworder(base_of(name) + it->second, static_cast<uint32_t>(de.shape[0]), static_cast<uint32_t>(de.shape[1]));
        }
    }
    lora_merged.clear();
    RawVector<uint8_t>().swap(waits);

    // Everything load() does not read itself (routed experts read later by the expert cache, vision tensors): verified
    // once per file version. The experts load() pins are checked from the pinned buffers further down.
    auto verify_rest_of_file = [&](const std::vector<char>* experts_done) -> bool {
        const double t0 = wall_seconds();
        const std::string stamp = f16sum_stamp_path(sidecar);
        if (f16_stamp_valid(stamp, file_bytes, file_mtime, sums)) {
            experts_verified_by_stamp = true;
        } else {
            std::vector<F16Range> ranges;
            for (size_t i = 0; i < dense_table.size(); ++i) {
                if (!dense_checked[i]) ranges.push_back({dense_table[i].file_offset, dense_table[i].byte_len, sums.dense[i], static_cast<uint32_t>(i), false});
            }
            for (size_t g = 0; g < expert_table.size(); ++g) {
                if (experts_done && (*experts_done)[g]) continue;
                ranges.push_back({expert_table[g].file_offset, expert_table[g].total_bytes, sums.experts[g], static_cast<uint32_t>(g), true});
            }
            uint64_t total = 0;
            for (const F16Range& r : ranges) total += r.bytes;
            console::detail("  [integrity] '%s' against its checksums\n", path.c_str());
            console::say("verifying %.1f GB (first start with this file)\n", total / 1e9);
            if (!f16_verify_ranges(path, ranges, dense_table, 8, err)) return false;
            if (!f16_stamp_write(stamp, file_bytes, file_mtime, sums)) {
                console::detail("  [integrity] cannot write '%s': the file will be verified again next load\n", stamp.c_str());
            }
        }
        verify_seconds += wall_seconds() - t0;
        return true;
    };
    if (verify_integrity && !sums.inside && !verify_rest_of_file(nullptr)) {
        h.close();
        return false;
    }

    // Sets the raw pointer and its typed twin together, from the same dense entry.
    std::unordered_map<std::string, const BFuzedDenseEntry*> by_name;
    by_name.reserve(dense_table.size());
    for (const auto& de : dense_table) by_name.emplace(std::string(de.name), &de);
    auto bind = [&](const std::string& name, const uint16_t*& field, WeightMatrix& twin) {
        auto it = vram_offsets.find(name);
        if (it == vram_offsets.end()) {
            err = "'" + path + "' is not a complete model file ('" + name + "' is missing). Download it again.";
            field = nullptr;
            return;
        }
        const BFuzedDenseEntry& de = *by_name.at(name);
        uint64_t rows = 1, cols = de.shape[0];                       // 1-D: one row
        if (de.ndim >= 2) {
            rows = de.shape[0];
            cols = 1;
            for (uint32_t d = 1; d < de.ndim && d < 6; ++d) cols *= de.shape[d];
        }
        const auto tp = transcoded_ptr.find(name);
        field = tp != transcoded_ptr.end() ? static_cast<const uint16_t*>(tp->second) : reinterpret_cast<const uint16_t*>(base_of(name) + it->second);
        twin = typed_view(field, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols));
        weight_bindings.push_back(WeightBinding{name, &field, &twin, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)});
    };

    bind("lm_head.weight", lm_head, wm.lm_head);
    bind("model.language_model.hyper_connection_mixer.hc_norm.weight", final_hc.hc_norm, wm.final_hc.norm);
    bind("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", final_hc.down, wm.final_hc.down);
    bind("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", final_hc.up, wm.final_hc.up);
    final_hc.inject = nullptr;

    bind("model.language_model.layers.1.ple.key_proj.weight", ple_weights.key_proj, wm.ple.key_proj);
    bind("model.language_model.layers.1.ple.value_proj.weight", ple_weights.value_proj, wm.ple.value_proj);
    bind("model.language_model.layers.1.ple.conv1d.weight", ple_weights.conv1d, wm.ple.conv1d);
    bind("model.language_model.layers.1.ple.norm_conv.weight", ple_weights.norm_conv, wm.ple.norm_conv);
    bind("model.language_model.layers.1.ple.norm_key.weight", ple_weights.norm_key, wm.ple.norm_key);
    bind("model.language_model.layers.1.ple.norm_query.weight", ple_weights.norm_query, wm.ple.norm_query);
    if (!err.empty()) { h.close(); return false; }

    int gdn_i = 0, qsa_i = 0;
    for (int L = 0; L < kNumLayers; ++L) {
        std::string pfx = "model.language_model.layers." + std::to_string(L) + ".";
        auto& lw = layers[L];
        lw.is_full_attn = ((L % 4) == 3);
        if (lw.is_full_attn) lw.full_attn_idx = qsa_i++;
        else lw.gdn_idx = gdn_i++;
        auto& tw = wm.layers[L];
        tw.is_full_attn = lw.is_full_attn;
        tw.full_attn_idx = lw.full_attn_idx;
        tw.gdn_idx = lw.gdn_idx;

        bind(pfx + "attn_hyper_connection.hc_norm.weight", lw.attn_hc.hc_norm, tw.attn_hc.norm);
        bind(pfx + "attn_hyper_connection.input_mix_weight_down.weight", lw.attn_hc.down, tw.attn_hc.down);
        bind(pfx + "attn_hyper_connection.input_mix_weight_up.weight", lw.attn_hc.up, tw.attn_hc.up);
        bind(pfx + "attn_hyper_connection.block_inject_weight.weight", lw.attn_hc.inject, tw.attn_hc.inject);

        bind(pfx + "mlp_hyper_connection.hc_norm.weight", lw.mlp_hc.hc_norm, tw.mlp_hc.norm);
        bind(pfx + "mlp_hyper_connection.input_mix_weight_down.weight", lw.mlp_hc.down, tw.mlp_hc.down);
        bind(pfx + "mlp_hyper_connection.input_mix_weight_up.weight", lw.mlp_hc.up, tw.mlp_hc.up);
        bind(pfx + "mlp_hyper_connection.block_inject_weight.weight", lw.mlp_hc.inject, tw.mlp_hc.inject);

        if (lw.is_full_attn) {
            bind(pfx + "self_attn.q_proj.weight", lw.qsa.q_proj, tw.qsa.q_proj);
            bind(pfx + "self_attn.k_proj.weight", lw.qsa.k_proj, tw.qsa.k_proj);
            bind(pfx + "self_attn.v_proj.weight", lw.qsa.v_proj, tw.qsa.v_proj);
            bind(pfx + "self_attn.o_proj.weight", lw.qsa.o_proj, tw.qsa.o_proj);
            bind(pfx + "self_attn.q_norm.weight", lw.qsa.q_norm, tw.qsa.q_norm);
            bind(pfx + "self_attn.k_norm.weight", lw.qsa.k_norm, tw.qsa.k_norm);
            bind(pfx + "self_attn.indexer.index_qk_proj.weight", lw.qsa.idx_qk_proj, tw.qsa.idx_qk_proj);
            bind(pfx + "self_attn.indexer.q_layernorm.weight", lw.qsa.idx_q_norm, tw.qsa.idx_q_norm);
            bind(pfx + "self_attn.indexer.k_layernorm.weight", lw.qsa.idx_k_norm, tw.qsa.idx_k_norm);
        } else {
            bind(pfx + "linear_attn.in_proj_qkv.weight", lw.gdn.in_proj_qkv, tw.gdn.in_proj_qkv);
            bind(pfx + "linear_attn.in_proj_z.weight", lw.gdn.in_proj_z, tw.gdn.in_proj_z);
            bind(pfx + "linear_attn.in_proj_a.weight", lw.gdn.in_proj_a, tw.gdn.in_proj_a);
            bind(pfx + "linear_attn.in_proj_b.weight", lw.gdn.in_proj_b, tw.gdn.in_proj_b);
            bind(pfx + "linear_attn.conv1d.weight", lw.gdn.conv1d, tw.gdn.conv1d);
            bind(pfx + "linear_attn.A_log", lw.gdn.A_log, tw.gdn.A_log);
            bind(pfx + "linear_attn.dt_bias", lw.gdn.dt_bias, tw.gdn.dt_bias);
            bind(pfx + "linear_attn.norm.weight", lw.gdn.norm, tw.gdn.norm);
            bind(pfx + "linear_attn.out_proj.weight", lw.gdn.out_proj, tw.gdn.out_proj);
        }

        bind(pfx + "mlp.gate.weight", lw.router_gate, tw.router_gate);
        bind(pfx + "mlp.shared_expert.gate_proj.weight", lw.sh_gate, tw.sh_gate);
        bind(pfx + "mlp.shared_expert.up_proj.weight", lw.sh_up, tw.sh_up);
        bind(pfx + "mlp.shared_expert.down_proj.weight", lw.sh_down, tw.sh_down);
        bind(pfx + "mlp.shared_expert_gate.weight", lw.sh_router, tw.sh_router);
        if (!err.empty()) { h.close(); return false; }
    }

    if (load_mtp) {
        mtp.loaded = true;
        bind("mtp.pre_fc_norm_embedding.weight", mtp.pre_fc_norm_emb, wm.mtp.pre_fc_norm_emb);
        bind("mtp.pre_fc_norm_hidden.weight", mtp.pre_fc_norm_hid, wm.mtp.pre_fc_norm_hid);
        bind("mtp.fc_embedding.weight", mtp.fc_embedding, wm.mtp.fc_embedding);
        bind("mtp.fc_hidden.weight", mtp.fc_hidden, wm.mtp.fc_hidden);
        bind("mtp.hyper_connection_mixer.hc_norm.weight", mtp.final_hc.hc_norm, wm.mtp.final_hc.norm);
        bind("mtp.hyper_connection_mixer.input_mix_weight_down.weight", mtp.final_hc.down, wm.mtp.final_hc.down);
        bind("mtp.hyper_connection_mixer.input_mix_weight_up.weight", mtp.final_hc.up, wm.mtp.final_hc.up);
        mtp.final_hc.inject = nullptr;

        auto& ml = mtp.layer;
        ml.is_full_attn = true;
        ml.full_attn_idx = 0;
        wm.mtp.loaded = true;
        auto& tml = wm.mtp.layer;
        tml.is_full_attn = true;
        tml.full_attn_idx = 0;
        bind("mtp.layers.0.attn_hyper_connection.hc_norm.weight", ml.attn_hc.hc_norm, tml.attn_hc.norm);
        bind("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", ml.attn_hc.down, tml.attn_hc.down);
        bind("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", ml.attn_hc.up, tml.attn_hc.up);
        bind("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", ml.attn_hc.inject, tml.attn_hc.inject);

        bind("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", ml.mlp_hc.hc_norm, tml.mlp_hc.norm);
        bind("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", ml.mlp_hc.down, tml.mlp_hc.down);
        bind("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", ml.mlp_hc.up, tml.mlp_hc.up);
        bind("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", ml.mlp_hc.inject, tml.mlp_hc.inject);

        bind("mtp.layers.0.self_attn.q_proj.weight", ml.qsa.q_proj, tml.qsa.q_proj);
        bind("mtp.layers.0.self_attn.k_proj.weight", ml.qsa.k_proj, tml.qsa.k_proj);
        bind("mtp.layers.0.self_attn.v_proj.weight", ml.qsa.v_proj, tml.qsa.v_proj);
        bind("mtp.layers.0.self_attn.o_proj.weight", ml.qsa.o_proj, tml.qsa.o_proj);
        bind("mtp.layers.0.self_attn.q_norm.weight", ml.qsa.q_norm, tml.qsa.q_norm);
        bind("mtp.layers.0.self_attn.k_norm.weight", ml.qsa.k_norm, tml.qsa.k_norm);
        bind("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", ml.qsa.idx_qk_proj, tml.qsa.idx_qk_proj);
        bind("mtp.layers.0.self_attn.indexer.q_layernorm.weight", ml.qsa.idx_q_norm, tml.qsa.idx_q_norm);
        bind("mtp.layers.0.self_attn.indexer.k_layernorm.weight", ml.qsa.idx_k_norm, tml.qsa.idx_k_norm);

        bind("mtp.layers.0.mlp.gate.weight", ml.router_gate, tml.router_gate);
        bind("mtp.layers.0.mlp.shared_expert.gate_proj.weight", ml.sh_gate, tml.sh_gate);
        bind("mtp.layers.0.mlp.shared_expert.up_proj.weight", ml.sh_up, tml.sh_up);
        bind("mtp.layers.0.mlp.shared_expert.down_proj.weight", ml.sh_down, tml.sh_down);
        bind("mtp.layers.0.mlp.shared_expert_gate.weight", ml.sh_router, tml.sh_router);
        if (!err.empty()) { h.close(); return false; }
    }

    // 2. Compute max compressed expert slot stride over the LM (0..39) + optional MTP (40) layers
    const int n_exp_layers = (load_mtp && header.n_expert_layers >= kNumExpertLayers) ? kNumExpertLayers : kNumLayers;
    max_expert_slot_bytes = 0;
    for (int L = 0; L < n_exp_layers; ++L) {
        for (int e = 0; e < kNumExperts; ++e) {
            const auto& ent = expert_table[L * kNumExperts + e];
            max_expert_slot_bytes = std::max(max_expert_slot_bytes, ent.total_bytes);
        }
    }
    max_expert_slot_bytes = static_cast<uint32_t>(align4k(max_expert_slot_bytes));

    h.close();
    if (verify_integrity) {
        console::detail("  [integrity] checksums ok (%.2f s)%s\n", verify_seconds,
                     sums.inside ? ", from the model file; experts are checked when they are read" : experts_verified_by_stamp ? ", whole file verified earlier (stamp)" : "");
    }
    return true;
}

bool read_file_tables(const std::string& path, BFuzedHeader& hd, std::vector<BFuzedExpertEntry>& experts, std::vector<BFuzedDenseEntry>& dense) {
    constexpr uint32_t kMostLayers = 256, kMostTensors = 1u << 16, kMostExpert = 64u << 20;
    RangeReader f;
    std::string e;
    if (!open_model_file(f, path, e) || !read_exact_at(f, 0, &hd, sizeof(hd), e)) return false;
    if (std::memcmp(hd.magic, "FUSED16\0", 8) != 0 || hd.version != kFormatVersion || hd.n_experts_per_layer != kNumExperts || hd.n_expert_layers < kNumLayers || hd.n_expert_layers > kMostLayers ||
        hd.n_dense_tensors > kMostTensors)
        return false;
    experts.resize(static_cast<size_t>(hd.n_expert_layers) * hd.n_experts_per_layer);
    dense.resize(hd.n_dense_tensors);
    if (!read_exact_at(f, hd.expert_table_offset, experts.data(), experts.size() * sizeof(BFuzedExpertEntry), e) ||
        !read_exact_at(f, hd.dense_table_offset, dense.data(), dense.size() * sizeof(BFuzedDenseEntry), e))
        return false;
    const auto inside = [size = f.size()](uint64_t at, uint64_t bytes) { return at <= size && bytes <= size - at; };
    return std::all_of(experts.begin(), experts.end(), [&](const BFuzedExpertEntry& x) { return x.total_bytes && x.total_bytes <= kMostExpert && inside(x.file_offset, x.total_bytes); }) &&
           std::all_of(dense.begin(), dense.end(), [&](const BFuzedDenseEntry& x) {
               return std::memchr(x.name, 0, sizeof(x.name)) && x.ndim <= std::size(x.shape) && x.raw_byte_len <= 16 * f.size() && inside(x.file_offset, x.byte_len);
           });
}

bool read_ram_need_base(const std::string& path, bool load_mtp, RamNeedBase& out) {
    BFuzedHeader hd{};
    std::vector<BFuzedExpertEntry> et;
    std::vector<BFuzedDenseEntry> dt;
    if (!read_file_tables(path, hd, et, dt)) return false;    // (the real load says why)
    const int n_layers = (load_mtp && hd.n_expert_layers >= static_cast<uint32_t>(kNumExpertLayers)) ? kNumExpertLayers : kNumLayers;
    RamNeedBase r;
    const size_t n_exp = static_cast<size_t>(n_layers) * hd.n_experts_per_layer;
    for (size_t k = 0; k < n_exp; ++k) r.stride = std::max<uint64_t>(r.stride, et[k].total_bytes);
    r.stride = align4k(r.stride);
    r.n_experts = n_exp;
    for (const auto& de : dt) {
        if (std::string(de.name) == kEmbedTokensName) r.embed_bytes = de.byte_len;
        else if (should_upload_to_vram(std::string(de.name), load_mtp)) {
            // a codec-5 tensor that is decoded at load occupies its raw size in the arena; the other codecs keep their stored size here
            r.dense_vram_bytes += de.codec_id == kCodecBFuzedQ ? dense_arena_bytes(de, false) : de.byte_len;
        }
    }
    out = r;
    return true;
}

bool probe_dense_raw(const std::string& path, bool load_mtp, DenseRawProbe& out) {
    BFuzedHeader hd{};
    std::vector<BFuzedExpertEntry> et;
    std::vector<BFuzedDenseEntry> dt;
    RangeReader h;
    std::string e;
    bool ok = read_file_tables(path, hd, et, dt) && open_model_file(h, path, e);
    if (!ok) return false;
    legacy_q_dense().clear();   // the same first-generation set load() derives from the blob headers (read together)
    if (ok) {
        std::vector<uint32_t> hdr(dt.size() * 16, 0);
        std::vector<RangeReader::Piece> pieces;
        for (size_t i = 0; i < dt.size(); ++i)
            if (dt[i].codec_id == kCodecBFuzedQ) pieces.push_back(RangeReader::Piece{dt[i].file_offset, &hdr[i * 16], 16 * sizeof(uint32_t)});
        ok = h.read_many(pieces.data(), pieces.size(), e);
        for (size_t i = 0; ok && i < dt.size(); ++i)
            if (dt[i].codec_id == kCodecBFuzedQ && hdr[i * 16 + 1] == 1u && hdr[i * 16 + 12] == 0u) legacy_q_dense().insert(std::string(dt[i].name));
    }
    h.close();
    if (!ok) {
        legacy_q_dense().clear();
        return false;
    }
    DenseRawProbe r;
    for (const auto& de : dt) {
        const std::string name(de.name);
        if (!should_upload_to_vram(name, load_mtp)) continue;
        if (keep_dense_compressed(de, false) || transcode_wanted(de, false)) {
            ++r.n_tensors;
            if (de.codec_id == kCodecBFuzedQ) {
                r.q_stored_bytes += de.byte_len;
                r.q_raw_bytes += de.raw_byte_len;
            }
            r.stored_bytes += de.byte_len;   // a transcoded blob has about the size of its stored form
            r.raw_bytes += de.raw_byte_len;
        }
        r.card_bytes += transcode_wanted(de, false) ? de.byte_len : dense_arena_bytes(de, false);
        // HCC stores the decode-path hyper-connection matrices in 13 of 16 bits; --dense-raw turns it off
        if (name.rfind("mtp.", 0) != 0 && (name.find("input_mix_weight_down.weight") != std::string::npos || name.find("input_mix_weight_up.weight") != std::string::npos ||
                                           name.find("block_inject_weight.weight") != std::string::npos))
            r.hc_extra_bytes += de.raw_byte_len ? de.raw_byte_len * 3 / 16 : de.byte_len * 3 / 16;
    }
    legacy_q_dense().clear();
    r.card_bytes -= std::min(r.card_bytes, r.hc_extra_bytes);
    out = r;
    return true;
}

bool measure_dense_q_window(const std::string& path, bool load_mtp, int T, DenseQWindowTime& out) {
    const auto t_begin = std::chrono::steady_clock::now();
    constexpr uint64_t kMiB = 1ull << 20, kTargetBytes = 96 * kMiB, kMaxOneBytes = 64 * kMiB;
    RangeReader h;
    {
        std::string open_err;
        if (!open_model_file(h, path, open_err)) return false;
    }
    BFuzedHeader hd{};
    std::string e;
    if (!read_exact_at(h, 0, &hd, sizeof(hd), e) || std::memcmp(hd.magic, "FUSED16\0", 8) != 0) {
        h.close();
        return false;
    }
    std::vector<BFuzedDenseEntry> dt(hd.n_dense_tensors);
    bool ok = read_exact_at(h, hd.dense_table_offset, dt.data(), dt.size() * sizeof(BFuzedDenseEntry), e);
    legacy_q_dense().clear();   // the same first-generation set load() derives from the blob headers (read together)
    if (ok) {
        std::vector<uint32_t> hdr(dt.size() * 16, 0);
        std::vector<RangeReader::Piece> pieces;
        for (size_t i = 0; i < dt.size(); ++i)
            if (dt[i].codec_id == kCodecBFuzedQ) pieces.push_back(RangeReader::Piece{dt[i].file_offset, &hdr[i * 16], 16 * sizeof(uint32_t)});
        ok = h.read_many(pieces.data(), pieces.size(), e);
        for (size_t i = 0; ok && i < dt.size(); ++i)
            if (dt[i].codec_id == kCodecBFuzedQ && hdr[i * 16 + 1] == 1u && hdr[i * 16 + 12] == 0u) legacy_q_dense().insert(std::string(dt[i].name));
    }
    // The sample: the first tensor of every role (layer numbers do not make a new role), then more until the target size.
    std::vector<size_t> picks;
    if (ok) {
        std::unordered_set<std::string> roles;
        std::vector<char> taken(dt.size(), 0);
        uint64_t total = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < dt.size() && total < kTargetBytes; ++i) {
                const BFuzedDenseEntry& de = dt[i];
                const std::string name(de.name);
                if (taken[i] || de.codec_id != kCodecBFuzedQ || de.ndim != 2 || de.byte_len > kMaxOneBytes || !should_upload_to_vram(name, load_mtp)) continue;
                if (!(keep_dense_compressed(de, false) || transcode_wanted(de, false))) continue;
                if (pass == 0) {
                    std::string role;
                    for (char c : name) { if (std::isdigit(static_cast<unsigned char>(c))) { if (role.empty() || role.back() != '#') role += '#'; } else role += c; }
                    if (!roles.insert(role).second) continue;
                }
                taken[i] = 1;
                picks.push_back(i);
                total += de.byte_len;
            }
        }
    }
    struct Item {
        WeightMatrix coded, raw;
        void* coded_ptr = nullptr;   // cudaFree'd, or bq_transcode_free'd
        void* raw_ptr = nullptr;
        bool f4 = false;
        uint32_t rows = 0, cols = 0;
    };
    std::vector<Item> items;
    void *d_x = nullptr, *d_y = nullptr, *d_flush = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool good = ok && !picks.empty();
    std::vector<uint8_t> stage;
    uint64_t sample_bytes = 0;
    uint32_t max_rows = 0, max_cols = 0;
    for (size_t k = 0; good && k < picks.size(); ++k) {
        const BFuzedDenseEntry& de = dt[picks[k]];
        stage.resize(static_cast<size_t>(de.byte_len));
        if (!read_exact_at(h, de.file_offset, stage.data(), stage.size(), e)) { good = false; break; }
        Item it;
        it.rows = static_cast<uint32_t>(de.shape[0]);
        it.cols = static_cast<uint32_t>(de.shape[1]);
        if (transcode_wanted(de, false)) {
            void* f4 = nullptr;
            size_t f4_bytes = 0;
            BqTranscodeStats ts{};
            if (!bq_transcode_f0_to_f4_alloc(stage.data(), stage.size(), &f4, &f4_bytes, nullptr, e, &ts)) { good = false; break; }
            it.f4 = true;
            it.coded_ptr = f4;
            it.coded = WeightMatrix(f4, it.rows, it.cols, Codec::BFuzedQ, f4_bytes);
        } else {
            uint8_t* d = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&d), stage.size() + 4096) != cudaSuccess) { good = false; break; }
            it.coded_ptr = d;
            if (cudaMemcpy(d, stage.data(), stage.size(), cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d); good = false; break; }
            it.coded = WeightMatrix(d, it.rows, it.cols, Codec::BFuzedQ, de.byte_len);
        }
        const size_t raw_bytes = static_cast<size_t>(it.rows) * it.cols * 2ull;
        if (cudaMalloc(&it.raw_ptr, raw_bytes + 4096) != cudaSuccess) {
            it.raw_ptr = nullptr;
            if (it.f4) bq_transcode_free(it.coded_ptr); else cudaFree(it.coded_ptr);
            good = false;
            break;
        }
        wm_decompress(it.coded, static_cast<uint16_t*>(it.raw_ptr), nullptr);
        it.raw = WeightMatrix(it.raw_ptr, it.rows, it.cols, raworder_wanted(de) ? Codec::RawOrderBf16 : Codec::RawBf16, raw_bytes);
        sample_bytes += de.byte_len;
        max_rows = std::max(max_rows, it.rows);
        max_cols = std::max(max_cols, it.cols);
        items.push_back(it);
    }
    h.close();
    legacy_q_dense().clear();
    double ms_coded = 1.0e30, ms_raw = 1.0e30;
    if (good) good = cudaDeviceSynchronize() == cudaSuccess;
    if (good) {
        std::vector<float> hx(static_cast<size_t>(max_cols) * T);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.01f * static_cast<float>(static_cast<int>(i % 7) - 3);
        good = cudaMalloc(&d_x, hx.size() * sizeof(float)) == cudaSuccess && cudaMalloc(&d_y, static_cast<size_t>(max_rows) * T * sizeof(float)) == cudaSuccess &&
               cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess && cudaEventCreate(&e0) == cudaSuccess &&
               cudaEventCreate(&e1) == cudaSuccess;
    }
    if (good) {
        int dev = 0, l2 = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        const size_t flush_bytes = std::min<size_t>(static_cast<size_t>(std::max(l2, 1 << 20)) * 2, 512ull << 20);
        if (cudaMalloc(&d_flush, flush_bytes) != cudaSuccess) d_flush = nullptr;
        const auto run = [&](bool coded) {
            for (const Item& it : items) win_gemv(coded ? it.coded : it.raw, static_cast<const float*>(d_x), static_cast<int>(it.cols), static_cast<float*>(d_y), static_cast<int>(it.rows), T, nullptr);
        };
        run(true);   // warm-up: the modules of the kernels load here, as they would in the first window
        run(false);
        good = cudaDeviceSynchronize() == cudaSuccess;
        for (int rep = 0; good && rep < 3; ++rep) {
            for (int side = 0; side < 2; ++side) {
                const bool coded = side == 0;
                if (d_flush) cudaMemsetAsync(d_flush, rep + 1, flush_bytes, nullptr);
                cudaEventRecord(e0, nullptr);
                run(coded);
                cudaEventRecord(e1, nullptr);
                good = cudaEventSynchronize(e1) == cudaSuccess;
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                double& best = coded ? ms_coded : ms_raw;
                if (ms > 0.0f) best = std::min(best, static_cast<double>(ms));
            }
        }
    }
    cudaDeviceSynchronize();
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (d_flush) cudaFree(d_flush);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    for (Item& it : items) {
        if (it.f4) bq_transcode_free(it.coded_ptr); else cudaFree(it.coded_ptr);
        if (it.raw_ptr) cudaFree(it.raw_ptr);
    }
    cudaGetLastError();
    if (!good || ms_coded > 1.0e29 || ms_raw > 1.0e29) return false;
    out.sample_mib = static_cast<double>(sample_bytes) / static_cast<double>(kMiB);
    out.ms_coded = ms_coded;
    out.ms_raw = ms_raw;
    out.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin).count();
    return true;
}

// Spare RAM slots by the real free-RAM headroom. The budget planner's value (`plan_min`) is the number of RAM slots the
// engine MUST have (indexer + hot-KV + prefill-workspace experts that go back to RAM); every slot above it is a stale-valid RAM home for a
// VRAM-resident expert (cache/device_cache_view.hpp: `home`), so an eviction of such an expert needs no write-back. This sizes the pool
// from the RAM budget of the memory contract: cap - (non-VRAM experts + cold-KV upper bound + other pinned bytes). At 1M the cold KV
// takes the headroom and the result is plan_min.
int auto_spare_slots(int plan_min, uint64_t stride_bytes, uint64_t n_ram_experts, double cold_kv_gib, uint64_t extra_bytes, int cap,
                     uint64_t ram_cap_bytes, uint64_t pinned_cap_bytes, std::string& note) {
    if (stride_bytes == 0) { note = "slot size unknown"; return plan_min; }
    constexpr double kGiB = 1073741824.0;
    const double pinned_fixed = static_cast<double>(n_ram_experts) * static_cast<double>(stride_bytes) + cold_kv_gib * kGiB;
    const double fixed = pinned_fixed + static_cast<double>(extra_bytes) + 0.5 * kGiB;
    const double room = std::min(static_cast<double>(ram_cap_bytes) - fixed, static_cast<double>(pinned_cap_bytes) - pinned_fixed);
    char buf[288];
    std::snprintf(buf, sizeof(buf), "RAM cap %.1f GiB (page-locked %.1f GiB), fixed %.1f GiB (RAM experts %.1f + cold KV %.1f + other %.1f), room %.1f GiB",
                  static_cast<double>(ram_cap_bytes) / kGiB, static_cast<double>(pinned_cap_bytes) / kGiB, fixed / kGiB,
                  static_cast<double>(n_ram_experts) * static_cast<double>(stride_bytes) / kGiB, cold_kv_gib,
                  static_cast<double>(extra_bytes) / kGiB, room / kGiB);
    note = buf;
    if (room <= 0.0) return plan_min;
    const int by_room = static_cast<int>(std::min<double>(room / static_cast<double>(stride_bytes), 1.0e9));
    return std::max(plan_min, std::min(cap, by_room));
}

}  // namespace bfuzed
