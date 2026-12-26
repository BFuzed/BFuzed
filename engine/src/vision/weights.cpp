// weights.cpp - see weights.hpp.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "weights.hpp"

#include "platform/os.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <map>

#include "../bfuzed_format.hpp"
#include "../weights/f16sum.hpp"

namespace bfuzed::vision {
namespace {
constexpr size_t kAlign = 256;
size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

WeightLayout make_layout() {
    WeightLayout L;
    size_t cur = 0;
    auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
    constexpr size_t E = kEmbd, F = kFfn, P = 2048;
    L.wpatch = take(E * 768 * 4);
    L.wpatch2 = take(E * 1536 * 4);
    L.bpatch = take(E * 4);
    L.pos = take((size_t) kPosRows * E * 4);
    L.postw = take(E * 4);
    L.postb = take(E * 4);
    L.bm0 = take(4 * E * 4);
    L.bm2 = take(P * 4);
    L.wm0 = take(4 * E * 4 * E * 2);
    L.wm2 = take(P * 4 * E * 2);
    for (LayerOffsets& y : L.layer) {
        y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
        y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take(F * 4); y.bdown = take(E * 4);
        y.wqkv = take(3 * E * E * 2); y.wo = take(E * E * 2);
        y.wup = take(F * E * 2); y.wdown = take(E * F * 2);
    }
    L.bytes = cur;
    return L;
}

// Reads `len` bytes at `offset` of the file unbuffered (the OS page cache is bypassed, as the model loader does for its own reads,
// so a bit flipped in cached RAM cannot reach the weights).
class UnbufferedFile {
public:
    bool open(const std::string& path, std::string& err) {
        h_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            err = "cannot open '" + path + "' (OS error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
    }
    ~UnbufferedFile() {
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        if (tmp_) VirtualFree(tmp_, 0, MEM_RELEASE);
    }
    bool read(uint64_t offset, void* dst, size_t len, std::string& err) {
        constexpr uint64_t kPage = 4096;
        const uint64_t a0 = offset & ~(kPage - 1);
        const size_t head = (size_t) (offset - a0);
        const size_t need = (head + len + kPage - 1) / kPage * kPage;
        if (need > cap_) {
            if (tmp_) VirtualFree(tmp_, 0, MEM_RELEASE);
            tmp_ = (uint8_t*) VirtualAlloc(nullptr, need, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            cap_ = tmp_ ? need : 0;
            if (!tmp_) { err = "out of memory reading the pack"; return false; }
        }
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG) a0;
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) { err = "seek in the pack failed"; return false; }
        size_t got_total = 0;
        while (got_total < head + len) {
            const DWORD chunk = (DWORD) std::min<size_t>(need - got_total, 16u << 20);
            DWORD got = 0;
            if (!ReadFile(h_, tmp_ + got_total, chunk, &got, nullptr) || got == 0) {
                if (got_total >= head + len) break;
                err = "reading the pack failed (OS error " + std::to_string(GetLastError()) + ")";
                return false;
            }
            got_total += got;
        }
        std::memcpy(dst, tmp_ + head, len);
        return true;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    uint8_t* tmp_ = nullptr;
    size_t cap_ = 0;
};

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::string shape_text(const std::vector<uint64_t>& s) {
    std::string t = "(";
    for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
    return t + ")";
}

}  // namespace

const WeightLayout& weight_layout() {
    static const WeightLayout L = make_layout();
    return L;
}

WeightImage::~WeightImage() {
    if (!data_) return;
    if (pinned_) cudaFreeHost(data_);
    else std::free(data_);
}

bool WeightImage::load(const std::string& pack_path, bool pinned, std::string& err) {
    if (data_) { err = "the weight image is already loaded"; return false; }
    const WeightLayout& L = weight_layout();
    UnbufferedFile file;
    if (!file.open(pack_path, err)) return false;
    // the pack's header and dense table (4 KiB header; entries of 256 bytes)
    std::vector<uint8_t> hdr_bytes(sizeof(BFuzedHeader));
    if (!file.read(0, hdr_bytes.data(), hdr_bytes.size(), err)) return false;
    BFuzedHeader hdr;
    std::memcpy(&hdr, hdr_bytes.data(), sizeof hdr);
    if (std::memcmp(hdr.magic, "FUSED16\0", 8) != 0 || hdr.version != kFormatVersion) {
        err = "'" + pack_path + "' is not a BFuzed model pack of this format";
        return false;
    }
    if (hdr.n_dense_tensors == 0 || hdr.n_dense_tensors > 1u << 20) { err = "the pack's dense table has an invalid size"; return false; }
    std::vector<BFuzedDenseEntry> table(hdr.n_dense_tensors);
    if (!file.read(hdr.dense_table_offset, table.data(), table.size() * sizeof(BFuzedDenseEntry), err)) return false;
    std::map<std::string, const BFuzedDenseEntry*> by_name;
    for (const BFuzedDenseEntry& e : table) {
        char nm[sizeof e.name + 1] = {};
        std::memcpy(nm, e.name, sizeof e.name);
        if (std::strncmp(nm, "model.visual.", 13) == 0) by_name[nm] = &e;
    }
    if (by_name.empty()) { err = "the pack has no vision tensors (model.visual.*): it was made without the vision tower"; return false; }

    // the image
    uint8_t* img = nullptr;
    if (pinned) {
        if (cudaHostAlloc((void**) &img, L.bytes, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "cannot pin " + std::to_string(L.bytes >> 20) + " MiB of host memory for the vision weights";
            return false;
        }
    } else {
        img = (uint8_t*) std::malloc(L.bytes);
        if (!img) { err = "out of memory for the vision weights"; return false; }
    }
    std::memset(img, 0, L.bytes);
    struct Guard {
        uint8_t* p; bool pinned; bool ok = false;
        ~Guard() { if (!ok && p) { if (pinned) cudaFreeHost(p); else std::free(p); } }
    } guard{img, pinned};

    std::vector<uint16_t> raw;
    // one tensor of the pack: checked against the expected shape (BF16, stored raw, hash equal to the pack's), returned as BF16 bits
    auto fetch = [&](const std::string& name, const std::vector<uint64_t>& shape) -> const uint16_t* {
        auto it = by_name.find(name);
        if (it == by_name.end()) { err = "the pack has no tensor " + name; return nullptr; }
        const BFuzedDenseEntry& e = *it->second;
        uint64_t elems = 1;
        for (uint64_t d : shape) elems *= d;
        if (e.dtype != kDtypeBf16) { err = "tensor " + name + " is not BF16 (dtype " + std::to_string(e.dtype) + ")"; return nullptr; }
        if (e.codec_id != kCodecRawBf16) { err = "tensor " + name + " is stored with codec " + std::to_string(e.codec_id) + "; the vision tower is read raw"; return nullptr; }
        std::vector<uint64_t> have(e.shape, e.shape + std::min<uint32_t>(e.ndim, 6));
        if (have != shape) { err = "tensor " + name + " has shape " + shape_text(have) + ", expected " + shape_text(shape); return nullptr; }
        if (e.byte_len != elems * 2) { err = "tensor " + name + " stores " + std::to_string(e.byte_len) + " bytes for " + std::to_string(elems) + " values"; return nullptr; }
        raw.resize((size_t) elems);
        if (!file.read(e.file_offset, raw.data(), (size_t) e.byte_len, err)) return nullptr;
        uint8_t digest[32];
        sha256(raw.data(), (size_t) e.byte_len, digest);
        if (std::memcmp(digest, e.sha256_raw, 32) != 0) { err = "tensor " + name + " does not match its stored SHA-256 (the pack is damaged)"; return nullptr; }
        return raw.data();
    };
    auto put_f32 = [&](size_t off, const std::string& name, const std::vector<uint64_t>& shape) {
        const uint16_t* r = fetch(name, shape);
        if (!r) return false;
        float* d = (float*) (img + off);
        for (size_t i = 0; i < raw.size(); ++i) d[i] = bf16_to_f32(r[i]);
        return true;
    };
    auto put_bf16 = [&](size_t off, const std::string& name, const std::vector<uint64_t>& shape) {
        const uint16_t* r = fetch(name, shape);
        if (!r) return false;
        std::memcpy(img + off, r, raw.size() * 2);
        return true;
    };
    constexpr uint64_t E = kEmbd, F = kFfn, P = 2048;
    // the patch embedding: [1152][3][2][16][16], channel, frame of the pair, row, column
    {
        const uint16_t* r = fetch("model.visual.patch_embed.proj.weight", {E, 3, 2, 16, 16});
        if (!r) return false;
        float* w1 = (float*) (img + L.wpatch);
        float* w2 = (float*) (img + L.wpatch2);
        for (uint64_t e = 0; e < E; ++e)
            for (int c = 0; c < 3; ++c)
                for (int i = 0; i < 256; ++i) {
                    const float t0 = bf16_to_f32(r[((e * 3 + c) * 2 + 0) * 256 + i]), t1 = bf16_to_f32(r[((e * 3 + c) * 2 + 1) * 256 + i]);
                    w1[e * 768 + c * 256 + i] = t0 + t1;
                    w2[e * 1536 + c * 512 + i] = t0;
                    w2[e * 1536 + c * 512 + 256 + i] = t1;
                }
    }
    if (!put_f32(L.bpatch, "model.visual.patch_embed.proj.bias", {E})) return false;
    if (!put_f32(L.pos, "model.visual.pos_embed.weight", {(uint64_t) kPosRows, E})) return false;
    if (!put_f32(L.postw, "model.visual.merger.norm.weight", {E})) return false;
    if (!put_f32(L.postb, "model.visual.merger.norm.bias", {E})) return false;
    if (!put_f32(L.bm0, "model.visual.merger.linear_fc1.bias", {4 * E})) return false;
    if (!put_f32(L.bm2, "model.visual.merger.linear_fc2.bias", {P})) return false;
    if (!put_bf16(L.wm0, "model.visual.merger.linear_fc1.weight", {4 * E, 4 * E})) return false;
    if (!put_bf16(L.wm2, "model.visual.merger.linear_fc2.weight", {P, 4 * E})) return false;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        const LayerOffsets& y = L.layer[l];
        if (!put_f32(y.ln1w, p + "norm1.weight", {E}) || !put_f32(y.ln1b, p + "norm1.bias", {E}) ||
            !put_f32(y.ln2w, p + "norm2.weight", {E}) || !put_f32(y.ln2b, p + "norm2.bias", {E}) ||
            !put_f32(y.bqkv, p + "attn.qkv.bias", {3 * E}) || !put_f32(y.bo, p + "attn.proj.bias", {E}) ||
            !put_f32(y.bup, p + "mlp.linear_fc1.bias", {F}) || !put_f32(y.bdown, p + "mlp.linear_fc2.bias", {E}) ||
            !put_bf16(y.wqkv, p + "attn.qkv.weight", {3 * E, E}) || !put_bf16(y.wo, p + "attn.proj.weight", {E, E}) ||
            !put_bf16(y.wup, p + "mlp.linear_fc1.weight", {F, E}) || !put_bf16(y.wdown, p + "mlp.linear_fc2.weight", {E, F}))
            return false;
    }
    // a pack with more blocks than the model's vision tower has is not this model's
    if (by_name.count("model.visual.blocks." + std::to_string(kLayers) + ".attn.qkv.weight")) {
        err = "the pack's vision tower has more than " + std::to_string(kLayers) + " blocks";
        return false;
    }
    guard.ok = true;
    data_ = img;
    bytes_ = L.bytes;
    pinned_ = pinned;
    return true;
}

}  // namespace bfuzed::vision
