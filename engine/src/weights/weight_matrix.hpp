#pragma once
// A typed handle to one weight matrix. The storage encoding (codec) is part of the type, so a caller can never treat a
// compressed blob as raw BF16 (the root cause of the 0%-MTP bug, 855232f). A future compressed model version adds a codec here
// and kernels for it. No other module changes.
#include <cuda_runtime.h>
#include <cstdint>

#include "bfuzed_format.hpp"   // codec ids of the pack file (kCodec*)

namespace bfuzed {
enum class Codec : uint8_t {
    RawBf16 = 0,       // plain row-major BF16 (only tensors the file stores raw and no kernel needs in d16 order)
    RawOrderBf16 = 1,  // raw BF16 consumed by the d16-order twin kernels (bit-identical to its Dense16 form)
    Dense16 = 2,       // TENSOR_DICT_3B pages: [dict 16B][u32 offsets (n_pages+1)][pad16][pages]
    Hcc13 = 3,         // lossless 13-bit hyper-connection codec (hc_comp)
    BFuzedQ = 4,       // quantized-level matrix blob (file codec id 5): coded pages, decoded to exact BF16 in the kernel
};

enum class ExpertCodec : uint8_t {
    Dict3B = 0,        // routed-expert blob layout of bfuzed_format.hpp
    BFuzedQ = 1,       // quantized-level expert matrices (file codec id 5): coded pages (mode 1) and / or lossless matrices (mode 2)
    // The two values below are never a file codec id: the loader sets one of them after it has read the blob mode of every expert role of a
    // codec-5 file (mode 3: EXL3 role blob). A file with no mode-3 role keeps BFuzedQ.
    BFuzedExl3 = 2,    // every expert role is a mode-3 (EXL3) blob
    BFuzedExl3Mix = 3, // mode-3 roles and lossless (mode 2) roles; an expert may mix both
};

// ---- codec registry. A future codec (f8hq, f6hq) touches exactly three files: a CodecTileLoader<> specialization in
// weights/codec_tiles.cuh, a row in the tables below + a dispatch case in weight_matrix.cu, and the format -> codec case in
// model_loader.cpp. Every name / property lookup in the engine goes through these tables, never through a private switch. ----
inline constexpr uint32_t kNoFileCodec = 0xFFFFFFFFu;

struct CodecInfo {
    Codec codec;
    const char* name;
    bool compressed;         // stored bytes are not raw BF16 words: no raw view, access only through wm_* / win_* / the tile loader
    uint8_t tile_codec;      // numeric TileCodec (weights/codec_tiles.cuh) of the loader that decodes it
    uint32_t file_codec_id;  // dense-table codec id (bfuzed_format.hpp) the loader reads this codec from; kNoFileCodec = derived at
                             // load time (the raw-order twin of a d16 tensor, the HCC copy built from a raw HC matrix)
};
inline constexpr CodecInfo kCodecTable[] = {
    {Codec::RawBf16, "RawBf16", false, 0, kCodecRawBf16},
    {Codec::RawOrderBf16, "RawOrderBf16", false, 1, kNoFileCodec},
    {Codec::Dense16, "Dense16", true, 2, kCodecTensorDict3B},
    {Codec::Hcc13, "Hcc13", true, 3, kNoFileCodec},
    {Codec::BFuzedQ, "BFuzedQ", true, 5, kCodecBFuzedQ},
};
inline constexpr int kNumCodecs = static_cast<int>(sizeof(kCodecTable) / sizeof(kCodecTable[0]));
constexpr bool codec_table_ordered() {
    for (int i = 0; i < kNumCodecs; ++i)
        if (static_cast<int>(kCodecTable[i].codec) != i) return false;
    return true;
}
static_assert(codec_table_ordered(), "kCodecTable must be indexed by the Codec value");

constexpr const CodecInfo* codec_info(Codec c) {
    return static_cast<int>(c) < kNumCodecs ? &kCodecTable[static_cast<int>(c)] : nullptr;
}
constexpr const char* codec_name(Codec c) {
    const CodecInfo* i = codec_info(c);
    return i ? i->name : "?";
}
// The codec a dense tensor is stored as in the pack file (raw -> RawBf16, TENSOR_DICT_3B -> Dense16); false for ids this build cannot read.
constexpr bool dense_codec_from_file_id(uint32_t file_codec_id, Codec* out) {
    for (int i = 0; i < kNumCodecs; ++i) {
        if (kCodecTable[i].file_codec_id == file_codec_id) {
            *out = kCodecTable[i].codec;
            return true;
        }
    }
    return false;
}

struct ExpertCodecInfo {
    ExpertCodec codec;
    const char* name;
    uint8_t tile_codec;      // numeric TileCodec of the expert tile loader
    uint32_t file_codec_id;  // codec id of BFuzedHeader / BFuzedExpertEntry
};
inline constexpr ExpertCodecInfo kExpertCodecTable[] = {
    {ExpertCodec::Dict3B, "Dict3B", 4, kCodecTensorDict3B},
    {ExpertCodec::BFuzedQ, "BFuzedQ", 5, kCodecBFuzedQ},
    {ExpertCodec::BFuzedExl3, "BFuzedExl3", 5, kCodecBFuzedQ},        // file id 5 resolves to the first row (BFuzedQ); the loader refines it
    {ExpertCodec::BFuzedExl3Mix, "BFuzedExl3Mix", 5, kCodecBFuzedQ},
};
inline constexpr int kNumExpertCodecs = static_cast<int>(sizeof(kExpertCodecTable) / sizeof(kExpertCodecTable[0]));
constexpr const ExpertCodecInfo* expert_codec_info(ExpertCodec c) {
    return static_cast<int>(c) < kNumExpertCodecs ? &kExpertCodecTable[static_cast<int>(c)] : nullptr;
}
constexpr const char* expert_codec_name(ExpertCodec c) {
    const ExpertCodecInfo* i = expert_codec_info(c);
    return i ? i->name : "?";
}
constexpr bool expert_codec_from_file_id(uint32_t file_codec_id, ExpertCodec* out) {
    for (int i = 0; i < kNumExpertCodecs; ++i) {
        if (kExpertCodecTable[i].file_codec_id == file_codec_id) {
            *out = kExpertCodecTable[i].codec;
            return true;
        }
    }
    return false;
}

class WeightMatrix {
public:
    WeightMatrix() = default;
    WeightMatrix(const void* data, uint32_t rows, uint32_t cols, Codec codec, uint64_t bytes, const void* meta = nullptr)
        : data_(data), meta_(meta), bytes_(bytes), rows_(rows), cols_(cols), codec_(codec) {}

    bool valid() const { return data_ != nullptr; }
    uint32_t rows() const { return rows_; }
    uint32_t cols() const { return cols_; }
    Codec codec() const { return codec_; }
    uint64_t stored_bytes() const { return bytes_; }
    bool compressed() const { const CodecInfo* i = codec_info(codec_); return i && i->compressed; }

    // Device pointer for kernels of THIS codec only (each kernel family checks the codec it was built for).
    const void* blob_for(Codec expected) const { return codec_ == expected ? data_ : nullptr; }
    // Raw BF16 view: only for RawBf16 / RawOrderBf16. Returns nullptr for compressed tensors, so there is no silent misuse.
    const uint16_t* raw_bf16() const {
        return (codec_ == Codec::RawBf16 || codec_ == Codec::RawOrderBf16) ? static_cast<const uint16_t*>(data_) : nullptr;
    }
    const void* meta() const { return meta_; }

private:
    const void* data_ = nullptr;
    const void* meta_ = nullptr;
    uint64_t bytes_ = 0;
    uint32_t rows_ = 0, cols_ = 0;
    Codec codec_ = Codec::RawBf16;
};

// dst[i][cols] = row ids[i] of W as BF16 (decodes Dense16 pages when needed). The fix for the 855232f bug class.
void wm_gather_rows(const WeightMatrix& W, const int32_t* d_ids, int n, uint16_t* dst_bf16, cudaStream_t s);
// Full decompression to row-major BF16 (prefill GEMM operands, the loader fallback).
void wm_decompress(const WeightMatrix& W, uint16_t* dst_bf16, cudaStream_t s);
// True when wm_decompress has a path for this codec. The loader asks before it uploads tensors it must decode at load, so a codec
// without a decoder in this build is a clean load error and not an abort.
bool wm_decompress_supported(Codec c);
// True when the routed-expert window kernels (window/expert_window.cu dispatch) have a case for this expert codec. The engine checks it
// where it sets ExpertGroups::codec, so a codec without kernels in this build is a clean error and not an abort in the first cycle.
bool wm_expert_kernels_ready(ExpertCodec c);

}  // namespace bfuzed
