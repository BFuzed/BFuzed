#pragma once

#include <cstdint>
#include <type_traits>

namespace bfuzed {
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kFormatVersionArch = 2u;   // a file of another architecture (BFuzedHeader::arch): readers of version 1 refuse it

// BFuzedHeader::arch, the model family whose core reads the file
inline constexpr uint32_t kArchQwen4Moe35b = 0u;     // also every file written before the field
inline constexpr uint32_t kArchMuseGlimmer30b = 1u;  // dense

inline constexpr uint32_t kCodecRawBf16 = 0u;
inline constexpr uint32_t kCodecLocalWindow3B = 1u;
inline constexpr uint32_t kCodecTensorDict3B = 2u;
inline constexpr uint32_t kCodecInt8Blk32 = 3u;
inline constexpr uint32_t kCodecInt6Blk16 = 4u;
inline constexpr uint32_t kCodecBFuzedQ = 5u;   // quantized expert matrices of the lossy levels
inline constexpr uint32_t kCodecPlanes16x64 = 6u;   // lossless BF16 of the dense models, high and low bits apart (dense/planes_codec.hpp)

// Compression level of a file (BFuzedHeader::level): the number in the level name x 100. A level is named product name + X,
// X = the file's average bits per weight without PLE (BFuzed8.88 -> 888); the lossless level is BFuzed16 (1600).
inline constexpr uint32_t kLevelLossless = 1600u;
inline constexpr uint32_t header_level(uint32_t stored) { return stored == 0u ? kLevelLossless : stored; }   // 0 = written before the field

inline constexpr uint32_t kPageVals = 1024u;

inline constexpr uint32_t kDtypeBf16 = 0u;
inline constexpr uint32_t kDtypeF32 = 1u;
inline constexpr uint32_t kDtypeI64 = 2u;
inline constexpr uint32_t kDtypeF16 = 3u;
inline constexpr uint32_t kDtypeU8 = 4u;

inline constexpr uint32_t kExpertGuRows = 1024u;
inline constexpr uint32_t kExpertGuCols = 2048u;
inline constexpr uint32_t kExpertDnRows = 2048u;
inline constexpr uint32_t kExpertDnCols = 512u;

inline constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}
inline constexpr uint64_t align16(uint64_t v) { return align_up(v, 16ull); }
inline constexpr uint64_t align64(uint64_t v) { return align_up(v, 64ull); }
inline constexpr uint64_t align4k(uint64_t v) { return align_up(v, 4096ull); }

struct BFuzedHeader {
    char magic[8];               // "FUSED16\0"
    uint32_t version;            // 1
    uint32_t codec_id;           // 2 = TENSOR_DICT_3B
    uint32_t n_expert_layers;    // 41 (0..39 LM + 40 MTP)
    uint32_t n_experts_per_layer;// 256
    uint32_t n_dense_tensors;    // 1256
    uint32_t reserved;
    uint64_t expert_table_offset;
    uint64_t dense_table_offset;
    uint64_t data_start_offset;  // 4KB-aligned
    uint64_t total_raw_expert_bytes;
    uint64_t total_comp_expert_bytes;
    uint64_t total_dense_bytes;
    uint32_t level;              // level number x 100 (1600 = BFuzed16, 888 = BFuzed8.88); 0 in files written before this field = 1600
    uint32_t arch;               // kArch* (version 2); 0 in version 1
    uint64_t sums_offset;        // the file's own checksums (weights/f16sum.hpp): a block that ends the file and begins on a multiple of 4,096; 0: it has none
    uint64_t sums_bytes;
    uint8_t pad[4096 - 104];
};
static_assert(sizeof(BFuzedHeader) == 4096, "BFuzedHeader must be 4096 bytes");
static_assert(std::is_trivially_copyable_v<BFuzedHeader>);

struct BFuzedExpertEntry {
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t codec_id;
    uint32_t flags;
    uint64_t file_offset;        // 4KB-aligned slot start in model.bfuzed
    uint32_t total_bytes;        // 4KB-aligned total slot size
    uint32_t gu_offset;          // relative to file_offset (0)
    uint32_t gu_bytes;           // 16B-aligned compressed gate_up_proj size
    uint32_t dn_offset;          // align16(gu_bytes)
    uint32_t dn_bytes;           // 16B-aligned compressed down_proj size
    uint32_t raw_gu_bytes;       // 4194304
    uint32_t raw_dn_bytes;       // 2097152
    uint32_t gu_rows;            // 1024
    uint32_t gu_cols;            // 2048
    uint32_t dn_rows;            // 2048
    uint32_t dn_cols;            // 512
    uint8_t sha256_raw[32];      // SHA-256 of concatenated raw gate_up + down BF16 bytes
    uint8_t pad[28];
};
static_assert(sizeof(BFuzedExpertEntry) == 128, "BFuzedExpertEntry must be 128 bytes");
static_assert(std::is_trivially_copyable_v<BFuzedExpertEntry>);

struct BFuzedDenseEntry {
    char name[128];              // null-terminated tensor name
    uint32_t dtype;              // 0=BF16, 1=F32, 2=I64, 3=F16, 4=U8
    uint32_t ndim;               // up to 6
    uint64_t shape[6];
    uint64_t file_offset;        // 64B-aligned offset in model.bfuzed
    uint64_t byte_len;
    uint8_t sha256_raw[32];       // SHA-256 of the RAW tensor bytes
    uint32_t codec_id;            // 0 = raw (byte_len bytes), 2 = TENSOR_DICT_3B blob (byte_len = stored size)
    uint32_t flags;
    uint64_t raw_byte_len;        // uncompressed size when codec_id != 0 (0 in files written before this field)
    uint8_t pad[8];
};
static_assert(sizeof(BFuzedDenseEntry) == 256, "BFuzedDenseEntry must be 256 bytes");
static_assert(std::is_trivially_copyable_v<BFuzedDenseEntry>);

struct BFuzedPleHeader {
    char magic[8];               // "F16PLE01"
    uint32_t version;            // 1
    uint32_t dtype;              // 0 = BF16
    uint64_t n_rows;             // 160,003,584
    uint32_t row_dim;            // 128
    uint32_t row_bytes;          // 256
    uint64_t table_offset;       // 4096
    uint64_t table_bytes;        // n_rows * row_bytes
    uint8_t sha256_table[32];
    uint8_t pad[4096 - 80];
};
static_assert(sizeof(BFuzedPleHeader) == 4096, "BFuzedPleHeader must be 4096 bytes");
static_assert(std::is_trivially_copyable_v<BFuzedPleHeader>);

}  // namespace bfuzed
