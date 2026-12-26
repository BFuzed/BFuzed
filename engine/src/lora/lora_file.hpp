#pragma once
// The BFuzed adapter file (`.bfuzedlora`): a LoRA adapter in this engine's own names and layout, read by `--lora` like a llama.cpp GGUF
// LoRA or a PEFT adapter.
//
// All numbers little endian. Every blob starts on a 4 KiB boundary.
//
//   header (4096 bytes)          LoraFileHeader
//   module table (4096-aligned)  n_modules x LoraFileEntry (256 bytes each)
//   data (4096-aligned blobs)    per module: A as FP32 [n_experts * r, in] row-major, then B as FP32 [out, n_experts * r] row-major
//
// A module is the pair of matrices of one adapted tensor under the engine's module names (the names resolve_module() in lora_adapter.hpp
// maps to a pack tensor: `model.language_model.layers.3.self_attn.o_proj`, `...mlp.experts.down_proj` for the 256 routed experts of a layer
// at once, `model.language_model.embed_tokens`, ...). The matrices are in the merge convention of lora_adapter.hpp (W[out, in] += B @ A);
// for the fused routed-expert modules A row e * r + k and B column k * 256 + e belong to expert e, rank index k (the PEFT layout).
//
// scale at load = float(user_scale * alpha / r)  (alpha / sqrt(r) when LORA_ENTRY_RSLORA is set), the same rule for every source format:
// alpha = r stands for the alpha 0 ("no scaling") of a llama.cpp adapter.
//
// Integrity: header_crc (CRC32C of the header with that field zero), table_crc (CRC32C of the table bytes), a_crc / b_crc (CRC32C of the
// blob bytes). base_id names the model pack the adapter was made for: SHA-256 over the raw-weight checksums of every tensor and expert of
// the pack (pack_identity()); the engine refuses an adapter whose base_id is not the pack's.
#include "lora/lora_adapter.hpp"

#include "../bfuzed_format.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::lora {
inline constexpr char kLoraFileMagic[8] = {'F', '1', '6', 'L', 'O', 'R', 'A', '\0'};
inline constexpr uint32_t kLoraFileVersion = 1u;
inline constexpr uint32_t kLoraEntryRslora = 1u;   // scale = alpha / sqrt(r)
inline constexpr uint32_t kLoraDtypeF32 = 0u;

struct LoraFileHeader {
    char magic[8];               // "F16LORA\0"
    uint32_t version;            // 1
    uint32_t n_modules;
    uint64_t table_offset;       // 4096
    uint64_t data_offset;        // 4 KiB aligned
    uint64_t file_bytes;         // total size, a multiple of 4096
    double alpha;                // the source's file-level alpha (display; the scale of a module uses the module's own alpha)
    uint32_t rank_min, rank_max;
    uint8_t base_id[32];         // pack identity (all zero = not recorded)
    uint8_t source_sha256[32];   // SHA-256 of the source file (all zero = not recorded)
    char source_format[16];      // "gguf", "peft"
    char arch[32];               // architecture the source names, "" when it names none
    char source_name[256];       // file name of the source
    uint32_t table_crc;
    uint32_t header_crc;
    uint8_t pad[4096 - 8 - 4 - 4 - 8 - 8 - 8 - 8 - 4 - 4 - 32 - 32 - 16 - 32 - 256 - 4 - 4];
};
static_assert(sizeof(LoraFileHeader) == 4096, "LoraFileHeader must be 4096 bytes");

struct LoraFileEntry {
    char name[160];              // module name
    uint32_t r, in, out, n_experts;
    double alpha;
    uint32_t flags;              // LORA_ENTRY_RSLORA
    uint32_t dtype;              // 0 = FP32
    uint64_t a_offset, a_bytes;
    uint64_t b_offset, b_bytes;
    uint32_t a_crc, b_crc;
    uint8_t pad[256 - 160 - 16 - 8 - 8 - 32 - 8];
};
static_assert(sizeof(LoraFileEntry) == 256, "LoraFileEntry must be 256 bytes");

// The identity of a .bfuzed pack as an adapter file records it (see above). Reads the header and both tables only.
bool pack_identity(const std::string& model_path, uint8_t out[32], std::string& err);

// The tables of a .bfuzed pack (header, dense table), what MergePlan::build checks an adapter against.
bool read_pack_tables(const std::string& model_path, BFuzedHeader& hdr, std::vector<BFuzedDenseEntry>& dense, std::string& err);

// The BFuzed adapter reader behind load_adapter() (called for a file whose first bytes are the magic above). When the file records a
// base_id it is kept in `out.prov`; check_base() compares it with the pack.
bool load_bfuzed_adapter(const LoraSpec& spec, Adapter& out, std::string& err);

// Compares the adapter's base_id (when it has one) with the pack's identity; a mismatch names both.
bool check_base(const Adapter& ad, const std::string& model_path, std::string& err);

}  // namespace bfuzed::lora
