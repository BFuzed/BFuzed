#pragma once
// Pack-file integrity. Host only, no CUDA. Shared by the loader and the tools that write model files.
//
// The checksums of a model file are one block:
//   F16SumHeader | u32 dense_crc[n_dense] | u32 expert_crc[n_experts] | u8 manifest[32]
// dense_crc[i]  = CRC32C of the byte_len STORED bytes of dense entry i
// expert_crc[g] = CRC32C of the total_bytes slot of expert entry g (padding included: it is what gets loaded)
// manifest      = SHA-256 of everything before it (the file-level hash; damaged checksums are rejected)
// The header also pins the model's header and both tables (CRC32C) and its size, so the checksums of another file are rejected.
//
// The block lies at the end of the model file itself (BFuzedHeader::sums_offset). There a file with experts has two more things behind it:
//   u8 padding[n_experts] | u8 sha256[32] of the whole block before it
// padding[g]    = 1: the bytes behind the blobs of expert g, up to the end of its slot, are zero; 2: they are not
// A model file without the block has it beside it as `<m>.bfuzed.f16sum`. A file with it may have that one too, for readers that know no other.
#include "../bfuzed_format.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
uint32_t crc32c(const void* data, size_t len, uint32_t crc = 0);   // incremental: crc32c(b, crc32c(a)) == crc32c(a+b)
void sha256(const void* data, size_t len, uint8_t out[32]);        // len < 4 GiB

struct F16SumHeader {
    char magic[8];               // "F16SUM01"
    uint32_t version;            // 1
    uint32_t n_dense;
    uint32_t n_experts;
    uint32_t header_crc;         // CRC32C of BFuzedHeader
    uint32_t expert_table_crc;
    uint32_t dense_table_crc;
    uint64_t model_bytes;        // size of the model file, with the block when it lies inside
    uint64_t bare_bytes;         // of a file with the block inside: its size without it; else 0
    uint8_t reserved[16];
};
static_assert(sizeof(F16SumHeader) == 64, "F16SumHeader must be 64 bytes");

struct F16Sums {
    F16SumHeader hdr{};
    std::vector<uint32_t> dense;
    std::vector<uint32_t> experts;
    uint8_t manifest[32]{};      // filled by save() and load()
    std::vector<uint8_t> padding;   // [n_experts] as in the block of a model file; empty when they came from a .f16sum
    bool inside = false;         // load() found them in the model file itself

    bool empty() const { return dense.empty() && experts.empty(); }
    // Records the identity of the model file (header, tables, size) and sizes the CRC arrays.
    void set_identity(const BFuzedHeader& h, const std::vector<BFuzedExpertEntry>& et,
                      const std::vector<BFuzedDenseEntry>& dt, uint64_t model_bytes);
    bool matches(const BFuzedHeader& h, const std::vector<BFuzedExpertEntry>& et,
                 const std::vector<BFuzedDenseEntry>& dt, uint64_t model_bytes, std::string& err) const;
    bool save(const std::string& path, std::string& err);   // a .f16sum
    // `path`: a .f16sum, or a model file that carries its checksums. Rejects a bad magic, size or manifest hash.
    bool load(const std::string& path, std::string& err);

private:
    std::vector<uint8_t> bytes();                           // of a .f16sum; fills `manifest`
    bool parse(const uint8_t* b, size_t n, const std::string& name, std::string& err);
    friend bool f16sum_attach(const std::string&, F16Sums&, const std::string&, std::string&);
};

// Where the checksums of a model file are when nobody names a place: in the file itself when it carries them, else beside it.
bool f16sum_inside(const std::string& model_path);
inline std::string f16sum_default_path(const std::string& model_path) { return model_path + ".f16sum"; }
inline std::string f16sum_path(const std::string& model_path) { return f16sum_inside(model_path) ? model_path : f16sum_default_path(model_path); }
inline std::string f16sum_stamp_path(const std::string& sum_path) { return sum_path + ".ok"; }

// Puts checksums into their model file. `sums` are those of the file as it is, its bytes checked against them, with `padding`; they become those of the changed file. The block is written and flushed before the
// header names it, and both are read again around the file cache. `sum_path`: a .f16sum to write anew, "" = none.
// While a file changes, "<model>.undo" (F16Undo) keeps its old header, size and .f16sum: after a crash f16sum_undo() goes back to them. False: the file is as it was, or `err` says that it is not.
bool f16sum_attach(const std::string& model_path, F16Sums& sums, const std::string& sum_path, std::string& err);
inline std::string f16sum_undo_path(const std::string& model_path) { return model_path + ".undo"; }
struct F16Undo {
    char magic[8];               // "F16UNDO1"
    uint64_t model_bytes;
    uint32_t path_bytes;         // behind this struct: the path of the .f16sum (none: it does not change), ...
    uint32_t sums_bytes;         // ... what it held (nothing: there was none), and a SHA-256 of all that
    BFuzedHeader header;
};
static_assert(sizeof(F16Undo) == 24 + sizeof(BFuzedHeader));

// 1: the bytes of an expert's slot behind its two blobs are zero; 2: they are not (F16Sums::padding).
uint8_t f16_padding(const BFuzedExpertEntry& e, const uint8_t* slot);

bool f16_file_identity(const std::string& path, uint64_t& bytes, uint64_t& mtime);

// One stored byte range of the model file and the CRC it must have.
struct F16Range {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t crc = 0;
    uint32_t index = 0;          // dense index or expert gid
    bool expert = false;
};
std::string f16_range_label(const F16Range& r, const std::vector<BFuzedDenseEntry>& dt);

// Streams every range from the file with `threads` readers; false on the first mismatch or I/O error.
bool f16_verify_ranges(const std::string& path, const std::vector<F16Range>& ranges, const std::vector<BFuzedDenseEntry>& dt,
                       int threads, std::string& err);

// "Experts of this exact file were verified" cache: keyed by (size, mtime, header CRC, manifest hash).
struct F16Stamp {
    char magic[8];               // "F16OK001"
    uint64_t model_bytes;
    uint64_t model_mtime;
    uint32_t header_crc;
    uint32_t reserved;
    uint8_t manifest[32];
};
bool f16_stamp_valid(const std::string& stamp_path, uint64_t model_bytes, uint64_t mtime, const F16Sums& sums);
bool f16_stamp_write(const std::string& stamp_path, uint64_t model_bytes, uint64_t mtime, const F16Sums& sums);

}  // namespace bfuzed
