#pragma once
// Writes a new .bfuzed pack in which LoRA adapters are merged into the tensors they adapt. The source pack is read verified (its
// checksum sidecar), every other tensor and expert is copied bit for bit, the merged ones are re-encoded in their own codec, and the
// result is re-read from the disk and verified before it gets its name (the same rules as the packer's own output).
#include "lora/lora_adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::lora {
struct BakeReport {
    uint64_t dense_merged = 0;
    uint64_t experts_merged = 0;
    uint64_t bytes_written = 0;
    double seconds = 0;
};

// `dst` is created with its own checksums, in the file and beside it. `progress` false silences the per-layer lines.
// `src_sidecar`: where the checksums of `src` are (empty = in the file, else "<src>.f16sum").
bool bake_pack(const std::string& src, const std::string& dst, const std::vector<Adapter>& adapters, bool progress, BakeReport& rep,
               std::string& err, const std::string& src_sidecar = std::string());

// Names the derived pack: a short hex key of the source pack's identity and every adapter's files and scale.
std::string bake_key(const std::string& src, const std::vector<Adapter>& adapters, std::string& err);

// Where the engine keeps (and looks for) the merged pack of these adapters: <cache_dir>\<model stem>.lora-<key>.bfuzed
// (cache_dir empty = "lora_cache" next to the model file). Empty string with `err` when an adapter file cannot be read.
std::string cached_pack_path(const std::string& model_path, const std::string& cache_dir, const std::vector<Adapter>& adapters, std::string& err);

}  // namespace bfuzed::lora
