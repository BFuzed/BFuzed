#pragma once
// Start-up side of --lora: reads the adapters, checks them against the model file, and decides how they are merged.
//   Dense targets only    the plan is handed to the model loader, which merges each tensor while it reads it (LoadedModel::lora_plan).
//   Routed-expert targets the experts live in the model file and are read by every memory tier from there, so the adapters are merged
//                         into a derived pack (lora/lora_bake.hpp) that is built once and kept in the cache directory; the engine
//                         then runs on that pack and the loader has nothing left to merge.
#include "lora/lora_adapter.hpp"
#include "lora/lora_merge.hpp"

#include <memory>
#include <string>
#include <vector>

namespace bfuzed::lora {
struct LoraSet {
    std::vector<Adapter> adapters;
    MergePlan plan;             // what the loader still has to merge (empty when everything is in the merged pack)
    std::string identity;       // names the adapters and scales; part of every cache key that depends on the weights
    std::string merged_pack;    // the pack the engine runs on when routed experts were merged (else empty)
};

// `model_path` is replaced by the merged pack and `model_sidecar` emptied (the pack carries its checksums) when the adapters touch routed experts.
// `cache_dir` empty = "lora_cache" next to the model file. Prints what it does (and what it costs) on stderr.
bool prepare_lora(const std::vector<std::string>& specs, const std::string& cache_dir, std::string& model_path, std::string& model_sidecar,
                  std::shared_ptr<LoraSet>& out, std::string& err);

}  // namespace bfuzed::lora
