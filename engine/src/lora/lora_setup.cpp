#include "lora/lora_setup.hpp"

#include "cache/load_progress.hpp"
#include "lora/lora_bake.hpp"
#include "lora/lora_file.hpp"
#include "platform/file_facts.hpp"
#include "weights/f16sum.hpp"
#include "util/console.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace bfuzed::lora {
namespace {
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

bool prepare_lora(const std::vector<std::string>& specs, const std::string& cache_dir, std::string& model_path, std::string& model_sidecar,
                  std::shared_ptr<LoraSet>& out, std::string& err) {
    namespace fs = std::filesystem;
    auto set = std::make_shared<LoraSet>();
    const double t0 = now_s();
    set->adapters.resize(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        LoraSpec spec;
        if (!parse_spec(specs[i], spec, err) || !load_adapter(spec, set->adapters[i], err)) return false;
        const Adapter& a = set->adapters[i];
        console::detail("  [lora] adapter '%s'%s\n", a.path.c_str(), console::ours(a.describe().substr(a.path.size())));
    }
    BFuzedHeader hdr{};
    std::vector<BFuzedDenseEntry> dense;
    if (!read_pack_tables(model_path, hdr, dense, err)) return false;
    for (const Adapter& ad : set->adapters)
        if (!check_base(ad, model_path, err)) return false;
    MergePlan full;
    if (!full.build(set->adapters, dense, hdr.n_expert_layers, err)) return false;
    if (full.empty()) { err = "--lora: the adapters change no tensor of the model"; return false; }
    for (const BFuzedDenseEntry& t : dense)
        if (const std::string name(t.name, strnlen(t.name, sizeof t.name)); t.codec_id == kCodecBFuzedQ && full.dense_pieces(name)) { err = "--lora: the adapter changes '" + name + "', which this level of the model keeps compressed. Use it with BFuzed16."; return false; }
    if (full.touches_experts() && header_level(hdr.level) != kLevelLossless) { err = "--lora: the adapter changes experts, which this level of the model keeps compressed. Use it with BFuzed16."; return false; }
    set->identity = bake_key(model_path, set->adapters, err);
    if (set->identity.empty()) return false;

    if (!full.touches_experts()) {
        set->plan = std::move(full);
        console::detail("  [lora] %zu dense tensors are merged while the model loads (%.2f s to read the adapters)\n", set->plan.dense_tensors(), now_s() - t0);
        out = std::move(set);
        return true;
    }

    // Routed experts: build (or reuse) the merged pack.
    const fs::path pack = cached_pack_path(model_path, cache_dir, set->adapters, err);
    if (pack.empty()) return false;
    std::error_code ec;
    fs::create_directories(pack.parent_path(), ec);
    if (ec) { err = "cannot create the LoRA cache directory '" + pack.parent_path().string() + "' (" + files::system_error(ec) + ")"; return false; }
    if (fs::is_regular_file(pack, ec) && (f16sum_inside(pack.string()) || fs::is_regular_file(f16sum_default_path(pack.string()), ec))) {
        console::detail("  [lora] routed experts %zu of %zu blocks adapted: reusing the merged pack %s\n", full.expert_slots(), static_cast<size_t>(hdr.n_expert_layers) * hdr.n_experts_per_layer,
                     pack.string().c_str());
    } else {
        console::detail("  [lora] %zu routed experts and %zu dense tensors are adapted: %s\n", full.expert_slots(), full.dense_tensors(), pack.string().c_str());
        console::say("writing a copy of the model with the adapters (first start with them)\n");
        BakeReport rep;
        load_progress::begin(model_path);                     // the page is told how far this is, and a start that is stopped ends here
        load_progress::up_to(0.7);                            // written; checked up to 0.8 (bake_pack); the load behind it is the rest of the bar
        const bool made = bake_pack(model_path, pack.string(), set->adapters, true, rep, err, model_sidecar);
        load_progress::end();
        if (!made) return false;
        console::detail("  [lora] merged: %llu dense tensors, %llu experts\n", static_cast<unsigned long long>(rep.dense_merged), static_cast<unsigned long long>(rep.experts_merged));
        console::say("copy written: %.1f GB in %.0f s\n", rep.bytes_written / 1e9, rep.seconds);
    }
    set->merged_pack = pack.string();
    model_path = set->merged_pack;
    model_sidecar.clear();
    out = std::move(set);
    return true;
}

}  // namespace bfuzed::lora
