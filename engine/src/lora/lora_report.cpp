#include "lora/lora_report.hpp"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "lora/lora_bake.hpp"
#include "lora/lora_file.hpp"
#include "lora/lora_setup.hpp"
#include "util/json_out.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed::lora {
namespace {
namespace fs = std::filesystem;

// The engine's reason as a sentence for the row of an adapter; what only a developer could use of it stays behind in `detail`.
std::string sentence(std::string s) {
    if (s.compare(0, 8, "--lora: ") == 0) s.erase(0, 8);
    const auto has = [&](const char* part) { return s.find(part) != std::string::npos; };
    if (has("unsupported LoRA target") || has("Unsupported LoRA target") || (has("adapter is ") && has("the tensor "))) return "It was made for another model.";
    if (!s.empty()) s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    if (!s.empty() && s.back() != '.') s += ".";
    return s;
}

// Why this adapter cannot be merged into this model file; empty: it can.
std::string refusal(const Adapter& a, const std::string& model, const BFuzedHeader& head, const std::vector<BFuzedDenseEntry>& dense, bool& experts) {
    std::string err;
    if (!check_base(a, model, err)) return err;
    MergePlan plan;
    if (!plan.build({a}, dense, head.n_expert_layers, err)) return err;
    if (plan.empty()) return "It changes no tensor of this model";
    for (const BFuzedDenseEntry& t : dense)
        if (t.codec_id == kCodecBFuzedQ && plan.dense_pieces(std::string(t.name, strnlen(t.name, sizeof t.name)))) return "It changes tensors that this level keeps compressed. Use it with BFuzed16";
    experts = plan.touches_experts();
    return experts && header_level(head.level) != kLevelLossless ? "It changes the experts, which this level keeps compressed. Use it with BFuzed16" : "";
}

}  // namespace

int report_lora(const std::vector<std::string>& words) {
    std::string model, cache;
    std::vector<std::string> specs;
    for (size_t i = 0; i < words.size(); i += 2) {
        const bool value = i + 1 < words.size();
        if (value && words[i] == "--model") model = words[i + 1];
        else if (value && words[i] == "--lora") specs.push_back(words[i + 1]);
        else if (value && words[i] == "--lora-cache-dir") cache = words[i + 1];
        else return std::printf("%s\n", JsonObject()("error", "--check-lora takes --model, --lora and --lora-cache-dir, each with a value").str().c_str()), 2;
    }
    BFuzedHeader head{};
    std::vector<BFuzedDenseEntry> dense;
    std::string err;
    const bool known = read_pack_tables(model, head, dense, err);
    JsonArray list;
    std::vector<Adapter> all;
    bool fits = known && !specs.empty(), experts = false;
    for (const std::string& s : specs) {
        LoraSpec spec;
        Adapter a;
        std::string why;
        std::error_code ec;
        if (!parse_spec(s, spec, why)) spec.path = s;
        else if (!fs::exists(fs::path(spec.path), ec)) why = "This file is not there";
        else if (load_adapter(spec, a, why)) why = known ? refusal(a, model, head, dense, experts) : err;
        else if (why.empty()) why = "This is no adapter";
        fits = fits && why.empty();
        list(JsonObject()("path", spec.path)("ok", why.empty())("why", text_or_null(sentence(why)))("detail", text_or_null(why)));
        if (why.empty()) all.push_back(std::move(a));
    }
    Raw copy{"null"};
    if (fits && experts) {
        const std::string path = cached_pack_path(model, cache, all, err);
        std::error_code ec;
        copy = {JsonObject()("path", path)("there", !path.empty() && fs::is_regular_file(fs::path(path), ec))("bytes", static_cast<uint64_t>(fs::file_size(fs::path(model), ec))).str()};
    }
    std::printf("%s\n", JsonObject()("adapters", list)("fits", fits)("copy", copy).str().c_str());
    return 0;
}

}  // namespace bfuzed::lora
