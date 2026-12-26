#include "lora/lora_adapter.hpp"

#include "grammar/json_value.hpp"
#include "lora/lora_file.hpp"
#include "lora/lora_gguf.hpp"
#include "weights/f16sum.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <thread>

#pragma fp_contract(off)

namespace bfuzed::lora {
namespace fs = std::filesystem;
using grammar::JsonReader;
using grammar::JsonValue;

namespace {
constexpr uint32_t kExpertsPerLayer = 256;
constexpr uint32_t kGateUpOut = 1024, kGateUpIn = 2048, kDownOut = 2048, kDownIn = 512, kInter = 512;

bool read_file(const fs::path& p, std::string& out, std::string& err) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { err = "cannot open '" + p.string() + "'"; return false; }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

struct StTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0, end = 0;   // relative to the data section
};

struct StFile {
    std::string path;
    uint64_t data_start = 0;
    std::vector<std::pair<std::string, StTensor>> tensors;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary);
        if (!f) { err = "cannot open '" + p + "'"; return false; }
        uint8_t len8[8];
        if (!f.read(reinterpret_cast<char*>(len8), 8)) { err = "'" + p + "': not a safetensors file"; return false; }
        uint64_t hl = 0;
        for (int i = 7; i >= 0; --i) hl = (hl << 8) | len8[i];
        if (hl == 0 || hl > (1ull << 28)) { err = "'" + p + "': bad safetensors header length"; return false; }
        std::string js(hl, '\0');
        if (!f.read(js.data(), static_cast<std::streamsize>(hl))) { err = "'" + p + "': truncated safetensors header"; return false; }
        JsonValue root;
        std::string jerr;
        if (!JsonReader::parse(js, root, jerr) || !root.is(JsonValue::Type::Object)) { err = "'" + p + "': " + (jerr.empty() ? "bad header" : jerr); return false; }
        data_start = 8 + hl;
        for (const auto& m : root.members) {
            if (m.first == "__metadata__") continue;
            const JsonValue& t = m.second;
            const JsonValue* dt = t.get("dtype");
            const JsonValue* sh = t.get("shape");
            const JsonValue* of = t.get("data_offsets");
            if (!dt || !sh || !of || of->items.size() != 2) { err = "'" + p + "': malformed tensor entry '" + m.first + "'"; return false; }
            StTensor st;
            st.dtype = dt->s;
            for (const auto& d : sh->items) st.shape.push_back(static_cast<uint64_t>(d.as_int()));
            st.begin = static_cast<uint64_t>(of->items[0].as_int());
            st.end = static_cast<uint64_t>(of->items[1].as_int());
            tensors.emplace_back(m.first, std::move(st));
        }
        return true;
    }

    // Reads a 2-D float tensor as FP32 (BF16, F16 and F32 are exact in FP32).
    bool read_f32(const std::string& name, const StTensor& t, std::vector<float>& out, uint64_t& rows, uint64_t& cols, std::string& err) const {
        if (t.shape.size() != 2) { err = "adapter tensor '" + name + "' is not 2-D"; return false; }
        rows = t.shape[0];
        cols = t.shape[1];
        uint64_t esz = 0;
        if (t.dtype == "BF16" || t.dtype == "F16") esz = 2;
        else if (t.dtype == "F32") esz = 4;
        else { err = "adapter tensor '" + name + "' has dtype '" + t.dtype + "' (BF16, F16 and F32 are supported)"; return false; }
        if (t.end < t.begin || t.end - t.begin != rows * cols * esz) { err = "adapter tensor '" + name + "': byte range does not match its shape"; return false; }
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open '" + path + "'"; return false; }
        std::vector<uint8_t> raw(t.end - t.begin);
        f.seekg(static_cast<std::streamoff>(data_start + t.begin));
        if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) { err = "adapter tensor '" + name + "': truncated file"; return false; }
        out.resize(rows * cols);
        for (uint64_t i = 0; i < rows * cols; ++i) {
            if (esz == 4) std::memcpy(&out[i], raw.data() + 4 * i, 4);
            else {
                uint16_t h;
                std::memcpy(&h, raw.data() + 2 * i, 2);
                out[i] = (t.dtype == "BF16") ? bf16_to_f32(h) : f16_to_f32(h);
            }
        }
        return true;
    }
};

struct Config {
    double alpha = 0;
    uint32_t r = 0;
    bool rslora = false;
    std::vector<std::pair<std::string, double>> rank_pattern, alpha_pattern;
};

bool json_flag(const JsonValue& root, const char* key, std::string& err, bool& out) {
    const JsonValue* v = root.get(key);
    out = false;
    if (!v || v->is(JsonValue::Type::Null)) return true;
    if (!v->is(JsonValue::Type::Bool)) { err = std::string("adapter_config.json: '") + key + "' is not a boolean"; return false; }
    out = v->b;
    return true;
}

bool parse_config(const std::string& text, Config& cfg, std::string& err) {
    JsonValue root;
    std::string jerr;
    if (!JsonReader::parse(text, root, jerr) || !root.is(JsonValue::Type::Object)) { err = "adapter_config.json: " + (jerr.empty() ? std::string("not an object") : jerr); return false; }
    if (const JsonValue* pt = root.get("peft_type"); pt && pt->is(JsonValue::Type::String) && pt->s != "LORA") {
        err = "adapter_config.json: peft_type is '" + pt->s + "', only LORA is supported";
        return false;
    }
    bool dora, fan, lbias;
    if (!json_flag(root, "use_dora", err, dora) || !json_flag(root, "fan_in_fan_out", err, fan) || !json_flag(root, "lora_bias", err, lbias) ||
        !json_flag(root, "use_rslora", err, cfg.rslora)) return false;
    if (dora) { err = "adapter_config.json: use_dora is not supported"; return false; }
    if (fan) { err = "adapter_config.json: fan_in_fan_out is not supported"; return false; }
    if (lbias) { err = "adapter_config.json: lora_bias is not supported"; return false; }
    if (const JsonValue* b = root.get("bias"); b && b->is(JsonValue::Type::String) && b->s != "none") {
        err = "adapter_config.json: bias '" + b->s + "' is not supported (only 'none')";
        return false;
    }
    if (const JsonValue* ms = root.get("modules_to_save"); ms && !ms->is(JsonValue::Type::Null) && !(ms->is(JsonValue::Type::Array) && ms->items.empty())) {
        err = "adapter_config.json: modules_to_save is not supported (the adapter carries full tensors)";
        return false;
    }
    const JsonValue* r = root.get("r");
    const JsonValue* a = root.get("lora_alpha");
    if (!r || !r->is(JsonValue::Type::Number) || r->as_int() <= 0) { err = "adapter_config.json: 'r' is missing"; return false; }
    if (!a || !a->is(JsonValue::Type::Number)) { err = "adapter_config.json: 'lora_alpha' is missing"; return false; }
    cfg.r = static_cast<uint32_t>(r->as_int());
    cfg.alpha = a->as_double();
    for (const char* key : {"rank_pattern", "alpha_pattern"}) {
        const JsonValue* p = root.get(key);
        if (!p || p->is(JsonValue::Type::Null)) continue;
        if (!p->is(JsonValue::Type::Object)) { err = std::string("adapter_config.json: '") + key + "' is not an object"; return false; }
        auto& dst = std::string(key) == "rank_pattern" ? cfg.rank_pattern : cfg.alpha_pattern;
        for (const auto& m : p->members) {
            if (!m.second.is(JsonValue::Type::Number)) { err = std::string("adapter_config.json: ") + key + " entry '" + m.first + "' is not a number"; return false; }
            dst.emplace_back(m.first, m.second.as_double());
        }
    }
    return true;
}

// PEFT's rule: the first pattern key that equals the module name or matches ".*\.KEY".
bool pattern_value(const std::vector<std::pair<std::string, double>>& pat, const std::string& module, double& v) {
    for (const auto& kv : pat) {
        bool hit = module == kv.first;
        if (!hit) {
            try { hit = std::regex_match(module, std::regex(".*\\." + kv.first)); } catch (const std::regex_error&) { hit = false; }
        }
        if (hit) { v = kv.second; return true; }
    }
    return false;
}

std::string strip_prefix(std::string m) {
    static const char* kPeft = "base_model.model.";
    if (m.rfind(kPeft, 0) == 0) m.erase(0, std::strlen(kPeft));
    if (m.rfind("model.layers.", 0) == 0) m.insert(6, "language_model.");   // text-only checkpoints name the language model "model"
    return m;
}

}  // namespace

bool parse_spec(const std::string& arg, LoraSpec& out, std::string& err) {
    out = LoraSpec{};
    if (arg.empty()) { err = "--lora: empty value"; return false; }
    const size_t c = arg.rfind(':');
    if (c == std::string::npos || c < 2) { out.path = arg; return true; }   // no scale, or a drive letter
    const std::string tail = arg.substr(c + 1);
    char* end = nullptr;
    const double s = std::strtod(tail.c_str(), &end);
    if (tail.empty() || end != tail.c_str() + tail.size() || !std::isfinite(s)) {
        err = "--lora '" + arg + "': the part after ':' must be a number (the scale)";
        return false;
    }
    out.path = arg.substr(0, c);
    out.scale = s;
    return true;
}

bool resolve_module(const std::string& module, Target& out, std::string& err) {
    out = Target{};
    static const std::regex dense_re(
        R"(^(model\.language_model|mtp)\.layers\.(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|self_attn\.indexer\.index_qk_proj|)"
        R"(linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|ple\.value_proj|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)|)"
        R"(mlp\.gate|mlp\.shared_expert_gate)$)");
    static const std::regex expert_re(
        R"(^(model\.language_model|mtp)\.layers\.(\d+)\.mlp\.experts(?:\.(\d+)\.(gate_proj|up_proj|down_proj)|\.(gate_up_proj|down_proj)|(?:\.base_layer)*)$)");
    std::smatch m;
    auto layer_ok = [&](const std::string& root, int layer, std::string& e) {
        if (root == "mtp") {
            if (layer != 0) { e = "unsupported LoRA target '" + module + "': the MTP block has one layer"; return false; }
        } else if (layer < 0 || layer >= 40) {
            e = "unsupported LoRA target '" + module + "': layer " + std::to_string(layer) + " does not exist (0..39)";
            return false;
        }
        return true;
    };
    if (module == "lm_head" || module == "mtp.fc_embedding" || module == "mtp.fc_hidden" || module == "model.language_model.embed_tokens") {
        out.kind = TargetKind::Dense;
        out.tensor = module + ".weight";
        return true;
    }
    if (std::regex_match(module, m, dense_re)) {
        const int layer = std::atoi(m[2].str().c_str());
        if (!layer_ok(m[1].str(), layer, err)) return false;
        out.kind = TargetKind::Dense;
        out.tensor = module + ".weight";
        return true;
    }
    if (std::regex_match(module, m, expert_re)) {
        const int layer = std::atoi(m[2].str().c_str());
        if (!layer_ok(m[1].str(), layer, err)) return false;
        out.expert_layer = m[1].str() == "mtp" ? 40 : layer;
        if (m[3].matched) {
            const int e = std::atoi(m[3].str().c_str());
            if (e < 0 || e >= static_cast<int>(kExpertsPerLayer)) { err = "unsupported LoRA target '" + module + "': expert " + std::to_string(e) + " does not exist (0..255)"; return false; }
            out.expert = e;
            const std::string k = m[4].str();
            out.kind = k == "gate_proj" ? TargetKind::ExpertGate : k == "up_proj" ? TargetKind::ExpertUp : TargetKind::ExpertDown;
        } else if (m[5].matched) {
            out.kind = m[5].str() == "gate_up_proj" ? TargetKind::FusedGateUp : TargetKind::FusedDown;
        } else {
            out.kind = TargetKind::FusedAuto;
        }
        return true;
    }
    err = "unsupported LoRA target '" + module +
          "' (supported: attention q/k/v/o and indexer projections, GDN in_proj_qkv/z/a/b and out_proj, shared expert gate/up/down, "
          "router, ple.value_proj, lm_head, embed_tokens, routed experts N.gate_proj/up_proj/down_proj or the fused gate_up_proj/down_proj parameters)";
    return false;
}

bool load_peft_adapter(const LoraSpec& spec, Adapter& out, std::string& err) {
    out = Adapter{};
    out.path = spec.path;
    out.user_scale = spec.scale;
    out.format = AdapterFormat::Peft;

    fs::path st_path, cfg_path;
    std::error_code ec;
    const fs::path p(spec.path);
    if (fs::is_directory(p, ec)) {
        st_path = p / "adapter_model.safetensors";
        cfg_path = p / "adapter_config.json";
    } else if (fs::is_regular_file(p, ec)) {
        st_path = p;
        cfg_path = p.parent_path() / "adapter_config.json";
    } else {
        err = "--lora '" + spec.path + "': no such file or directory";
        return false;
    }
    if (!fs::is_regular_file(st_path, ec)) { err = "--lora '" + spec.path + "': '" + st_path.string() + "' not found"; return false; }
    if (!fs::is_regular_file(cfg_path, ec)) { err = "--lora '" + spec.path + "': '" + cfg_path.string() + "' not found"; return false; }

    out.weights_file = st_path.string();
    out.config_file = cfg_path.string();
    std::string cfg_text;
    Config cfg;
    if (!read_file(cfg_path, cfg_text, err) || !parse_config(cfg_text, cfg, err)) return false;
    StFile st;
    if (!st.open(st_path.string(), err)) return false;

    static const std::regex key_re(R"(^(.*)\.lora_([AB])(?:\.[^.]+)?\.weight$)");
    std::map<std::string, std::pair<const StTensor*, const StTensor*>> pairs;   // module -> {A, B}
    std::vector<std::string> order;
    for (const auto& kv : st.tensors) {
        std::smatch m;
        if (!std::regex_match(kv.first, m, key_re)) {
            err = "adapter tensor '" + kv.first + "' is not a LoRA A / B matrix (embedding adapters, DoRA magnitudes and biases are not supported)";
            return false;
        }
        const std::string mod = strip_prefix(m[1].str());
        auto it = pairs.find(mod);
        if (it == pairs.end()) { it = pairs.emplace(mod, std::make_pair(nullptr, nullptr)).first; order.push_back(mod); }
        (m[2].str() == "A" ? it->second.first : it->second.second) = &kv.second;
    }
    if (order.empty()) { err = "--lora '" + spec.path + "': no LoRA tensors"; return false; }

    for (const std::string& mod : order) {
        const auto& pr = pairs[mod];
        if (!pr.first || !pr.second) { err = "adapter module '" + mod + "' has only one of lora_A / lora_B"; return false; }
        Module m;
        m.name = mod;
        if (!resolve_module(mod, m.target, err)) return false;
        std::vector<float> a, b;
        uint64_t ar, ac, br, bc;
        if (!st.read_f32(mod + ".lora_A", *pr.first, a, ar, ac, err) || !st.read_f32(mod + ".lora_B", *pr.second, b, br, bc, err)) return false;
        // Rank and alpha for this module: the per-module patterns win over the global values.
        double rk = cfg.r, alpha = cfg.alpha;
        pattern_value(cfg.rank_pattern, mod, rk);
        pattern_value(cfg.alpha_pattern, mod, alpha);
        if (rk < 1 || rk != std::floor(rk)) { err = "adapter module '" + mod + "': invalid rank in the config"; return false; }

        const bool fused = m.target.kind == TargetKind::FusedGateUp || m.target.kind == TargetKind::FusedDown || m.target.kind == TargetKind::FusedAuto;
        m.n_experts = fused ? kExpertsPerLayer : 1;
        m.r = static_cast<uint32_t>(rk);
        m.in = static_cast<uint32_t>(ac);
        m.out = static_cast<uint32_t>(br);
        if (ar != static_cast<uint64_t>(m.n_experts) * m.r || bc != ar) {
            err = "adapter module '" + mod + "': lora_A is [" + std::to_string(ar) + ", " + std::to_string(ac) + "], lora_B is [" + std::to_string(br) + ", " +
                  std::to_string(bc) + "], the config rank is " + std::to_string(m.r) + (fused ? " per expert x 256 experts" : "");
            return false;
        }
        if (m.target.kind == TargetKind::FusedAuto) {
            if (m.in == kGateUpIn && m.out == kGateUpOut) m.target.kind = TargetKind::FusedGateUp;
            else if (m.in == kDownIn && m.out == kDownOut) m.target.kind = TargetKind::FusedDown;
            if (m.target.kind != TargetKind::FusedAuto) {   // the module gets the name that says which parameter it is (and that a BFuzed file can resolve again)
                const std::string tail = ".base_layer";
                while (m.name.size() > tail.size() && m.name.compare(m.name.size() - tail.size(), tail.size(), tail) == 0) m.name.erase(m.name.size() - tail.size());
                m.name += m.target.kind == TargetKind::FusedGateUp ? ".gate_up_proj" : ".down_proj";
            } else { err = "adapter module '" + mod + "': the matrices [" + std::to_string(m.out) + " x " + std::to_string(m.in) + "] fit neither the experts' gate_up (1024 x 2048) nor down (2048 x 512)"; return false; }
        }
        m.alpha = alpha;
        m.rslora = cfg.rslora;
        m.scale = module_scale(spec.scale, alpha, m.r, cfg.rslora);
        m.a = std::move(a);
        m.b = std::move(b);
        if (!check_module(m, err)) return false;
        out.modules.push_back(std::move(m));
    }
    out.prov.source_name = fs::path(out.weights_file).filename().string();
    out.prov.source_format = "peft";
    out.prov.file_alpha = cfg.alpha;
    return true;
}

const char* format_name(AdapterFormat f) {
    switch (f) {
        case AdapterFormat::Peft: return "PEFT";
        case AdapterFormat::Gguf: return "GGUF";
        case AdapterFormat::BFuzed: return "BFuzed";
    }
    return "?";
}

bool check_module(const Module& m, std::string& err) {
    const std::string who = "adapter module '" + m.name + "': ";
    const auto k = m.target.kind;
    const bool fused = k == TargetKind::FusedGateUp || k == TargetKind::FusedDown;
    if (k == TargetKind::FusedAuto) { err = who + "the target is unresolved"; return false; }
    if (m.r == 0 || m.in == 0 || m.out == 0) { err = who + "empty matrix"; return false; }
    if (m.n_experts != (fused ? kExpertsPerLayer : 1u)) { err = who + "expert count " + std::to_string(m.n_experts) + " does not fit the target"; return false; }
    if (m.a.size() != static_cast<size_t>(m.n_experts) * m.r * m.in || m.b.size() != static_cast<size_t>(m.out) * m.n_experts * m.r) {
        err = who + "A holds " + std::to_string(m.a.size()) + " and B " + std::to_string(m.b.size()) + " values, the shapes (rank " + std::to_string(m.r) + ", in " +
              std::to_string(m.in) + ", out " + std::to_string(m.out) + ") need " + std::to_string(static_cast<size_t>(m.n_experts) * m.r * m.in) + " and " +
              std::to_string(static_cast<size_t>(m.out) * m.n_experts * m.r);
        return false;
    }
    if (!std::isfinite(m.scale)) { err = who + "the scale is not finite"; return false; }
    const uint32_t want_in = (k == TargetKind::ExpertDown || k == TargetKind::FusedDown) ? kDownIn : (k == TargetKind::Dense) ? m.in : kGateUpIn;
    const uint32_t want_out = (k == TargetKind::ExpertGate || k == TargetKind::ExpertUp) ? kInter
                              : (k == TargetKind::ExpertDown || k == TargetKind::FusedDown) ? kDownOut
                              : k == TargetKind::FusedGateUp ? kGateUpOut : m.out;
    if (m.in != want_in || m.out != want_out) {
        err = who + std::to_string(m.out) + " x " + std::to_string(m.in) + " does not fit the routed expert block (" + std::to_string(want_out) + " x " + std::to_string(want_in) + ")";
        return false;
    }
    return true;
}

bool detect_format(const std::string& path, AdapterFormat& out, std::string& err) {
    std::error_code ec;
    const fs::path p(path);
    if (fs::is_directory(p, ec)) { out = AdapterFormat::Peft; return true; }
    if (!fs::is_regular_file(p, ec)) { err = "--lora '" + path + "': no such file or directory"; return false; }
    std::ifstream f(path, std::ios::binary);
    uint8_t head[16] = {};
    if (!f || (!f.read(reinterpret_cast<char*>(head), sizeof(head)) && f.gcount() < 9)) { err = "--lora '" + path + "': cannot read the file or it is too short to be an adapter"; return false; }
    if (std::memcmp(head, "GGUF", 4) == 0) { out = AdapterFormat::Gguf; return true; }
    if (std::memcmp(head, "F16LORA\0", 8) == 0) { out = AdapterFormat::BFuzed; return true; }
    uint64_t hl = 0;
    for (int i = 7; i >= 0; --i) hl = (hl << 8) | head[i];
    if (hl > 0 && hl < (1ull << 28) && head[8] == '{') { out = AdapterFormat::Peft; return true; }
    err = "--lora '" + path + "': not a LoRA adapter (expected a PEFT directory or safetensors file, a llama.cpp GGUF LoRA, or a BFuzed adapter file)";
    return false;
}

bool load_adapter(const LoraSpec& spec, Adapter& out, std::string& err) {
    AdapterFormat f;
    if (!detect_format(spec.path, f, err)) return false;
    switch (f) {
        case AdapterFormat::Gguf: return load_gguf_adapter(spec, out, err);
        case AdapterFormat::BFuzed: return load_bfuzed_adapter(spec, out, err);
        case AdapterFormat::Peft: return load_peft_adapter(spec, out, err);
    }
    return false;
}

std::string Adapter::content_key() const {
    uint32_t h1 = 0x13579BDFu, h2 = 0x2468ACE0u;
    auto mix = [&](const void* d, size_t n) {
        h1 = crc32c(d, n, h1);
        h2 = crc32c(d, n, h2 ^ 0x9E3779B9u);
    };
    for (const Module& m : modules) {
        mix(m.name.data(), m.name.size());
        const uint32_t dims[4] = {m.r, m.in, m.out, m.n_experts};
        mix(dims, sizeof(dims));
        mix(&m.scale, sizeof(m.scale));
        mix(m.a.data(), m.a.size() * sizeof(float));
        mix(m.b.data(), m.b.size() * sizeof(float));
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%08x%08x", h1, h2);
    return buf;
}

std::string Adapter::describe() const {
    uint32_t rmin = ~0u, rmax = 0;
    size_t dense = 0, per_expert = 0, fused = 0;
    for (const Module& m : modules) {
        rmin = std::min(rmin, m.r);
        rmax = std::max(rmax, m.r);
        if (m.target.kind == TargetKind::Dense) ++dense;
        else if (m.n_experts > 1) ++fused;
        else ++per_expert;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), " [%s]: %zu modules (dense %zu, routed-expert %zu, fused-expert %zu), rank %u..%u, scale %g", format_name(format),
                  modules.size(), dense, per_expert, fused, rmin, rmax, user_scale);
    return path + buf;
}

namespace {
void merge_rows(uint16_t* w, uint32_t cols, uint32_t row_begin, uint32_t row_end, const std::vector<Piece>& pieces) {
    std::vector<float> sum(cols), delta(cols);
    std::vector<uint8_t> touched(cols);
    std::vector<const Piece*> active;
    for (uint32_t i = row_begin; i < row_end; ++i) {
        active.clear();
        for (const Piece& p : pieces)
            if (i >= p.row0 && i < p.row0 + p.mod->out) active.push_back(&p);
        if (active.empty()) continue;
        uint16_t* wr = w + static_cast<size_t>(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) sum[j] = bf16_to_f32(wr[j]);
        std::fill(touched.begin(), touched.end(), uint8_t{0});
        for (const Piece* p : active) {
            const Module& m = *p->mod;
            const uint32_t li = i - p->row0;
            const size_t width = static_cast<size_t>(m.n_experts) * m.r;
            std::fill(delta.begin(), delta.end(), 0.0f);
            for (uint32_t k = 0; k < m.r; ++k) {
                const size_t arow = m.n_experts == 1 ? k : static_cast<size_t>(p->expert) * m.r + k;
                const size_t bcol = m.n_experts == 1 ? k : static_cast<size_t>(k) * m.n_experts + p->expert;
                const float bk = m.b[static_cast<size_t>(li) * width + bcol];
                const float* a = m.a.data() + arow * m.in;
                for (uint32_t j = 0; j < cols; ++j) delta[j] = delta[j] + bk * a[j];
            }
            for (uint32_t j = 0; j < cols; ++j) {
                const float t = delta[j] * m.scale;
                if (t != 0.0f) { sum[j] = sum[j] + t; touched[j] = 1; }
            }
        }
        for (uint32_t j = 0; j < cols; ++j)
            if (touched[j]) wr[j] = f32_to_bf16_rne(sum[j]);
    }
}

}  // namespace

bool merge_into(uint16_t* w, uint32_t rows, uint32_t cols, const std::vector<Piece>& pieces, unsigned threads, std::string& err) {
    for (const Piece& p : pieces) {
        if (!p.mod || p.mod->in != cols || p.row0 + p.mod->out > rows || p.expert >= p.mod->n_experts) {
            err = "LoRA module '" + (p.mod ? p.mod->name : std::string("?")) + "' does not fit the tensor it adapts";
            return false;
        }
    }
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::min<unsigned>(threads, std::max(1u, rows));
    if (threads == 1) {
        merge_rows(w, cols, 0, rows, pieces);
        return true;
    }
    std::vector<std::thread> pool;
    const uint32_t chunk = (rows + threads - 1) / threads;
    for (unsigned t = 0; t < threads; ++t) {
        const uint32_t b = t * chunk, e = std::min(rows, b + chunk);
        if (b >= e) break;
        pool.emplace_back([&, b, e] { merge_rows(w, cols, b, e, pieces); });
    }
    for (auto& th : pool) th.join();
    return true;
}

}  // namespace bfuzed::lora
