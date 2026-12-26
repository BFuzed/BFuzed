#include "lora/lora_gguf.hpp"

#include "../bfuzed_format.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>

namespace bfuzed::lora {
namespace fs = std::filesystem;

namespace {
constexpr uint32_t kGgmlF32 = 0, kGgmlF16 = 1, kGgmlBf16 = 30;
constexpr uint64_t kMaxString = 1ull << 28;

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type = 0;
    uint64_t offset = 0;   // relative to the data section
    uint64_t elems() const { uint64_t n = 1; for (uint64_t d : ne) n *= d; return n; }
};

class Cursor {
public:
    explicit Cursor(std::ifstream& f) : f_(f) {}
    bool raw(void* dst, size_t n) { return static_cast<bool>(f_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n))); }
    template <class T> bool get(T& v) { return raw(&v, sizeof(T)); }
    bool str(std::string& s) {
        uint64_t n = 0;
        if (!get(n) || n > kMaxString) return false;
        s.resize(static_cast<size_t>(n));
        return n == 0 || raw(s.data(), static_cast<size_t>(n));
    }
    bool skip(uint64_t n) { f_.seekg(static_cast<std::streamoff>(n), std::ios::cur); return static_cast<bool>(f_); }
    uint64_t pos() { return static_cast<uint64_t>(f_.tellg()); }

private:
    std::ifstream& f_;
};

uint32_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

bool skip_value(Cursor& c, uint32_t type, int depth) {
    if (type == 8) { std::string s; return c.str(s); }
    if (type == 9) {
        uint32_t et = 0;
        uint64_t n = 0;
        if (depth > 2 || !c.get(et) || !c.get(n)) return false;
        if (const uint32_t sz = scalar_size(et)) return c.skip(n * sz);
        for (uint64_t i = 0; i < n; ++i)
            if (!skip_value(c, et, depth + 1)) return false;
        return true;
    }
    const uint32_t sz = scalar_size(type);
    return sz != 0 && c.skip(sz);
}

float elem_to_f32(const uint8_t* p, uint32_t type) {
    if (type == kGgmlF32) { float f; std::memcpy(&f, p, 4); return f; }
    uint16_t h;
    std::memcpy(&h, p, 2);
    return type == kGgmlF16 ? f16_to_f32(h) : bf16_to_f32(h);
}

bool read_floats(std::ifstream& f, uint64_t data_start, uint64_t file_size, const GgufTensor& t, std::vector<float>& out, std::string& err) {
    const uint64_t esz = t.type == kGgmlF32 ? 4 : 2;
    const uint64_t n = t.elems();
    const uint64_t begin = data_start + t.offset;
    if (begin + n * esz > file_size || begin + n * esz < begin) { err = "LoRA tensor '" + t.name + "' data is not within the file (the file is corrupted or incomplete)"; return false; }
    std::vector<uint8_t> raw(static_cast<size_t>(n * esz));
    f.seekg(static_cast<std::streamoff>(begin));
    if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) { err = "LoRA tensor '" + t.name + "': cannot read its data"; return false; }
    out.resize(static_cast<size_t>(n));
    for (size_t i = 0; i < out.size(); ++i) out[i] = elem_to_f32(raw.data() + i * esz, t.type);
    return true;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

}  // namespace

bool map_gguf_tensor(const std::string& name, std::string& module, GgufLayout& layout, std::string& err) {
    layout = GgufLayout::Plain;
    if (name == "token_embd.weight") { module = "model.language_model.embed_tokens"; layout = GgufLayout::Embedding; return true; }
    if (name == "output.weight") { module = "lm_head"; return true; }
    static const std::regex blk_re(R"(^blk\.(\d+)\.([a-z0-9_]+)\.weight$)");
    std::smatch m;
    if (std::regex_match(name, m, blk_re)) {
        const std::string pre = "model.language_model.layers." + m[1].str() + ".";
        const std::string k = m[2].str();
        if (k == "attn_output") { module = pre + "self_attn.o_proj"; return true; }
        if (k == "ssm_out") { module = pre + "linear_attn.out_proj"; return true; }
        if (k == "ffn_down_shexp") { module = pre + "mlp.shared_expert.down_proj"; return true; }
        if (k == "ffn_gate_shexp") { module = pre + "mlp.shared_expert.gate_proj"; return true; }
        if (k == "ffn_up_shexp") { module = pre + "mlp.shared_expert.up_proj"; return true; }
        if (k == "ple_value") { module = pre + "ple.value_proj"; return true; }
        if (k == "ffn_down_exps") { module = pre + "mlp.experts.down_proj"; layout = GgufLayout::FusedExperts; return true; }
    }
    err = "unsupported GGUF LoRA tensor '" + name +
          "' (supported for qwen4exp: blk.N.attn_output, ssm_out, ffn_down_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_exps, ple_value, token_embd, output)";
    return false;
}

bool load_gguf_adapter(const LoraSpec& spec, Adapter& out, std::string& err) {
    out = Adapter{};
    out.path = spec.path;
    out.user_scale = spec.scale;
    out.format = AdapterFormat::Gguf;
    out.weights_file = spec.path;
    const std::string who = "--lora '" + spec.path + "': ";
    std::ifstream f(spec.path, std::ios::binary | std::ios::ate);
    if (!f) { err = who + "cannot open the file"; return false; }
    const uint64_t file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0);
    Cursor c(f);

    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!c.raw(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !c.get(version)) { err = who + "not a GGUF file"; return false; }
    if (version != 2 && version != 3) { err = who + "GGUF version " + std::to_string(version) + " is not supported (2 and 3 are)"; return false; }
    if (!c.get(n_tensors) || !c.get(n_kv) || n_tensors > (1u << 20) || n_kv > (1u << 20)) { err = who + "bad GGUF header"; return false; }

    std::string arch, general_type, adapter_type;
    double alpha = 0;
    bool alpha_set = false;
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!c.str(key) || !c.get(type)) { err = who + "cannot read the GGUF metadata"; return false; }
        auto want_string = [&](std::string& dst) {
            if (type != 8 || !c.str(dst)) { err = who + "metadata '" + key + "' is not a string"; return false; }
            return true;
        };
        bool ok = true;
        if (key == "general.architecture") ok = want_string(arch);
        else if (key == "general.type") ok = want_string(general_type);
        else if (key == "adapter.type") ok = want_string(adapter_type);
        else if (key == "adapter.lora_alpha") {
            float a = 0;
            if (type != 6 || !c.get(a)) { err = who + "adapter.lora_alpha is not a 32-bit float"; return false; }
            alpha = a;
            alpha_set = true;
        } else if (key == "general.alignment") {
            if (type != 4 || !c.get(alignment) || alignment == 0 || (alignment & (alignment - 1))) { err = who + "general.alignment is not a power of two"; return false; }
        } else ok = skip_value(c, type, 0);
        if (!ok) { if (err.empty()) err = who + "cannot read the GGUF metadata '" + key + "'"; return false; }
    }
    if (general_type != "adapter") { err = who + "expected general.type 'adapter', got '" + general_type + "'"; return false; }
    if (adapter_type != "lora") { err = who + "expected adapter.type 'lora', got '" + adapter_type + "'"; return false; }
    if (arch != "qwen4exp") { err = who + "the adapter is for architecture '" + arch + "'; only qwen4exp is supported"; return false; }
    (void)alpha_set;

    std::vector<GgufTensor> tensors(static_cast<size_t>(n_tensors));
    for (GgufTensor& t : tensors) {
        uint32_t nd = 0;
        if (!c.str(t.name) || !c.get(nd) || nd == 0 || nd > 4) { err = who + "cannot read the tensor table"; return false; }
        t.ne.resize(nd);
        for (uint64_t& d : t.ne)
            if (!c.get(d) || d == 0) { err = who + "tensor '" + t.name + "': bad dimensions"; return false; }
        if (!c.get(t.type) || !c.get(t.offset)) { err = who + "cannot read the tensor table"; return false; }
        if (t.type != kGgmlF32 && t.type != kGgmlF16 && t.type != kGgmlBf16) {
            err = who + "LoRA tensor '" + t.name + "' has ggml type " + std::to_string(t.type) + " (F32, F16 and BF16 are supported)";
            return false;
        }
    }
    const uint64_t data_start = bfuzed::align_up(c.pos(), alignment);

    // pairs, in file order
    struct Pair { const GgufTensor* a = nullptr; const GgufTensor* b = nullptr; };
    std::map<std::string, Pair> pairs;
    std::vector<std::string> order;
    size_t ignored_norms = 0;
    for (const GgufTensor& t : tensors) {
        std::string base;
        bool is_a = false;
        if (ends_with(t.name, ".lora_a")) { base = t.name.substr(0, t.name.size() - 7); is_a = true; }
        else if (ends_with(t.name, ".lora_b")) base = t.name.substr(0, t.name.size() - 7);
        else if (ends_with(t.name, "_norm.weight")) { ++ignored_norms; continue; }   // llama.cpp ignores them as well
        else { err = who + "LoRA tensor '" + t.name + "' has an unexpected suffix (expected .lora_a or .lora_b)"; return false; }
        auto it = pairs.find(base);
        if (it == pairs.end()) { it = pairs.emplace(base, Pair{}).first; order.push_back(base); }
        (is_a ? it->second.a : it->second.b) = &t;
    }
    if (order.empty()) { err = who + "no LoRA tensors"; return false; }
    if (ignored_norms) console::detail("  [lora] %s: %zu norm tensors ignored (as usual for such files)\n", fs::path(spec.path).filename().string().c_str(), ignored_norms);

    for (const std::string& base : order) {
        const Pair& pr = pairs[base];
        if (!pr.a || !pr.b) { err = who + "LoRA tensor pair for '" + base + "' is missing one component"; return false; }
        Module m;
        GgufLayout layout;
        if (!map_gguf_tensor(base, m.name, layout, err)) { err = who + err; return false; }
        if (!resolve_module(m.name, m.target, err)) return false;
        const GgufTensor &ta = *pr.a, &tb = *pr.b;
        std::vector<float> fa, fb;
        auto shape_err = [&](const char* why) { err = who + "'" + base + "': " + why; return false; };
        if (layout == GgufLayout::Plain) {
            if (ta.ne.size() != 2 || tb.ne.size() != 2) return shape_err("lora_a and lora_b must be 2-D");
            if (ta.ne[1] != tb.ne[0]) return shape_err("lora_a is not transposed (lora_a is {in, r} and lora_b {r, out})");
            m.in = static_cast<uint32_t>(ta.ne[0]);
            m.r = static_cast<uint32_t>(ta.ne[1]);
            m.out = static_cast<uint32_t>(tb.ne[1]);
            m.n_experts = 1;
            if (!read_floats(f, data_start, file_size, ta, m.a, err) || !read_floats(f, data_start, file_size, tb, m.b, err)) return false;
        } else if (layout == GgufLayout::Embedding) {
            if (ta.ne.size() != 2 || tb.ne.size() != 2 || ta.ne[0] != tb.ne[0]) return shape_err("the embedding pair must be lora_a {r, vocab} and lora_b {r, hidden}");
            m.r = static_cast<uint32_t>(ta.ne[0]);
            m.out = static_cast<uint32_t>(ta.ne[1]);   // vocab
            m.in = static_cast<uint32_t>(tb.ne[1]);    // hidden
            m.n_experts = 1;
            std::vector<float> bt;
            if (!read_floats(f, data_start, file_size, ta, m.b, err) || !read_floats(f, data_start, file_size, tb, bt, err)) return false;
            m.a.resize(bt.size());   // [hidden, r] as stored -> A [r, hidden]
            for (uint32_t j = 0; j < m.in; ++j)
                for (uint32_t k = 0; k < m.r; ++k) m.a[static_cast<size_t>(k) * m.in + j] = bt[static_cast<size_t>(j) * m.r + k];
        } else {
            if (ta.ne.size() != 3 || tb.ne.size() != 3 || ta.ne[1] != tb.ne[0] || ta.ne[2] != tb.ne[2]) return shape_err("the routed-experts pair must be lora_a {in, r, experts} and lora_b {r, out, experts}");
            m.in = static_cast<uint32_t>(ta.ne[0]);
            m.r = static_cast<uint32_t>(ta.ne[1]);
            m.out = static_cast<uint32_t>(tb.ne[1]);
            m.n_experts = static_cast<uint32_t>(ta.ne[2]);
            if (m.n_experts != 256) return shape_err("the model has 256 routed experts per layer");
            std::vector<float> bg;
            if (!read_floats(f, data_start, file_size, ta, m.a, err) || !read_floats(f, data_start, file_size, tb, bg, err)) return false;
            // lora_b of expert e is {r, out}: element (k, i) at e * out * r + i * r + k. The fused layout wants B [out, E * r], column k * E + e.
            const size_t E = m.n_experts, r = m.r, out_n = m.out;
            m.b.resize(bg.size());
            for (size_t e = 0; e < E; ++e)
                for (size_t i = 0; i < out_n; ++i)
                    for (size_t k = 0; k < r; ++k) m.b[i * (E * r) + k * E + e] = bg[e * out_n * r + i * r + k];
        }
        m.alpha = alpha != 0 ? alpha : static_cast<double>(m.r);   // llama.cpp: alpha 0 = no scaling
        m.rslora = false;
        m.scale = module_scale(spec.scale, m.alpha, m.r, false);
        if (!check_module(m, err)) { err = who + err; return false; }
        out.modules.push_back(std::move(m));
    }
    out.prov.source_name = fs::path(spec.path).filename().string();
    out.prov.source_format = "gguf";
    out.prov.arch = arch;
    out.prov.file_alpha = alpha;
    return true;
}

}  // namespace bfuzed::lora
