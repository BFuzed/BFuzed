#pragma once
// LoRA adapters merged into the weights: PEFT reader, module-name mapping and the merge arithmetic.
// Host only, no CUDA.
//
// Merge arithmetic:
//   scale   = float(user_scale * alpha / r)            (alpha / sqrt(r) for rsLoRA; double arithmetic, one rounding to float)
//   delta   = fl(B @ A)                                 k ascending, every product and every sum rounded to FP32 (no FMA)
//   W'      = rne_bf16(float(W) + fl(delta * scale))    one rounding to BF16, round to nearest even
// Several adapters add their fl(delta * scale) to the FP32 sum one after the other (adapter order) before the single rounding.
// An element whose every delta is exactly zero keeps its original bits (so a zero adapter is the identity, -0.0 and NaN payloads
// included).
//
// Three file formats are read into the same in-memory Adapter (our module names, FP32 A / B, alpha, rank), so they merge to the same
// bits: a PEFT directory or safetensors file, a llama.cpp GGUF LoRA (lora_gguf.hpp) and the BFuzed adapter file (lora_file.hpp).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace bfuzed::lora {
// "PATH[:SCALE]". A colon at index 1 is a drive letter; SCALE is a finite number.
struct LoraSpec {
    std::string path;
    double scale = 1.0;
};
bool parse_spec(const std::string& arg, LoraSpec& out, std::string& err);

enum class TargetKind : uint8_t {
    Dense,        // one pack tensor, `tensor`
    ExpertGate,   // rows [0, 512) of one routed expert's gate_up block
    ExpertUp,     // rows [512, 1024) of the same block
    ExpertDown,   // one routed expert's down block
    FusedGateUp,  // every expert of one layer, gate and up together (one PEFT parameter target)
    FusedDown,    // every expert of one layer
    FusedAuto,    // PEFT target_parameters: the module is the experts block, the matrix shapes say gate_up or down
};

struct Target {
    TargetKind kind = TargetKind::Dense;
    std::string tensor;       // Dense: the pack tensor name
    int expert_layer = -1;    // experts: 0..39 language layers, 40 = the MTP layer
    int expert = -1;          // ExpertGate / ExpertUp / ExpertDown
};

// Maps a PEFT module name (prefix "base_model.model." already removed) to what it adapts. An unknown or unsupported module
// returns false with a message naming it.
bool resolve_module(const std::string& module, Target& out, std::string& err);

// One lora_A / lora_B pair.
struct Module {
    std::string name;         // module name as the adapter file spells it
    Target target;
    uint32_t r = 0;           // rank (per expert for the fused targets)
    uint32_t in = 0;          // input features
    uint32_t out = 0;         // output features
    uint32_t n_experts = 1;   // 256 for the fused targets, else 1
    double alpha = 0;         // the adapter's alpha for this module
    bool rslora = false;      // scale = alpha / sqrt(r) instead of alpha / r
    float scale = 0.f;        // module_scale(user scale, alpha, r, rslora)  (see above)
    std::vector<float> a;     // [n_experts * r, in]   row-major
    std::vector<float> b;     // [out, n_experts * r]  row-major
};

// scale = user_scale * alpha / r  (alpha / sqrt(r) for rsLoRA), computed in double and rounded once to FP32.
inline float module_scale(double user_scale, double alpha, uint32_t r, bool rslora) {
    const double denom = rslora ? std::sqrt(static_cast<double>(r)) : static_cast<double>(r);
    return static_cast<float>(user_scale * alpha / denom);
}

enum class AdapterFormat : uint8_t { Peft, Gguf, BFuzed };
const char* format_name(AdapterFormat f);

// Where an adapter came from and (BFuzed files) which base model it was made for.
struct Provenance {
    std::string source_name;            // file name of the original adapter (PEFT / GGUF) or of the file this one was converted from
    std::string source_format;          // "peft", "gguf"
    std::string arch;                   // architecture the source names ("qwen4exp" for GGUF), else empty
    double file_alpha = 0;              // the source's file-level alpha (GGUF adapter.lora_alpha, PEFT lora_alpha), for display only
    bool has_source_sha = false;
    uint8_t source_sha256[32] = {};     // SHA-256 of the source file
    bool has_base_id = false;
    uint8_t base_id[32] = {};           // identity of the model pack the adapter was made for (pack_identity in lora_file.hpp)
};

struct Adapter {
    std::string path;         // as given
    double user_scale = 1.0;
    AdapterFormat format = AdapterFormat::Peft;
    std::string weights_file, config_file;   // the files the adapter was read from (config_file: PEFT only)
    Provenance prov;
    std::vector<Module> modules;
    std::string describe() const;   // one line: the path as it is, then format, modules, ranks, targets
    // A short hex key of everything that decides the merged weights: module names, shapes, scales and the A / B values. The same adapter
    // read from PEFT, GGUF or a BFuzed file has the same key (so they share one merged pack).
    std::string content_key() const;
};

// Finds the format of an adapter from what the path holds: a directory is a PEFT directory; a file is told by its first bytes
// (GGUF magic, BFuzed adapter magic, safetensors header), never by its extension.
bool detect_format(const std::string& path, AdapterFormat& out, std::string& err);

// Reads an adapter in any of the three formats. PEFT: a directory (adapter_config.json + adapter_model.safetensors) or an
// adapter_model.safetensors file next to its adapter_config.json; DoRA, LoRA biases, fan_in_fan_out, modules_to_save and any key that is
// not a LoRA A / B matrix are refused.
bool load_adapter(const LoraSpec& spec, Adapter& out, std::string& err);
bool load_peft_adapter(const LoraSpec& spec, Adapter& out, std::string& err);

// Checks one module against the shape rules of its target (rank, fused-expert layout, the routed-expert block sizes) and that A / B
// hold the numbers their shapes say. Every reader ends with it, so a damaged or foreign file is refused with the module's name.
bool check_module(const Module& m, std::string& err);

// A slice of a destination tensor that one module adapts: rows [row0, row0 + out) of a [rows, in] BF16 tensor.
struct Piece {
    const Module* mod = nullptr;
    uint32_t expert = 0;      // which expert's slice of a fused module (0 for the others)
    uint32_t row0 = 0;
};

// Applies the pieces to a row-major BF16 tensor in place (see the arithmetic above). `cols` must equal every piece's `in`.
// Rows no piece covers are untouched. `threads` = 0 picks the hardware concurrency.
bool merge_into(uint16_t* w, uint32_t rows, uint32_t cols, const std::vector<Piece>& pieces, unsigned threads, std::string& err);

inline float bf16_to_f32(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign << 31;
        } else {
            int e = -1;
            uint32_t m = man;
            do { ++e; m <<= 1; } while (!(m & 0x400u));
            u = (sign << 31) | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        u = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        u = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    static_assert(sizeof(u) == sizeof(f));
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);   // NaN stays a NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

}  // namespace bfuzed::lora
