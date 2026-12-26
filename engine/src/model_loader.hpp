#pragma once

#include "bfuzed_format.hpp"
#include "util/raw_vector.hpp"
#include "lora/lora_merge.hpp"
#include "model_file.hpp"
#include "model_sizes.hpp"   // kVocabSize
#include "ple_reader.hpp"
#include "weights/f16sum.hpp"
#include "weights/model_weights.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
inline constexpr int kNumLayers = 40;
inline constexpr int kNumExpertLayers = 41;  // 40 LM + 1 MTP layer
inline constexpr int kNumExperts = 256;
inline constexpr int kTopK = 8;
inline constexpr int kHidden = 2048;
inline constexpr int kHcStreams = 4;
inline constexpr int kHcDim = kHidden * kHcStreams;  // 8192
inline constexpr int kHcLowRank = 256;
inline constexpr int kMoeInter = 512;

// GDN geometry
inline constexpr int kGdnHeadDim = 128;
inline constexpr int kGdnHk = 16;
inline constexpr int kGdnHv = 32;
inline constexpr int kGdnQkvDim = 2 * kGdnHk * kGdnHeadDim + kGdnHv * kGdnHeadDim;  // 8192
inline constexpr int kGdnValDim = kGdnHv * kGdnHeadDim;                              // 4096
inline constexpr int kGdnConvK = 4;

// QSA (Full Attention) geometry
inline constexpr int kQsaHeads = 16;
inline constexpr int kQsaKvHeads = 2;
inline constexpr int kQsaHeadDim = 256;
inline constexpr int kQsaRotDim = 64;
inline constexpr int kQsaIdxHeads = 4;
inline constexpr int kQsaIdxDim = 128;
inline constexpr int kQsaIdxBlock = 4;
inline constexpr int kQsaIdxBudget = 2048;
inline constexpr int kQsaIdxTopBlocks = kQsaIdxBudget / kQsaIdxBlock;  // 512
inline constexpr double kRopeTheta = 10000000.0;
inline constexpr float kRmsEps = 1e-6f;

// LoadedModel has two views of every tensor. The `const uint16_t*` fields of the structs below are the raw view (for a
// compressed tensor the pointer is a BLOB, not BF16). LoadedModel::wm (weights/model_weights.hpp) is the typed view, codec
// included, and the only one new code may use.

struct HcWeights {
    const uint16_t* hc_norm = nullptr;       // [8192] BF16, zero-centered -> (1 + w)
    const uint16_t* down = nullptr;          // [256, 8192] BF16
    const uint16_t* up = nullptr;            // [8192, 256] BF16
    const uint16_t* inject = nullptr;        // [4, 8192] BF16 (nullptr for final mixer)
};

struct GdnWeights {
    const uint16_t* in_proj_qkv = nullptr;   // [8192, 2048] BF16
    const uint16_t* in_proj_z = nullptr;     // [4096, 2048] BF16
    const uint16_t* in_proj_a = nullptr;     // [32, 2048] BF16
    const uint16_t* in_proj_b = nullptr;     // [32, 2048] BF16
    const uint16_t* conv1d = nullptr;        // [8192, 4] BF16
    const uint16_t* A_log = nullptr;         // [32] BF16
    const uint16_t* dt_bias = nullptr;       // [32] BF16
    const uint16_t* norm = nullptr;          // [128] BF16 (direct w, NOT 1+w!)
    const uint16_t* out_proj = nullptr;      // [2048, 4096] BF16
};

struct QsaWeights {
    const uint16_t* q_proj = nullptr;        // [8192, 2048] BF16 (16 heads * 2 * 256: Q + gate)
    const uint16_t* k_proj = nullptr;        // [512, 2048] BF16
    const uint16_t* v_proj = nullptr;        // [512, 2048] BF16
    const uint16_t* o_proj = nullptr;        // [2048, 4096] BF16
    const uint16_t* q_norm = nullptr;        // [256] BF16 (1 + w)
    const uint16_t* k_norm = nullptr;        // [256] BF16 (1 + w)
    const uint16_t* idx_qk_proj = nullptr;   // [640, 2048] BF16 (Q_idx[4,128] + K_idx[1,128])
    const uint16_t* idx_q_norm = nullptr;    // [128] BF16 (1 + w)
    const uint16_t* idx_k_norm = nullptr;    // [128] BF16 (1 + w)
};

struct PleLayerWeights {
    const uint16_t* key_proj = nullptr;      // [8192, 2048] BF16
    const uint16_t* value_proj = nullptr;    // [2048, 2048] BF16
    const uint16_t* conv1d = nullptr;        // [8192, 4] BF16
    const uint16_t* norm_conv = nullptr;     // [8192] BF16 (1 + w)
    const uint16_t* norm_key = nullptr;      // [8192] BF16 (1 + w)
    const uint16_t* norm_query = nullptr;    // [8192] BF16 (1 + w)
};

struct LayerWeights {
    bool is_full_attn = false;
    int full_attn_idx = -1;                  // 0..9
    int gdn_idx = -1;                        // 0..29
    HcWeights attn_hc;
    HcWeights mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    const uint16_t* router_gate = nullptr;   // [256, 2048] BF16
    const uint16_t* sh_gate = nullptr;       // [512, 2048] BF16
    const uint16_t* sh_up = nullptr;         // [512, 2048] BF16
    const uint16_t* sh_down = nullptr;       // [2048, 512] BF16
    const uint16_t* sh_router = nullptr;     // [1, 2048] BF16
};

struct MtpWeights {
    bool loaded = false;
    const uint16_t* pre_fc_norm_emb = nullptr; // [2048] BF16 (1+w)
    const uint16_t* pre_fc_norm_hid = nullptr; // [8192] BF16 (1+w over 8192)
    const uint16_t* fc_embedding = nullptr;    // [2048, 2048] BF16
    const uint16_t* fc_hidden = nullptr;       // [2048, 2048] BF16
    HcWeights final_hc;
    LayerWeights layer;                        // QSA full-attention + MoE (expert layer 40)
};

// A codec-5 dense matrix kept coded in VRAM (the roles with a coded kernel: GDN qkv / z / out_proj, QSA q_proj / o_proj, large lm_head).
struct BFuzedQDense {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t bytes = 0;   // stored bytes
    bool transcoded = false;   // not the file's blob: the load-time form-0 -> form-4 transcode of it (the scrub keeps a derived reference, not the file CRC)
};
const BFuzedQDense* bfuzedq_dense_find(const void* device_blob);   // nullptr: not a kept-coded codec-5 matrix
size_t bfuzedq_dense_max_raw_bytes(size_t limit);                   // largest rows * cols * 2 among them that is <= limit

// Kernel families a layer's routed experts need (LoadedModel::layer_role_mask): which role blob kinds occur in the layer's 256 experts.
// "Coded" = a codec-5 mode 1 / 2 blob (coded pages or lossless matrix), computed by the codec-5 kernels; Exl3 = a mode 3 blob (the EXL3 chain).
inline constexpr uint32_t kExpertRoleGuExl3 = 1u, kExpertRoleGuCoded = 2u, kExpertRoleDnExl3 = 4u, kExpertRoleDnCoded = 8u;

struct LoadedModel {
    std::string model_path;
    BFuzedHeader header{};
    std::vector<BFuzedExpertEntry> expert_table;  // 41 * 256
    std::vector<uint8_t> layer_role_mask;         // [expert layer]: kExpertRole* bits of the role blobs present (filled for codec-5 files; empty = unknown)

    // Host-resident embed_tokens (1.017 GB, 4KB/tok lookup -> saves 1 GB VRAM for experts!)
    RawVector<uint16_t> embed_tokens_host;         // [248320, 2048] BF16

    // Single contiguous VRAM arena for all dense text weights (~4.65 GB)
    void* dense_vram_arena = nullptr;
    size_t dense_vram_bytes = 0;
    // HCC: the raw hyper-connection matrices (down/up/inject, ~640 MiB) live in their own arena so they can be freed once the lossless
    // compressed copy is built (prefill then decodes HCC into a scratch). Only used with hc_split (set before load; text-only, raw HC kernels).
    bool hc_split = false;
    void* hc_raw_arena = nullptr;
    size_t hc_raw_bytes = 0;
    void free_hc_raw();

    const uint16_t* lm_head = nullptr;             // [248320, 2048] BF16 in VRAM
    HcWeights final_hc;
    PleLayerWeights ple_weights;
    PleConsts ple_consts;
    std::array<LayerWeights, kNumLayers> layers{};
    MtpWeights mtp{};

    uint32_t max_expert_slot_bytes = 0;            // 4KB-aligned max slot across expert layers

    // Typed view of every tensor above (a tensor that is not loaded has an invalid twin).
    ModelWM wm;
    // Routed-expert codec of the loaded file (header + expert table validated by load(); Dict3B until a file says otherwise).
    ExpertCodec expert_codec() const { return wm.expert_codec; }
    // Level of the loaded file (header; 1600 = BFuzed16, 888 = BFuzed8.88).
    uint32_t level() const { return header_level(header.level); }
    // One row per bound tensor: name, raw pointer field and typed twin (both inside this object), shape.
    struct WeightBinding {
        std::string name;
        const uint16_t** raw;
        WeightMatrix* twin;
        uint32_t rows, cols;
    };
    std::vector<WeightBinding> weight_bindings;
    // Re-derives every twin from the current raw pointers and codec registries. Whoever builds the HCC copies
    // (hc_comp_build) calls it afterwards so the HC twins become Codec::Hcc13; free_hc_raw() calls it itself.
    void refresh_weights();

    // Integrity (weights/f16sum.hpp). load() fails when the checksums are missing or any of them differs:
    //  - header and both tables, every dense tensor it reads: on every load;
    //  - checksums from a .f16sum: the rest of the file once, remembered in "<sidecar>.ok" keyed by (size, mtime, header, manifest hash).
    // With checksums in the file itself nothing is written beside it and the rest is checked where it is read: experts by whoever reads
    // them (check_or_heal_expert_blob, the scrub), the tensors for pictures by their SHA-256.
    bool verify_integrity = true;                  // set before load(); false only for tools working on unfinished files
    std::string sum_path;                          // set before load(): a .f16sum or the model file; empty = in the model file, else "<model>.f16sum"
    F16Sums sums;
    double verify_seconds = 0.0;                   // time load() spent on checksums
    bool experts_verified_by_stamp = false;
    // For code that reads an expert slot from the file itself: `slot` holds expert_table[gid].total_bytes bytes.
    bool check_expert_blob(int gid, const void* slot, std::string& err) const;
    // Like check_expert_blob, but on mismatch re-reads directly from disk with FILE_FLAG_NO_BUFFERING to heal OS page-cache bit flips.
    bool check_or_heal_expert_blob(int gid, void* slot, std::string& err) const;

    LoadedModel() = default;
    ~LoadedModel();
    LoadedModel(const LoadedModel&) = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    // Dense lossless codec (model_d16.bfuzed). dense_raw = decompress every compressed dense tensor at load time.
    bool dense_raw = false;
    // LoRA: dense tensors of this plan are merged while they are read (set before load(); the plan outlives the model). Routed-expert
    // targets are not handled here: they live in a merged pack (lora/lora_bake.hpp).
    const lora::MergePlan* lora_plan = nullptr;
    uint64_t lora_tensors = 0;              // dense tensors merged by load()
    double lora_seconds = 0.0;              // wall time of that merge
    bool has_dense_codec = false;           // file carries codec-2 dense tensors
    uint64_t transcoded_dense_bytes = 0;         // of these:
    std::vector<void*> transcoded_dense_blobs;   // form-4 blobs of the transcoded first-generation dense matrices (own allocations, freed by release())
    uint64_t dense_comp_tensors = 0;        // tensors kept compressed in VRAM (decoded on the fly through the Dense16 tile loader)
    uint64_t dense_comp_saved_bytes = 0;    // raw - stored bytes of those tensors

    bool load(const std::string& path, std::string& err, bool load_mtp = false);
    void release();
};

// The header and both tables of a model file, for whoever asks what it holds before it is loaded. False: it cannot be read, is not one of this model, or its tables name places and sizes that it cannot have (it is damaged or
// not complete): nobody goes by such numbers.
bool read_file_tables(const std::string& model_path, BFuzedHeader& header, std::vector<BFuzedExpertEntry>& experts, std::vector<BFuzedDenseEntry>& dense);

// What the model file says about the RAM and VRAM the engine needs (read before anything is allocated).
struct RamNeedBase {
    uint64_t stride = 0;            // expert slot size (4 KiB aligned)
    uint64_t n_experts = 0;         // experts of the layers that will be loaded
    uint64_t embed_bytes = 0;       // host copy of the embedding table
    uint64_t dense_vram_bytes = 0;  // dense weights uploaded to the card
};
// False when the file cannot be read (the real load reports why); the memory contract is then skipped.
bool read_ram_need_base(const std::string& model_path, bool load_mtp, RamNeedBase& out);

// What decoding the compressed dense tensors once at load (instead of keeping them coded) would cost in VRAM and save per window.
// stored = VRAM bytes of the tensors that are kept coded (or transcoded) and decoded again in every window; raw = their size once decoded;
// hc_extra = extra VRAM of the hyper-connection matrices when HCC is switched off with it. False when the file cannot be read.
struct DenseRawProbe {
    uint64_t n_tensors = 0;
    uint64_t stored_bytes = 0;
    uint64_t q_stored_bytes = 0;   // of those, the codec-5 (BFuzedQ) ones: the only ones a drafted window decodes in its kernels at a cost
    uint64_t q_raw_bytes = 0;      // their size once decoded
    uint64_t raw_bytes = 0;
    uint64_t hc_extra_bytes = 0;
    uint64_t card_bytes = 0;       // of all dense tensors that go to the card, as a load leaves them there when it keeps the compressed ones coded
};
bool probe_dense_raw(const std::string& model_path, bool load_mtp, DenseRawProbe& out);

// The real window kernels on real codec-5 dense tensors of the file, on THIS card: a sample of them (about 96 MiB coded, one of each role first) is read
// from the file, put on the card coded (the form the window reads when they are kept) and decoded once (the raw form), and `win_gemv` of T rows is timed on
// both with a cold L2. `ms_coded` / `ms_raw` = one window over the whole sample; `sample_mib` = its stored size. Free VRAM needed: about 0.5 GiB, all of it freed
// before this returns. False when the file or the card cannot do it.
struct DenseQWindowTime {
    double sample_mib = 0.0;
    double ms_coded = 0.0;
    double ms_raw = 0.0;
    double wall_ms = 0.0;
};
bool measure_dense_q_window(const std::string& model_path, bool load_mtp, int T, DenseQWindowTime& out);

// Spare RAM slots = max(plan_min, min(cap, free-RAM headroom)); `note` explains the numbers (printed by the engine).
int auto_spare_slots(int plan_min, uint64_t stride_bytes, uint64_t n_ram_experts, double cold_kv_gib, uint64_t extra_bytes, int cap,
                     uint64_t ram_cap_bytes, uint64_t pinned_cap_bytes, std::string& note);

}  // namespace bfuzed
