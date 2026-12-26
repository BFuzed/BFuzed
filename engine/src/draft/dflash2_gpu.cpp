// Host side of the device-resident DFlash2 drafter (loading, allocation, graph capture, launches).
#include "dflash2_gpu.hpp"
#include "dflash2_gpu_kernels.hpp"

#include "dflash2.hpp"        // drafter geometry constants (kDFlash*)
#include "model_loader.hpp"   // kHidden, kVocabSize, kRmsEps, kRopeTheta
#include "window/window_ops.hpp"   // win_gemv (context append)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include "platform/crt.hpp"
#include "util/console.hpp"
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace bfuzed {
namespace {
constexpr size_t kKvElems = static_cast<size_t>(kDFlashLayers) * kDFlashWindow * kDFlashKvHeads * kDFlashHeadDim;
constexpr size_t kLayerKvStride = static_cast<size_t>(kDFlashWindow) * kDFlashKvHeads * kDFlashHeadDim;
constexpr size_t kCodebookElems = static_cast<size_t>(kVocabSize) * kDFlashSelectorRank;

struct Tensor { uint64_t begin = 0, end = 0; };

// Minimal safetensors header reader: every entry is {"dtype":..,"shape":[..],"data_offsets":[b,e]}.
bool parse_header(const std::string& hdr, std::unordered_map<std::string, Tensor>& out) {
    size_t pos = 0;
    while (true) {
        const size_t key_end_marker = hdr.find("\"data_offsets\"", pos);
        if (key_end_marker == std::string::npos) return !out.empty();
        const size_t obj = hdr.rfind('{', key_end_marker);
        if (obj == std::string::npos || obj == 0) return false;
        const size_t q1 = hdr.rfind('"', obj - 1);
        if (q1 == std::string::npos || q1 == 0) return false;
        const size_t q0 = hdr.rfind('"', q1 - 1);
        const size_t br = hdr.find('[', key_end_marker);
        if (q0 == std::string::npos || br == std::string::npos) return false;
        char* e = nullptr;
        Tensor t;
        t.begin = std::strtoull(hdr.c_str() + br + 1, &e, 10);
        while (*e == ',' || *e == ' ') ++e;
        t.end = std::strtoull(e, nullptr, 10);
        out.emplace(hdr.substr(q0 + 1, q1 - q0 - 1), t);
        pos = br + 1;
    }
}

bool read_at(std::FILE* f, uint64_t off, void* dst, size_t len) {
    return _fseeki64(f, static_cast<int64_t>(off), SEEK_SET) == 0 && std::fread(dst, 1, len, f) == len;
}

struct File {
    std::FILE* f = nullptr;
    ~File() { if (f) std::fclose(f); }
};

bool ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("DFlash2Gpu: ") + what + ": " + cudaGetErrorString(e);
    cudaGetLastError();
    return false;
}

inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint8_t host_f32_to_e4m3_rn(float v) {
    if (v > 448.0f) v = 448.0f;
    if (v < -448.0f) v = -448.0f;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const float av = std::fabs(v);
    if (av < (1.0f / 1024.0f)) return sign;
    if (av < (1.0f / 64.0f)) {
        const int m = static_cast<int>(std::nearbyintf(av * 512.0f));
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    const uint32_t au = u & 0x7FFFFFFFu;
    int e = static_cast<int>((au >> 23) & 0xFFu) - 120;
    const uint32_t frac = au & 0x7FFFFFu;
    uint32_t m = (frac + 0x7FFFFu + ((frac >> 20) & 1u)) >> 20;
    if (m >= 8u) { m = 0u; ++e; }
    if (e >= 15) { e = 15; if (m > 6u) m = 6u; }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(m));
}

// Every row has a scale of its own, so the rows are shared out to several threads.
void quantize_bf16_host_rowwise(const uint16_t* src, int rows, int cols, uint8_t* dst, float* sc_out) {
    constexpr int kRun = 32;
    std::atomic<int> next{0};
    const auto work = [&] {
        for (int from; (from = next.fetch_add(kRun)) < rows;)
            for (int r = from; r < std::min(rows, from + kRun); ++r) {
                const uint16_t* sr = src + static_cast<size_t>(r) * cols;
                uint8_t* dr = dst + static_cast<size_t>(r) * cols;
                float amax = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    const float a = std::fabs(host_bf16_to_f32(sr[c]));
                    if (a > amax) amax = a;
                }
                const float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                sc_out[r] = sc;
                for (int c = 0; c < cols; ++c) dr[c] = host_f32_to_e4m3_rn(host_bf16_to_f32(sr[c]) * inv);
            }
    };
    std::vector<std::thread> t;
    for (unsigned i = 1, n = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 16u); i < n && static_cast<int>(i) * kRun < rows; ++i) t.emplace_back(work);
    work();
    for (std::thread& x : t) x.join();
}

}  // namespace

DFlash2Gpu::~DFlash2Gpu() { release(); }

void DFlash2Gpu::release() {
    if (draft_graph_) { cudaGraphExecDestroy(draft_graph_); draft_graph_ = nullptr; }
    for (LtGemm* g : {&lt_square_, &lt_down_}) {
        if (g->op) cublasLtMatmulDescDestroy(g->op);
        if (g->a) cublasLtMatrixLayoutDestroy(g->a);
        if (g->b) cublasLtMatrixLayoutDestroy(g->b);
        if (g->c) cublasLtMatrixLayoutDestroy(g->c);
        *g = LtGemm{};
    }
    if (lt_) { cublasLtDestroy(lt_); lt_ = nullptr; }
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (cublas_side_) { cublasDestroy(cublas_side_); cublas_side_ = nullptr; }
    if (side_) { cudaStreamDestroy(side_); side_ = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (shared_) {   // the base instance's: never freed here
        h_pred_cb_ = h_succ_cb_ = nullptr;
        d_head_ids_ = nullptr;
        shared_ = false;
    }
    if (d_weights_) { cudaFree(d_weights_); d_weights_ = nullptr; }
    if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
    if (d_batch_) { cudaFree(d_batch_); d_batch_ = nullptr; }
    batch_bytes_ = 0;
    context_only_ = false;
    d_refs_ = nullptr;
    for (int L = 0; L < 5; ++L) ring_k_[L] = ring_v_[L] = nullptr;
    if (h_pred_cb_) { cudaFreeHost(h_pred_cb_); h_pred_cb_ = nullptr; }
    if (h_succ_cb_) { cudaFreeHost(h_succ_cb_); h_succ_cb_ = nullptr; }
    if (h_out_) { cudaFreeHost(h_out_); h_out_ = nullptr; }
    if (embed_registered_) { cudaHostUnregister(embed_registered_); embed_registered_ = nullptr; }
    embed_mapped_ = nullptr;
    d_out_ = nullptr;
    d_head_ids_ = nullptr;
    vram_bytes_ = 0;
}

bool DFlash2Gpu::load_weights(const std::string& path, std::string& err) {
    File file;
    file.f = std::fopen(path.c_str(), "rb");
    if (!file.f) { err = "the drafter's file '" + path + "' cannot be opened"; return false; }
    uint64_t hdr_len = 0;
    if (!read_at(file.f, 0, &hdr_len, 8) || hdr_len > (1ull << 24)) { err = "the drafter's file is damaged. Download it again."; return false; }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    std::unordered_map<std::string, Tensor> tensors;
    if (!read_at(file.f, 8, hdr.data(), hdr.size()) || !parse_header(hdr, tensors)) { err = "the drafter's file is damaged. Download it again."; return false; }
    const uint64_t base = 8 + hdr_len;

    const std::string pred_name = "candidate_selector.predecessor_codebook";
    const std::string succ_name = "candidate_selector.successor_codebook";
    std::unordered_map<std::string, size_t> offs;
    size_t total = 0;
    // Commit fusion: the 10 k / v projections of the 5 layers live in ONE contiguous [5 * 512][2048] BF16 matrix, rows
    // L0k, L0v, L1k, L1v, ...: a single win_gemv per commit writes d_ctx_kv_ [T][5 * 512] in its final layout. The per-layer
    // k_proj / v_proj pointers of the draft path point INTO it (same bytes, no second copy).
    constexpr size_t kKvCatRows = static_cast<size_t>(kDFlashLayers) * 512;
    size_t kv_cat_off = total;
    total += (kKvCatRows * kHidden * 2 + 255) & ~size_t(255);
    for (int L = 0; L < kDFlashLayers; ++L) {
        for (int v = 0; v < 2; ++v) {
            const std::string name = "layers." + std::to_string(L) + ".self_attn." + (v ? "v" : "k") + "_proj.weight";
            const auto it = tensors.find(name);
            if (it == tensors.end() || it->second.end - it->second.begin != static_cast<uint64_t>(256) * kHidden * 2) {
                err = "the drafter's file does not fit this model (" + name + ")";
                return false;
            }
            offs.emplace(name, kv_cat_off + (static_cast<size_t>(L) * 512 + static_cast<size_t>(v) * 256) * kHidden * 2);
        }
    }
    for (const auto& [name, t] : tensors) {
        if (name == pred_name || name == succ_name || offs.count(name)) continue;
        offs.emplace(name, total);
        total += (static_cast<size_t>(t.end - t.begin) + 255) & ~size_t(255);
    }
    if (!ok(cudaMalloc(&d_weights_, total), "cudaMalloc(weights)", err)) return false;
    vram_bytes_ += total;

    std::vector<uint8_t> stage;
    for (const auto& [name, off] : offs) {
        const Tensor& t = tensors[name];
        stage.resize(static_cast<size_t>(t.end - t.begin));
        if (!read_at(file.f, base + t.begin, stage.data(), stage.size())) { err = "the drafter's file is damaged (" + name + "). Download it again."; return false; }
        if (!ok(cudaMemcpy(static_cast<uint8_t*>(d_weights_) + off, stage.data(), stage.size(), cudaMemcpyHostToDevice),
                "upload", err)) return false;
    }

    const auto codebook = [&](const std::string& name, uint16_t*& dst) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end() || it->second.end - it->second.begin != kCodebookElems * 2) { err = "DFlash2Gpu: " + name; return false; }
        if (!ok(cudaHostAlloc(reinterpret_cast<void**>(&dst), kCodebookElems * 2, cudaHostAllocMapped), "pin codebook", err)) return false;
        if (!read_at(file.f, base + it->second.begin, dst, kCodebookElems * 2)) { err = "the drafter's file is damaged (" + name + "). Download it again."; return false; }
        return true;
    };
    if (!codebook(pred_name, h_pred_cb_) || !codebook(succ_name, h_succ_cb_)) return false;

    const auto w = [&](const std::string& name, size_t elems) -> const uint16_t* {
        const auto it = offs.find(name);
        if (it == offs.end() || tensors[name].end - tensors[name].begin != elems * 2) {
            if (err.empty()) err = "the drafter's file does not fit this model (" + name + ")";
            return nullptr;
        }
        return reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(d_weights_) + it->second);
    };
    const size_t H = kHidden, R = kDFlashSelectorRank;
    kv_cat_w_ = reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(d_weights_) + kv_cat_off);
    fc_w_ = w("fc.weight", H * kAuxDim);
    hidden_norm_w_ = w("hidden_norm.weight", H);
    norm_w_ = w("norm.weight", H);
    sel_hid_proj_w_ = w("candidate_selector.hidden_projection.weight", R * H);
    for (int L = 0; L < kDFlashLayers; ++L) {
        const std::string p = "layers." + std::to_string(L) + ".";
        Layer& l = layers_[L];
        l.input_norm = w(p + "input_layernorm.weight", H);
        l.post_attn_norm = w(p + "post_attention_layernorm.weight", H);
        l.q_proj = w(p + "self_attn.q_proj.weight", H * H);
        l.k_proj = w(p + "self_attn.k_proj.weight", 256 * H);
        l.v_proj = w(p + "self_attn.v_proj.weight", 256 * H);
        l.o_proj = w(p + "self_attn.o_proj.weight", H * H);
        l.q_norm = w(p + "self_attn.q_norm.weight", 128);
        l.k_norm = w(p + "self_attn.k_norm.weight", 128);
        l.attn_conv_base = w(p + "attention_conv.base_kernel", 4 * H);
        l.attn_conv_proj = w(p + "attention_conv.kernel_projection.weight", 512 * H);
        l.mlp_conv_base = w(p + "mlp_conv.base_kernel", 4 * H);
        l.mlp_conv_proj = w(p + "mlp_conv.kernel_projection.weight", 512 * H);
        l.gate_proj = w(p + "mlp.gate_proj.weight", kDFlashInter * H);
        l.up_proj = w(p + "mlp.up_proj.weight", kDFlashInter * H);
        l.down_proj = w(p + "mlp.down_proj.weight", H * kDFlashInter);
    }
    return err.empty();
}

bool DFlash2Gpu::load_weights_fp8(const std::string& path, std::string& err) {
    File file;
    file.f = std::fopen(path.c_str(), "rb");
    if (!file.f) { err = "the drafter's file '" + path + "' cannot be opened"; return false; }
    uint64_t hdr_len = 0;
    if (!read_at(file.f, 0, &hdr_len, 8) || hdr_len > (1ull << 24)) { err = "the drafter's file is damaged. Download it again."; return false; }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    std::unordered_map<std::string, Tensor> tensors;
    if (!read_at(file.f, 8, hdr.data(), hdr.size()) || !parse_header(hdr, tensors)) { err = "the drafter's file is damaged. Download it again."; return false; }
    const uint64_t base = 8 + hdr_len;

    const std::string pred_name = "candidate_selector.predecessor_codebook";
    const std::string succ_name = "candidate_selector.successor_codebook";
    const auto codebook = [&](const std::string& name, uint16_t*& dst) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end() || it->second.end - it->second.begin != kCodebookElems * 2) { err = "DFlash2Gpu: " + name; return false; }
        if (!ok(cudaHostAlloc(reinterpret_cast<void**>(&dst), kCodebookElems * 2, cudaHostAllocMapped), "pin codebook", err)) return false;
        if (!read_at(file.f, base + it->second.begin, dst, kCodebookElems * 2)) { err = "the drafter's file is damaged (" + name + "). Download it again."; return false; }
        return true;
    };
    if (!codebook(pred_name, h_pred_cb_) || !codebook(succ_name, h_succ_cb_)) return false;

    const size_t H = kHidden, R = kDFlashSelectorRank;
    auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };

    struct Bf16Item { std::string name; size_t elems; const uint16_t** ptr; size_t off; };
    struct Fp8Item { std::string name; int rows, cols; Fp8Mat* dst; size_t w_off, sc_off; };
    std::vector<Bf16Item> bf16_items;
    std::vector<Fp8Item> fp8_items;
    size_t total = 0;
    auto add_bf16 = [&](const std::string& name, size_t elems, const uint16_t*& p) {
        bf16_items.push_back({name, elems, &p, total});
        total = align256(total + elems * 2);
    };
    auto add_fp8 = [&](const std::string& name, int rows, int cols, Fp8Mat& m) {
        size_t wo = total;
        total = align256(total + static_cast<size_t>(rows) * cols);
        size_t so = total;
        total = align256(total + static_cast<size_t>(rows) * sizeof(float));
        fp8_items.push_back({name, rows, cols, &m, wo, so});
    };

    // Contiguous fused q|k|v [2560][2048] per layer + contiguous kv_cat [5*512][2048] for single-launch commit!
    size_t qkv_w_off[kDFlashLayers], qkv_sc_off[kDFlashLayers];
    for (int L = 0; L < kDFlashLayers; ++L) {
        qkv_w_off[L] = total; total = align256(total + static_cast<size_t>(2560) * H);
        qkv_sc_off[L] = total; total = align256(total + 2560 * sizeof(float));
    }
    const size_t kv_cat_w_off = total; total = align256(total + static_cast<size_t>(kDFlashLayers) * 512 * H);
    const size_t kv_cat_sc_off = total; total = align256(total + static_cast<size_t>(kDFlashLayers) * 512 * sizeof(float));

    add_bf16("hidden_norm.weight", H, hidden_norm_w_);
    add_bf16("norm.weight", H, norm_w_);
    add_fp8("fc.weight", static_cast<int>(H), kAuxDim, fc_fp8_);
    add_fp8("candidate_selector.hidden_projection.weight", static_cast<int>(R), static_cast<int>(H), sel_hid_proj_fp8_);
    for (int L = 0; L < kDFlashLayers; ++L) {
        const std::string p = "layers." + std::to_string(L) + ".";
        Layer& l = layers_[L];
        add_bf16(p + "input_layernorm.weight", H, l.input_norm);
        add_bf16(p + "post_attention_layernorm.weight", H, l.post_attn_norm);
        add_bf16(p + "self_attn.q_norm.weight", 128, l.q_norm);
        add_bf16(p + "self_attn.k_norm.weight", 128, l.k_norm);
        add_bf16(p + "attention_conv.base_kernel", 4 * H, l.attn_conv_base);
        add_bf16(p + "mlp_conv.base_kernel", 4 * H, l.mlp_conv_base);
        add_fp8(p + "self_attn.o_proj.weight", static_cast<int>(H), static_cast<int>(H), l.o_fp8);
        add_fp8(p + "attention_conv.kernel_projection.weight", 512, static_cast<int>(H), l.attn_conv_fp8);
        add_fp8(p + "mlp_conv.kernel_projection.weight", 512, static_cast<int>(H), l.mlp_conv_fp8);
        add_fp8(p + "mlp.gate_proj.weight", kDFlashInter, static_cast<int>(H), l.gate_fp8);
        add_fp8(p + "mlp.up_proj.weight", kDFlashInter, static_cast<int>(H), l.up_fp8);
        add_fp8(p + "mlp.down_proj.weight", static_cast<int>(H), kDFlashInter, l.down_fp8);
    }

    if (!ok(cudaMalloc(&d_weights_, total), "cudaMalloc(weights_fp8)", err)) return false;
    vram_bytes_ += total;
    uint8_t* const dev_base = static_cast<uint8_t*>(d_weights_);

    std::vector<uint16_t> stage_bf16;
    std::vector<uint8_t> stage_fp8;
    std::vector<float> stage_sc;

    auto read_bf16 = [&](const std::string& name, size_t elems) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end() || it->second.end - it->second.begin != elems * 2) {
            err = "the drafter's file does not fit this model (" + name + ")";
            return false;
        }
        stage_bf16.resize(elems);
        if (!read_at(file.f, base + it->second.begin, stage_bf16.data(), elems * 2)) {
            err = "the drafter's file is damaged (" + name + "). Download it again.";
            return false;
        }
        return true;
    };

    for (const auto& bi : bf16_items) {
        if (!read_bf16(bi.name, bi.elems)) return false;
        if (!ok(cudaMemcpy(dev_base + bi.off, stage_bf16.data(), bi.elems * 2, cudaMemcpyHostToDevice), "upload bf16", err))
            return false;
        *bi.ptr = reinterpret_cast<const uint16_t*>(dev_base + bi.off);
    }
    for (const auto& fi : fp8_items) {
        const size_t elems = static_cast<size_t>(fi.rows) * fi.cols;
        if (!read_bf16(fi.name, elems)) return false;
        stage_fp8.resize(elems);
        stage_sc.resize(fi.rows);
        quantize_bf16_host_rowwise(stage_bf16.data(), fi.rows, fi.cols, stage_fp8.data(), stage_sc.data());
        if (!ok(cudaMemcpy(dev_base + fi.w_off, stage_fp8.data(), elems, cudaMemcpyHostToDevice), "upload fp8", err) ||
            !ok(cudaMemcpy(dev_base + fi.sc_off, stage_sc.data(), fi.rows * sizeof(float), cudaMemcpyHostToDevice), "upload sc", err))
            return false;
        fi.dst->w = dev_base + fi.w_off;
        fi.dst->sc = reinterpret_cast<const float*>(dev_base + fi.sc_off);
    }
    // Fused q|k|v per layer + contiguous kv_cat for commit
    kv_cat_fp8_.w = dev_base + kv_cat_w_off;
    kv_cat_fp8_.sc = reinterpret_cast<const float*>(dev_base + kv_cat_sc_off);
    for (int L = 0; L < kDFlashLayers; ++L) {
        const std::string p = "layers." + std::to_string(L) + ".self_attn.";
        layers_[L].qkv_fp8.w = dev_base + qkv_w_off[L];
        layers_[L].qkv_fp8.sc = reinterpret_cast<const float*>(dev_base + qkv_sc_off[L]);
        const struct { const char* sfx; int rows; int qkv_r0; int kvcat_r0; } parts[3] = {
            {"q_proj.weight", static_cast<int>(H), 0, -1},
            {"k_proj.weight", 256, static_cast<int>(H), L * 512},
            {"v_proj.weight", 256, static_cast<int>(H) + 256, L * 512 + 256},
        };
        for (const auto& pt : parts) {
            const size_t elems = static_cast<size_t>(pt.rows) * H;
            if (!read_bf16(p + pt.sfx, elems)) return false;
            stage_fp8.resize(elems);
            stage_sc.resize(pt.rows);
            quantize_bf16_host_rowwise(stage_bf16.data(), pt.rows, static_cast<int>(H), stage_fp8.data(), stage_sc.data());
            if (!ok(cudaMemcpy(dev_base + qkv_w_off[L] + static_cast<size_t>(pt.qkv_r0) * H, stage_fp8.data(), elems,
                               cudaMemcpyHostToDevice), "upload qkv_fp8", err) ||
                !ok(cudaMemcpy(dev_base + qkv_sc_off[L] + static_cast<size_t>(pt.qkv_r0) * sizeof(float), stage_sc.data(),
                               pt.rows * sizeof(float), cudaMemcpyHostToDevice), "upload qkv_sc", err))
                return false;
            if (pt.kvcat_r0 >= 0) {
                if (!ok(cudaMemcpy(dev_base + kv_cat_w_off + static_cast<size_t>(pt.kvcat_r0) * H, stage_fp8.data(), elems,
                                   cudaMemcpyHostToDevice), "upload kvcat_fp8", err) ||
                    !ok(cudaMemcpy(dev_base + kv_cat_sc_off + static_cast<size_t>(pt.kvcat_r0) * sizeof(float), stage_sc.data(),
                                   pt.rows * sizeof(float), cudaMemcpyHostToDevice), "upload kvcat_sc", err))
                    return false;
            }
        }
    }
    return true;
}

bool DFlash2Gpu::init(const DFlash2GpuConfig& cfg, std::string& err) {
    release();
    err.clear();
    fp8_ = cfg.fp8;
    const bool has_head = fp8_ ? (cfg.d_head_fp8 != nullptr && cfg.d_head_scale != nullptr) : (cfg.d_head != nullptr);
    if (!cfg.embed_tokens_host || !has_head || cfg.head_rows <= 0 || cfg.head_rows > kVocabSize ||
        (!cfg.head_ids && cfg.head_rows != kVocabSize)) {
        err = "DFlash2Gpu: bad config (embedding table, proposal head and head ids)";
        return false;
    }
    d_head_ = cfg.d_head;
    d_head_fp8_ = cfg.d_head_fp8;
    d_head_scale_ = cfg.d_head_scale;
    head_rows_ = cfg.head_rows;
    if (fp8_) {
        if (!load_weights_fp8(cfg.weights, err)) return false;
    } else {
        if (!load_weights(cfg.weights, err)) return false;
        if (!create_handles(err)) return false;
    }
    dfg::set_attention_limits();

    // host embedding table, device-visible: the anchor row is read by the first kernel of the draft
    void* emb = const_cast<uint16_t*>(cfg.embed_tokens_host);
    const cudaError_t re = cudaHostRegister(emb, static_cast<size_t>(kVocabSize) * kHidden * 2, cudaHostRegisterMapped);
    if (re == cudaSuccess) embed_registered_ = emb;
    else if (re == cudaErrorHostMemoryAlreadyRegistered) cudaGetLastError();
    else return ok(re, "register embedding table", err);
    void* emb_dev = nullptr;
    if (!ok(cudaHostGetDevicePointer(&emb_dev, emb, 0), "embedding device pointer", err)) return false;
    embed_mapped_ = static_cast<const uint16_t*>(emb_dev);

    if (!alloc_scratch(cfg.head_ids != nullptr, err)) return false;
    if (cfg.head_ids &&
        !ok(cudaMemcpy(d_head_ids_, cfg.head_ids, static_cast<size_t>(head_rows_) * 4, cudaMemcpyHostToDevice), "head ids", err))
        return false;
    if (!ok(cudaMemcpy(d_mask_row_, cfg.embed_tokens_host + static_cast<size_t>(kDFlashMaskTokenId) * kHidden, kHidden * 2,
                       cudaMemcpyHostToDevice), "mask row", err)) return false;
    return true;
}

bool DFlash2Gpu::create_handles(std::string& err) {
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS || cublasCreate(&cublas_side_) != CUBLAS_STATUS_SUCCESS) {
        err = "DFlash2Gpu: cublasCreate";
        return false;
    }
    if (!ok(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking), "side stream", err) ||
        !ok(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), "event", err) ||
        !ok(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming), "event", err)) return false;

    if (cublasLtCreate(&lt_) != CUBLAS_STATUS_SUCCESS) { err = "DFlash2Gpu: cublasLtCreate"; return false; }
    return lt_prepare(lt_square_, kHidden, kHidden, err) && lt_prepare(lt_down_, kHidden, kDFlashInter, err);
}

bool DFlash2Gpu::init_shared(const DFlash2Gpu& base, std::string& err) {
    release();
    err.clear();
    if (!base.d_scratch_ || !base.embed_mapped_ || !base.h_pred_cb_ || !base.h_succ_cb_) { err = "DFlash2Gpu: init_shared: the base drafter is not initialised"; return false; }
    shared_ = true;
    fp8_ = base.fp8_;
    for (int L = 0; L < kDFlashLayers; ++L) layers_[L] = base.layers_[L];
    fc_w_ = base.fc_w_;
    hidden_norm_w_ = base.hidden_norm_w_;
    norm_w_ = base.norm_w_;
    sel_hid_proj_w_ = base.sel_hid_proj_w_;
    kv_cat_w_ = base.kv_cat_w_;
    fc_fp8_ = base.fc_fp8_;
    kv_cat_fp8_ = base.kv_cat_fp8_;
    sel_hid_proj_fp8_ = base.sel_hid_proj_fp8_;
    d_head_ = base.d_head_;
    d_head_fp8_ = base.d_head_fp8_;
    d_head_scale_ = base.d_head_scale_;
    head_rows_ = base.head_rows_;
    h_pred_cb_ = base.h_pred_cb_;
    h_succ_cb_ = base.h_succ_cb_;
    embed_mapped_ = base.embed_mapped_;
    if (!fp8_ && !create_handles(err)) return false;
    dfg::set_attention_limits();
    if (!alloc_scratch(false, err)) return false;
    d_head_ids_ = base.d_head_ids_;
    return ok(cudaMemcpy(d_mask_row_, base.d_mask_row_, kHidden * 2, cudaMemcpyDeviceToDevice), "mask row", err);
}

void DFlash2Gpu::copy_context_from(const DFlash2Gpu& other, cudaStream_t s) {
    if (&other == this) return;
    for (int L = 0; L < kDFlashLayers; ++L) {   // a layer at a time: a context's ring may be pool pages
        if (!ring_k_[L] || !other.ring_k_[L]) return;
        cudaMemcpyAsync(ring_k_[L], other.ring_k_[L], kLayerKvStride * 2, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(ring_v_[L], other.ring_v_[L], kLayerKvStride * 2, cudaMemcpyDeviceToDevice, s);
    }
}

bool DFlash2Gpu::alloc_scratch(bool own_head_ids, std::string& err) {
    // one arena for all device buffers
    size_t total = 0;
    std::vector<std::pair<void**, size_t>> plan;
    const auto want = [&](auto*& p, size_t count) {
        plan.emplace_back(reinterpret_cast<void**>(&p), total);
        total += (count * sizeof(*p) + 255) & ~size_t(255);
    };
    const size_t H = kHidden;
    want(d_kv_k_, kKvElems); want(d_kv_v_, kKvElems); want(d_mask_row_, H);
    want(d_res_, 8 * H); want(d_h_, 8 * H); want(d_conv_in_, 8 * H); want(d_proj_, 8 * 512); want(d_d1_, 8 * 256);
    want(d_q_, 8 * H); want(d_k_, 8 * 256); want(d_v_, 8 * 256); want(d_attn_, 8 * H); want(d_sub_, 8 * H);
    if (!fp8_) { want(d_gate_, 8 * kDFlashInter); want(d_up_, 8 * kDFlashInter); }
    want(d_mid_, 8 * kDFlashInter);
    want(d_logits_, static_cast<size_t>(7) * head_rows_);
    want(d_top_tmp_ids_, 7 * 64 * 16); want(d_top_tmp_vals_, 7 * 64 * 16);
    want(d_cand_ids_, 7 * 16); want(d_cand_vals_, 7 * 16); want(d_cand_global_, 7 * 16);
    want(d_proj_h_, 7 * kDFlashSelectorRank);
    want(d_cb_succ_, 112 * kDFlashSelectorRank); want(d_cb_pred_, 97 * kDFlashSelectorRank);
    want(d_lat_best_, 7 * 16); want(d_lat_conf_, 7 * 16); want(d_rope_, 8 * 64); want(d_inv_freq_, 64);
    want(d_att_acc_, 128 * dfg::kAttnChunks * 32); want(d_att_ml_, 128 * dfg::kAttnChunks);
    if (!fp8_) want(d_lt_ws_, kLtWorkspace);
    want(d_ctx_aux_, static_cast<size_t>(kMaxT) * kAuxDim);
    want(d_ctx_proj_, kMaxT * H); want(d_ctx_hid_, kMaxT * H); want(d_ctx_kv_, kMaxT * 5 * 512);
    want(d_warm_in_, 2);
    want(d_out_, 1);
    if (own_head_ids) want(d_head_ids_, head_rows_);
    if (!ok(cudaMalloc(&d_scratch_, total), "cudaMalloc(scratch)", err)) return false;
    for (const auto& [pp, off] : plan) *pp = static_cast<uint8_t*>(d_scratch_) + off;
    vram_bytes_ += total;
    for (int L = 0; L < kDFlashLayers; ++L) {
        ring_k_[L] = d_kv_k_ + L * kLayerKvStride;
        ring_v_[L] = d_kv_v_ + L * kLayerKvStride;
    }

    if (!ok(cudaMemset(d_scratch_, 0, total), "clear", err)) return false;
    double inv_freq[64];
    for (int p = 0; p < 64; ++p) inv_freq[p] = 1.0 / std::pow(static_cast<double>(static_cast<float>(kRopeTheta)), 2.0 * p / 128.0);
    if (!ok(cudaMemcpy(d_inv_freq_, inv_freq, sizeof(inv_freq), cudaMemcpyHostToDevice), "rope table", err)) return false;
    if (!ok(cudaHostAlloc(reinterpret_cast<void**>(&h_out_), sizeof(DFlash2DraftOut), cudaHostAllocMapped), "mapped out", err))
        return false;
    std::memset(h_out_, 0, sizeof(DFlash2DraftOut));
    void* od = nullptr;
    if (!ok(cudaHostGetDevicePointer(&od, h_out_, 0), "mapped out pointer", err)) return false;
    h_out_dev_ = static_cast<DFlash2DraftOut*>(od);
    return true;
}

void DFlash2Gpu::reset(cudaStream_t s) {
    for (int L = 0; L < kDFlashLayers; ++L) {
        if (!ring_k_[L]) return;   // (a context without its ring)
        cudaMemsetAsync(ring_k_[L], 0, kLayerKvStride * 2, s);
        cudaMemsetAsync(ring_v_[L], 0, kLayerKvStride * 2, s);
    }
}

// cuBLAS GEMM with the shapes, flags and compute type of the reference arithmetic (used where its algorithm choice is already good).
void DFlash2Gpu::gemm(const uint16_t* W_nk, const uint16_t* X_tk, void* Y_tn, cudaDataType y_type, int T, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha, W_nk, CUDA_R_16BF, K, X_tk, CUDA_R_16BF, K, &beta, Y_tn,
                 y_type, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// cuBLAS picks split-K = 1 for the [2048, 2048] and [2048, 6144] projections with 8 rows, which leaves the GPU latency bound
// (12 us / 35 us). The split-K = 16 algorithm of the same kernel family runs them in 8 us / 19 us.
bool DFlash2Gpu::lt_prepare(LtGemm& g, int N, int K, std::string& err) {
    const auto fail = [&](const char* what) { err = std::string("DFlash2Gpu: cublasLt ") + what; return false; };
    if (cublasLtMatmulDescCreate(&g.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return fail("desc");
    const cublasOperation_t trans = CUBLAS_OP_T;
    if (cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&g.a, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&g.b, CUDA_R_16BF, K, 8, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&g.c, CUDA_R_16BF, N, 8, N) != CUBLAS_STATUS_SUCCESS) return fail("layout");
    cublasLtMatmulPreference_t pref;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return fail("preference");
    const size_t ws = kLtWorkspace;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t res[32];
    int n = 0;
    const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt_, g.op, g.a, g.b, g.c, g.c, pref, 32, res, &n);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || n == 0) return fail("heuristic");
    int pick = 0;
    for (int i = 0; i < n; ++i) {
        int split = 0;
        size_t got = 0;
        if (res[i].state == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &got) ==
                CUBLAS_STATUS_SUCCESS && split == 16) { pick = i; break; }
    }
    g.algo = res[pick].algo;   // no split-K=16 candidate (another cuBLAS version): the library's first choice
    return true;
}

void DFlash2Gpu::lt_gemm(const LtGemm& g, const uint16_t* W_nk, const uint16_t* X_tk, uint16_t* Y_tn, cudaStream_t s) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmul(lt_, g.op, &alpha, W_nk, g.a, X_tk, g.b, &beta, Y_tn, g.c, Y_tn, g.c, &g.algo, d_lt_ws_, kLtWorkspace, s);
}

void DFlash2Gpu::gemm_side(const uint16_t* W_nk, const uint16_t* X_tk, uint16_t* Y_tn, int T, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas_side_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha, W_nk, CUDA_R_16BF, K, X_tk, CUDA_R_16BF, K, &beta, Y_tn,
                 CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// fork: work issued on the side stream starts after everything issued on `s` so far; join: `s` waits for the side stream.
// Under capture these become the two edges of a parallel branch of the graph.
void DFlash2Gpu::fork(cudaStream_t s) {
    cudaEventRecord(ev_fork_, s);
    cudaStreamWaitEvent(side_, ev_fork_);
}
void DFlash2Gpu::join(cudaStream_t s) {
    cudaEventRecord(ev_join_, side_);
    cudaStreamWaitEvent(s, ev_join_);
}

void DFlash2Gpu::enqueue_draft_with(const int32_t* d_anchor, const int32_t* d_ctx_len, cudaStream_t s) {
    if (fp8_) {
        dfg::launch_init_block(embed_mapped_, d_anchor, d_ctx_len, d_mask_row_, d_res_, d_rope_, d_inv_freq_, s);
        dfg::launch_rmsnorm_bf16(d_res_, layers_[0].input_norm, d_h_, 8, kHidden, kRmsEps, s);
        for (int L = 0; L < kDFlashLayers; ++L) {
            const Layer& l = layers_[L];
            if (L > 0)
                dfg::launch_conv_finish_add_norm(d_sub_, d_d1_, layers_[L - 1].mlp_conv_base + 2 * kHidden, d_res_, l.input_norm,
                                                 d_h_, kRmsEps, s);
            dfg::launch_fp8_gemv_bf16_out(l.attn_conv_fp8.w, l.attn_conv_fp8.sc, d_h_, d_proj_, 8, 512, kHidden, s);
            dfg::launch_conv_prepare(d_proj_, d_h_, l.attn_conv_base, d_conv_in_, d_d1_, s);
            dfg::launch_fp8_qkv_fused(l.qkv_fp8.w, l.qkv_fp8.sc, d_conv_in_, d_q_, d_k_, d_v_, kHidden, s);
            dfg::launch_blk_qk_norm_rope(d_q_, d_k_, l.q_norm, l.k_norm, d_rope_, kRmsEps, s);
            dfg::launch_blk_attend(d_q_, d_k_, d_v_, d_kv_k_ + L * kLayerKvStride, d_kv_v_ + L * kLayerKvStride, d_attn_,
                                   d_ctx_len, kDFlashWindow, d_att_acc_, d_att_ml_, s);
            dfg::launch_fp8_gemv_bf16_out(l.o_fp8.w, l.o_fp8.sc, d_attn_, d_sub_, 8, kHidden, kHidden, s);
            dfg::launch_conv_finish_add_norm(d_sub_, d_d1_, l.attn_conv_base + 2 * kHidden, d_res_, l.post_attn_norm, d_h_,
                                             kRmsEps, s);
            dfg::launch_fp8_gemv_bf16_out(l.mlp_conv_fp8.w, l.mlp_conv_fp8.sc, d_h_, d_proj_, 8, 512, kHidden, s);
            dfg::launch_conv_prepare(d_proj_, d_h_, l.mlp_conv_base, d_conv_in_, d_d1_, s);
            dfg::launch_fp8_gate_up_silu(l.gate_fp8.w, l.gate_fp8.sc, l.up_fp8.w, l.up_fp8.sc, d_conv_in_, d_mid_,
                                         kDFlashInter, kHidden, s);
            dfg::launch_fp8_gemv_bf16_out(l.down_fp8.w, l.down_fp8.sc, d_mid_, d_sub_, 8, kHidden, kDFlashInter, s);
        }
        dfg::launch_conv_finish_add_norm(d_sub_, d_d1_, layers_[kDFlashLayers - 1].mlp_conv_base + 2 * kHidden, d_res_, norm_w_,
                                         d_h_, kRmsEps, s);
        const uint16_t* prop_h = d_h_ + kHidden;
        dfg::launch_fp8_gemv_f32_out(d_head_fp8_, d_head_scale_, prop_h, d_logits_, 7, head_rows_, kHidden, s);
        dfg::launch_topk16(d_logits_, 7, head_rows_, d_top_tmp_ids_, d_top_tmp_vals_, d_cand_ids_, d_cand_vals_, s);
        dfg::launch_fp8_gemv_f32_out(sel_hid_proj_fp8_.w, sel_hid_proj_fp8_.sc, prop_h, d_proj_h_, 7, kDFlashSelectorRank,
                                     kHidden, s);
        dfg::launch_cb_gather(h_succ_cb_, h_pred_cb_, d_cand_ids_, d_head_ids_, d_anchor, d_cand_global_, d_cb_succ_, d_cb_pred_,
                              s);
        dfg::launch_lattice(d_cand_vals_, d_proj_h_, d_cb_succ_, d_cb_pred_, d_lat_best_, d_lat_conf_, s);
        dfg::launch_walk(d_lat_best_, d_lat_conf_, d_cand_global_, d_anchor, d_out_, h_out_dev_, s);
        return;
    }
    cublasSetStream(cublas_, s);
    cublasSetStream(cublas_side_, side_);
    dfg::launch_init_block(embed_mapped_, d_anchor, d_ctx_len, d_mask_row_, d_res_, d_rope_, d_inv_freq_, s);
    dfg::launch_rmsnorm_bf16(d_res_, layers_[0].input_norm, d_h_, 8, kHidden, kRmsEps, s);
    for (int L = 0; L < kDFlashLayers; ++L) {
        const Layer& l = layers_[L];
        if (L > 0)
            dfg::launch_conv_finish_add_norm(d_sub_, d_d1_, layers_[L - 1].mlp_conv_base + 2 * kHidden, d_res_, l.input_norm, d_h_,
                                             kRmsEps, s);
        gemm(l.attn_conv_proj, d_h_, d_proj_, CUDA_R_16BF, 8, 512, kHidden);
        dfg::launch_conv_prepare(d_proj_, d_h_, l.attn_conv_base, d_conv_in_, d_d1_, s);
        fork(s);                                                       // q  |  k, v
        lt_gemm(lt_square_, l.q_proj, d_conv_in_, d_q_, s);
        gemm_side(l.k_proj, d_conv_in_, d_k_, 8, 256, kHidden);
        gemm_side(l.v_proj, d_conv_in_, d_v_, 8, 256, kHidden);
        join(s);
        dfg::launch_blk_qk_norm_rope(d_q_, d_k_, l.q_norm, l.k_norm, d_rope_, kRmsEps, s);
        dfg::launch_blk_attend(d_q_, d_k_, d_v_, d_kv_k_ + L * kLayerKvStride, d_kv_v_ + L * kLayerKvStride, d_attn_, d_ctx_len,
                               kDFlashWindow, d_att_acc_, d_att_ml_, s);
        lt_gemm(lt_square_, l.o_proj, d_attn_, d_sub_, s);
        dfg::launch_conv_finish_add_norm(d_sub_, d_d1_, l.attn_conv_base + 2 * kHidden, d_res_, l.post_attn_norm, d_h_, kRmsEps, s);
        gemm(l.mlp_conv_proj, d_h_, d_proj_, CUDA_R_16BF, 8, 512, kHidden);
        dfg::launch_conv_prepare(d_proj_, d_h_, l.mlp_conv_base, d_conv_in_, d_d1_, s);
        fork(s);                                                       // gate  |  up
        gemm(l.gate_proj, d_conv_in_, d_gate_, CUDA_R_16BF, 8, kDFlashInter, kHidden);
        gemm_side(l.up_proj, d_conv_in_, d_up_, 8, kDFlashInter, kHidden);
        join(s);
        dfg::launch_silu_mul(d_gate_, d_up_, d_mid_, 8 * kDFlashInter, s);
        lt_gemm(lt_down_, l.down_proj, d_mid_, d_sub_, s);
    }
    dfg::launch_conv_finish_add_norm(d_sub_, d_d1_, layers_[kDFlashLayers - 1].mlp_conv_base + 2 * kHidden, d_res_, norm_w_, d_h_,
                                     kRmsEps, s);
    const uint16_t* prop_h = d_h_ + kHidden;
    fork(s);                                                           // head + top-16  |  selector projection
    gemm(d_head_, prop_h, d_logits_, CUDA_R_32F, 7, head_rows_, kHidden);
    dfg::launch_topk16(d_logits_, 7, head_rows_, d_top_tmp_ids_, d_top_tmp_vals_, d_cand_ids_, d_cand_vals_, s);
    {
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas_side_, CUBLAS_OP_T, CUBLAS_OP_N, kDFlashSelectorRank, 7, kHidden, &alpha, sel_hid_proj_w_, CUDA_R_16BF,
                     kHidden, prop_h, CUDA_R_16BF, kHidden, &beta, d_proj_h_, CUDA_R_32F, kDFlashSelectorRank, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    join(s);
    dfg::launch_cb_gather(h_succ_cb_, h_pred_cb_, d_cand_ids_, d_head_ids_, d_anchor, d_cand_global_, d_cb_succ_, d_cb_pred_, s);
    dfg::launch_lattice(d_cand_vals_, d_proj_h_, d_cb_succ_, d_cb_pred_, d_lat_best_, d_lat_conf_, s);
    dfg::launch_walk(d_lat_best_, d_lat_conf_, d_cand_global_, d_anchor, d_out_, h_out_dev_, s);
}

void DFlash2Gpu::enqueue_draft(cudaStream_t s) { enqueue_draft_with(bind_.d_anchor, bind_.d_ctx_len, s); }

bool DFlash2Gpu::capture_draft(int max_k, cudaStream_t s) {
    if (context_only_) return false;   // (it drafts in batched passes only)
    if (!d_scratch_ || !bind_.d_anchor || !bind_.d_ctx_len || max_k < 1 || max_k > kMaxK) return false;
    if (draft_graph_) { cudaGraphExecDestroy(draft_graph_); draft_graph_ = nullptr; }
    // warm up (cuBLAS workspace / kernel selection) on private inputs: the bound values may not be initialised yet
    const int32_t warm[2] = {0, 1};
    std::string err;
    if (cudaMemcpy(d_warm_in_, warm, sizeof(warm), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    enqueue_draft_with(d_warm_in_, d_warm_in_ + 1, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) { cudaGetLastError(); return false; }
    cudaMemset(d_out_, 0, sizeof(DFlash2DraftOut));
    std::memset(h_out_, 0, sizeof(DFlash2DraftOut));

    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { cudaGetLastError(); return false; }
    enqueue_draft(s);
    if (cudaStreamEndCapture(s, &graph) != cudaSuccess || !graph) { cudaGetLastError(); return false; }
    size_t nodes = 0;
    cudaGraphGetNodes(graph, nullptr, &nodes);
    draft_nodes_ = static_cast<int>(nodes);
    const cudaError_t ce = cudaGraphInstantiate(&draft_graph_, graph, 0);
    cudaGraphDestroy(graph);
    if (ce != cudaSuccess) { cudaGetLastError(); draft_graph_ = nullptr; return false; }
    return true;
}

// The block is always 8 rows (a row depends only on earlier rows, so a smaller k reads a prefix of the same result).
void DFlash2Gpu::launch_draft(int /*k*/, cudaStream_t s) {
    if (draft_graph_) cudaGraphLaunch(draft_graph_, s);
}

void DFlash2Gpu::enqueue_append(const uint16_t* d_aux, int T, const int32_t* d_pos0, int pos_off, const int32_t* d_n_keep,
                                cudaStream_t s) {
    dfg::KNormPtrs kn{};
    for (int L = 0; L < kDFlashLayers; ++L) kn.w[L] = layers_[L].k_norm;
    if (fp8_) {
        dfg::launch_fp8_gemv_f32_out(fc_fp8_.w, fc_fp8_.sc, d_aux, d_ctx_proj_, T, kHidden, kAuxDim, s);
        dfg::launch_rmsnorm_f32_round(d_ctx_proj_, hidden_norm_w_, d_ctx_hid_, T, kHidden, kRmsEps, s);
        dfg::launch_fp8_gemv_f32_in_out(kv_cat_fp8_.w, kv_cat_fp8_.sc, d_ctx_hid_, d_ctx_kv_, T, kDFlashLayers * 512, kHidden, s);
        if (context_only_)
            dfg::launch_ctx_store_refs(d_ctx_kv_, kn, d_refs_, d_pos0, pos_off, d_n_keep, T, kDFlashWindow, static_cast<float>(kRopeTheta),
                                       kRmsEps, s);
        else
            dfg::launch_ctx_store(d_ctx_kv_, kn, d_kv_k_, d_kv_v_, d_pos0, pos_off, d_n_keep, T, kDFlashWindow,
                                  static_cast<float>(kRopeTheta), kRmsEps, s);
        return;
    }
    const auto raw = [](const uint16_t* w, uint32_t rows, uint32_t cols) {
        return WeightMatrix(w, rows, cols, Codec::RawBf16, static_cast<uint64_t>(rows) * cols * 2);
    };
    dfg::launch_bf16_to_f32(d_aux, d_ctx_aux_, T * kAuxDim, s);
    win_gemv(raw(fc_w_, kHidden, kAuxDim), d_ctx_aux_, kAuxDim, d_ctx_proj_, kHidden, T, s);
    dfg::launch_rmsnorm_f32_round(d_ctx_proj_, hidden_norm_w_, d_ctx_hid_, T, kHidden, kRmsEps, s);
    // ONE projection for all 10 k / v matrices (was 10 serial win_gemv launches): out row = [L0k L0v L1k L1v ...] = d_ctx_kv_ [T][5 * 512]
    win_gemv(raw(kv_cat_w_, kDFlashLayers * 512, kHidden), d_ctx_hid_, kHidden, d_ctx_kv_, kDFlashLayers * 512, T, s);
    dfg::launch_ctx_store(d_ctx_kv_, kn, d_kv_k_, d_kv_v_, d_pos0, pos_off, d_n_keep, T, kDFlashWindow,
                          static_cast<float>(kRopeTheta), kRmsEps, s);
}

void DFlash2Gpu::launch_commit(const int32_t* d_n_keep, int T, cudaStream_t s) {
    enqueue_append(bind_.d_aux, std::clamp(T, 1, kMaxT), bind_.d_pos0, 0, d_n_keep, s);
}

// ---- the batched pass (see the header)

bool DFlash2Gpu::init_batch(std::string& err) {
    if (!fp8_ || !d_scratch_) { err = "DFlash2Gpu: the batched pass needs an initialised drafter with FP8 weights"; return false; }
    if (d_batch_) return true;
    constexpr int P = kPassSlots, R = 8 * kPassSlots;
    size_t total = 0;
    std::vector<std::pair<void**, size_t>> plan;
    const auto want = [&](auto*& p, size_t count) {
        plan.emplace_back(reinterpret_cast<void**>(&p), total);
        total += (count * sizeof(*p) + 255) & ~size_t(255);
    };
    const size_t H = kHidden;
    want(b_res_, R * H); want(b_h_, R * H); want(b_conv_in_, R * H); want(b_proj_, R * 512); want(b_d1_, R * 256);
    want(b_q_, R * H); want(b_k_, R * 256); want(b_v_, R * 256); want(b_attn_, R * H); want(b_sub_, R * H);
    want(b_mid_, static_cast<size_t>(R) * kDFlashInter);
    want(b_logits_, static_cast<size_t>(R) * head_rows_);
    want(b_top_tmp_ids_, P * 7 * 64 * 16); want(b_top_tmp_vals_, P * 7 * 64 * 16);
    want(b_cand_ids_, P * 7 * 16); want(b_cand_vals_, P * 7 * 16); want(b_cand_global_, P * 7 * 16);
    want(b_proj_h_, R * kDFlashSelectorRank);
    want(b_cb_succ_, P * 112 * kDFlashSelectorRank); want(b_cb_pred_, P * 97 * kDFlashSelectorRank);
    want(b_lat_best_, P * 7 * 16); want(b_lat_conf_, P * 7 * 16); want(b_rope_, R * 64);
    want(b_att_acc_, static_cast<size_t>(P) * 128 * dfg::kAttnChunks * 32); want(b_att_ml_, static_cast<size_t>(P) * 128 * dfg::kAttnChunks);
    if (!ok(cudaMalloc(&d_batch_, total), "cudaMalloc(batch pass)", err)) return false;
    for (const auto& [pp, off] : plan) *pp = static_cast<uint8_t*>(d_batch_) + off;
    batch_bytes_ = total;
    vram_bytes_ += total;
    return ok(cudaMemset(d_batch_, 0, total), "clear batch pass", err);
}

DFlash2SlotRefs DFlash2Gpu::own_refs() const {
    DFlash2SlotRefs r;
    r.anchor = bind_.d_anchor;
    r.ctx_len = bind_.d_ctx_len;
    for (int L = 0; L < kDFlashLayers; ++L) {
        r.ring_k[L] = ring_k_[L];
        r.ring_v[L] = ring_v_[L];
    }
    r.out = d_out_;
    r.mapped = h_out_dev_;
    return r;
}

// The launches are sized for blocks of 8 rows (T = 8m); the kernels read the pass's block (B) and rows (B * m) from the pass list:
// the blocks are packed (block i at rows Bi..), the GEMVs' row groups past B * m return, the per-block kernels take B rows and B - 1 proposals.
void DFlash2Gpu::enqueue_draft_batch(const DFlash2SlotRefs* d_slots, const int32_t* d_list, int m, cudaStream_t s) {
    m = std::clamp(m, 1, kPassSlots);
    const int T = 8 * m;
    const int32_t* d_rows = d_list + kPassSlots + 1;
    dfg::launch_init_block_batch(embed_mapped_, d_slots, d_list, m, d_mask_row_, b_res_, b_rope_, d_inv_freq_, s);
    dfg::launch_rmsnorm_bf16(b_res_, layers_[0].input_norm, b_h_, T, kHidden, kRmsEps, s);
    for (int L = 0; L < kDFlashLayers; ++L) {
        const Layer& l = layers_[L];
        if (L > 0)
            dfg::launch_conv_finish_add_norm_rows(b_sub_, b_d1_, layers_[L - 1].mlp_conv_base + 2 * kHidden, b_res_, l.input_norm, b_h_, kRmsEps,
                                                  T, s, d_list);
        dfg::launch_fp8_gemv_bf16_out(l.attn_conv_fp8.w, l.attn_conv_fp8.sc, b_h_, b_proj_, T, 512, kHidden, s, d_rows);
        dfg::launch_conv_prepare_rows(b_proj_, b_h_, l.attn_conv_base, b_conv_in_, b_d1_, T, s, d_list);
        dfg::launch_fp8_qkv_fused_rows(l.qkv_fp8.w, l.qkv_fp8.sc, b_conv_in_, b_q_, b_k_, b_v_, kHidden, T, s, d_rows);
        dfg::launch_blk_qk_norm_rope_rows(b_q_, b_k_, l.q_norm, l.k_norm, b_rope_, kRmsEps, T, s);
        dfg::launch_blk_attend_batch(b_q_, b_k_, b_v_, d_slots, d_list, m, L, b_attn_, kDFlashWindow, b_att_acc_, b_att_ml_, s);
        dfg::launch_fp8_gemv_bf16_out(l.o_fp8.w, l.o_fp8.sc, b_attn_, b_sub_, T, kHidden, kHidden, s, d_rows);
        dfg::launch_conv_finish_add_norm_rows(b_sub_, b_d1_, l.attn_conv_base + 2 * kHidden, b_res_, l.post_attn_norm, b_h_, kRmsEps, T, s, d_list);
        dfg::launch_fp8_gemv_bf16_out(l.mlp_conv_fp8.w, l.mlp_conv_fp8.sc, b_h_, b_proj_, T, 512, kHidden, s, d_rows);
        dfg::launch_conv_prepare_rows(b_proj_, b_h_, l.mlp_conv_base, b_conv_in_, b_d1_, T, s, d_list);
        dfg::launch_fp8_gate_up_silu_rows(l.gate_fp8.w, l.gate_fp8.sc, l.up_fp8.w, l.up_fp8.sc, b_conv_in_, b_mid_, kDFlashInter, kHidden, T, s,
                                          d_rows);
        dfg::launch_fp8_gemv_bf16_out(l.down_fp8.w, l.down_fp8.sc, b_mid_, b_sub_, T, kHidden, kDFlashInter, s, d_rows);
    }
    dfg::launch_conv_finish_add_norm_rows(b_sub_, b_d1_, layers_[kDFlashLayers - 1].mlp_conv_base + 2 * kHidden, b_res_, norm_w_, b_h_, kRmsEps,
                                          T, s, d_list);
    // the proposal head and the selector projection over every row (row 0 of a block is not a proposal: computed, not read)
    dfg::launch_fp8_gemv_f32_out(d_head_fp8_, d_head_scale_, b_h_, b_logits_, T, head_rows_, kHidden, s, d_rows);
    dfg::launch_topk16_blocks(b_logits_, m, head_rows_, b_top_tmp_ids_, b_top_tmp_vals_, b_cand_ids_, b_cand_vals_, d_list, s);
    dfg::launch_fp8_gemv_f32_out(sel_hid_proj_fp8_.w, sel_hid_proj_fp8_.sc, b_h_, b_proj_h_, T, kDFlashSelectorRank, kHidden, s, d_rows);
    dfg::launch_cb_gather_batch(h_succ_cb_, h_pred_cb_, b_cand_ids_, d_head_ids_, d_slots, d_list, m, b_cand_global_, b_cb_succ_, b_cb_pred_, s);
    dfg::launch_lattice_batch(b_cand_vals_, b_proj_h_, b_cb_succ_, b_cb_pred_, b_lat_best_, b_lat_conf_, d_list, m, s);
    dfg::launch_walk_batch(b_lat_best_, b_lat_conf_, b_cand_global_, d_slots, d_list, m, s);
}

bool DFlash2Gpu::init_context(const DFlash2Gpu& base, const DFlash2SlotRefs* d_refs, std::string& err) {
    release();
    err.clear();
    if (!base.fp8_ || !base.d_scratch_ || !d_refs) { err = "DFlash2Gpu: init_context needs an initialised FP8 drafter and a table entry"; return false; }
    shared_ = true;
    context_only_ = true;
    fp8_ = true;
    for (int L = 0; L < kDFlashLayers; ++L) layers_[L] = base.layers_[L];
    fc_w_ = base.fc_w_;
    hidden_norm_w_ = base.hidden_norm_w_;
    norm_w_ = base.norm_w_;
    sel_hid_proj_w_ = base.sel_hid_proj_w_;
    kv_cat_w_ = base.kv_cat_w_;
    fc_fp8_ = base.fc_fp8_;
    kv_cat_fp8_ = base.kv_cat_fp8_;
    sel_hid_proj_fp8_ = base.sel_hid_proj_fp8_;
    d_head_ = base.d_head_;
    d_head_fp8_ = base.d_head_fp8_;
    d_head_scale_ = base.d_head_scale_;
    head_rows_ = base.head_rows_;
    h_pred_cb_ = base.h_pred_cb_;
    h_succ_cb_ = base.h_succ_cb_;
    embed_mapped_ = base.embed_mapped_;
    d_head_ids_ = base.d_head_ids_;
    d_refs_ = d_refs;
    // what a context's commit and record need (FP8 commit: no BF16 widening of the taps)
    size_t total = 0;
    std::vector<std::pair<void**, size_t>> plan;
    const auto want = [&](auto*& p, size_t count) {
        plan.emplace_back(reinterpret_cast<void**>(&p), total);
        total += (count * sizeof(*p) + 255) & ~size_t(255);
    };
    want(d_ctx_proj_, kMaxT * kHidden); want(d_ctx_hid_, kMaxT * kHidden); want(d_ctx_kv_, kMaxT * 5 * 512);
    want(d_out_, 1);
    if (!ok(cudaMalloc(&d_scratch_, total), "cudaMalloc(context)", err)) return false;
    for (const auto& [pp, off] : plan) *pp = static_cast<uint8_t*>(d_scratch_) + off;
    vram_bytes_ += total;
    if (!ok(cudaMemset(d_scratch_, 0, total), "clear", err)) return false;
    if (!ok(cudaHostAlloc(reinterpret_cast<void**>(&h_out_), sizeof(DFlash2DraftOut), cudaHostAllocMapped), "mapped out", err)) return false;
    std::memset(h_out_, 0, sizeof(DFlash2DraftOut));
    void* od = nullptr;
    if (!ok(cudaHostGetDevicePointer(&od, h_out_, 0), "mapped out pointer", err)) return false;
    h_out_dev_ = static_cast<DFlash2DraftOut*>(od);
    return true;
}

void DFlash2Gpu::bind_ring(uint16_t* const k[5], uint16_t* const v[5], cudaStream_t s, bool keep) {
    for (int L = 0; L < kDFlashLayers; ++L) {
        ring_k_[L] = k[L];
        ring_v_[L] = v[L];
    }
    if (!keep) reset(s);
}

void DFlash2Gpu::unbind_ring() {
    for (int L = 0; L < kDFlashLayers; ++L) ring_k_[L] = ring_v_[L] = nullptr;
}

void DFlash2Gpu::set_slot_refs(DFlash2SlotRefs* d_dst, const DFlash2SlotRefs& value, cudaStream_t s) { dfg::launch_set_slot_refs(d_dst, value, s); }

void DFlash2Gpu::set_pass_list(int32_t* d_dst, const int* slots, int m, cudaStream_t s, int block) {
    dfg::PassList l{};
    m = std::clamp(m, 0, kPassSlots);
    for (int i = 0; i < m; ++i) l.slot[i] = slots[i];
    l.block = std::clamp(block, 2, kMaxT);
    l.rows = l.block * m;
    dfg::launch_set_pass_list(d_dst, l, m, s);
}

void DFlash2Gpu::append(const uint16_t* d_aux, int n, int start_pos, cudaStream_t s) {
    // only the last window positions can ever be read
    int done = std::max(0, n - kDFlashWindow);
    while (done < n) {
        const int T = std::min(kMaxT, n - done);
        enqueue_append(d_aux + static_cast<size_t>(done) * kAuxDim, T, nullptr, start_pos + done, nullptr, s);
        done += T;
    }
}

}  // namespace bfuzed
