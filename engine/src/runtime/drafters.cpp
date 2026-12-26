// See drafters.hpp.
#include "drafters.hpp"

#include "../draft/dflash2_gpu.hpp"
#include "../draft/dflash2_gpu_kernels.hpp"
#include "../draft/mtp_batch.hpp"
#include "../draft/mtp_graph.hpp"
#include "../model_loader.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace bfuzed {
namespace {
constexpr int kEmbDim = 2048;

// token ids of the shortlist: the file's ids first, then the lowest ids not yet taken
std::vector<int32_t> shortlist_ids(const std::string& path, int n) {
    std::vector<int32_t> file_ids;
    if (!path.empty()) {
        if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            const long bytes = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            file_ids.resize(static_cast<size_t>(bytes) / sizeof(int32_t));
            file_ids.resize(std::fread(file_ids.data(), sizeof(int32_t), file_ids.size(), f));
            std::fclose(f);
        } else {
            console::detail("  [draft] cannot open draft vocab '%s'; using the lowest token ids\n", path.c_str());
        }
    }
    std::vector<uint8_t> taken(kVocabSize, 0);
    std::vector<int32_t> ids;
    ids.reserve(n);
    for (int32_t id : file_ids) {
        if (static_cast<int>(ids.size()) >= n) break;
        if (id >= 0 && id < kVocabSize && !taken[id]) { taken[id] = 1; ids.push_back(id); }
    }
    for (int32_t id = 0; static_cast<int>(ids.size()) < n && id < kVocabSize; ++id)
        if (!taken[id]) { taken[id] = 1; ids.push_back(id); }
    return ids;
}

}  // namespace

struct Drafters::Impl {
    DraftKind kind = DraftKind::None;
    std::unique_ptr<DFlash2Gpu> dflash;
    DFlash2Gpu* prompt_target = nullptr;   // set_prompt_target
    int prompt_slot = 0;                   // set_prompt_slot (MTP)
    MtpBatch* mtp_batch = nullptr;         // set_mtp_batch
    std::unique_ptr<MtpDrafter> mtp;
    uint16_t* d_head = nullptr;        // [head_rows][2048] BF16 (BF16 DFlash2 or MTP)
    uint8_t* d_head_fp8 = nullptr;     // [head_rows][2048] FP8 E4M3 (FP8 DFlash2)
    float* d_head_scale = nullptr;     // [head_rows] FP32 per-row scale (FP8 DFlash2)
    int32_t* d_head_ids = nullptr;
    std::vector<int32_t> head_ids;     // empty = identity (full vocabulary)
    int head_rows = 0;

    bool build_head(const DrafterEnv& env, bool fp8_head, cudaStream_t s, std::string& err) {
        const WeightMatrix& lm = env.model->wm.lm_head;
        if (!lm.valid() || lm.cols() != kEmbDim) { err = "draft head: no lm_head"; return false; }
        const int want = env.draft_vocab_size;
        const bool full = want <= 0 || want >= kVocabSize;
        head_rows = full ? kVocabSize : want;
        if (cudaMalloc(reinterpret_cast<void**>(&d_head_ids), static_cast<size_t>(head_rows) * sizeof(int32_t)) != cudaSuccess) {
            err = "draft head: cudaMalloc(ids) failed";
            return false;
        }
        std::vector<int32_t> ids;
        if (full) {
            ids.resize(kVocabSize);
            for (int i = 0; i < kVocabSize; ++i) ids[i] = i;
        } else {
            ids = shortlist_ids(env.draft_vocab_path, head_rows);
            head_ids = ids;
        }
        if (cudaMemcpy(d_head_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "draft head: id upload failed";
            return false;
        }
        if (fp8_head) {
            // Chunked quantization (<= 16 MiB transient BF16 staging) so init never spikes VRAM!
            if (cudaMalloc(reinterpret_cast<void**>(&d_head_fp8), static_cast<size_t>(head_rows) * kEmbDim) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_head_scale), static_cast<size_t>(head_rows) * sizeof(float)) != cudaSuccess) {
                err = "draft head: cudaMalloc(fp8) failed";
                return false;
            }
            constexpr int kChunkRows = 4096;   // 4096 * 2048 * 2B = 16 MiB transient
            uint16_t* d_stage = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&d_stage), static_cast<size_t>(kChunkRows) * kEmbDim * 2) != cudaSuccess) {
                err = "draft head: cudaMalloc(stage) failed";
                return false;
            }
            for (int r0 = 0; r0 < head_rows; r0 += kChunkRows) {
                const int n = std::min(kChunkRows, head_rows - r0);
                wm_gather_rows(lm, d_head_ids + r0, n, d_stage, s);
                dfg::launch_quantize_bf16_to_fp8_rowwise(d_stage, n, kEmbDim,
                                                         d_head_fp8 + static_cast<size_t>(r0) * kEmbDim,
                                                         d_head_scale + r0, s);
            }
            const cudaError_t se = cudaStreamSynchronize(s);
            cudaFree(d_stage);
            if (se != cudaSuccess) { err = "draft head: fp8 quantization failed"; return false; }
            return true;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_head), static_cast<size_t>(head_rows) * kEmbDim * 2) != cudaSuccess) {
            err = "draft head: cudaMalloc failed";
            return false;
        }
        if (full) wm_decompress(lm, d_head, s);
        else wm_gather_rows(lm, d_head_ids, head_rows, d_head, s);     // lossless: the original BF16 rows
        if (cudaStreamSynchronize(s) != cudaSuccess) { err = "draft head: building failed"; return false; }
        return true;
    }
};

Drafters::Drafters() : impl_(std::make_unique<Impl>()) {}
Drafters::~Drafters() { release(); }

void Drafters::release() {
    Impl& m = *impl_;
    m.prompt_target = nullptr;
    m.prompt_slot = 0;
    m.mtp_batch = nullptr;
    m.dflash.reset();
    m.mtp.reset();
    if (m.d_head) cudaFree(m.d_head);
    if (m.d_head_fp8) cudaFree(m.d_head_fp8);
    if (m.d_head_scale) cudaFree(m.d_head_scale);
    if (m.d_head_ids) cudaFree(m.d_head_ids);
    m.d_head = nullptr;
    m.d_head_fp8 = nullptr;
    m.d_head_scale = nullptr;
    m.d_head_ids = nullptr;
    m.head_ids.clear();
    m.kind = DraftKind::None;
}

DraftKind Drafters::kind() const { return impl_->kind; }

Drafter* Drafters::get() const {
    if (impl_->dflash) return impl_->dflash.get();
    if (impl_->mtp) return impl_->mtp.get();
    return nullptr;
}

DFlash2Gpu* Drafters::dflash() const { return impl_->dflash.get(); }
MtpDrafter* Drafters::mtp() const { return impl_->mtp.get(); }

void Drafters::set_prompt_target(DFlash2Gpu* d) { impl_->prompt_target = d; }
void Drafters::set_prompt_slot(int slot) { impl_->prompt_slot = slot; }
void Drafters::set_mtp_batch(MtpBatch* batch) { impl_->mtp_batch = batch; }

bool Drafters::create(DraftKind kind, const DrafterEnv& env, cudaStream_t s, std::string& err) {
    release();
    Impl& m = *impl_;
    if (kind == DraftKind::None) return true;
    if (!env.model || !env.refs.next_anchor) { err = "drafter: no model / window engine"; return false; }
    const bool fp8_df2 = (kind == DraftKind::DFlash2 && env.draft_fp8);
    if (!m.build_head(env, fp8_df2, s, err)) return false;
    if (kind == DraftKind::DFlash2) {
        if (!env.refs.aux || !env.refs.kv_len || !env.refs.pos0) { err = "drafter: the window engine writes no DFlash2 aux taps"; return false; }
        auto d = std::make_unique<DFlash2Gpu>();
        DFlash2GpuConfig c;
        c.weights = env.dflash;
        c.embed_tokens_host = env.model->embed_tokens_host.data();
        c.d_head = m.d_head;
        c.d_head_fp8 = m.d_head_fp8;
        c.d_head_scale = m.d_head_scale;
        c.head_rows = m.head_rows;
        c.head_ids = m.head_ids.empty() ? nullptr : m.head_ids.data();
        c.fp8 = fp8_df2;
        if (!d->init(c, err)) return false;
        DFlash2GpuBind b;
        b.d_anchor = env.refs.next_anchor;
        b.d_ctx_len = env.refs.kv_len;
        b.d_aux = env.refs.aux;
        b.d_pos0 = env.refs.pos0;
        d->bind(b);
        d->reset(s);
        m.dflash = std::move(d);
    } else {
        auto d = std::make_unique<MtpDrafter>();
        MtpConfig c;
        c.weights = &env.model->wm.mtp;
        c.d_rope_cos = env.rope_cos;
        c.d_rope_sin = env.rope_sin;
        c.d_rope_map = env.rope_map;
        c.d_embed = env.refs.embed_mapped;
        c.d_head = m.d_head;
        c.d_head_ids = m.d_head_ids;
        c.n_head = m.head_rows;
        c.max_seq = env.max_seq;
        c.kv = env.kv;
        c.cache = env.cache;
        c.d_residual = env.refs.R;
        c.d_next_anchor = env.refs.next_anchor;
        if (!d->init(c, err)) return false;
        // VRAM accounting: the drafter holds no per-token memory; its KV is one more layer of the pool pages
        m.mtp = std::move(d);
    }
    m.kind = kind;
    return true;
}

bool Drafters::append_prompt(const uint16_t* d_aux, const float* d_R, const int32_t* tokens, int n, int start_pos, cudaStream_t s,
                             std::string& err) {
    if (n <= 0) return true;
    if (impl_->dflash) {
        if (!d_aux) { err = "drafter prompt: DFlash2 needs the aux taps"; return false; }
        DFlash2Gpu* d = impl_->prompt_target ? impl_->prompt_target : impl_->dflash.get();
        if (start_pos == 0) d->reset(s);
        d->append(d_aux, n, start_pos, s);
    } else if (impl_->mtp) {
        if (!d_R || !tokens) { err = "drafter prompt: MTP needs the residual rows and the tokens"; return false; }
        if (impl_->prompt_slot > 0) {   // a secondary batch slot's prompt: its own context (without a batch drafter it has none: nothing to fill)
            if (impl_->mtp_batch && !impl_->mtp_batch->prefill(impl_->prompt_slot, d_R, tokens, n, start_pos, s, err)) return false;
            return true;
        }
        if (!impl_->mtp->prefill(d_R, tokens, n, start_pos, s)) { err = "drafter prompt: " + impl_->mtp->error(); return false; }
    }
    return true;
}

void Drafters::begin(int32_t anchor, int pos, cudaStream_t s) {
    if (impl_->mtp) impl_->mtp->reset(anchor, pos, s);
}

void Drafters::record_commit(const int32_t* d_n_keep, int T, bool drafted, cudaStream_t s) {
    if (impl_->mtp) impl_->mtp->record_commit(d_n_keep, T, drafted, s);
    else if (impl_->dflash) impl_->dflash->launch_commit(d_n_keep, T, s);
}

}  // namespace bfuzed
