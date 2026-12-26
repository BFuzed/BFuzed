#include "engine.hpp"
#include "config/spec_auto.hpp"
#include "kv/kv_tier_plan.hpp"
#include "memory/card_free.hpp"
#include "memory/card_watch.hpp"
#include "memory/ram_watch.hpp"
#include "memory/memory_probe.hpp"
#include "memory/rates_probe.hpp"
#include "memory/start_plan.hpp"
#include "cache/direct_file.hpp"
#include "cache/file_walk.hpp"
#include "cache/load_progress.hpp"
#include "memory/step_cost.hpp"
#include "weights/dense16.hpp"
#include "weights/hcc_access.hpp"
#include "prefill/pf_qsa.hpp"
#include "window/window_ops.hpp"
#include "runtime/drafters.hpp"
#include "runtime/batch_budget.hpp"
#include "runtime/accept_sample.hpp"
#include "runtime/draft_tap.hpp"
#include "runtime/port_rules.hpp"
#include "lora/lora_setup.hpp"
#include "per_device.hpp"

#include <immintrin.h>
#include "platform/crt.hpp"
#include "util/console.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <thread>
#include <vector>

namespace bfuzed {
namespace {
// ---- expert-cache VRAM budget ----------------------------------------------------------------------------------------------
// The cache takes everything that is free at its init except what is allocated AFTER it (CUDA graphs, window engine, the drafter)
// and a final margin that stays free for the whole run: Windows WDDM demotes allocations to shared system memory (and persistent-kernel
// blocks can stall for seconds) when the card is over-committed, so the margin covers other apps' growth (compositor,
// browser) and lazily loaded modules.
const MemPolicy kMemPolicy{};               // margins and floors of the memory contract (default margin 1.5 GiB of free VRAM at the END of a run, as cudaMemGetInfo reports it: the desktop shares this GPU)
// GB/s from locked RAM to the card: of the second one of two copies, the first one wakes the bus.
double copy_gbps(void* to, const void* from, size_t bytes, cudaStream_t s) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, s);
    cudaEventRecord(e0, s);
    cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, s);
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms > 0.0f ? (static_cast<double>(bytes) / 1e9) / (static_cast<double>(ms) / 1e3) : 0.0;
}

template <typename T>
bool alloc_dev(T*& ptr, size_t count, std::string& err, const char* tag) {
    cudaError_t ce = cudaMalloc(&ptr, count * sizeof(T));
    if (ce != cudaSuccess) {
        err = std::string("cudaMalloc(") + tag + ") failed: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

template <typename T>
bool alloc_mapped(T*& h_ptr, T*& d_ptr, size_t count, std::string& err, const char* tag) {
    cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&h_ptr), count * sizeof(T), cudaHostAllocMapped);
    if (ce != cudaSuccess) {
        err = std::string("cudaHostAllocMapped(") + tag + ") failed: " + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ptr), h_ptr, 0);
    if (ce != cudaSuccess) {
        err = std::string("cudaHostGetDevicePointer(") + tag + ") failed: " + cudaGetErrorString(ce);
        return false;
    }
    std::memset(h_ptr, 0, count * sizeof(T));
    return true;
}

template <typename T>
void free_dev(T*& ptr) {
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
}

template <typename T>
void free_host(T*& ptr) {
    if (ptr) { cudaFreeHost(const_cast<std::remove_volatile_t<T>*>(ptr)); ptr = nullptr; }
}

}  // namespace

BFuzedEngine::~BFuzedEngine() { release(); }

void BFuzedEngine::release() {
    kv_set_pin_yield_hook(nullptr);
    stop_memory_watch();
    stop_ram_watch();
    we_.release();
    peer_release();
    drafters_ = nullptr;
    free_dev(d_win_aux_);
    prefill_v2_release();

    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (ev_dma_done_) { cudaEventDestroy(ev_dma_done_); ev_dma_done_ = nullptr; }
    if (stream_compute_) { cudaStreamDestroy(stream_compute_); stream_compute_ = nullptr; }
    if (stream_dma_) { cudaStreamDestroy(stream_dma_); stream_dma_ = nullptr; }

    free_dev(d_rope_cos_); free_dev(d_rope_sin_);
    rope_prim_.release();
    rope_cur_ = &rope_prim_;
    free_dev(d_gdn_states_); free_dev(d_gdn_conv_states_);
    free_dev(d_idx_k_tail_);
    free_dev(d_ple_hist_);

    free_dev(d_moe_mid_); free_dev(d_logits_);
    free_dev(d_dense_scratch_); dense_scratch_bytes_ = 0;

    free_host(h_pf_emb_pinned_); free_host(h_pf_ple_pinned_);
    free_host(h_pf_top_ids_pinned_); free_host(h_pf_top_w_pinned_);
    free_host(h_pf_tok_idx_pinned_); free_host(h_pf_tok_w_pinned_);
    free_host(h_next_tok_mapped_); d_next_tok_mapped_ = nullptr;

    kv_tiers_.release();
    cache_.release();
    ple_.close();
    hc_comp_clear();
    for (void* q : hc_raw_keep_) cudaFree(q);
    hc_raw_keep_.clear();
    model_.release();
}

namespace {
// Compressed dense matrix -> decode to the BF16 scratch (same stream as cuBLAS) and use that as the GEMM operand.
const uint16_t* dense16_gemm_operand(const uint16_t* W, uint16_t* scratch, size_t scratch_bytes, cudaStream_t s) {
    if (hc_comp_raw_dropped()) {
        const uint16_t* r = hc_comp_gemm_operand(W, scratch, scratch_bytes, s);
        if (r != W) return r;
    }
    if (const BFuzedQDense* qd = bfuzedq_dense_find(W)) {   // codec 5 kept coded: decode through the one decoder of the engine
        const size_t qbytes = static_cast<size_t>(qd->rows) * qd->cols * 2ull;
        if (!scratch || qbytes > scratch_bytes) {
            console::detail("internal error: the product with a coded %ux%u matrix needs a %zu-byte scratch (have %zu)\n", qd->rows, qd->cols, qbytes, scratch_bytes);
            console::problem("Error: internal error\n");
            std::abort();
        }
        wm_decompress(WeightMatrix(W, qd->rows, qd->cols, Codec::BFuzedQ, qd->bytes), scratch, s);
        return scratch;
    }
    const Dense16Info* di = dense16_find(W);
    if (!di) return W;
    const size_t bytes = static_cast<size_t>(di->rows) * di->cols * 2ull;
    if (!scratch || bytes > scratch_bytes) {
        console::detail("internal error: the product with a compressed %ux%u matrix needs a %zu-byte scratch (have %zu)\n", di->rows, di->cols, bytes, scratch_bytes);
        console::problem("Error: internal error\n");
        std::abort();
    }
    launch_dense16_decompress(W, scratch, static_cast<int>(di->rows), static_cast<int>(di->cols), s);
    return scratch;
}
}  // namespace

void BFuzedEngine::gemm_bf16_f32(const uint16_t* W_nk, const uint16_t* X_tk, float* Y_tn, int T, int N, int K) {
    W_nk = dense16_gemm_operand(W_nk, d_dense_scratch_, dense_scratch_bytes_, stream_compute_);
    if (pfv2_active() && pfv2_->lt.gemm(W_nk, X_tk, Y_tn, T, N, K, stream_compute_)) return;
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas_,
                 CUBLAS_OP_T, CUBLAS_OP_N,
                 N, T, K,
                 &alpha,
                 W_nk, CUDA_R_16BF, K,
                 X_tk, CUDA_R_16BF, K,
                 &beta,
                 Y_tn, CUDA_R_32F, N,
                 CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

ExpertClassBudget compute_expert_class_budget(const LoadedModel& model, int n_layers) {
    const size_t n = static_cast<size_t>(n_layers) * kNumExperts;
    std::vector<uint64_t> sz(n, 0);
    for (size_t g = 0; g < n && g < model.expert_table.size(); ++g)
        sz[g] = align4k(model.expert_table[g].total_bytes);
    return expert_class_budget_from_sizes(sz, model.max_expert_slot_bytes);
}

uint64_t largest_expert_bytes(const std::string& path, bool want_mtp) {
    ExpertClassBudget cb{};
    return read_expert_class_budget(path, want_mtp, cb) ? cb.max_stride : 0;
}

// The RAM side of the memory contract (memory/memory_contract.hpp), resolved before anything is loaded: what the machine has, what
// the user allows, and whether the experts that are not in VRAM, the spare pool, the cold KV and the fixed caches fit.
bool BFuzedEngine::resolve_ram_contract(const EngineConfig& cfg, bool want_mtp, std::string& err) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    HostProbe host;
    std::string pin_note;
    RamNeedBase base;
    const bool have_host = probe_host(0, host, pin_note);
    const bool have_base = read_ram_need_base(cfg.model_path, want_mtp, base);
    MemPolicy pol = kMemPolicy;
    pol.ram_reserve = cfg.ram_reserve_spec;   // --ram-reserve (unset: the default share of the machine's RAM)
    ram_later_bytes_ = static_cast<uint64_t>(pol.ram_later_gib * kGiB);
    if (!have_host) {   // cannot probe: do not block
        ram_budget_ = RamBudget{};
        ram_budget_.cap = ram_budget_.pinned_cap = UINT64_MAX;
        return true;
    }
    {   // what the process holds now: the plan measures what the engine adds to it on the host before the expert pool is sized
        ram_base_ = process_memory();
        size_t f0 = 0, t0 = 0;
        if (cudaMemGetInfo(&f0, &t0) == cudaSuccess) ram_vram_free0_ = f0; else { cudaGetLastError(); ram_vram_free0_ = 0; }
    }
    if (!have_base) {
        ram_budget_ = RamBudget{};
        ram_budget_.cap = host_available(host);
        ram_budget_.pinned_cap = std::min(ram_budget_.cap, host.pin_room);
        return true;
    }
    ExpertClassBudget cb{};
    if (!read_expert_class_budget(cfg.model_path, want_mtp, cb)) cb = {};
    const uint64_t pool_bytes = cfg.vram_cache_gb > 0.0 ? static_cast<uint64_t>(cfg.vram_cache_gb * kGiB) : static_cast<uint64_t>(std::max(0, pre_pool_slots_)) * base.stride;
    RamNeeds need;
    need.experts = spare_experts_ram(cb, base.stride, pool_bytes, cache_opt_.spare_slots);
    need.cold = static_cast<uint64_t>(pre_cold_kv_gib_ * kGiB);
    // the engine's own host memory beside the pool: embeddings and caches (estimated now, measured again before the pool is sized), plus what still
    // comes after the plan (staging, the buffers of the first requests): the plan leaves it free on top of the reserve
    ram_other_est_ = base.embed_bytes + static_cast<uint64_t>(cfg.ple_cache_rows) * kPleRowBytes + (512ull << 20) + cfg.vision_host_bytes;
    ram_other_bytes_ = need.other = ram_other_est_ + ram_later_bytes_;
    if (!resolve_ram(cfg.ram_spec, host, pol, [&](uint64_t cap, uint64_t pinned) { return ram_musts(need, cap, pinned); }, ram_budget_, err)) return false;
    console::detail("  [memory] %s%s%s\n", console::ours(describe_ram(ram_budget_, host)), pin_note.empty() ? "" : " | ", console::ours(pin_note));
    return true;
}

// The VRAM side, resolved once the dense weights are loaded: the cap is what the engine may still allocate (an explicit --vram counts
// what the engine already holds), and the musts come from the planner: the margin shrinks only when they would not fit otherwise.
bool BFuzedEngine::resolve_vram_contract(const VramInputs& in, size_t free_b, size_t total_b, std::string& err) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    DeviceProbe dev;
    dev.free = free_b;                                        // free_by_both: not what this process alone sees
    dev.total = total_b;
    size_t own = free_b, own_total = 0;
    if (cudaMemGetInfo(&own, &own_total) != cudaSuccess) cudaGetLastError();
    // the engine's own allocations so far, and what the picture encoder keeps (allocated before the start: not in the difference). Of a card that other programs fill Windows gives this process less, and the runtime's
    // free memory falls by that, too: the system's count of what a process holds tells the two apart
    uint64_t held = start_free_vram_ > own ? start_free_vram_ - own : 0;
    if (uint64_t now = start_held_vram_ ? card_held(kMainDevice) : 0) {
        if (now > start_held_vram_) held = std::min(held, now - start_held_vram_);
    }
    held += cfg_.vision_vram_bytes;
    dev.held = held;
    MemSpec spec = cfg_.vram_spec;
    if (spec.given) {
        const uint64_t want = mem_spec_bytes(spec, dev.total);
        if (want <= held) {
            char buf[240];
            std::snprintf(buf, sizeof(buf), "Not enough GPU memory to start: --vram allows %.1f GB, needs at least %.1f GB\nOptions: a larger --vram | a shorter --ctx-size | --kv int8 | a smaller level",
                          static_cast<double>(want) / kGiB, static_cast<double>(held) / kGiB);
            err = buf;
            return false;
        }
        spec.percent = false;
        spec.value = static_cast<double>(want - held) / kGiB;
    }
    if (!resolve_vram(spec, dev, kMemPolicy, [&](uint64_t cap) { return vram_musts(in, free_b, held, cap); }, vram_budget_, err)) return false;
    console::detail("  [memory] %s\n", console::ours(describe_vram(vram_budget_, dev)));
    return true;
}

// --spec auto: the share (percent) of the routing that lands on the `n_file` experts the plan leaves in the model file. The routing profile gives it;
// without a profile the share of the experts stands in for it.
static double auto_file_share_pct(int n_file, int n_layers) {
    const double s = expert_file_routing_share_pct(n_file, n_layers);
    return s >= 0.0 ? s : 100.0 * static_cast<double>(n_file) / (static_cast<double>(n_layers) * kNumExperts);
}

// The step-cost inputs of one memory plan (memory/step_cost.hpp): `resident` experts on the card(s), `n_file` of the others in the model file, `copies`
// RAM copies of the residents (an evicted resident without one is written back).
struct PlanPrice {
    StepCostIn in;
    double file_experts = 0.0;
};
static StepCostIn plan_step_in(const MachineRates& rates, int total_experts, int layers, double resident, double avg_bytes, double kv_bytes, int n_file,
                               double copies) {
    StepCostIn s;
    s.rates = rates;
    s.total_experts = total_experts;
    s.layers = layers;
    s.resident_experts = resident;
    s.expert_bytes = avg_bytes;
    s.kv_bytes_per_tok = kv_bytes;
    s.file_mass = n_file > 0 ? std::max(0.0, auto_file_share_pct(n_file, layers)) / 100.0 : 0.0;
    s.writeback_share = (resident > 0.0 && resident < static_cast<double>(total_experts)) ? 1.0 - std::min(1.0, std::max(0.0, copies) / resident) : 0.0;
    return s;
}

bool BFuzedEngine::begin(const EngineConfig& cfg_in, std::string& err) {
    release();
    EngineConfig cfg = cfg_in;   // the start-up decisions (--spec auto before the load) change what this run uses
    cfg_ = cfg;
    parallel_slots_ = 0;
    peer_planned_ = 0;
    auto_file_tier_ = false;
    if (cfg.gpu_peer) {
        peer_planned_ = peer_slots_for(cfg, err);
        if (peer_planned_ < 16) return false;
    }
    const bool want_mtp = cfg.draft_mode == SpecMode::MTP;
    const int kv_layers = want_mtp ? kKvLayersWithMtp : kQsaLayers;   // the MTP drafter's layer is one more layer of every KV page
    // The rates of this machine, before any plan decision uses them: the card and the host link both ways now, the model file's read prices once
    // the first plan says the file is read around the OS cache (below; the file is read through it until then, cache/direct_file.hpp).
    std::vector<FileRecord> probe_recs;
    RatesProbeTimes probe_times;
    double probe_ms = 0.0;
    {
        load_progress::step("bus and drive");
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<BFuzedExpertEntry> et;
        if (read_expert_table(cfg.model_path, want_mtp, et)) {
            probe_recs.reserve(et.size());
            for (const BFuzedExpertEntry& e : et) probe_recs.push_back(FileRecord{e.file_offset, e.total_bytes});
            probe_recs = pick_probe_records(probe_recs, 48);
        }
        rates_ = probe_machine_rates(cfg.model_path, {}, &probe_times, cfg.link_expected_gbps);
        probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    load_progress::step("plan");
    pf_chunk_ = kPrefillMaxChunk;
    {
        int want = std::min(cfg.prefill_chunk, cfg.max_seq_len);
        if (cfg.prompt_hint > 0) want = std::min(want, (cfg.prompt_hint + 255) / 256 * 256);
        pf_chunk_ = std::max(kPrefillMaxChunk, want);
    }

    bool dense_raw_eff = cfg.dense_raw;   // --dense-raw (dev) forces it; otherwise the start pricing below decides per card
    model_.dense_raw = dense_raw_eff;
    model_.lora_plan = cfg.lora ? &cfg.lora->plan : nullptr;
    {
        // Estimate the dynamic spare_ram_slots = I(max_seq) + B_max + W_pf(C*) + 128 via plan_vram() so the RAM contract does not
        // count ~26 GiB of pinned memory too many at --ctx-size 1M (refined with exact F after model load).
        CardFree at_start;
        card_free(at_start);
        start_free_vram_ = at_start.own;
        start_held_vram_ = cfg_in.vram_spec.given ? card_held(kMainDevice) : 0;
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const uint64_t fb0 = free_by_both(at_start, static_cast<uint64_t>(kFullCardReserveGiB * kGiB)), tb0 = at_start.total;
        double est_free_gib = static_cast<double>(fb0) / kGiB;
        double est_total_gib = static_cast<double>(tb0) / kGiB;
        double est_margin_gib = kMemPolicy.vram_margin_gib;
        if (cfg.vram_spec.given) {   // an explicit ceiling replaces the margin
            est_free_gib = std::min(est_free_gib, static_cast<double>(mem_spec_bytes(cfg.vram_spec, static_cast<uint64_t>(est_total_gib * kGiB))) / kGiB);
            est_margin_gib = 0.0;
        }
        est_free_gib = std::max(1.0, est_free_gib - 5.0);   // approximate dense weights + HCC + RoPE + GDN
        VramInputs pre_in{};
        pre_in.free_gib = est_free_gib;
        pre_in.desktop_margin_gib = est_margin_gib;
        pre_in.post_cache_gib = post_cache_reserve_gib(cfg) + 0.09;   // (+ the widest batch window's rows below, when every expert stays on the card)
        pre_in.kappa_per_pinned_gib = kPinnedVramPerGiB;
        pre_in.slot_bytes = 4513280ull;
        ExpertClassBudget pre_cb{};
        if (read_expert_class_budget(cfg.model_path, want_mtp, pre_cb)) {
            pre_in.slot_bytes = pre_cb.max_stride;
            pre_in.avg_expert_bytes = pre_cb.avg_bytes;
        }
        pre_in.total_experts = (want_mtp ? kNumExpertLayers : kNumLayers) * kNumExperts;
        pre_in.n_kv_layers = kv_layers;
        pre_in.kv_dtype = cfg.kv_dtype;
        pre_in.max_seq = cfg.max_seq_len;
        pre_in.draft_mode = static_cast<int>(cfg.draft_mode);
        pre_in.kv_policy = cfg.kv_policy;
        pre_in.kv_hot_tokens_override = cfg.kv_hot_tokens;
        pre_in.expert_floor_frac = cfg.expert_floor_frac;
        pre_in.pf_expert_floor = cfg.pf_expert_floor;
        pre_in.max_pf_chunk = pf_chunk_;
        VramPlan pre_plan = plan_vram(pre_in);
        if (cfg.gpu_auto.on && !cfg.gpu_peer) {   // one card or two: decided from the same estimate the RAM contract below uses
            const bool ok = pre_cb.max_stride > 0;
            gpu_auto_decide(cfg, pre_plan.expert_slots_at_max, ok ? pre_cb.max_stride : pre_in.slot_bytes, ok ? pre_cb.avg_bytes : 0, pre_in.total_experts);
        }
        {   // The widest batch window, priced in this estimate by the rule of the final plan (plan_batch_rows): its rows past 8 are reserved, and every decision taken from this estimate (--spec auto, the dense
            // weights' form, the file's read mode, the RAM contract) counts them. Priced as EXL3 (the codec is read below); a second card (gpu_auto_decide) means 8-row windows.
            bool whole = false;
            const int rows = plan_batch_rows(cfg_, pre_in, true, peer_planned_, whole);
            if (rows > kWinMaxT) {
                pre_in.post_cache_gib += batch_rows_extra_gib(cfg_, rows, true, true);
                pre_plan = plan_vram(pre_in);
            }
        }
        {   // The model file's read mode for this run; the pass that places the experts looks at the final plan again (ExpertCache::load_exclusive). When it is read around the memory its read prices are measured now.
            // The file stays in the memory that the computer has to spare, for the next start, where nearly all of the model lies on the card and the RAM has room for the file beside the engine's own: then no
            // expert has to stay in the file either, and what its reads cost need not be known.
            std::error_code none;
            const std::uintmax_t file_bytes = std::filesystem::file_size(cfg.model_path, none);
            const double slot = static_cast<double>(pre_in.slot_bytes), pool = std::max(0, pre_plan.pool_slots - 16) * slot;                           // 16: the victims' ring
            const double all = pre_cb.total_cls_bytes ? static_cast<double>(pre_cb.total_cls_bytes) : pre_in.total_experts * slot;
            const double ram = std::max(0.0, all - pool) + pre_plan.spare_ram_slots * slot + (pre_plan.cold_kv_ram_max_gib + 3.0) * kGiB;
            const bool every_on_card = !none && !cfg.gpu_peer && pool > 0.95 * all && worth_keeping(cfg.model_path, file_bytes, static_cast<uint64_t>(ram));
            const auto t1 = std::chrono::steady_clock::now();
            if (every_on_card) {
                probe_times.file_not_needed = true;
            } else {
                set_cached_reads("");
                probe_file_rates(cfg.model_path, probe_recs, rates_, &probe_times);
            }
            probe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            console::detail("  %s\n", console::ours(describe_rates(rates_, probe_ms, probe_times)));
        }
        auto use_pre_plan = [&](const VramPlan& p) {
            pre_pool_slots_ = p.pool_slots;
            pre_cold_kv_gib_ = p.cold_kv_ram_max_gib;
            cache_opt_.spare_slots = p.spare_ram_slots;
        };
        use_pre_plan(pre_plan);
        if (!resolve_ram_contract(cfg, want_mtp, err)) return false;
        if (cfg.draft_auto && cfg.draft_mode == SpecMode::DFLASH2) {
            // --spec auto, before anything is loaded: the predicted time per token of both plans on this machine (memory/step_cost.hpp). The plan of each
            // mode (dflash2 takes VRAM for the drafter) and the RAM contract give the experts on the card, in RAM and in the model file.
            VramInputs plain_in = pre_in;
            plain_in.draft_mode = 0;
            {
                EngineConfig c_plain = cfg;
                c_plain.draft_mode = SpecMode::NONE;
                plain_in.post_cache_gib = post_cache_reserve_gib(c_plain) + 0.09;
            }
            const VramPlan plain_plan = plan_vram(plain_in);
            const int n_exp_layers = want_mtp ? kNumExpertLayers : kNumLayers;
            const double stride = static_cast<double>(pre_cb.max_stride ? pre_cb.max_stride : pre_in.slot_bytes);
            const double avg = pre_cb.avg_bytes ? static_cast<double>(pre_cb.avg_bytes) : stride;
            // the experts of a plan that stay in the model file and the RAM copies left for the card's residents, as the load will place them (the same
            // arithmetic as the SSD tier's sizing after the load, with the plan's estimate of the card)
            auto price = [&](const VramPlan& p) {
                const double total = static_cast<double>(pre_in.total_experts);
                const double resident = std::min(total, static_cast<double>(p.experts_at_max + peer_planned_));
                const double outside = std::max(0.0, total - resident);
                double fit = outside, copies = resident;
                if (ram_budget_.cap != UINT64_MAX) {
                    const double cold = p.cold_kv_ram_max_gib * 1073741824.0;
                    const double spare = static_cast<double>(std::max(cache_opt_.spare_slots, 256)) * stride;
                    const double room_total = ram_budget_.cap > ram_other_bytes_ ? static_cast<double>(ram_budget_.cap - ram_other_bytes_) : 0.0;
                    const double room = std::min(room_total, static_cast<double>(ram_budget_.pinned_cap)) - cold - spare;
                    fit = std::clamp(room / avg, 0.0, outside);
                    copies = std::max(0.0, room / avg - outside);
                }
                PlanPrice r;
                r.file_experts = outside - fit;
                r.in = plan_step_in(rates_, pre_in.total_experts, n_exp_layers, resident, avg, p.est_kv_bytes_per_tok, static_cast<int>(r.file_experts), copies);
                return r;
            };
            const PlanPrice pd = price(pre_plan);
            const PlanPrice pp = price(plain_plan);
            config::SpecAutoInput in;
            in.drafter_files = true;
            in.priced = true;
            in.ms_draft = step_cost_drafted(pd.in, StepDraft::Dflash2).ms_tok;
            in.ms_plain = step_cost_plain(pp.in, 1).ms_tok;
            in.ssd_tier = pd.file_experts > 0.0;
            auto_file_tier_ = in.ssd_tier;
            in.ssd_routing_pct = 100.0 * pd.in.file_mass;
            const config::SpecAutoChoice choice = config::choose_spec(in);
            console::detail("  %s\n", console::ours(choice.line));
            if (choice.kind == config::DraftKind::None) {   // plain from the start: the memory plan, the dense-weight choice and every buffer are a plain run's
                cfg.draft_mode = SpecMode::NONE;
                cfg.draft_auto = false;
                cfg_.draft_mode = SpecMode::NONE;
                cfg_.draft_auto = false;
                pre_in = plain_in;
                pre_plan = plain_plan;
                use_pre_plan(pre_plan);
            }
        }
        if (!cfg.dense_raw && !cfg.lora && cfg.vram_cache_gb <= 0.0 && pre_in.free_gib > 0.0) {
            // Compressed vs raw dense weights, priced on this card: decoding the kept-compressed dense tensors in every window against the VRAM
            // (expert slots) their raw form takes. Same card model and miss curve as the dflash2 gate.
            DenseRawProbe probe;
            if (probe_dense_raw(cfg.model_path, want_mtp, probe) && probe.n_tensors > 0) {
                constexpr double kMiB = 1024.0 * 1024.0;
                VramInputs in_c = pre_in;
                int dev = 0;
                cudaGetDevice(&dev);
                in_c.card_mem_gbps = rates_.card_gbps;
                in_c.card_sms = rates_.card_sms;
                in_c.host_link_gbps = rates_.h2d_gbps;
                in_c.peer_experts = peer_planned_;
                const double extra_mib = (static_cast<double>(probe.raw_bytes) - static_cast<double>(probe.stored_bytes) + static_cast<double>(probe.hc_extra_bytes)) / kMiB;
                VramInputs in_r = in_c;
                in_r.free_gib = std::max(1.0, in_c.free_gib - extra_mib / 1024.0);
                const VramPlan p_c = plan_vram(in_c);
                const VramPlan p_r = plan_vram(in_r);
                DenseRawIn din;
                din.extra_read_mib = extra_mib;
                din.q_extra_read_mib = (static_cast<double>(probe.q_raw_bytes) - static_cast<double>(probe.q_stored_bytes)) / kMiB;
                din.q_stored_mib = static_cast<double>(probe.q_stored_bytes) / kMiB;
                double sample_wall_ms = 0.0;
                if (cfg.draft_mode != SpecMode::NONE && probe.q_stored_bytes > 0) {   // plain decode never decodes them in a window: nothing to measure
                    DenseQWindowTime qt;
                    if (measure_dense_q_window(cfg.model_path, want_mtp, 4, qt)) {
                        din.have_measure = true;
                        din.q_sample_mib = qt.sample_mib;
                        din.q_sample_ms_coded = qt.ms_coded;
                        din.q_sample_ms_raw = qt.ms_raw;
                        sample_wall_ms = qt.wall_ms;
                    }
                }
                DenseRawPrice pr = vram_price_dense_raw(in_c, p_c, in_r, p_r, din);
                // On compute capability 8.6 (RTX 30) the codec-5 dense weights are decoded once at load although their own kernels cost the same either way: the
                // window's expert kernels run slower next to the coded ones. Only while raw takes a small share of the expert slots.
                bool route_sm86 = false;
                {
                    int ccmaj = 0, ccmin = 0;
                    if (cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&ccmin, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && ccmaj == 8 && ccmin == 6) {
                        const int lost = p_c.experts_at_max - p_r.experts_at_max;
                        if (!pr.raw && cfg.draft_mode == SpecMode::DFLASH2 && probe.q_stored_bytes > 0 && lost >= 0 && lost <= p_c.experts_at_max / 10) {
                            pr.raw = true;
                            route_sm86 = true;
                        }
                    }
                    cudaGetLastError();
                }
                if (pr.raw && cfg.draft_mode == SpecMode::DFLASH2) {   // raw dense weights must not tip the dflash2 gate into plain decode (plain loses with them)
                    VramInputs in_cp = in_c, in_rp = in_r;
                    in_cp.draft_mode = 0;
                    in_rp.draft_mode = 0;
                    if (vram_draft_loses_to_plain(in_r, p_r, in_rp, plan_vram(in_rp)) && !vram_draft_loses_to_plain(in_c, p_c, in_cp, plan_vram(in_cp))) pr.raw = false;
                }
                dense_raw_eff = pr.raw;
                char qinfo[160] = "";
                if (pr.measured) std::snprintf(qinfo, sizeof(qinfo), ", measured on %.0f MiB of codec-5 tensors in %.0f ms: window kernels %.2f coded vs %.2f raw", din.q_sample_mib, sample_wall_ms, din.q_sample_ms_coded, din.q_sample_ms_raw);
                else if (cfg.draft_mode != SpecMode::NONE && probe.q_stored_bytes > 0) std::snprintf(qinfo, sizeof(qinfo), ", not measurable here");
                model_.dense_raw = dense_raw_eff;
            }
        }
        cache_opt_.admit = cfg.admit;
    }
    // The hyper-connection matrices are kept in 13 bits a number, without loss, and their raw copy is dropped: prefill decodes them into the GEMM scratch.
    const bool want_hcc = !dense_raw_eff;
    model_.hc_split = want_hcc;
    model_.sum_path = cfg.model_sidecar;
    model_.verify_integrity = cfg.verify_integrity;
    if (cfg_.draft_mode == SpecMode::DFLASH2) fetch_ahead(cfg.dflash_path);                // while the model is read: it is wanted at the end
    load_progress::step("weights but the experts");
    if (!model_.load(cfg.model_path, err, want_mtp)) return false;   // the cache places them
    load_progress::step("their other forms");
    if (!wm_expert_kernels_ready(model_.expert_codec())) {   // stop before the experts are read: this build cannot compute them yet
        err = std::string("the routed-expert codec ") + expert_codec_name(model_.expert_codec()) + " of '" + cfg.model_path +
              "' has no window kernels in this build yet (not available yet)";
        return false;
    }
    // HCC: lossless compressed copy (13 bits/element, round-trip verified on the GPU) of the decode-path HC matrices. With hc_split the raw
    // copies sit in their own arena and are freed here once every matrix compressed (decode reads HCC, prefill decodes HCC into the GEMM scratch).
    if (want_hcc) {
        int ok = 0, bad = 0;
        bool keep_arena = false;
        // A matrix triple (down/up/inject) is decoded from HCC only if all of its members compressed; otherwise the whole triple keeps private
        // raw copies (decode falls back to the raw HC kernel for it) so the shared raw arena can be freed.
        {   // one exact block for every compressed copy that will be built (see hc_comp_reserve)
            size_t total = 0;
            auto want = [&](const HcWeights& w) {
                const uint16_t* m[3] = {w.down, w.up, w.inject};
                const int rr[3] = {256, 8192, 4}, cc[3] = {8192, 256, 8192};
                bool fits = true;
                size_t b = 0;
                for (int i = 0; i < 3; ++i) {
                    if (!m[i] || dense16_find(m[i])) continue;
                    if (!hc_comp_fits(m[i], rr[i], cc[i], 0)) fits = false; else b += hc_comp_slot_bytes(rr[i], cc[i]);
                }
                if (fits) total += b;
            };
            for (int L = 0; L < kNumLayers; ++L) { want(model_.layers[L].attn_hc); want(model_.layers[L].mlp_hc); }
            want(model_.final_hc);
            hc_comp_reserve(total);
        }
        auto hc = [&](HcWeights& w) {
            const uint16_t** m[3] = {&w.down, &w.up, &w.inject};
            const int rr[3] = {256, 8192, 4}, cc[3] = {8192, 256, 8192};
            int n_bad = 0, n_ok = 0;
            // The triple is all-or-nothing (down/up/inject share one codec): test every member first so no VRAM is spent on a compressed copy that would not be used.
            bool triple_fits = true;
            for (int i = 0; i < 3; ++i) {
                const uint16_t* p = *m[i];
                if (p && !dense16_find(p) && !hc_comp_fits(p, rr[i], cc[i], 0)) triple_fits = false;
            }
            for (int i = 0; i < 3; ++i) {
                const uint16_t* p = *m[i];
                if (!p || dense16_find(p)) continue;   // raw BF16 matrices only
                if (triple_fits && hc_comp_build(p, rr[i], cc[i], 0)) ++n_ok; else ++n_bad;
            }
            ok += n_ok; bad += n_bad;
            if (n_bad > 0 && model_.hc_raw_arena) {
                for (int i = 0; i < 3; ++i) {
                    const uint16_t* p = *m[i];
                    if (!p || dense16_find(p)) continue;
                    const size_t by = static_cast<size_t>(rr[i]) * cc[i] * 2;
                    void* q = nullptr;
                    if (cudaMalloc(&q, by) == cudaSuccess && cudaMemcpy(q, p, by, cudaMemcpyDeviceToDevice) == cudaSuccess) { hc_raw_keep_.push_back(q); *m[i] = static_cast<const uint16_t*>(q); }
                    else { cudaGetLastError(); keep_arena = true; }
                }
            }
        };
        for (int L = 0; L < kNumLayers; ++L) { hc(model_.layers[L].attn_hc); hc(model_.layers[L].mlp_hc); }
        hc(model_.final_hc);
        bool dropped = false;
        if (model_.hc_raw_arena && !keep_arena && ok > 0) {
            size_t f0 = 0, f1 = 0, tt = 0; cudaMemGetInfo(&f0, &tt);
            model_.free_hc_raw();
            cudaMemGetInfo(&f1, &tt);
            hc_comp_set_raw_dropped(true);
            dropped = true;
        }
    }
    model_.refresh_weights();   // the typed twins of the HC matrices must carry the codec the HCC build left
    const size_t q_scratch = bfuzedq_dense_max_raw_bytes(64ull << 20);   // codec-5 matrices kept coded (every one except a large lm_head)
    if (hc_comp_raw_dropped() || dense16_count() > 0 || q_scratch > 0) {
        dense_scratch_bytes_ = std::max<size_t>({dense16_count() > 0 ? dense16_max_raw_bytes(64ull << 20) : 0, hc_comp_raw_dropped() ? hc_comp_max_raw_bytes() : 0, q_scratch});  // every matrix except lm_head
        if (dense_scratch_bytes_ > 0 && cudaMalloc(reinterpret_cast<void**>(&d_dense_scratch_), dense_scratch_bytes_) != cudaSuccess) {
            err = "cudaMalloc(dense decode scratch) failed";
            return false;
        }
    }
    load_progress::step("PLE");
    if (!ple_.open(cfg.ple_path, model_.ple_consts, cfg.ple_cache_rows, err)) return false;
    load_progress::step("buffers");

    cudaStreamCreateWithFlags(&stream_compute_, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&stream_dma_, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&ev_dma_done_, cudaEventDisableTiming);

    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed";
        return false;
    }
    cublasSetStream(cublas_, stream_compute_);

    const int half_rot = kQsaRotDim / 2;
    std::vector<float> h_cos(static_cast<size_t>(cfg.max_seq_len) * half_rot);
    std::vector<float> h_sin(static_cast<size_t>(cfg.max_seq_len) * half_rot);
    std::vector<double> inv(static_cast<size_t>(half_rot));
    for (int i = 0; i < half_rot; ++i) inv[static_cast<size_t>(i)] = std::pow(kRopeTheta, -2.0 * static_cast<double>(i) / static_cast<double>(kQsaRotDim));
    std::atomic<int> next_row{0};
    const auto rows = [&] {
        constexpr int kRun = 1024;
        for (int from; (from = next_row.fetch_add(kRun)) < cfg.max_seq_len;)
            for (int p = from; p < std::min(cfg.max_seq_len, from + kRun); ++p)
                for (int i = 0; i < half_rot; ++i) {
                    const double ang = static_cast<double>(p) * inv[static_cast<size_t>(i)];
                    h_cos[static_cast<size_t>(p) * half_rot + i] = static_cast<float>(std::cos(ang));
                    h_sin[static_cast<size_t>(p) * half_rot + i] = static_cast<float>(std::sin(ang));
                }
    };
    std::vector<std::future<void>> others;
    try {
        for (unsigned i = 1; i < std::clamp(std::thread::hardware_concurrency() / 2, 1u, 16u); ++i) others.push_back(std::async(std::launch::async, rows));
    } catch (const std::exception&) {                         // no more threads: those that there are do it, and this one
    }
    rows();
    for (std::future<void>& f : others) f.get();
    if (!alloc_dev(d_rope_cos_, h_cos.size(), err, "rope_cos") ||
        !alloc_dev(d_rope_sin_, h_sin.size(), err, "rope_sin")) return false;
    cudaMemcpy(d_rope_cos_, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rope_sin_, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (!rope_prim_.init(err)) return false;

    const size_t gdn_state_per_layer = static_cast<size_t>(kGdnHeadDim) * kGdnHv * kGdnHeadDim;
    const size_t gdn_conv_per_layer = 3ull * kGdnQkvDim;

    if (!alloc_dev(d_gdn_states_, 30ull * gdn_state_per_layer, err, "gdn_states") ||
        !alloc_dev(d_gdn_conv_states_, 30ull * gdn_conv_per_layer, err, "gdn_conv_states") ||
        !alloc_dev(d_idx_k_tail_, 10ull * 4ull * kQsaIdxDim, err, "idx_k_tail") ||
        !alloc_dev(d_ple_hist_, 9ull * kHcDim, err, "ple_hist")) return false;
    for (int l = 0; l < 30; ++l) {
        st_rec_[l] = d_gdn_states_ + static_cast<size_t>(l) * gdn_state_per_layer;
        st_conv_[l] = d_gdn_conv_states_ + static_cast<size_t>(l) * gdn_conv_per_layer;
    }

    // Decode scratch
    if (!alloc_dev(d_moe_mid_, kTopK * kMoeInter, err, "moe_mid") ||
        !alloc_dev(d_logits_, static_cast<size_t>(kWinMaxT) * kVocabSize, err, "logits")) return false;   // (a wider batch window: see window_init)

    // Prefill buffers are NOT allocated here: the prefill lease carves its workspace from the pool tail (350 MiB stay available to expert slots).
    constexpr size_t B = kPrefillMaxChunk;

    cudaHostAlloc(&h_pf_emb_pinned_, static_cast<size_t>(pf_chunk_) * kHidden * sizeof(uint16_t), cudaHostAllocDefault);
    cudaHostAlloc(&h_pf_ple_pinned_, static_cast<size_t>(pf_chunk_) * kPleEmbedDim * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&h_pf_top_ids_pinned_, B * kTopK * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&h_pf_top_w_pinned_, B * kTopK * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&h_pf_tok_idx_pinned_, B * kTopK * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&h_pf_tok_w_pinned_, B * kTopK * sizeof(float), cudaHostAllocDefault);

    if (!alloc_mapped(h_next_tok_mapped_, d_next_tok_mapped_, 1, err, "next_tok")) return false;
    link_again_ = copy_gbps(d_gdn_states_, h_pf_ple_pinned_, std::min({size_t{64} << 20, static_cast<size_t>(pf_chunk_) * kPleEmbedDim * sizeof(float), 30 * gdn_state_per_layer * sizeof(float)}),
                            stream_compute_);                 // over states that have no content yet

    // Modules that are first launched inside the timed decode: load them here, so that a cold GPU code cache costs load time, not decode time
    warm_accept_sample_module();
    warm_draft_tap_module();

    // Warm up cuBLAS BF16 Tensor Core heuristics BEFORE ExpertCache queries free VRAM!
    {
        uint16_t* d_wx = nullptr;
        float* d_wy = nullptr;
        if (!alloc_dev(d_wx, 16ull * kHidden, err, "warmup_x") || !alloc_dev(d_wy, 16ull * kNumExperts, err, "warmup_y")) return false;
        cudaMemsetAsync(d_wx, 0, 16ull * kHidden * sizeof(uint16_t), stream_compute_);
        gemm_bf16_f32(model_.layers[0].router_gate, d_wx, d_wy, 16, kNumExperts, kHidden);
        cudaStreamSynchronize(stream_compute_);
        cudaFree(d_wx);
        cudaFree(d_wy);
    }

    if (cfg_.draft_mode == SpecMode::DFLASH2) {
        // the drafter itself is built on the window engine (runtime/spec_stack); here only the aux-tap buffers
        if (!alloc_dev(d_win_aux_, static_cast<size_t>(kWinMaxT) * 10240ull, err, "win_dflash_aux")) return false;
    }
    if (!prefill_v2_init(err)) return false;   // before the cache sizes itself
    if (cfg_.gpu_peer && !peer_open(err)) return false;   // takes its memory before the budget below measures what is free
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

    // Card-independent VRAM/KV/prefill budget planner from the measured free VRAM F.
    const int n_exp_layers = want_mtp ? kNumExpertLayers : kNumLayers;
    const ExpertClassBudget exp_cb = compute_expert_class_budget(model_, n_exp_layers);
    avg_expert_bytes_ = exp_cb.avg_bytes ? exp_cb.avg_bytes : model_.max_expert_slot_bytes;
    int pf_acc_groups = 64;
    {
        CardFree on_card;                                     // with what other programs hold: a runtime that has just started does not see them
        card_free(on_card);
        const size_t free_b = free_by_both(on_card, static_cast<uint64_t>(kFullCardReserveGiB * kGiB)), total_b = on_card.total;
        const double free_g = static_cast<double>(free_b) / kGiB;
        // the GPU page tables of the page-locked RAM tier (kPinnedVramPerGiB): at most every expert, the spare places and the cold KV in RAM,
        // within what the RAM contract lets the engine lock (the copies of the card's experts are locked too, so the planner's P(S) is not it)
        double pinned_g = static_cast<double>(exp_cb.total_cls_bytes) / kGiB + pre_cold_kv_gib_ +
                          static_cast<double>(cache_opt_.spare_slots) * static_cast<double>(model_.max_expert_slot_bytes) / kGiB;
        if (ram_budget_.pinned_cap != UINT64_MAX) pinned_g = std::min(pinned_g, static_cast<double>(ram_budget_.pinned_cap) / kGiB);
        const bool exl3 = model_.expert_codec() == ExpertCodec::BFuzedExl3 || model_.expert_codec() == ExpertCodec::BFuzedExl3Mix;
        CardInputs card = card_inputs(cfg_, exp_cb, free_g, pinned_g, pf_chunk_, exl3, peer_planned_);
        VramInputs& vin = card.in;
        pf_acc_groups = card.acc_groups;
        batch_rows_ = kWinMaxT;
        const auto choose_rows = [&] {                        // once the margin is known
            choose_batch_rows(card, cfg_, exl3, peer_planned_);
            batch_rows_ = card.batch_rows;
            if (batch_rows_ > kWinMaxT)
                console::detail("  [batch] windows of up to %d rows (%d requests x %d rows%s), %.0f MiB beside the 8-row window\n", batch_rows_,
                             cfg_.parallel_hint > 0 ? std::min(cfg_.parallel_hint, kBatchMaxSlots) : kBatchMaxSlots, kBatchSegRows,
                             card.resident ? ", every expert in VRAM" : ", every expert in VRAM while conversations are short", batch_rows_extra_gib(cfg_, batch_rows_, true, exl3) * 1024.0);
        };
        if (cfg_.draft_mode == SpecMode::DFLASH2 && cfg.vram_cache_gb <= 0.0) {
            VramInputs vin_plain = vin;
            EngineConfig cfg_plain = cfg_;
            cfg_plain.draft_mode = SpecMode::NONE;
            vin_plain.draft_mode = 0;
            vin_plain.post_cache_gib = post_cache_reserve_gib(cfg_plain) + card.stage_gib + card.tables_gib;
            std::string draft_err;
            const bool draft_ok = resolve_vram_contract(vin, free_b, total_b, draft_err);
            if (draft_ok) {
                vin.desktop_margin_gib = vram_budget_.margin_gib;
                vin_plain.desktop_margin_gib = vram_budget_.margin_gib;
                choose_rows();
            }
            {   // what the drafting gate needs to know about this machine: the card, the host link (measured at start), the second card's experts
                vin.card_mem_gbps = rates_.card_gbps;
                vin.card_sms = rates_.card_sms;
                vin.host_link_gbps = rates_.h2d_gbps;   // 0 = could not measure: the gate's default
                vin.peer_experts = peer_planned_;
                vin_plain.card_mem_gbps = vin.card_mem_gbps;
                vin_plain.card_sms = vin.card_sms;
                vin_plain.host_link_gbps = vin.host_link_gbps;
                vin_plain.peer_experts = vin.peer_experts;
            }
            const VramPlan p_draft = plan_vram(vin);
            const VramPlan p_plain = plan_vram(vin_plain);
            double est_df = 0.0, est_pl = 0.0;
            // The drafter is dropped when it does not fit next to the experts the card must hold (any mode) and, with --spec auto and a plan that
            // reads experts from the model file, when the expert slots it takes from the card are predicted to make it slower. With every expert on
            // the card or in RAM the run drafts (config/spec_auto.hpp), as an explicit --spec dflash2 does whatever the plan: the runtime controller
            // runs plain cycles when drafting does not pay.
            const bool slower = vram_draft_loses_to_plain(vin, p_draft, vin_plain, p_plain, &est_df, &est_pl);
            const bool no_room = !draft_ok || (p_draft.pool_slots < vram_must_slots(vin, p_draft) && p_plain.pool_slots >= vram_must_slots(vin_plain, p_plain));
            if (no_room && !cfg.draft_auto) {                 // somebody has chosen it: never a start without it
                if (!draft_ok && !resolve_vram_contract(vin_plain, free_b, total_b, err)) return false;                // nor does the model alone
                err = "--spec dflash2: not enough VRAM for the draft model beside the model\nOptions: --spec auto | a shorter --ctx-size | --kv int8 | a larger --vram";
                return false;
            }
            if (no_room || (cfg.draft_auto && auto_file_tier_ && slower)) {
                if (!draft_ok) {
                    if (!resolve_vram_contract(vin_plain, free_b, total_b, err)) return false;
                    vin_plain.desktop_margin_gib = vram_budget_.margin_gib;
                }
                cfg_.draft_mode = SpecMode::NONE;
                free_dev(d_win_aux_);
                vin = vin_plain;
                vram_plan_ = plan_vram(vin);
                vram_must_slots_ = vram_must_slots(vin, vram_plan_);
                if (no_room) {
                    console::detail("  spec auto: plain (the draft model does not fit in VRAM)\n");
                } else {
                    console::detail("  spec auto: plain (the drafter would take room from the experts and make replies slower)\n");
                }
            } else {
                vram_plan_ = p_draft;
                vram_must_slots_ = vram_must_slots(vin, vram_plan_);
            }
        } else {
            std::string vram_err;
            if (!resolve_vram_contract(vin, free_b, total_b, vram_err)) {
                if (const size_t at = vram_err.find("\nOptions: "); at != std::string::npos && want_mtp && cfg.vram_cache_gb <= 0.0) vram_err.insert(at + 10, "--spec auto | ");   // the MTP head takes a part of it
                err = vram_err;
                return false;
            }
            vin.desktop_margin_gib = vram_budget_.margin_gib;
            choose_rows();
            vram_plan_ = plan_vram(vin);
            vram_must_slots_ = vram_must_slots(vin, vram_plan_);
        }
        {   // the cache of one conversation of --ctx-size tokens: what it takes and where it lies (the indexer's keys, 128 floats for four tokens of a layer, always on the card)
            const double token = static_cast<double>(kv_layers) * (kv_block_bytes(cfg.kv_dtype) / kKvBlockTokens + 128), all = token * cfg.max_seq_len / kGiB;
            const double card = vram_plan_.all_vram_fits ? all : std::min(all, static_cast<double>(vram_plan_.hot_kv_slots + vram_plan_.indexer_slots_max) * static_cast<double>(vin.slot_bytes) / kGiB);
            console::detail("  [kv] --kv %s: %.2f KB a token; %d tokens take %.2f GB: %.2f GB in VRAM, %.2f GB in RAM\n", console::ours(kv_forms_name(kv_pair_of(cfg.kv_dtype))), token / 1024.0, cfg.max_seq_len, all,
                         card, all - card);
        }

        cache_opt_.spare_slots = vram_plan_.spare_ram_slots;
        if (vram_plan_.prefill_chunk > 0) {
            pf_chunk_ = std::min(pf_chunk_, std::max(64, vram_plan_.prefill_chunk));
        }
    }

    double cache_gb = cfg.vram_cache_gb;
    if (cache_gb <= 0.0) {
        const double stride_g = static_cast<double>(model_.max_expert_slot_bytes) / kGiB;
        cache_gb = static_cast<double>(vram_plan_.pool_slots) * stride_g;
    }
    refine_ram_plan();   // the engine's own host memory beside the pool is measured now: the pool takes what is left above the reserve
    const uint64_t cache_bytes = static_cast<uint64_t>(cache_gb * 1073741824.0), n_outside = experts_outside(exp_cb, static_cast<uint64_t>(n_exp_layers) * kNumExperts, cache_bytes, static_cast<uint64_t>(peer_planned_));
    // The SSD tier: how many of the experts outside VRAM RAM can hold; the coldest of the rest stay in the model file.
    cache_opt_.ram_expert_limit = 0x7FFFFFFF;
    uint64_t ssd_experts_est = 0;   // the experts the plan leaves in the model file (0 = the SSD tier is empty)
    {
        uint64_t fit = experts_in_ram(exp_cb, n_outside, cache_bytes, cache_opt_.spare_slots, static_cast<uint64_t>(vram_plan_.cold_kv_ram_max_gib * 1073741824.0), ram_other_bytes_, ram_budget_);
        if (fit < n_outside) {
            cache_opt_.ram_expert_limit = static_cast<int>(fit);
            ssd_experts_est = n_outside - fit;
        }
    }
    // Spare RAM slots (stale-valid homes of VRAM-resident experts: an eviction that finds its home intact needs no write-back)
    // sized by the real free-RAM headroom instead of the planner minimum.
    // Several sequences: a request that joins running ones prefills beside their KV, so the experts its workspace lease sends to RAM need places
    // the KV does not take (BatchPort::init). With every expert on the card the reclaimable slots are the reserve alone: those places are added to
    // it, so neither a RAM give-back nor the cold KV of the running requests takes them; with experts in RAM the live copies hold them.
    parallel_lease_slots_ = cfg.parallel_hint == 1 ? 0
                                                   : kv_pf_workspace_slots(std::min(pf_chunk_, kBatchPrefillPiece), cfg.max_seq_len,
                                                                           static_cast<int>(cfg.draft_mode), model_.max_expert_slot_bytes);
    int reserve_slots = std::min(cache_opt_.spare_slots, vram_plan_.spare_ram_slots);   // the planner minimum: the protected working reserve
    if (cache_opt_.spare_slots > 0) {
        {
            const uint64_t stride_b = model_.max_expert_slot_bytes;
            const uint64_t nram = std::min<uint64_t>(n_outside, static_cast<uint64_t>(cache_opt_.ram_expert_limit));
            const uint64_t nram_eq = (exp_cb.n_classes > 1 && stride_b > 0)
                                         ? (nram * exp_cb.avg_bytes + stride_b - 1) / stride_b
                                         : nram;
            std::string note;
            const int plan_min = cache_opt_.spare_slots;
            int sp = auto_spare_slots(plan_min, stride_b, nram_eq, vram_plan_.cold_kv_ram_max_gib,
                                      ram_other_bytes_ > (512ull << 20) ? ram_other_bytes_ - (512ull << 20) : 0, 4096, ram_budget_.cap, ram_budget_.pinned_cap, note);
            // no expert is held in RAM (all on the card(s), or none fits): no miss needs a copy, only the working reserve is kept. Otherwise copies use every byte the RAM rule allows (--ram or the free-RAM rule): they only ever remove write-backs, and the dynamic
            // RAM tier gives the bytes back when the machine needs them.
            // Several sequences, every expert on the card: the reserve also holds the places of a joining request's prefill lease, within what the
            // RAM rule allows.
            if (nram == 0) {
                sp = plan_min + std::clamp(sp - plan_min, 0, parallel_lease_slots_);
                reserve_slots += sp - plan_min;
            }
            cache_opt_.spare_slots = sp;
        }
    }
    cache_opt_.peer_experts = peer_on_ ? peer_.n_slots() : 0;
    cache_opt_.segmented = cfg.dynamic_vram;
    cache_opt_.segment_bytes = static_cast<uint64_t>(std::max(2, cfg.vram_segment_mib)) << 20;
    cache_opt_.retry_smaller = !(cfg.vram_spec.given || cfg.vram_cache_gb > 0.0);
    cache_opt_.ssd_cached = cfg.ssd_io_cached;
    cache_opt_.file_armed = cfg.dynamic_ram;   // a RAM give-back may leave the coldest RAM experts in the model file (the tier starts empty)
    const double resident_now = std::min(static_cast<double>(n_exp_layers) * kNumExperts, static_cast<double>(vram_plan_.experts_at_max + peer_planned_));
    if (cfg.parallel_hint <= 0) {
        // --parallel auto: every slot. Every ready request runs in the batch while the admission books let it fit, the others wait in the queue,
        // first come first served (runtime/par_control.hpp parallel_slots); a slot takes its state and KV from the
        // pool only while a request holds it. An explicit --parallel N keeps its meaning.
        parallel_slots_ = kBatchMaxSlots;
        console::detail("  [parallel] auto: %d slots: every ready request runs in the batch, the others wait in the queue (first come, first served)\n",
                     parallel_slots_);
    }
    {   // the reads the widest decode window can post: the SSD tier keeps that many read slots free (a request must never find the list empty). Sized
        // for the requests decoded at once (one in the CLI; every slot of the server), times the rows of a drafted window when drafting
        const int n_req = cfg.parallel_hint > 0 ? cfg.parallel_hint : std::max(1, parallel_slots_);
        const int rows = std::clamp(n_req * (cfg_.draft_mode == SpecMode::NONE ? 1 : 4), 1, 32);
        const double share = std::max(0.0, auto_file_share_pct(static_cast<int>(ssd_experts_est), n_exp_layers)) / 100.0;
        cache_opt_.ssd_window_reads = ssd_window_reads(n_exp_layers, rows, share);
    }
    cache_opt_.pinned_cap_bytes = ram_budget_.pinned_cap == UINT64_MAX ? 0 : ram_budget_.pinned_cap;
    cache_opt_.activity = &activity_;
    cache_opt_.wake = [this] { wake(); };
    cache_opt_.reserve_spare_slots = reserve_slots;
    cache_opt_.pool_budget_bytes = 0;
    if (ram_budget_.cap != UINT64_MAX || ram_budget_.pinned_cap != UINT64_MAX) {
        // what the pool (RAM experts + reclaimable slots) may take at exact class bytes: the contract's total and page-locked room, as the
        // automatic sizing counts them, less the cold KV; the cache cuts only the optional reclaimable slots to fit
        const uint64_t cold_b = static_cast<uint64_t>(vram_plan_.cold_kv_ram_max_gib * 1073741824.0);
        const uint64_t other_b = ram_other_bytes_;
        const uint64_t by_total = ram_budget_.cap == UINT64_MAX ? UINT64_MAX : (ram_budget_.cap > cold_b + other_b ? ram_budget_.cap - cold_b - other_b : 0);
        // The page-lock room (as the OS reports it: what is already pinned, the vision weights included, is out of it) is shared with the cold KV slabs, reserved
        // here at their upper bound before any RAM copy takes it, and with the pinned buffers the engine allocates after the pool. The optional copies leave a slack
        // for those on top, so the OS' page-lock limit is not what the first long request hits; the RAM experts and the protected reserve are not cut by it.
        const uint64_t pin_other = ram_budget_.pinned_cap == UINT64_MAX ? 0 : std::max<uint64_t>(1ull << 30, ram_budget_.pinned_cap / 32);
        const uint64_t by_pin = ram_budget_.pinned_cap == UINT64_MAX ? UINT64_MAX : (ram_budget_.pinned_cap > cold_b + pin_other ? ram_budget_.pinned_cap - cold_b - pin_other : 0);
        cache_opt_.pool_budget_bytes = std::max<uint64_t>(std::min(by_total, by_pin), 1);
    }
    if (!load_progress::go_on("sizes of the experts", err)) return false;
    cache_opt_.background = true;
    if (!cache_.init(model_, cache_gb, err, cache_opt_)) return false;
    if (!load_progress::go_on("tables", err)) return false;
    if (!cache_.init_device(err)) {
        if (err.empty()) err = "the device-resident expert cache is not available";
        return false;
    }
    if (cfg_.gpu_peer && (!cache_.loaded(err) || !peer_fill(err))) return false;         // the windows are made with the table of its experts
    if (!kv_pool_.init(cache_, cfg.kv_dtype, err, kv_layers)) return false;
    kv_pool_.set_floor_slots(vram_must_slots_);
    resize_request_.store(0);
    ram_request_.store(0);
    ram_yield_request_.store(0);
    {
        KvTierConfig tc{};
        tc.kv_dtype = cfg.kv_dtype;
        tc.n_layers = kv_layers;
        tc.max_seq = cfg.max_seq_len;
        tc.hot_kv_slots = std::max(1, vram_plan_.hot_kv_slots);
        tc.hot_kv_tokens_cap = cfg.kv_hot_tokens;
        tc.policy = (cfg.kv_policy == 0) ? kv_default_policy() : cfg.kv_policy;
        tc.all_vram_fits = vram_plan_.all_vram_fits && (cfg.kv_hot_tokens <= 0);
        tc.prefill_acc_groups = pf_acc_groups;
        if (cfg_.draft_mode == SpecMode::NONE) batch_rows_ = kWinMaxT;   // (the drafter did not fit: a batch window holds a row a request)
        tc.decode_stage_rows = batch_rows_;   // a batch window's segments stage their RAM blocks side by side (kv/kv_batch.hpp QsaStagePlanBatch)
        kv_cfg_ = tc;
        if (!kv_tiers_.init(kv_pool_, tc, err)) return false;
    }
    kv_view_ = kv_tiers_.view();
    kv_paged_ = true;
    if (cfg.draft_auto && cfg_.draft_mode == SpecMode::DFLASH2 && cache_.file_tier()) {
        // --spec auto, the exact answer: the choice before the load priced an estimate of the SSD tier, the pool the cache built from the exact class sizes
        // is the truth. Priced again with the experts the cache really left in the model file (a borderline case: the plan stays a drafted run's).
        const double avg = static_cast<double>(exp_cb.avg_bytes ? exp_cb.avg_bytes : model_.max_expert_slot_bytes);
        const StepCostIn s = plan_step_in(rates_, n_exp_layers * kNumExperts, n_exp_layers, resident_now, avg, vram_plan_.est_kv_bytes_per_tok,
                                          cache_.file_only_experts(), static_cast<double>(cache_opt_.spare_slots));
        config::SpecAutoInput in;
        in.drafter_files = true;
        in.ssd_tier = true;
        in.ssd_routing_pct = 100.0 * s.file_mass;
        in.priced = true;
        in.ms_draft = step_cost_drafted(s, StepDraft::Dflash2).ms_tok;
        in.ms_plain = step_cost_plain(s, 1).ms_tok;
        const config::SpecAutoChoice choice = config::choose_spec(in);
        console::detail("  %s (after the load)\n", console::ours(choice.line));
        if (choice.kind == config::DraftKind::None) {   // the buffers stay as planned for a drafted run; only the drafter is dropped
            cfg_.draft_mode = SpecMode::NONE;
            free_dev(d_win_aux_);
        }
    }
    if (cfg_.draft_mode == SpecMode::NONE) batch_rows_ = kWinMaxT;   // no drafted batch windows: a row a request
    if (batch_rows_ > kWinMaxT) {   // the logits of the widest batch window (the plan reserved its rows past 8): a row a window row
        free_dev(d_logits_);
        if (!alloc_dev(d_logits_, static_cast<size_t>(batch_rows_) * kVocabSize, err, "logits")) return false;
    }
    return load_progress::go_on("windows", err) && window_init(err);
}

bool BFuzedEngine::finish(std::string& err) {
    load_progress::step("waiting for the experts");
    if (!cache_.loaded(err)) return false;
    we_.start_scrub();
    set_cached_reads("");                                     // whoever reads the model file from now on (a repair, the drive tier) reads the drive
    load_progress::step("first prompt");
    Drafters* const drafters = std::exchange(drafters_, nullptr);                    // the first prompt is nobody's
    const bool warm = prefill_warmup(err);
    drafters_ = drafters;
    if (!warm) return false;
    reset_sequence();
    bool watch_card = cfg_.dynamic_vram && cache_.segmented(), watch_ram = cfg_.dynamic_ram;
    if (watch_card) start_memory_watch();
    if (watch_ram) start_ram_watch();
    if (cache_.ram_chunks_total() > 0) kv_set_pin_yield_hook([this](uint64_t bytes) { return give_back_for_pinned(bytes); });   // copies yield to a cold-KV slab
    return true;
}

// A cold-KV slab found the page-lock room full (the RAM pool's optional copies and the other pinned buffers share it): RAM chunks go back, copies first, at
// the engine's next quiescent point, and the slab allocator tries again. Runs on the slab allocator's thread; waits (bounded) for the quiescent point.
bool BFuzedEngine::give_back_for_pinned(uint64_t bytes) {
    if (cache_.ram_chunks_total() == 0 || ram_watch_stop_.load()) return false;
    const int before = cache_.ram_chunks_retired();
    if (before >= cache_.ram_chunks_total()) return false;
    const uint64_t cb = std::max<uint64_t>(1, cache_.ram_chunk_bytes());
    const int want = static_cast<int>(std::min<uint64_t>((2 * bytes + cb - 1) / cb, static_cast<uint64_t>(cache_.ram_chunks_total() - before)));   // twice the slab: the next one should not meet the same wall
    console::detail("  [memory] the page-lock room is full: %d RAM chunks go back so a cold-KV slab of %.0f MiB can be locked\n", want, static_cast<double>(bytes) / 1048576.0);
    ram_yield_request_.fetch_add(want);
    wake();
    for (int i = 0; i < 300; ++i) {   // up to 15 s
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (const int gone = cache_.ram_chunks_retired() - before; gone > 0) {
            cold_yield_chunks_.fetch_add(gone);
            return true;
        }
        if (ram_watch_stop_.load()) return false;
    }
    return false;
}

// The RAM the cold KV can still take from the optional copies: what the pool held above its protected reserve at load, less the chunks that went back
// for the machine's sake (a give-back takes the copies first, so they used up the optional part). The chunks given back for cold slabs stay counted: they
// are the room the running requests' promises are made of.
uint64_t BFuzedEngine::cold_kv_yield_bytes() const {
    if (vram_plan_.all_vram_fits || cache_.ram_chunks_total() == 0) return 0;
    const uint64_t opt = cache_.ram_optional_bytes();
    const int other = std::max(0, cache_.ram_chunks_retired() - cold_yield_chunks_.load());
    const uint64_t gone = static_cast<uint64_t>(other) * cache_.ram_chunk_bytes();
    return opt > gone ? opt - gone : 0;
}

// What a RAM give-back for the machine leaves in the expert cache's RAM pool beside its protected reserve: the places one full prompt chunk's workspace
// lease takes (a long prompt after a deep give-back keeps its chunk), and the cold KV promised to the running requests that the plan's reserve does not
// cover and that was not yielded to their slabs yet. A give-back for a cold-KV slab is that yield: it keeps the reserve and the places of the promised
// KV slots.
ExpertCache::RetireNeeds BFuzedEngine::retire_needs(bool for_machine) const {
    ExpertCache::RetireNeeds n;
    // the KV pool slots promised to the running requests and not taken yet displace tail experts as a lease does: their RAM places stay, also when a
    // cold-KV slab asks (a running request's KV never meets a refused eviction)
    const int kv_promised = kv_promised_slots_.load(std::memory_order_relaxed);
    n.lease_min_experts = cfg_.pf_expert_floor;
    if (!for_machine) {
        n.lease_pages = kv_promised;
        return n;
    }
    n.lease_pages = kv_pf_workspace_slots(pf_chunk_, cfg_.max_seq_len, static_cast<int>(cfg_.draft_mode), cache_.slot_bytes()) + kv_promised;
    const uint64_t promised = cold_kv_promised_.load(std::memory_order_relaxed);
    const uint64_t covered = cold_kv_budget_bytes() + static_cast<uint64_t>(std::max(0, cold_yield_chunks_.load())) * cache_.ram_chunk_bytes();
    n.cold_bytes = promised > covered ? promised - covered : 0;
    return n;
}

BatchSlotInit BFuzedEngine::primary_slot_init() {
    BatchSlotInit i;
    for (int l = 0; l < 30; ++l) {
        i.gdn_rec[l] = st_rec_[l];
        i.gdn_conv[l] = st_conv_[l];
    }
    i.idx_tail = d_idx_k_tail_;
    i.ple_hist = d_ple_hist_;
    i.rope = rope_prim_.device();
    i.kv = kv_tiers_.view();
    i.ensure_kv = [this](int tokens, cudaStream_t s, std::string& err) { return kv_tiers_.ensure_kv(tokens, s, err); };
    return i;
}

void BFuzedEngine::bind_sequence(const SeqBinding* b) {
    if (drafters_) {   // the bound sequence's prompt rows go to its own drafter context
        drafters_->set_prompt_target(b ? b->draft_ctx : nullptr);
        drafters_->set_prompt_slot(b ? b->draft_slot : 0);
    }
    if (!b) {   // back to the primary sequence
        if (!bound_other_) {   // only the KV manager the pool delegates to may have changed (a new manager attaches itself)
            kv_pool_.attach_tier_manager(&kv_tiers_, kv_tiers_.owner());
            px_ = &prefix_prim_;
            tiers_cur_ = &kv_tiers_;
            rope_cur_ = &rope_prim_;
            return;
        }
        std::copy(prim_.gdn_rec, prim_.gdn_rec + 30, st_rec_);
        std::copy(prim_.gdn_conv, prim_.gdn_conv + 30, st_conv_);
        d_idx_k_tail_ = prim_.idx_tail;
        d_ple_hist_ = prim_.ple_hist;
        kv_view_ = kv_tiers_.view();
        kv_pool_.attach_tier_manager(&kv_tiers_, kv_tiers_.owner());
        px_ = &prefix_prim_;
        tiers_cur_ = &kv_tiers_;
        rope_cur_ = &rope_prim_;
        bound_other_ = false;
        return;
    }
    if (!bound_other_) {
        std::copy(st_rec_, st_rec_ + 30, prim_.gdn_rec);
        std::copy(st_conv_, st_conv_ + 30, prim_.gdn_conv);
        prim_.idx_tail = d_idx_k_tail_;
        prim_.ple_hist = d_ple_hist_;
        prim_.tiers = &kv_tiers_;
    }
    std::copy(b->gdn_rec, b->gdn_rec + 30, st_rec_);
    std::copy(b->gdn_conv, b->gdn_conv + 30, st_conv_);
    d_idx_k_tail_ = b->idx_tail;
    d_ple_hist_ = b->ple_hist;
    kv_view_ = b->tiers->view();
    kv_pool_.attach_tier_manager(b->tiers, b->tiers->owner());
    px_ = b->prefix ? b->prefix : &prefix_dummy_;
    tiers_cur_ = b->tiers;
    rope_cur_ = b->rope ? b->rope : &rope_prim_;
    bound_other_ = true;
}

bool BFuzedEngine::can_adopt_sequence(const SeqBinding& from, std::string& err) const {
    if (bound_other_ || !from.tiers || from.tiers == &kv_tiers_ || !from.idx_tail || !from.ple_hist) {
        err = "adopt_sequence: the primary sequence must be bound and the other one complete";
        return false;
    }
    for (int l = 0; l < 30; ++l)
        if (!from.gdn_rec[l] || !from.gdn_conv[l]) { err = "adopt_sequence: the other sequence's state is incomplete"; return false; }
    return kv_tiers_.can_adopt(*from.tiers, err);
}

bool BFuzedEngine::adopt_sequence(const SeqBinding& from, int planned_tokens, std::string& err) {
    if (!can_adopt_sequence(from, err)) return false;
    we_.drain();
    // the rotary positions first (the primary holds no sequence: its next prefill sets them anyway), then the KV, which may still refuse
    if (from.rope && !rope_prim_.copy_from(*from.rope, stream_compute_, err)) return false;
    if (!from.rope && !rope_prim_.set_identity(stream_compute_, err)) return false;
    if (!kv_tiers_.adopt(*from.tiers, stream_compute_, err)) return false;
    // the committed state beside the KV: the same bytes at the primary's addresses (the ones the solo graphs and the prefill read)
    const size_t rec_bytes = static_cast<size_t>(kGdnHeadDim) * kGdnHv * kGdnHeadDim * sizeof(float);
    const size_t conv_bytes = 3ull * kGdnQkvDim * sizeof(float);
    for (int l = 0; l < 30; ++l) {
        cudaMemcpyAsync(st_rec_[l], from.gdn_rec[l], rec_bytes, cudaMemcpyDeviceToDevice, stream_compute_);
        cudaMemcpyAsync(st_conv_[l], from.gdn_conv[l], conv_bytes, cudaMemcpyDeviceToDevice, stream_compute_);
    }
    cudaMemcpyAsync(d_idx_k_tail_, from.idx_tail, 10ull * 4ull * kQsaIdxDim * sizeof(float), cudaMemcpyDeviceToDevice, stream_compute_);
    cudaMemcpyAsync(d_ple_hist_, from.ple_hist, 9ull * kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, stream_compute_);
    const cudaError_t ce = cudaStreamSynchronize(stream_compute_);
    if (ce != cudaSuccess) { err = std::string("adopt_sequence: ") + cudaGetErrorString(ce); return false; }
    if (from.prefix) {
        prefix_prim_ = std::move(*from.prefix);
        *from.prefix = PrefixState{};
    } else {
        prefix_prim_ = PrefixState{};
    }
    std::string cerr;
    if (!reserve_primary_cold(planned_tokens, cerr, 0))
        console::detail("  [memory] the cold KV of the request that moved to the primary slot is not held (%s): it is locked as its pages spill\n", console::reason(cerr));
    return true;
}

void BFuzedEngine::set_wake(std::function<void()> wake) {
    const std::lock_guard<std::mutex> lock(wake_mu_);
    wake_ = std::move(wake);
}
void BFuzedEngine::wake() {
    const std::lock_guard<std::mutex> lock(wake_mu_);
    if (wake_) wake_();
}
void BFuzedEngine::request_vram_resize(int64_t bytes) { resize_request_.fetch_add(bytes), wake(); }
void BFuzedEngine::request_ram_resize(int64_t chunks) { ram_request_.fetch_add(chunks), wake(); }

// The reserve in force: what the plan kept available (the default share of the machine's RAM, or --ram-reserve, possibly shrunk to fit). The same
// number is the plan's margin, the RAM watcher's reserve and what the prompt cache's RAM tier never takes.
uint64_t BFuzedEngine::ram_reserve_bytes() const {
    if (ram_budget_.reserve_bytes > 0) return ram_budget_.reserve_bytes;
    MemPolicy pol = kMemPolicy;   // the plan was not resolved (no probe): the same rule on the machine as it is
    pol.ram_reserve = cfg_.ram_reserve_spec;
    const uint64_t total = host_total_now();
    return total > 0 ? requested_ram_reserve_bytes(pol, total) : (2ull << 30);
}

// The RAM plan before the expert pool is sized. The engine's own host memory that is not the pool (embeddings, caches, buffers, the CUDA context's
// pinned parts) is measured as what the process has committed since the contract was resolved, and counted, with the room for what still comes after
// the plan, against the cap: the pool takes what is left above the reserve, so a loaded and idle engine keeps about reserve + that room available.
void BFuzedEngine::refine_ram_plan() {
    if (ram_budget_.cap == UINT64_MAX) return;   // the machine was not probed
    constexpr double kGiB = 1073741824.0;
    constexpr uint64_t kMeasureSlack = 3ull << 30;   // the plan follows the measurement up to this far above the estimate
    // Host memory only: the video memory the engine took since the baseline (weights, buffers) is in the process' commit on Windows too
    uint64_t vram_taken = 0;
    {
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) vram_taken = ram_vram_free0_ > f ? ram_vram_free0_ - f : 0; else cudaGetLastError();
    }
    const ProcessMemory now = process_memory();
    const uint64_t grown = engine_host_growth(now, ram_base_, vram_taken);
    const EngineHostBound bound = bound_engine_host(ram_other_est_, grown, kMeasureSlack);
    ram_other_bytes_ = bound.used + ram_later_bytes_;
    console::detail("  [memory] engine memory beside the expert pool: %.2f GB measured on the host (estimate %.2f GB) + %.2f GB for what comes later = %.2f GB counted in the plan\n",
                 static_cast<double>(grown) / kGiB, static_cast<double>(ram_other_est_) / kGiB, static_cast<double>(ram_later_bytes_) / kGiB, static_cast<double>(ram_other_bytes_) / kGiB);
    if (bound.far_above)
        console::detail("  [memory] warning: the measured host memory (%.2f GB) is far above the estimate (%.2f GB); the plan counts %.2f GB of it (process %s %.2f GB, video memory taken since the start %.2f GB)\n",
                     static_cast<double>(grown) / kGiB, static_cast<double>(ram_other_est_) / kGiB, static_cast<double>(bound.used) / kGiB, now.ws_valid ? "private working set" : "commit",
                     static_cast<double>(now.ws_valid ? now.private_ws : now.commit) / kGiB, static_cast<double>(vram_taken) / kGiB);
}

void BFuzedEngine::set_ram_pressure_hook(std::function<uint64_t()> hook) {
    std::lock_guard<std::mutex> lk(ram_hook_mu_);
    ram_pressure_hook_ = std::move(hook);
}

// Looks at the machine's available memory, every second while requests run, and asks for RAM chunks to go back or to come again; the decisions are memory/ram_watch.hpp.
void BFuzedEngine::start_ram_watch() {
    if (ram_watch_.joinable() || cache_.ram_chunks_total() == 0) return;
    RamWatchParams p;
    p.chunk_bytes = cache_.ram_chunk_bytes();
    p.reserve_bytes = ram_reserve_bytes();
    if (ram_later_bytes_ > 0) p.later_bytes = ram_later_bytes_;
    ram_watch_stop_.store(false);
    {
        const uint64_t avail = host_available_now();
        console::detail("  [memory] RAM is given back as soon as the PC has less than %.2f GB available and taken again when it is free; available after the load: %.2f GB (reserve %.2f GB + %.2f GB of room for what comes later)\n",
                     static_cast<double>(p.reserve_bytes) / 1073741824.0, static_cast<double>(avail) / 1073741824.0, static_cast<double>(p.reserve_bytes) / 1073741824.0,
                     static_cast<double>(p.later_bytes) / 1073741824.0);
    }
    ram_watch_ = std::thread([this, p] {
        RamWatch watch(p);
        const auto t0 = std::chrono::steady_clock::now();
        int seen_yield = cold_yield_chunks_.load();
        double at_rest = 0;
        while (!activity_.pause([this] { return ram_watch_stop_.load(); }, 1.0, at_rest)) {
            const uint64_t now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
            if (const int y = cold_yield_chunks_.load(); y != seen_yield) {   // chunks went to a cold-KV slab: for the take-back rule that is a give-back too
                seen_yield = y;
                watch.note_give_back(now);
            }
            if (ram_request_.load() != 0) continue;
            const uint64_t avail = host_available_now();
            at_rest = Activity::look_again(avail > p.reserve_bytes ? static_cast<double>(avail - p.reserve_bytes) : 0, Activity::kRamSpeed);
            if (avail == 0) continue;
            int d = watch.step(now, avail, cache_.ram_chunks_retired());
            if (d > 0) {   // the prompt cache's RAM tier gives its memory back before any expert chunk goes
                uint64_t freed = 0;
                {
                    std::lock_guard<std::mutex> lk(ram_hook_mu_);
                    if (ram_pressure_hook_) freed = ram_pressure_hook_();
                }
                if (freed == 0) freed = peer_ram_give_back();   // then the copies of the second card's experts, which only make prompts faster
                if (freed > 0) {   // chunks only for what is still missing
                    const uint64_t avail_now = host_available_now(), target = p.reserve_bytes + p.later_bytes;
                    if (avail_now > 0) d = std::min(d, static_cast<int>(((avail_now < target ? target - avail_now : 0) + p.chunk_bytes - 1) / p.chunk_bytes));
                }
            }
            if (d != 0) request_ram_resize(d);
        }
    });
}

void BFuzedEngine::stop_ram_watch() {
    ram_watch_stop_.store(true);
    activity_.wake();
    if (ram_watch_.joinable()) ram_watch_.join();
}

// Looks at the card's free memory, every 100 ms while requests run, and asks for a give-back or a retake; the decision logic is memory/card_watch.hpp.
void BFuzedEngine::start_memory_watch() {
    if (!cache_.segmented() || memory_watch_.joinable()) return;
    CardWatchParams p;
    p.segment_bytes = cache_.arena().seg_size(0);
    const double target_gib = std::min(vram_budget_.margin_gib, 1.5);
    p.margin_bytes = static_cast<uint64_t>(target_gib * 1073741824.0);
    p.trigger_bytes = static_cast<uint64_t>(std::max(0.5, std::min(1.25, target_gib - 0.1)) * 1073741824.0);
    memory_watch_stop_.store(false);
    memory_watch_ = std::thread([this, p] {
        CardWatch watch(p);
        const auto t0 = std::chrono::steady_clock::now();
        double at_rest = 0;
        while (!activity_.pause([this] { return memory_watch_stop_.load(); }, 0.1, at_rest)) {
            if (resize_request_.load() != 0) continue;   // the last request has not been served yet
            CardFree free;
            if (!card_free(free)) continue;
            const uint64_t f = free_by_both(free);
            at_rest = Activity::look_again(f > p.trigger_bytes ? static_cast<double>(f - p.trigger_bytes) : 0, Activity::kCardSpeed);
            const uint64_t now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
            const int d = watch.step(now, f, lent_segments_.load());
            if (d != 0) request_vram_resize(static_cast<int64_t>(d) * static_cast<int64_t>(p.segment_bytes));
        }
    });
}

void BFuzedEngine::stop_memory_watch() {
    memory_watch_stop_.store(true);
    activity_.wake();
    if (memory_watch_.joinable()) memory_watch_.join();
}

bool BFuzedEngine::memory_resize_pending() {
    if (ram_yield_request_.load(std::memory_order_relaxed) != 0) return true;
    if (const int64_t rq = ram_request_.load(std::memory_order_relaxed); rq != 0) {
        if (rq < 0) return cache_.stage_ram_chunks(static_cast<int>(-rq));   // taking chunks back: they are allocated and locked in the background first
        return true;
    }
    if (cache_.file_tier() && cache_.file_trim_due()) return true;
    return resize_request_.load(std::memory_order_relaxed) != 0;
}

// Runs at a quiescent point: every stream is drained, nothing reads the pool.
void BFuzedEngine::memory_resize(cudaStream_t s) {
    if (cache_.file_trim_due()) {   // SSD tier: a FIFO of reclaimable RAM slots ran low (ssd_trim_due); return the slots of the coldest RAM experts
        const int freed = cache_.trim_ram_tier();
        if (freed > 0) console::detail("  [SSD tier] returned %d RAM slots (the coldest experts now stay in the model file)\n", freed);
    }
    // dynamic RAM: a give-back for a cold-KV slab first (it is the yield the running requests were promised), then the machine's give-back or take-back
    for (int pass = 0; pass < 2; ++pass) {
        const bool yield = pass == 0;
        const int64_t rc = yield ? ram_yield_request_.exchange(0) : ram_request_.exchange(0);
        if (rc == 0) continue;
        std::string rerr;
        const int n = rc > 0 ? cache_.retire_ram_chunks(static_cast<int>(rc), retire_needs(!yield), rerr) : cache_.restore_ram_chunks(static_cast<int>(-rc), rerr);
        if (n > 0) {
            const auto t_trim = std::chrono::steady_clock::now();
            if (rc > 0) kv_tiers_.trim_cold(0);
            const double trim_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_trim).count();
            const auto& mv = cache_.last_ram_move();
            console::detail("  [dynamic-ram] %s %d chunks (%.1f GiB) in %.0f ms stopped (memory unlock %.0f ms, locked in the background %.0f ms, cold KV trim %.0f ms; %d experts copied = %.1f GiB, %d left in the model file); %d of %d chunks are out; model-file reads so far %u\n",
                         rc > 0 ? "gave back" : "took back", n, static_cast<double>(n) * static_cast<double>(cache_.ram_chunk_bytes()) / 1073741824.0,
                         mv.ms, mv.lock_ms, mv.background_ms, trim_ms, mv.relocated, static_cast<double>(mv.copied_bytes) / 1073741824.0, mv.dropped,
                         cache_.ram_chunks_retired(), cache_.ram_chunks_total(), cache_.file_reads_posted());
        } else {
            console::detail("  [dynamic-ram] %s refused, nothing changed: %s\n", rc > 0 ? "giving back" : "taking back", console::reason(rerr));
        }
    }
    const int64_t want = resize_request_.exchange(0);
    if (want == 0 || !cache_.segmented()) return;
    const uint64_t seg = std::max<uint64_t>(1, cache_.arena().seg_size(0));
    const int count = static_cast<int>((static_cast<uint64_t>(want < 0 ? -want : want) + seg - 1) / seg);
    VramPool::ResizeResult r;
    std::string err;
    const bool ok = want > 0 ? kv_pool_.lend_segments(std::min(count, kv_pool_.segments_mapped()), s, r, err) : kv_pool_.unlend_segments(count, s, r, err);
    if (ok) lent_segments_.store(kv_pool_.segments_total() - kv_pool_.segments_mapped());
    if (ok)
        console::detail("  [dynamic-vram] %s %d segments (%d slots) in %.1f ms; pool now %d of %d slots\n", want > 0 ? "gave back" : "took back", r.segments, r.slots, r.ms,
                     cache_.slot_count(), cache_.capacity_slots());
    else
        console::detail("  [dynamic-vram] %s refused, nothing changed: %s\n", want > 0 ? "giving back" : "taking back", console::reason(err));
}

void* BFuzedEngine::lend_region(uint64_t bytes, std::string& err) {
    if (region_loan_.active()) {
        if (bytes <= region_bytes_) return region_ptr_;
        return_region();
    }
    we_.drain();
    cudaStreamSynchronize(stream_compute_);
    // the contract (vision/vision.hpp) promises a 256-byte aligned block of at least `bytes`: the borrowed range carries the room to align its start
    constexpr uint64_t kRegionAlign = 256;
    const int n = static_cast<int>((bytes + kRegionAlign - 1 + cache_.slot_bytes() - 1) / cache_.slot_bytes());
    const int room = cache_.lendable_slots(cfg_.pf_expert_floor);
    if (n > room) {
        err = "the image needs " + std::to_string(n) + " expert-cache slots and " + std::to_string(room) + " can be lent";
        return nullptr;
    }
    if (!cache_.lend_tail(n, cfg_.pf_expert_floor, region_loan_)) {
        err = "the expert cache cannot lend " + std::to_string(n) + " slots now (not enough reclaimable RAM slots to take the displaced experts)";
        return nullptr;
    }
    const uintptr_t raw = reinterpret_cast<uintptr_t>(region_loan_.base);
    const uintptr_t aligned = (raw + kRegionAlign - 1) & ~static_cast<uintptr_t>(kRegionAlign - 1);
    region_ptr_ = reinterpret_cast<uint8_t*>(aligned);
    region_bytes_ = static_cast<uint64_t>(n) * cache_.slot_bytes() - (aligned - raw);
    if (reinterpret_cast<uintptr_t>(region_ptr_) % kRegionAlign != 0 || region_bytes_ < bytes) {
        err = "the lent region is not aligned or too small";
        return_region();
        return nullptr;
    }
    return region_ptr_;
}

uint64_t BFuzedEngine::lendable_region_bytes() const {
    const uint64_t slots = static_cast<uint64_t>(cache_.lendable_slots(cfg_.pf_expert_floor));
    const uint64_t b = slots * cache_.slot_bytes();
    return b > 256 ? b - 256 : 0;
}

void BFuzedEngine::return_region() {
    if (!region_loan_.active()) return;
    std::string err;
    if (!cache_.return_tail(region_loan_, stream_compute_, err))
        console::detail("[vision] refilling the expert cache failed: %s\n", console::reason(err));
    region_bytes_ = 0;
    region_ptr_ = nullptr;
}

void BFuzedEngine::reset_sequence() {
    we_.drain();
    kv_pool_.release_kv(stream_compute_);   // delegates to KvTierManager::reset_sequence (keeps cold slabs warm!)
    px_->cached_tokens.clear();
    px_->snap_pos = 0;
    px_->prefill_end = 0;
    px_->last_prefill_next_tok = 0;
    px_->filling = false;
    for (int l = 0; l < 30; ++l) {   // the state of the bound sequence (the primary's unless another one is bound)
        cudaMemsetAsync(st_rec_[l], 0, static_cast<size_t>(kGdnHeadDim) * kGdnHv * kGdnHeadDim * sizeof(float), stream_compute_);
        cudaMemsetAsync(st_conv_[l], 0, 3ull * kGdnQkvDim * sizeof(float), stream_compute_);
    }
    cudaMemsetAsync(d_idx_k_tail_, 0, 10ull * 4ull * kQsaIdxDim * sizeof(float), stream_compute_);
    cudaMemsetAsync(d_ple_hist_, 0, 9ull * kHcDim * sizeof(float), stream_compute_);
    cudaStreamSynchronize(stream_compute_);
}

void BFuzedEngine::capture_prefix_snapshot(int pos) {
    constexpr size_t n_gdn = 30ull * kGdnHeadDim * kGdnHv * kGdnHeadDim, n_conv = 30ull * 3ull * kGdnQkvDim;
    constexpr size_t n_tail = 10ull * 4ull * kQsaIdxDim, n_ple = 9ull * kHcDim;
    px_->snap_gdn.resize(n_gdn); px_->snap_conv.resize(n_conv); px_->snap_idxtail.resize(n_tail); px_->snap_ple.resize(n_ple);
    for (int l = 0; l < 30; ++l) {
        cudaMemcpyAsync(px_->snap_gdn.data() + static_cast<size_t>(l) * (n_gdn / 30), st_rec_[l], (n_gdn / 30) * 4, cudaMemcpyDeviceToHost, stream_compute_);
        cudaMemcpyAsync(px_->snap_conv.data() + static_cast<size_t>(l) * (n_conv / 30), st_conv_[l], (n_conv / 30) * 4, cudaMemcpyDeviceToHost, stream_compute_);
    }
    cudaMemcpyAsync(px_->snap_idxtail.data(), d_idx_k_tail_, n_tail * 4, cudaMemcpyDeviceToHost, stream_compute_);
    cudaMemcpyAsync(px_->snap_ple.data(), d_ple_hist_, n_ple * 4, cudaMemcpyDeviceToHost, stream_compute_);
    cudaStreamSynchronize(stream_compute_);
    px_->snap_pos = pos;
}

void BFuzedEngine::restore_prefix_snapshot() {
    for (int l = 0; l < 30; ++l) {
        cudaMemcpyAsync(st_rec_[l], px_->snap_gdn.data() + static_cast<size_t>(l) * (px_->snap_gdn.size() / 30), (px_->snap_gdn.size() / 30) * 4, cudaMemcpyHostToDevice, stream_compute_);
        cudaMemcpyAsync(st_conv_[l], px_->snap_conv.data() + static_cast<size_t>(l) * (px_->snap_conv.size() / 30), (px_->snap_conv.size() / 30) * 4, cudaMemcpyHostToDevice, stream_compute_);
    }
    cudaMemcpyAsync(d_idx_k_tail_, px_->snap_idxtail.data(), px_->snap_idxtail.size() * 4, cudaMemcpyHostToDevice, stream_compute_);
    cudaMemcpyAsync(d_ple_hist_, px_->snap_ple.data(), px_->snap_ple.size() * 4, cudaMemcpyHostToDevice, stream_compute_);
    cudaStreamSynchronize(stream_compute_);
}

// Bit-exact prefix cache. A prefill of the full prompt differs numerically from a prefill that starts mid-way unless the
// split is at a multiple of kPrefixBoundary (chunked GDN / indexer / attention tiling are relative to the chunk start), and
// decode-produced state differs from prefill-produced state. So: the only resumable state is the snapshot captured at the
// last kPrefixBoundary multiple <= prompt length DURING PREFILL. A hit restores it and re-prefills from there; the part of
// the cache beyond (decode output, ragged prompt tail) is always recomputed by prefill.
bool BFuzedEngine::prefill_with_prefix_cache(const std::vector<int32_t>& tokens,
                                              int32_t& next_token_out,
                                              std::string& err,
                                              MediaPrompt* media) {
    PrefixPrefill pp;
    if (!begin_prefix_prefill(tokens, pp, err, media) || !continue_prefix_prefill(pp, 0, err)) return false;
    next_token_out = pp.next;
    return true;
}

void BFuzedEngine::embed_tap_collect(const float* d_rows, int T, cudaStream_t s) {
    EmbedTap& tap = *embed_tap_;
    const bool all = tap.pooling == EmbedPooling::Mean;
    const int first = all ? 0 : T - 1;
    const int n = T - first;
    tap.rows.resize(static_cast<size_t>(n) * kHidden);
    cudaError_t ce = cudaMemcpyAsync(tap.rows.data(), d_rows + static_cast<size_t>(first) * kHidden, tap.rows.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) {
        tap.failed = true;
        tap.err = std::string("embedding: reading the final hidden rows failed: ") + cudaGetErrorString(ce);
        return;
    }
    if (all) {
        for (int t = 0; t < n; ++t) {
            const float* row = tap.rows.data() + static_cast<size_t>(t) * kHidden;
            for (int d = 0; d < kHidden; ++d) tap.sum[d] += static_cast<double>(row[d]);
        }
        tap.count += n;
    } else {
        tap.last = tap.rows;
        tap.count = 1;
    }
}

bool BFuzedEngine::embed_tokens(const std::vector<int32_t>& tokens, EmbedPooling pooling, std::vector<float>& out, std::string& err) {
    if (tokens.empty()) {
        err = "embedding: empty input";
        return false;
    }
    capture_sequence();   // the primary sequence may hold a conversation: it goes to the prompt cache before the input replaces it
    reset_sequence();
    EmbedTap tap;
    tap.pooling = pooling;
    tap.sum.assign(kHidden, 0.0);
    embed_tap_ = &tap;
    int32_t next = 0;
    const bool ok = prefill_tokens(tokens.data(), static_cast<int>(tokens.size()), 0, -1, -1, next, err, -1, true);
    embed_tap_ = nullptr;
    reset_sequence();   // the sequence held the input, not a conversation: the prefix cache starts empty
    if (!ok) return false;
    if (tap.count == 0) {
        err = "embedding: no hidden rows were produced";
        return false;
    }
    std::vector<double> v(kHidden);
    for (int d = 0; d < kHidden; ++d) v[d] = pooling == EmbedPooling::Mean ? tap.sum[d] / static_cast<double>(tap.count) : static_cast<double>(tap.last[d]);
    double ss = 0.0;
    for (double x : v) ss += x * x;
    const double inv = ss > 0.0 ? 1.0 / std::sqrt(ss) : 0.0;
    out.resize(kHidden);
    for (int d = 0; d < kHidden; ++d) out[d] = static_cast<float>(v[d] * inv);
    return true;
}

// The primary sequence's cold KV (the pages that no longer fit in the Hot-KV tier) lives in pinned RAM, in 64 MiB slabs. They are locked here, for the planned length of the request, at the
// start of its prefill, so a refusal can never end a reply in the middle: the engine is at a quiescent point (the window engine drains before it runs the memory work), so a full page-lock room is
// answered at once by the RAM pool's copies going back, and when the machine has no RAM to give the request waits for it (other programs free some,
// the RAM watch gives chunks back) instead of failing. If none comes within the wait (30 s for a new request) the request is refused before it has produced anything.
// The slabs stay held against the give-back's trim until the next request replaces the hold.
bool BFuzedEngine::reserve_primary_cold(int planned_tokens, std::string& err, uint64_t wait_ms) {
    if (tiers_cur_ != &kv_tiers_ || vram_plan_.all_vram_fits) return true;   // another slot locks its own at admission; this plan never spills
    const int tokens = std::min<int>(cfg_.max_seq_len, planned_tokens + kWinMaxQueued * kWinMaxT + 64);   // + the decode queue's look-ahead and the page rounding
    const KvTierGeometry g = kv_tier_geometry(kv_pool_.page_bytes(), kv_cfg_);
    const uint64_t need = kv_tier_demand(g, tokens).cold_bytes;
    ColdReserveOptions opt;
    opt.wait_ms = wait_ms;
    opt.hold = true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = kv_tiers_.reserve_cold(need, [this] { we_.run_pending_memory_work(); }, opt, err);
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok && wait_ms > 0)   // (a sequence that moved to the primary slot is not refused: its caller reports it)
        console::detail("  [memory] the request is refused: its cold KV (%.0f MiB of page-locked RAM) could not be locked in %.0f s: %s\n", static_cast<double>(need) / 1048576.0, waited, console::reason(err));
    else if (waited >= 1.0)
        console::detail("  [memory] the cold KV of the request (%.0f MiB of page-locked RAM) was locked after waiting %.1f s for RAM\n", static_cast<double>(need) / 1048576.0, waited);
    return ok;
}

uint64_t BFuzedEngine::primary_cold_need(int planned_tokens) const {
    if (vram_plan_.all_vram_fits) return 0;   // the primary sequence never spills
    const int tokens = std::min<int>(cfg_.max_seq_len, planned_tokens + kWinMaxQueued * kWinMaxT + 64);   // (as reserve_primary_cold)
    return kv_tier_demand(kv_tier_geometry(kv_pool_.page_bytes(), kv_cfg_), tokens).cold_bytes;
}

// What one request's cold KV can ever lock (a request above it is refused at once: the pool could never back it): the plan's cold-KV reserve and the RAM pool's optional copies, which give their RAM back when a slab cannot be
// locked, or the RAM the plan leaves free if that is more, within the machine's page-lock room and its RAM above the reserve. The reserve alone is too
// little for a conversation that fills a context beyond the card: it counts the tokens of the Selection-LRU as hot, and their cells lie in the slabs, too.
uint64_t BFuzedEngine::cold_lock_ceiling() const {
    uint64_t c = UINT64_MAX;
    const uint64_t budget = cold_kv_budget_bytes(), left = ram_left_free();
    if (budget > 0 && left > 0) c = std::max(budget + cold_kv_yield_bytes(), left);
    if (ram_budget_.pinned_cap != UINT64_MAX) c = std::min<uint64_t>(c, ram_budget_.pinned_cap);
    const uint64_t total = host_total_now(), reserve = ram_reserve_bytes();
    if (total > reserve) c = std::min<uint64_t>(c, total - reserve);
    return c;
}

void BFuzedEngine::release_primary_cold() {
    if (tiers_cur_ != &kv_tiers_ || vram_plan_.all_vram_fits) return;
    ColdReserveOptions opt;
    opt.wait_ms = 0;
    opt.hold = true;   // bytes 0 with the hold: the hold is released, the slabs stay until the trim takes them
    std::string err;
    kv_tiers_.reserve_cold(0, [] {}, opt, err);
}

bool BFuzedEngine::begin_prefix_prefill(const std::vector<int32_t>& tokens, PrefixPrefill& pp, std::string& err, MediaPrompt* media, int planned_tokens,
                                        uint64_t cold_wait_ms) {
    if (tokens.empty()) {
        err = "begin_prefix_prefill: empty tokens";
        return false;
    }
    // before this request touches anything
    if (!reserve_primary_cold(std::max(planned_tokens, static_cast<int>(tokens.size())), err, cold_wait_ms)) return false;
    if (px_->filling) reset_sequence();   // an earlier prefill of this sequence was abandoned half way (cancelled, stopped): what it left is no point
    pp = PrefixPrefill{};
    pp.tokens = &tokens;
    if (media && !media->parts.empty()) {
        pp.media = media;
        pp.key = media->key(tokens);
    }
    // what the caches compare: the prompt's tokens, with every picture cell standing for its picture (MediaPrompt::key)
    const std::vector<int32_t>& cmp = pp.media ? pp.key : tokens;
    // a stored resumable point longer than what memory offers is restored first; then the in-memory logic below resumes from it as from any snapshot
    if (backing_ && static_cast<int>(cmp.size()) >= backing_->min_tokens()) {
        size_t mem_match = 0;
        const size_t mem_lim = std::min(cmp.size(), px_->cached_tokens.size());
        while (mem_match < mem_lim && cmp[mem_match] == px_->cached_tokens[mem_match]) ++mem_match;
        const int mem_pos = (px_->snap_pos > 0 && mem_match >= static_cast<size_t>(px_->snap_pos) && static_cast<size_t>(px_->snap_pos) < cmp.size()) ? px_->snap_pos : 0;
        const int disk_pos = backing_->find(cmp.data(), cmp.size());
        std::string rerr;
        if (disk_pos > mem_pos) {
            // The restore replaces what the sequence holds. Its latest point goes to the backing first, unless the stored point extends it (the same
            // conversation, a longer point: the shorter one is of no use any more).
            const bool extended = px_->snap_pos > 0 && mem_match >= static_cast<size_t>(px_->snap_pos) && disk_pos > px_->snap_pos;
            if (!extended) capture_sequence();
            if (restore_from_backing(cmp, disk_pos, rerr)) ++backing_hits_;
            else console::detail("[prefix cache] a stored prefix was not usable: %s\n", console::reason(rerr));
        }
    }
    size_t match = 0;
    const size_t lim = std::min(cmp.size(), px_->cached_tokens.size());
    while (match < lim && cmp[match] == px_->cached_tokens[match]) ++match;
    if (match == cmp.size() && match == px_->cached_tokens.size() && static_cast<int>(match) == px_->prefill_end && match > 0 &&
        we_.stats().cycles == px_->cycles_at_prefill && px_->epoch == prefill_epoch_) {
        pp.next = px_->last_prefill_next_tok;   // identical prompt, no decode in between: logits are still valid
        pp.pos = static_cast<int>(tokens.size());
        pp.done = true;
        return true;
    }
    size_t b = 0;
    if (px_->snap_pos > 0 && match >= static_cast<size_t>(px_->snap_pos) && static_cast<size_t>(px_->snap_pos) < cmp.size()) b = px_->snap_pos;
    px_->last_resume_pos = static_cast<int64_t>(b);
    // the rotary positions of this prompt (the cells below `b` were rotated by the same ones: their keys match), and the rows of
    // the pictures the prefill still reads
    if (pp.media) {
        std::vector<int32_t> pos;
        int off = 0;
        pp.media->positions(static_cast<int>(tokens.size()), pos, off);
        if (!rope_cur_->set(pos.data(), static_cast<int>(tokens.size()), off, stream_compute_, err)) return false;
        if (!pp.media->resolve_from(static_cast<int>(b), err)) return false;
    } else if (!rope_cur_->set_identity(stream_compute_, err)) {
        return false;
    }
    if (b == 0) {
        capture_sequence();   // a conversation that does not continue here (another prompt takes its sequence): its point goes to the backing before the reset
        reset_sequence();
    } else {
        restore_prefix_snapshot();
        tiers_cur_->invalidate_lru_from(static_cast<int>(b), stream_compute_);
    }
    pp.pos = static_cast<int>(b);
    const int bs = static_cast<int>(tokens.size() / kPrefixBoundary) * kPrefixBoundary;
    if (bs > static_cast<int>(b)) pp.snap_at = bs;
    px_->filling = true;   // until continue_prefix_prefill completes the prompt: the snapshot may be the new one while the cached tokens are still the old ones
    return true;
}

BFuzedEngine::WeightPlaces BFuzedEngine::weight_places() {
    const int slots = cache_.expert_slots();
    const uint64_t dense = model_.dense_vram_bytes + model_.transcoded_dense_bytes + (model_.hc_raw_arena ? model_.hc_raw_bytes : 0) + hc_comp_bytes();  // the block of the load, and what has memory of its own beside it
    WeightPlaces w;
    if (places_slots_ >= 0 && cache_.in_device_mode()) {
        w = places_;
        uint64_t& beside = w.ram || !w.file ? w.ram : w.file;                  // where the experts went or came from
        const uint64_t moved = static_cast<uint64_t>(std::abs(places_slots_ - slots)) * avg_expert_bytes();
        const uint64_t out = slots < places_slots_ ? std::min(moved, w.card - std::min(w.card, dense)) : 0, in = slots > places_slots_ ? std::min(moved, beside) : 0;
        w.card += in - out;
        beside += out - in;
        return w;
    }
    const auto& table = model_.expert_table;
    std::vector<char> second(table.size(), 0);
    for (const int gid : cache_.peer_gids()) second[static_cast<size_t>(gid)] = 1;
    w.card = dense;
    for (size_t gid = 0; gid < std::min(table.size(), static_cast<size_t>(cache_.n_expert_layers()) * kNumExperts); ++gid)
        (second[gid] ? w.second : cache_.peek_slot_base(static_cast<int>(gid)) ? w.card : cache_.ram_blob(static_cast<int>(gid)) ? w.ram : w.file) += table[gid].total_bytes;
    places_ = w;
    places_slots_ = slots;
    return w;
}

bool BFuzedEngine::continue_prefix_prefill(PrefixPrefill& pp, int max_tokens, std::string& err, const std::function<void(int)>& reached) {
    pf_refused_clean_ = false;
    if (pp.done) return true;
    const std::vector<int32_t>& tokens = *pp.tokens;
    const std::vector<int32_t>& cmp = pp.media ? pp.key : tokens;
    const int total = static_cast<int>(tokens.size());
    const int remaining = total - pp.pos;
    int n = remaining;
    if (max_tokens > 0 && remaining > max_tokens) n = std::max(kPrefixBoundary, (max_tokens / kPrefixBoundary) * kPrefixBoundary);
    const int32_t p0 = pp.pos >= 2 ? tokens[static_cast<size_t>(pp.pos) - 2] : -1;
    const int32_t p1 = pp.pos >= 1 ? tokens[static_cast<size_t>(pp.pos) - 1] : -1;
    const int snap_here = (pp.snap_at > pp.pos && pp.snap_at <= pp.pos + n) ? pp.snap_at : -1;
    pf_media_ = pp.media;
    pf_reached_ = reached ? &reached : nullptr;
    const bool ok = prefill_tokens(tokens.data() + pp.pos, n, pp.pos, p0, p1, pp.next, err, snap_here, pp.pos > 0 || pp.media != nullptr);
    pf_reached_ = nullptr;
    pf_media_ = nullptr;
    if (!ok) {
        if (!pf_refused_clean_) reset_sequence();   // a refusal of the piece's memory changed nothing: the prefill can go on from pp.pos later
        return false;
    }
    pp.pos += n;
    if (pp.pos == total) {
        px_->cached_tokens = cmp;
        px_->prefill_end = total;
        px_->last_prefill_next_tok = pp.next;
        px_->cycles_at_prefill = we_.stats().cycles;
        px_->epoch = ++prefill_epoch_;
        if (pp.snap_at > 0) px_->snap_pos = pp.snap_at;   // captured inside prefill_tokens (state at snap_at); the backing gets it when the sequence is let go (capture_sequence)
        px_->filling = false;
        pp.done = true;
    }
    return true;
}

// Brings a stored resumable point back: the KV pages in growth order (the tier manager evicts hot pages as it grows, exactly as during a prefill), then
// the sequence's snapshot. Afterwards the sequence looks like one that just prefilled tokens[0, pos).
bool BFuzedEngine::restore_from_backing(const std::vector<int32_t>& tokens, int pos, std::string& err) {
    reset_sequence();
    StateImage st;
    auto put = [&](int page0, int page1, const uint8_t* images, std::string& e) {
        if (!tiers_cur_->ensure_kv(page1 * 64, stream_compute_, e)) return false;
        return tiers_cur_->import_pages(page0, page1, images, stream_compute_, e);
    };
    if (!backing_->load(tokens.data(), pos, st, put, err)) {
        reset_sequence();
        return false;
    }
    px_->snap_gdn = std::move(st.gdn);
    px_->snap_conv = std::move(st.conv);
    px_->snap_idxtail = std::move(st.idxtail);
    px_->snap_ple = std::move(st.ple);
    px_->snap_pos = pos;
    px_->cached_tokens.assign(tokens.begin(), tokens.begin() + pos);
    px_->prefill_end = 0;   // no valid last logits: the identical-prompt shortcut must not fire
    return true;
}

void BFuzedEngine::store_to_backing(const std::vector<int32_t>& tokens, int pos) {
    // the snapshot is lent to the backing without a copy (about 63 MiB) and put back whatever happens
    StateImage st;
    st.gdn.swap(px_->snap_gdn);
    st.conv.swap(px_->snap_conv);
    st.idxtail.swap(px_->snap_idxtail);
    st.ple.swap(px_->snap_ple);
    struct Giveback {
        PrefixState* px;
        StateImage& st;
        ~Giveback() {
            px->snap_gdn.swap(st.gdn);
            px->snap_conv.swap(st.conv);
            px->snap_idxtail.swap(st.idxtail);
            px->snap_ple.swap(st.ple);
        }
    } giveback{px_, st};
    auto get = [&](int page0, int page1, uint8_t* dst, std::string& e) { return tiers_cur_->export_pages(page0, page1, dst, stream_compute_, e); };
    backing_->store(tokens.data(), pos, st, get);
}

// A point the backing holds already costs it one hash of the prompt (it touches the point); one it does not hold is copied out of the KV pages.
bool BFuzedEngine::capture_sequence() {
    if (!backing_ || px_ == &prefix_dummy_) return false;
    const int pos = px_->snap_pos;
    if (!point_is_capturable(pos, px_->cached_tokens.size(), px_->filling, backing_->min_tokens())) return false;
    store_to_backing(px_->cached_tokens, pos);
    return true;
}

void BFuzedEngine::warn_if_card_is_short() const {
    CardFree free;
    card_free(free);
    const double free_g = static_cast<double>(free.pages ? std::max(free.own, free.card + (kOwnKeeps - kCardKeeps)) : free.own) / (1024.0 * 1024.0 * 1024.0);   // what other programs hold was planned for: only a full card is worth a word
    // the one-time growth after the pool is sized happens during init, so what is free now is what the run keeps
    if (cfg_.vram_cache_gb <= 0.0 && free_g < vram_budget_.margin_gib - 0.35)
        console::warn("%.1f GB of VRAM free, %.1f planned: another program took it. If replies are slow, lower --vram.\n",
                     free_g, vram_budget_.margin_gib);
}

// ---- Init warmup: one prefill chunk, plus the H2D bandwidth and compute-rate calibration ------------------------------------
// Loads prefill CUDA modules, selects PfLtGemm algorithms for all standard buckets, pre-seeds stale-valid RAM copies of tail
// experts (so the first real prefill's borrow_tail_exclusive is a 0-byte clean flip), and measures H2D BW (GB/s) and R_comp (tok/s).
bool BFuzedEngine::prefill_warmup(std::string& err) {
    pf_calib_ = PrefillCalib{};
    if (!pfv2_ || !pfv2_->ready) return true;

    const auto t0 = std::chrono::steady_clock::now();
    const int n_exp = kNumLayers * kNumExperts;
    std::vector<uint8_t> was_in_vram(static_cast<size_t>(n_exp), 0);
    for (int gid = 0; gid < n_exp; ++gid) {
        if (cache_.peek_slot_base(gid) != nullptr) was_in_vram[gid] = 1;
    }

    reset_sequence();
    const int T_warm = std::min(1024, cfg_.max_seq_len);
    const int ws_target = cfg_.prompt_hint > 0 ? std::min(cfg_.prompt_hint, pf_chunk_) : 4096;
    const int ws_warm = std::min(pf_chunk_, std::max(T_warm, ws_target));
    if (!ensure_kv(T_warm, err)) return false;
    const int C = pfv2_workspace_acquire(ws_warm);
    if (C <= 0) {
        reset_sequence();
        return true;   // tight VRAM fallback: skip warmup cleanly
    }

    auto& p = *pfv2_;
    p.in_warmup = true;
    const int T_run = std::min(T_warm, C);

    // 1. Measure pinned-RAM -> VRAM H2D bandwidth (GB/s) for the 16/24/32 GB budget planner.
    {
        const size_t h2d_bytes = std::min({size_t(64ull << 20),
                                           static_cast<size_t>(pf_chunk_) * kPleEmbedDim * sizeof(float),
                                           static_cast<size_t>(C) * kHcDim * sizeof(float)});
        pf_calib_.h2d_bw_gbs = copy_gbps(p.w.R, h_pf_ple_pinned_, h2d_bytes, stream_compute_);
    }

    // 2. Run 1-chunk dummy prefill (token 0 -> only 16 PLE rows, 8 experts/layer) to load all prefill CUDA modules + LM head.
    std::vector<int32_t> dummy(static_cast<size_t>(T_run), 0);
    int32_t dummy_next = 0;
    const bool ok1 = pf_forward_chunk(dummy.data(), T_run, 0, -1, -1, false, true, &dummy_next, err);
    if (!ok1) {
        p.in_warmup = false;
        pfv2_workspace_release();
        reset_sequence();
        return false;
    }

    // 3. Warm up TC MMA pf_indexer_score_select (loads score + 2-pass select kernels without extra KV pages).
    {
        KvView dummy_kv{};
        dummy_kv.legacy_idx_pool = p.w.R;   // >= 256 * 8192 = 2M floats >> 520 * 128 floats
        dummy_kv.legacy_idx_stride = 0;
        pf::pf_indexer_score_select(dummy_kv, false, 0, p.w.idx_qrot, p.w.idx_sel,
                                    p.w.idx_scores, p.w.idx_scores_floats, 2048, std::min(T_run, 48), stream_compute_);
        cudaStreamSynchronize(stream_compute_);
    }

    // 4. Warm up PfLtGemm buckets on real non-zero BF16 activations/weights (eliminates cold select_algo stalls on 4K/32K/1M).
    {
        static constexpr int kBuckets[] = {16, 64, 256, 1024, 2048, 4096, 8192, 16384};
        static constexpr int kShapes[][2] = {
            {kHcLowRank + kHcStreams, kHcDim}, {kHcLowRank, kHcDim},
            {kHcDim, kPleEmbedDim}, {kHidden, kPleEmbedDim},
            {8192, kHidden}, {512, kHidden}, {640, kHidden}, {kHidden, 4096},
            {kPfProjStride, kHidden}, {kNumExperts, kHidden},
            {2 * kMoeInter, kHidden}, {kHidden, kMoeInter}, {1, kHidden}
        };
        for (const auto& sh : kShapes) {
            p.lt.warmup_shape(p.w.merged_w, p.w.xn_bf16, sh[0], sh[1], kBuckets,
                              static_cast<int>(sizeof(kBuckets) / sizeof(kBuckets[0])), stream_compute_);
        }
    }

    // 5. Measure warm compute rate R_comp (tok/s) with all modules & PfLtGemm warm.
    {
        const auto tc0 = std::chrono::steady_clock::now();
        const bool ok2 = pf_forward_chunk(dummy.data(), T_run, 0, -1, -1, false, false, &dummy_next, err);
        const double comp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        if (!ok2) {
            p.in_warmup = false;
            pfv2_workspace_release();
            reset_sequence();
            return false;
        }
        if (comp_s > 0.0) pf_calib_.r_comp_tps = static_cast<double>(T_run) / comp_s;
    }

    p.in_warmup = false;
    pfv2_workspace_release();
    reset_sequence();

    // 6. Re-promote evicted tail experts back to VRAM so decode starts 100% full AND tail slots retain home_[gid] >= 0
    //    (clean O(1) flip with zero D2H copy on the first real prefill's borrow_tail_exclusive!).
    {
        int repromoted = 0;
        for (int gid = 0; gid < n_exp; ++gid) {
            if (was_in_vram[gid] && cache_.peek_slot_base(gid) == nullptr) {
                const uint8_t *gu = nullptr, *dn = nullptr;
                bool miss = false;
                if (!cache_.ensure_expert(gid / kNumExperts, gid % kNumExperts, stream_dma_, gu, dn, miss, err)) break;
                ++repromoted;
            }
        }
        if (repromoted > 0) cudaStreamSynchronize(stream_dma_);
    }
    cache_.reset_stats();

    pf_calib_.warmup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pf_calib_.valid = true;
    return true;
}

// KV pages for positions [0, tokens) plus the decode queue margin (the window engine grows further between cycles).
bool BFuzedEngine::ensure_kv(int tokens, std::string& err) {
    if (!kv_pool_.ensure_kv(std::min(cfg_.max_seq_len, tokens + kWinMaxQueued * kWinMaxT), stream_compute_, err)) return false;
    return true;
}

bool BFuzedEngine::prefill_tokens(const int32_t* tokens,
                                   int n_tokens,
                                   int start_pos,
                                   int32_t init_prev0,
                                   int32_t init_prev1,
                                   int32_t& next_token_out,
                                   std::string& err,
                                   int snap_at,
                                   bool force_chunked) {
    if (n_tokens <= 0) return true;
    if (start_pos + n_tokens > cfg_.max_seq_len) {
        err = "Prefill exceeds max_seq_len (" + std::to_string(cfg_.max_seq_len) + ")";
        return false;
    }
    if (n_tokens <= 8 && !force_chunked) {
        for (int i = 0; i < n_tokens; ++i) {
            int32_t p0 = (i >= 2) ? tokens[i - 2] : ((i == 1) ? init_prev1 : init_prev0);
            int32_t p1 = (i >= 1) ? tokens[i - 1] : init_prev1;
            if (!step_token(tokens[i], start_pos + i, p0, p1, (i + 1 == n_tokens), next_token_out, err)) {
                return false;
            }
            if (drafters_) {
                const WindowDeviceRefs r = we_.refs();
                if (!drafters_->append_prompt(r.aux, r.R, tokens + i, 1, start_pos + i, stream_compute_, err)) return false;
            }
        }
        return true;
    }

    const int dflash_tail_start = std::max(0, start_pos + n_tokens - kDFlashWindow);
    // what the piece takes comes first (its KV pages: refused, nothing changed; its workspace lease): a refusal here leaves the sequence as it was
    if (!ensure_kv(start_pos + n_tokens, err)) {
        pf_refused_clean_ = true;
        return false;
    }
    struct WsGuard { BFuzedEngine* e; ~WsGuard() { e->pfv2_workspace_release(); } } ws_guard{this};
    int chunk = 0;
    pfv2_ws_ok_ = false;
    if (pfv2_ && pfv2_->ready) {
        pf_ple_prefetch(tokens, n_tokens, init_prev0, init_prev1);   // SSD reads overlap the workspace lease
        const int c = pfv2_workspace_acquire(force_chunked ? std::max(n_tokens, 4 * kPrefixBoundary) : n_tokens);
        if (c > 0) { chunk = c; pfv2_ws_ok_ = true; }
    }
    if (!pfv2_ws_ok_) {
        err = "prefill: failed to acquire prefill workspace (insufficient VRAM)";
        pf_refused_clean_ = true;
        return false;
    }
    if (chunk < n_tokens && chunk > kPrefixBoundary && (chunk % kPrefixBoundary) != 0) chunk -= chunk % kPrefixBoundary;   // keep interior chunk starts on the boundary grid
    int done = 0;
    while (done < n_tokens) {
        int T = std::min(chunk, n_tokens - done);
        if (snap_at > 0 && start_pos + done < snap_at && start_pos + done + T > snap_at) T = snap_at - (start_pos + done);
        int32_t p0 = (done >= 2) ? tokens[done - 2] : ((done == 1) ? init_prev1 : init_prev0);
        int32_t p1 = (done >= 1) ? tokens[done - 1] : init_prev1;
        bool is_last = (done + T == n_tokens);
        if (!prefill_chunk(tokens + done, T, start_pos + done, p0, p1, dflash_tail_start,
                           is_last, next_token_out, err)) {
            return false;
        }
        done += T;
        if (snap_at > 0 && start_pos + done == snap_at) capture_prefix_snapshot(snap_at);
        if (pf_reached_ && !is_last) (*pf_reached_)(start_pos + done);
    }
    if (pfv2_ws_ok_) {
        pfv2_workspace_release();   // slots go back to the cache before the last tokens' experts are admitted
        pfv2_warm_last();
        pfv2_ws_ok_ = false;
    }
    return true;
}

bool BFuzedEngine::prefill_chunk(const int32_t* tokens,
                                  int T,
                                  int start_pos,
                                  int32_t init_prev0,
                                  int32_t init_prev1,
                                  int dflash_tail_start,
                                  bool compute_last_logits,
                                  int32_t& next_token_out,
                                  std::string& err) {
    // DFlash2 keeps a sliding window: chunks before its last window are not needed (the first chunk starts a new context)
    const bool want_dflash_on_chunk = drafters_ && drafters_->wants_aux() && (start_pos + T > dflash_tail_start || start_pos == 0);

    pfv2_in_prefill_ = true;
    pfv2_->capture_last = compute_last_logits;
    const bool fwd_ok = pf_forward_chunk(tokens, T, start_pos, init_prev0, init_prev1, want_dflash_on_chunk,
                                         compute_last_logits, &next_token_out, err);
    pfv2_in_prefill_ = false;
    if (!fwd_ok) {
        return false;
    }

    // d_pf_R_ / d_pf_dflash_aux_ hold the chunk's final residual rows and aux taps
    if (drafters_ && (drafters_->wants_residuals() || want_dflash_on_chunk) &&
        !drafters_->append_prompt(d_pf_dflash_aux_, d_pf_R_, tokens, T, start_pos, stream_compute_, err)) return false;
    return true;
}

bool BFuzedEngine::step_token(int32_t token_id,
                               int pos,
                               int32_t prev0,
                               int32_t prev1,
                               bool compute_logits,
                               int32_t& next_token_out,
                               std::string& err) {
    if (token_id < 0 || token_id >= kVocabSize) {
        err = "Token ID out of range: " + std::to_string(token_id);
        return false;
    }
    if (pos < 0 || pos >= cfg_.max_seq_len) {
        err = "Position exceeds max_seq_len (" + std::to_string(cfg_.max_seq_len) + ")";
        return false;
    }
    (void)compute_logits;   // the window graph always ends with the LM head
    return window_step(token_id, pos, prev0, prev1, next_token_out, err);
}

}  // namespace bfuzed
