#pragma once
// Private definition of WindowEngine::Impl (runtime/window_engine.hpp): shared by window_engine.cpp (the solo path) and
// window_engine_batch.cpp (the batch family of windows for several sequences). Nothing outside runtime/ includes it.
#include "runtime/window_engine.hpp"
#include "runtime/batch_kernels.hpp"

#include "runtime/accept_sample.hpp"
#include "runtime/guarded_accept.hpp"
#include "runtime/window_engine_kernels.hpp"
#include "cache/pool_state.hpp"
#include "draft/dflash_tap.hpp"
#include "config/engine_config.hpp"
#include "expert_cache.hpp"
#include "host_priority.hpp"
#include "memory/vram_pool.hpp"
#include "model_loader.hpp"
#include "ple_reader.hpp"
#include "peer/peer_tier.hpp"
#include "peer/peer_scrub.hpp"
#include "peer/peer_adapt.hpp"
#include "window/expert_window.hpp"
#include "window/gdn_window.hpp"
#include "window/hc_claim.hpp"
#include "window/moe_misc_window.hpp"
#include "window/ple_window.hpp"
#include "window/qsa_window.hpp"

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace bfuzed {
namespace wen_detail {
constexpr int kRing = 64;                       // mapped AcceptOut ring (power of two, > kWinMaxQueued)
constexpr int kLogSlots = 8;                    // pinned logits slots when want_logits
constexpr uint64_t kGpuSampleEvery = 16;
static_assert(kRing > kWinMaxQueued);

inline int32_t vload(const int32_t* p) { return *reinterpret_cast<const volatile int32_t*>(p); }
inline uint32_t vload(const uint32_t* p) { return *reinterpret_cast<const volatile uint32_t*>(p); }

template <class T>
bool host_mapped(T*& h, T*& d, size_t n, std::string& err) {
    cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&h), n * sizeof(T), cudaHostAllocMapped);
    if (ce == cudaSuccess) ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), h, 0);
    if (ce != cudaSuccess) {
        err = std::string("window engine: mapped allocation failed: ") + cudaGetErrorString(ce);
        return false;
    }
    std::memset(h, 0, n * sizeof(T));
    return true;
}

}  // namespace wen_detail

struct WindowEngine::Impl {
    WindowEngineInit in;
    int fill_blocks = 12;                                   // blocks of the kernel that copies the missing experts to the card (ExpertPool::launch_fill): any number gives the same result
    HcSync* hc_sync = nullptr;                              // per-instance exchange state of the HC kernel (window/hc_claim.hpp)
    WindowScratch wscratch;                                 // per-instance device scratch of the window ops (window_ops.hpp)
    bool wscratch_ok = false;
    const ModelWM* wm = nullptr;
    ExpertPool pool;
    ExpertGroups groups{};
    PlanConfig pc;
    // Resident window graphs: while every layer expert sits in VRAM the plan has no misses, so the graphs are captured without the
    // fill / write-back / victim-pick nodes. Decided at init; the first launch after any eviction of a layer expert (a KV page, prefill
    // workspace, vision loan or lent segment that outgrew the surplus) re-captures the full graphs for good.
    bool lean_graphs = false;
    bool resident_graphs_wanted() const;   // the load-time condition (switch on, no second card, all layer experts in VRAM)

    // ---- second-GPU expert tier (in.peer) ----
    peer::PeerCtl* d_peer_ctl = nullptr;
    peer::PeerLink peer_link{};
    cudaStream_t peer_s = nullptr;
    cudaEvent_t ev_peer_join = nullptr;
    void peer_publish(int layer, int rows);   // capture: the layer's ring, on its own stream beside the main card's experts
    void combine(int layer, int rows);        // capture: win_combine, or the variant that takes the peer's rows

    // ---- streams / events ----
    cudaStream_t s = nullptr, side[3] = {}, dma = nullptr, wb = nullptr;
    bool own_stream = false;
    cudaEvent_t ev_fork[3] = {}, ev_join[3] = {};
    cudaEvent_t ev_moe_fork = nullptr, ev_moe_join = nullptr, ev_pick = nullptr, ev_wb_fork = nullptr, ev_wb[2] = {};
    cudaEvent_t ev_log[wen_detail::kLogSlots] = {};

    // ---- window buffers (brows rows, one allocation: the solo windows use the first 8, a batch window up to brows) ----
    int brows = kWinMaxT;                                   // rows of the widest batch window (WindowEngineInit::batch_rows, 8..kBatchMaxRows)
    float* arena = nullptr;
    float *R = nullptr, *mixed = nullptr, *inject = nullptr, *block_out = nullptr, *qkv = nullptr, *z = nullptr, *gate = nullptr,
          *beta = nullptr, *o = nullptr, *k = nullptr, *v = nullptr, *idx_qk = nullptr, *attn_y = nullptr, *router = nullptr,
          *sh_router = nullptr, *sh_mid = nullptr, *sh_out = nullptr, *parts = nullptr, *ple_emb = nullptr;
    int32_t* argmax = nullptr;
    GdnWindowScratch gdn_ws[kGdnLayers] = {};
    bool gdn_ws_ok = false;
    QsaWindowScratch qsa_ws{};
    bool qsa_ws_ok = false;
    PleWindowScratch* ple_ws = nullptr;
    WenCtl* d_ctl = nullptr;
    uint64_t dead_drafted = 0, dead_cut = 0, dead_rows = 0; // dead_from diagnostics: drafted cycles, cycles cut short by dead_from (next draft still matched), rows given up
    bool dead_on = false;                                   // the planner's dead_from decision is armed (WindowEngineInit::dead_from_lambda > 0)
    float *h_cmiss = nullptr, *d_cmiss = nullptr;           // host-updatable [0] miss cost, [1] file-read cost (us), copied into WenCtl by the gather
    const void* pf_ptr_[2] = {};                            // PLE projection weights the wait kernel prefetches into L2
    unsigned long long pf_bytes_[2] = {};
    WenPleStats* d_ple_stats = nullptr;                     // what the PLE wait node saw
    AcceptOut* d_out = nullptr;

    // ---- host <-> device ----
    const uint16_t* d_embed = nullptr;
    bool embed_registered = false;
    float *h_staging = nullptr, *d_staging = nullptr;       // [brows][2048] PLE rows
    int32_t *h_flag = nullptr, *d_flag = nullptr;           // cycle whose PLE rows are staged
    int32_t *h_status = nullptr, *d_status = nullptr;       // 1 PLE timeout, 2 token out of range, 4 HC wait timeout (kHcStatusWait)
    WenWindowRec *h_rec = nullptr, *d_rec = nullptr;
    AcceptOut *h_ring = nullptr, *d_ring = nullptr;
    // drafts written by the host (prompt lookup): [kRing][8] tokens and stated chances, the slot of a cycle is its number mod kRing (> the cycles in flight)
    int32_t *h_hdraft = nullptr, *d_hdraft = nullptr;
    float *h_hconf = nullptr, *d_hconf = nullptr;
    TokenGuard* guard = nullptr;                            // the current solo request's constraint (null: none)
    LpRing lp;                                              // the current solo request's log-probability ring
    GuardedAccept ga;                                       // shared by the solo path and every batch slot (one engine thread)
    std::function<bool(std::string&)> healthy;              // WindowEngine::check, for the waits of a guarded accept
    // The accept of a window: plain, with log probabilities, and / or under a guard. False with `err` on a failure of a guarded accept.
    bool accept_stage(TokenGuard* g, LpRing* lp_ring, AcceptArgs a, std::string& err) {
        a.lp = (lp_ring && lp_ring->top >= 0) ? lp_ring : nullptr;
        if (!g) { accept_plain(a); return true; }
        return ga.run(*g, a, healthy, err);
    }
    // The guard a window needs: none while a lazy guard cannot act within the tokens that may still be unobserved (token_guard.hpp).
    static TokenGuard* guard_for(TokenGuard* g, int max_unobserved) { return g && g->lazy() && g->idle(max_unobserved) ? nullptr : g; }
    // Rows of the solo cycles enqueued and not yet polled.
    int rows_in_flight() const {
        int n = 0;
        for (uint64_t q = polled; q < enq; ++q) n += cycle_T[q & (wen_detail::kRing - 1)];
        return n;
    }
    float* h_logits = nullptr;                              // [wen_detail::kLogSlots][8][vocab] pinned, on demand

    // ---- graphs ----
    cudaGraphExec_t win[3][kWinMaxT + 1] = {};   // [QsaIndexMode][T]: one graph per index mode (no heavy selector at short context)
    cudaGraphExec_t com[kWinMaxT + 1] = {};
    bool fused_commit = true;              // Drafter::launch_commit_fused (target + drafter commit in one linear graph) when the drafter has it

    // ---- accept ----
    uint64_t* d_accept = nullptr;
    size_t accept_bytes = 0;
    SamplingParams sp{};
    int32_t req_prev0 = -1, req_prev1 = -1;
    bool want_logits = false;

    // Clears everything a failed / aborted request can leave behind that the NEXT request must not inherit (call it with the stream drained): the status
    // word and the feeder failure flag. h_status and d_status are one
    // mapped word (d_status is the device alias of h_status), so one host store clears both views.
    void reset_failure_state() {
        if (h_status) *reinterpret_cast<volatile int32_t*>(h_status) = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            feeder_err.clear();
        }
        feeder_failed.store(false);
    }

    // ---- progress ----
    uint64_t enq = 0, polled = 0;          // since the last set_request (= accept seq numbers)
    int64_t pos_bound = 0;                 // committed length if every row of every queued cycle is kept
    uint8_t cycle_T[wen_detail::kRing] = {};           // window size per accept slot

    // KV pages for every position the queued cycles plus a margin can reach (no-op while the pages are there)
    bool grow_kv(int64_t reach, std::string& err) {
        if (!in.kv_pool) return true;
        const int64_t need = std::min<int64_t>(in.max_seq, reach + static_cast<int64_t>(kWinMaxQueued) * kWinMaxT);
        return in.kv_pool->ensure_kv(static_cast<int>(need), s, err);
    }
    int slot_of_polled = -1;
    bool begun = false;
    int32_t cycle_no = 0;                  // total cycles enqueued (mirrors WenCtl::cycle), never reset
    WindowEngineStats st;
    // sampled GPU time of a window graph (every kGpuSampleEvery-th cycle, read back without waiting)
    cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr;
    int gpu_sample_T = 0;                  // T of the pending sample, 0 = none
    uint64_t gpu_samples[kWinMaxT + 1] = {};

    // read the PLE wait counters back (the stream must be idle: drain / release)
    void collect_ple_stats() {
        if (!d_ple_stats) return;
        WenPleStats h{};
        if (cudaMemcpy(&h, d_ple_stats, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        for (int b = 0; b < 2; ++b) {
            WindowEngineStats::PleWait& o = st.ple_wait[b];
            o.n = h.n[b];
            o.blocked = h.blocked[b];
            const double inv = h.n[b] ? 1.0 / (1000.0 * static_cast<double>(h.n[b])) : 0.0;
            o.wait_us = static_cast<double>(h.wait_ns[b]) * inv;
            o.wait_max_us = static_cast<double>(h.wait_max_ns[b]) / 1000.0;
            o.lat_us = static_cast<double>(h.lat_ns[b]) * inv;
            o.cover_us = static_cast<double>(h.lay0_ns[b]) * inv;
        }
    }

    void collect_gpu_sample() {
        if (gpu_sample_T == 0 || cudaEventQuery(ev_t1) != cudaSuccess) return;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev_t0, ev_t1) == cudaSuccess) {
            const int T = gpu_sample_T;
            st.gpu_ms_window[T] += (ms - st.gpu_ms_window[T]) / static_cast<double>(++gpu_samples[T]);
            st.gpu_n[T] = gpu_samples[T];
        }
        gpu_sample_T = 0;
    }

    // ---- PLE feeder ----
    std::thread feeder;
    std::mutex mu;
    std::condition_variable cv;
    int32_t feeder_target = 0;             // cycles the feeder has to serve (guarded by mu)
    std::atomic<bool> stop{false};
    std::atomic<bool> feeder_failed{false};
    std::string feeder_err;                // guarded by mu

    // ---- integrity scrub ----
    IntegrityScrub scrub;
    bool scrub_on = false;

    // ---- batch family (runtime/window_engine_batch.cpp): windows whose rows belong to several sequences ----
    struct BatchState;
    BatchState* batch = nullptr;
    std::atomic<uint8_t> fam[wen_detail::kRing] = {};      // window family of each cycle (0 solo, 1 batch), set before the feeder is released
    BatchWindowRec *h_brec = nullptr, *d_brec = nullptr;   // the batch record the PLE feeder polls
    bool capture_batch_window(int R, QsaIndexMode mode, bool drafted, std::string& err);
    bool capture_batch_commit(int R, std::string& err);
    void release_batch();

    bool init(const WindowEngineInit& i, std::string& err);
    void release();
    bool capture_window(int T, QsaIndexMode mode, std::string& err);
    bool capture_commit(int T, std::string& err);
    void record_commit_linear(int T, cudaStream_t st);
    void feeder_main();

    void fork(int i) {
        cudaEventRecord(ev_fork[i], s);
        cudaStreamWaitEvent(side[i], ev_fork[i], 0);
    }
    void join(int i) {
        cudaEventRecord(ev_join[i], side[i]);
        cudaStreamWaitEvent(s, ev_join[i], 0);
    }
    bool finish_capture(cudaGraphExec_t& exec, int* nodes, const char* tag, int T, std::string& err) {
        cudaGraph_t g = nullptr;
        cudaError_t ce = cudaStreamEndCapture(s, &g);
        if (ce == cudaSuccess) ce = cudaGetLastError();
        if (ce == cudaSuccess && nodes) {
            size_t n = 0;
            ce = cudaGraphGetNodes(g, nullptr, &n);
            *nodes = static_cast<int>(n);
        }
        if (ce == cudaSuccess) ce = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
        if (g) cudaGraphDestroy(g);
        if (ce != cudaSuccess) {
            err = std::string("window engine: capture of ") + tag + " T=" + std::to_string(T) + " failed: " + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
};

}  // namespace bfuzed
