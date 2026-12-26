// The batch family of the window engine: windows whose rows belong to several sequences (runtime/window_engine.hpp "Batch family").
//
// One graph per (row count R, QSA index mode), captured from the same window ops as the solo graph (window_engine.cpp capture_window);
// the ops that touch per-sequence state are their segmented twins (window/gdn_batch, qsa_batch, ple_batch), which take the state of each row's
// sequence from the device tables of this file. Phase 1: one row per sequence per cycle, all rows kept, no drafter, so the GDN state and the QSA /
// PLE commits happen inside the window graph exactly like the T = 1 solo graph. A cycle is: gather (plain launch) -> window graph -> one solo
// accept per sequence (plain launches, the unchanged accept kernels) -> advance (plain launch).
#include "runtime/window_engine_impl.hpp"

#include "kv/kv_batch.hpp"
#include "runtime/batch_budget.hpp"
#include "window/gdn_batch.hpp"
#include "window/ple_batch.hpp"
#include "window/qsa_batch.hpp"
#include "util/console.hpp"

namespace bfuzed {
using namespace wen_detail;

static_assert(kBatchRoundMaxRows == kBatchMaxRows, "runtime/batch_budget.hpp plans the rows of kv/kv_batch.hpp's windows");
static_assert(WindowEngine::kBatchSegMaxRows == kBatchSegRows && kBatchSegRows <= kWinMaxT, "a segment is one sequence's window (<= 8 rows)");

namespace {
constexpr int kBatchRing = 64;      // BatchCycleRec ring: 8 slots x at most 6 cycles in flight each < 64, so an entry is never overwritten early
constexpr int kBatchMaxInFlight = 6;
// The QSA index modes a window can need at this context (qsa_index_mode_for_reach of a reach <= max_seq): the batch graphs of the others are not
// captured (their device memory: a graph of a wide window is several MiB).
bool batch_mode_reachable(int md, int max_seq) {
    return md == kQsaIndexDense || (md == kQsaIndexShort && max_seq > kQsaDenseMaxTokens) || (md == kQsaIndexLong && max_seq > kQsaShortMaxTokens);
}
// The graph of a window of `reach` tokens at most: its mode's, or (a mode not captured) the Short then the Long graph, which are right at any length.
template <size_t N>
cudaGraphExec_t batch_graph_for(cudaGraphExec_t (&g)[3][N], int rows, long long reach) {
    const int md = qsa_index_mode_for_reach(reach);
    if (g[md][rows]) return g[md][rows];
    return g[kQsaIndexShort][rows] ? g[kQsaIndexShort][rows] : g[kQsaIndexLong][rows];
}
}  // namespace

struct WindowEngine::Impl::BatchState {
    struct Slot {
        bool bound = false, begun = false;
        BatchSlotInit init;
        uint64_t* d_accept = nullptr;
        size_t accept_bytes = 0;
        SamplingParams sp{};
        TokenGuard* guard = nullptr;
        LpRing lp;
        AcceptOut *h_ring = nullptr, *d_ring = nullptr;   // mapped [kRing]
        uint64_t enq = 0, polled = 0;
        int64_t pos_bound = 0;                            // committed length if every queued row is kept
        uint8_t rows_of[kRing] = {};                      // rows of each enqueued cycle (its record's index): the rows a record did not keep leave pos_bound
    };
    KvView geom;
    QsaBatchScratch qsa;
    GdnBatchScratch gdn;
    PleBatchScratch ple;                // the PLE window scratch of up to brows rows
    int32_t* d_btok = nullptr;          // device [kBatchMaxRows]: the window's input tokens (a segment's drafts are tok[row0 + 1 ..])
    QsaBatchSlot* d_qslots = nullptr;
    GdnBatchSlot* d_gslots = nullptr;
    float** d_ple_hist = nullptr;
    BatchSlotRef* d_ref = nullptr;
    BatchSlotCtl* d_sctl = nullptr;
    QsaBatchTab* d_tab = nullptr;
    AcceptOut* d_outs = nullptr;
    int32_t* d_ones = nullptr;
    BatchCycleRec *h_cyc = nullptr, *d_cyc = nullptr;
    uint64_t cyc_idx = 0;
    cudaGraphExec_t bwin[3][kWinMaxT + 1] = {};   // one row a slot: rows = slots <= 8
    // drafted windows (batch_init_drafts): window graph per (index mode, row bucket), commit graph per bucket, per-slot aux taps, per-segment kept rows
    cudaGraphExec_t bdwin[3][kBatchMaxRows + 1] = {};
    cudaGraphExec_t bcom[kBatchMaxRows + 1] = {};
    bool drafts = false;
    uint16_t* d_aux_slots = nullptr;    // [kBatchMaxSlots][8 rows][5 * 2048] BF16 (slot 0 uses the solo path's WindowEngineInit::d_aux)
    uint16_t** d_aux_of_slot = nullptr; // device [kBatchMaxSlots]
    int32_t* d_seg_keep = nullptr;      // device [kBatchMaxSeg]: rows kept per segment (written by the advance, read by the commit graph)
    cudaStream_t seg_s[kBatchMaxSeg] = {};   // drafted windows: each segment's accept + its drafter's append run side by side
    cudaEvent_t ev_seg_fork = nullptr, ev_seg_join[kBatchMaxSeg] = {};
    BatchSlotRef h_ref[kBatchMaxSlots]; // host copy of d_ref
    Slot slot[kBatchMaxSlots];
    BatchCommitHook* hook = nullptr;    // a drafter whose contexts take every batch window's rows in one pass (MTP), after the window's commit
};

namespace {
template <class T>
bool dalloc(T*& p, size_t n, std::string& err) {
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess || cudaMemset(p, 0, n * sizeof(T)) != cudaSuccess) {
        err = "window engine: batch table allocation failed";
        return false;
    }
    return true;
}

// The slot's entry of the table the segmented kernels read: its tiered-KV tables, its Selection-LRU capacity, its indexer tail and rotary positions.
QsaBatchSlot batch_slot_tables(const BatchSlotInit& init) {
    QsaBatchSlot q{};
    q.kv_page_ptr = init.kv.kv_page_ptr;
    q.kv_page_is_ram = init.kv.kv_page_is_ram;
    q.d_has_ram = init.kv.d_has_ram;
    q.idx_slot_base = init.kv.idx_slot_base;
    q.lru_slot_base = init.kv.lru_slot_base;
    q.d_hot_slot = init.kv.d_hot_slot;
    q.d_lru_tag = init.kv.d_lru_tag;
    q.d_lru_ref = init.kv.d_lru_ref;
    q.d_lru_hand = init.kv.d_lru_hand;
    q.d_decode_stage = init.kv.d_decode_stage;
    q.d_tier_stats = init.kv.d_tier_stats;
    q.lru_cap_per_layer = init.kv.lru_cap_per_layer;
    q.idx_tail = init.idx_tail;
    q.rope = init.rope;
    return q;
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// graphs
// ---------------------------------------------------------------------------------------------------------------------------------
bool WindowEngine::Impl::capture_batch_window(int rows, QsaIndexMode mode, bool drafted, std::string& err) {
    BatchState& b = *batch;
    const WindowScratchScope scratch_scope(&wscratch);   // the window ops bake this instance's scratch into the graph
    b.qsa.mode = mode;
    const int segs = std::min(rows, kBatchMaxSeg);   // launch segments: the most a window of `rows` rows can hold (extra grid rows are idle)
    const QsaBatchCtx ctx{b.geom, b.d_qslots, b.d_tab, rows, segs};
    PlanConfig pcb = pc;   // the planner's dead-row truncation is window-global: it would drop other sequences' rows
    pcb.dead_from = nullptr;
    pcb.dead_from_lambda = 0.0f;
    pcb.c_miss_us = nullptr;
    pcb.row_p = nullptr;   // every batch row is kept with p = 1 (the gather's rowp = 1): the same plan, and no read past WenCtl::rowp[8] in a wide window
    const ModelWM& m = *wm;
    const DeviceCacheView& cvw = in.cache->device_view();
    const float eps = kRmsEps;
    bool pick_pending = false;
    bool wb_rec[2] = {false, false};

    cudaError_t ce = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { err = std::string("window engine: begin capture: ") + cudaGetErrorString(ce); return false; }

    for (int L = 0; L < kNumLayers; ++L) {
        const LayerWM& lw = m.layers[L];
        if (L == 1) {
            launch_wen_ple_wait(d_ctl, d_flag, d_staging, ple_emb, rows, d_status, d_ple_stats, s);
            win_ple_seg(m.ple, ple_emb, R, b.d_ple_hist, b.d_tab, &b.ple, rows, eps, s);
        }

        win_hc_read_pf(R, lw.attn_hc, lw.mlp_hc.norm, &lw.mlp_hc, mixed, inject, rows, eps, s, hc_sync, d_status);
        // the drafters' taps of every row (the solo graph's launch_capture_dflash_aux, into the row's slot's region): with per-slot drafters every
        // window has them, also one of a row a request, so that each slot's drafter context advances with every position its sequence commits
        if (b.d_aux_of_slot && L >= 20 && L <= 36 && (L & 3) == 0) launch_batch_capture_aux(mixed, b.d_aux_of_slot, b.d_tab, rows, (L - 20) / 4, s);

        if (lw.is_full_attn) {
            const int qi = lw.full_attn_idx;
            fork(0); fork(1); fork(2);
            win_gemv(lw.qsa.k_proj, mixed, kHidden, k, 512, rows, side[0]);
            win_gemv(lw.qsa.v_proj, mixed, kHidden, v, 512, rows, side[1]);
            win_gemv(lw.qsa.idx_qk_proj, mixed, kHidden, idx_qk, 640, rows, side[2]);
            win_gemv(lw.qsa.q_proj, mixed, kHidden, qkv, 8192, rows, s);
            // the score kernel's row bound: a drafted window's longest segment (4 rows up to a window of 4 rows, else a segment's 8)
            win_qsa_index_seg(lw.qsa, qi, idx_qk, ctx, &b.qsa, drafted ? (rows <= 4 ? 4 : kBatchSegMaxRows) : 1, eps, side[2]);
            join(0); join(1); join(2);
            win_qsa_attend_seg(lw.qsa, qi, qkv, k, v, ctx, &b.qsa, attn_y, eps, s);
            win_gemv(lw.qsa.o_proj, attn_y, 4096, block_out, kHidden, rows, s);
        } else {
            const int gi = lw.gdn_idx;
            fork(1);
            win_gdn_ab_gate_beta(mixed, lw.gdn, gate, beta, rows, side[1]);
            win_gemv(lw.gdn.in_proj_qkv, mixed, kHidden, qkv, kGdnQkvDim, rows, s);
            fork(0);
            win_gemv(lw.gdn.in_proj_z, mixed, kHidden, z, kGdnValDim, rows, side[0]);
            join(1);
            if (drafted) win_gdn_seg_window(b.d_gslots, b.d_tab, segs, gi, qkv, lw.gdn.conv1d, gate, beta, o, &gdn_ws[gi], eps, s);
            else win_gdn_seg(b.d_gslots, b.d_tab, rows, gi, qkv, lw.gdn.conv1d, gate, beta, o, &b.gdn, eps, s);
            join(0);
            win_gdn_outproj(lw.gdn.out_proj, o, z, lw.gdn.norm, block_out, rows, eps, s);
        }

        const WeightMatrix& next_norm = L + 1 < kNumLayers ? m.layers[L + 1].attn_hc.norm : m.final_hc.norm;
        const int par = L & 1;
        win_hc_write_read_pf(R, block_out, lw.mlp_hc, next_norm, L + 1 < kNumLayers ? &m.layers[L + 1].attn_hc : &m.final_hc, mixed, inject, rows, eps, s, hc_sync, d_status);

        // ---- MoE: the same ops as the solo graph, over the rows of every sequence ----
        fork(0);
        win_shared_gateup(lw, mixed, sh_mid, rows, side[0]);
        win_shared_down(lw, sh_mid, sh_out, rows, side[0]);
        if (pick_pending) { cudaStreamWaitEvent(s, ev_pick, 0); pick_pending = false; }
        if (wb_rec[par]) cudaStreamWaitEvent(s, ev_wb[par], 0);
        win_router_plan(lw, mixed, router, sh_router, cvw, L, rows, pcb, groups, s);
        cudaEventRecord(ev_moe_fork, s);
        peer_publish(L, rows);
        cudaStreamWaitEvent(side[2], ev_moe_fork, 0);
        pool.launch_prepick_incremental(cvw, groups, side[2]);
        cudaEventRecord(ev_pick, side[2]);
        pick_pending = true;
        cudaStreamWaitEvent(dma, ev_moe_fork, 0);
        pool.launch_fill(cvw, groups, par, dma, fill_blocks);
        cudaEventRecord(ev_wb_fork, dma);
        cudaStreamWaitEvent(wb, ev_wb_fork, 0);
        pool.launch_writeback(cvw, par, wb);
        cudaEventRecord(ev_wb[par], wb);
        wb_rec[par] = true;
        win_experts(groups, 1, mixed, parts, rows, dma);
        cudaEventRecord(ev_moe_join, dma);
        win_experts_after_plan(groups, mixed, parts, rows, s);
        cudaStreamWaitEvent(s, ev_moe_join, 0);
        join(0);
        combine(L, rows);
    }

    if (drafted) {   // the rows each segment keeps are known after the accepts: the commits are the commit graph's (capture_batch_commit)
        win_final_lm(R, m.final_hc, m.lm_head, in.d_logits, argmax, rows, s);
    } else {
        // every row is a committed row of its own sequence: the commits run beside the LM head, as in the T = 1 solo graph
        fork(0);
        if (pick_pending) cudaStreamWaitEvent(side[0], ev_pick, 0);
        ple_commit_seg(b.d_ple_hist, b.d_tab, &b.ple, b.d_ones, segs, side[0]);
        qsa_commit_seg(ctx, &b.qsa, b.d_ones, side[0]);
        pool.commit_stats(cvw, &b.d_tab->n_rows, rows, side[0]);
        win_final_lm(R, m.final_hc, m.lm_head, in.d_logits, argmax, rows, s);
        join(0);
    }

    for (int p = 0; p < 2; ++p)
        if (wb_rec[p]) cudaStreamWaitEvent(s, ev_wb[p], 0);
    if (pick_pending) cudaStreamWaitEvent(s, ev_pick, 0);
    return finish_capture(drafted ? b.bdwin[mode][rows] : b.bwin[mode][rows], nullptr, drafted ? "drafted batch window" : "batch window", rows, err);
}

// The commit of a drafted batch window of `rows` rows: per segment the rows it kept (BatchState::d_seg_keep, written by the advance) go into its slot's
// state, as the solo commit graph com[T] does for one sequence (GDN / QSA / PLE; the expert-pool statistics of every row of the window).
bool WindowEngine::Impl::capture_batch_commit(int rows, std::string& err) {
    BatchState& b = *batch;
    const int segs = std::min(rows, kBatchMaxSeg);   // launch segments: the most a window of `rows` rows can hold (extra grid rows are idle)
    const QsaBatchCtx ctx{b.geom, b.d_qslots, b.d_tab, rows, segs};
    cudaError_t ce = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { err = std::string("window engine: begin capture: ") + cudaGetErrorString(ce); return false; }
    fork(0);
    ple_commit_seg(b.d_ple_hist, b.d_tab, &b.ple, b.d_seg_keep, segs, side[0]);
    qsa_commit_seg(ctx, &b.qsa, b.d_seg_keep, side[0]);
    pool.commit_stats(in.cache->device_view(), &b.d_tab->n_rows, rows, side[0]);
    gdn_commit_seg(b.d_gslots, b.d_tab, segs, gdn_ws, b.d_seg_keep, s);
    join(0);
    return finish_capture(b.bcom[rows], nullptr, "drafted batch commit", rows, err);
}

void WindowEngine::Impl::release_batch() {
    if (!batch) return;
    BatchState& b = *batch;
    if (s) cudaStreamSynchronize(s);
    for (auto& per_mode : b.bwin)
        for (auto& g : per_mode)
            if (g) cudaGraphExecDestroy(g);
    for (auto& per_mode : b.bdwin)
        for (auto& g : per_mode)
            if (g) cudaGraphExecDestroy(g);
    for (auto& g : b.bcom)
        if (g) cudaGraphExecDestroy(g);
    for (int i = 0; i < kBatchMaxSeg; ++i) {
        if (b.seg_s[i]) cudaStreamDestroy(b.seg_s[i]);
        if (b.ev_seg_join[i]) cudaEventDestroy(b.ev_seg_join[i]);
    }
    if (b.ev_seg_fork) cudaEventDestroy(b.ev_seg_fork);
    for (BatchState::Slot& sl : b.slot) {
        if (sl.d_accept) cudaFree(sl.d_accept);
        if (sl.h_ring) cudaFreeHost(sl.h_ring);
        sl.lp.release();
    }
    qsa_batch_scratch_destroy(b.qsa);
    gdn_batch_scratch_destroy(b.gdn);
    ple_batch_scratch_destroy(b.ple);
    for (void* p : {static_cast<void*>(b.d_qslots), static_cast<void*>(b.d_gslots), static_cast<void*>(b.d_ple_hist), static_cast<void*>(b.d_ref),
                    static_cast<void*>(b.d_sctl), static_cast<void*>(b.d_tab), static_cast<void*>(b.d_outs), static_cast<void*>(b.d_ones),
                    static_cast<void*>(b.d_aux_slots), static_cast<void*>(b.d_aux_of_slot), static_cast<void*>(b.d_seg_keep),
                    static_cast<void*>(b.d_btok)})
        if (p) cudaFree(p);
    if (b.h_cyc) cudaFreeHost(b.h_cyc);
    if (h_brec) { cudaFreeHost(h_brec); h_brec = d_brec = nullptr; }
    delete batch;
    batch = nullptr;
    cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------------------------------------------------------------
bool WindowEngine::batch_ready() const { return impl_ && impl_->batch; }

bool WindowEngine::batch_init(std::string& err) {
    if (!impl_) { err = "window engine: not initialised"; return false; }
    Impl& m = *impl_;
    if (m.batch) return true;
    m.batch = new Impl::BatchState;
    Impl::BatchState& b = *m.batch;
    b.geom = m.in.kv;
    if (!b.geom.is_tiered()) { err = "window engine: the batch windows need the tiered KV layout"; return false; }
    if (!dalloc(b.d_qslots, kBatchMaxSlots, err) || !dalloc(b.d_gslots, kBatchMaxSlots, err) || !dalloc(b.d_ple_hist, kBatchMaxSlots, err) ||
        !dalloc(b.d_ref, kBatchMaxSlots, err) || !dalloc(b.d_sctl, kBatchMaxSlots, err) || !dalloc(b.d_tab, 1, err) ||
        !dalloc(b.d_outs, kBatchMaxSlots, err) || !dalloc(b.d_ones, kBatchMaxSlots, err) || !dalloc(b.d_btok, kBatchMaxRows, err))
        return false;
    {
        BatchSlotRef* ref = b.h_ref;
        int32_t ones[kBatchMaxSlots];
        for (int i = 0; i < kBatchMaxSlots; ++i) {
            // slot 0 shares the solo path's accept record, accept state and ring, so a request moves between the families without a copy
            ref[i].next_anchor = i == 0 ? &m.d_out->next_anchor : &b.d_outs[i].next_anchor;
            ref[i].n_keep = i == 0 ? &m.d_out->n_keep : &b.d_outs[i].n_keep;
            ref[i].draft = nullptr;
            ones[i] = 1;
        }
        cudaMemcpy(b.d_ref, ref, sizeof(b.h_ref), cudaMemcpyHostToDevice);
        cudaMemcpy(b.d_ones, ones, sizeof(ones), cudaMemcpyHostToDevice);
    }
    if (!host_mapped(b.h_cyc, b.d_cyc, kBatchRing, err) || !host_mapped(m.h_brec, m.d_brec, 1, err)) return false;
    if (!qsa_batch_scratch_create(b.qsa, &m.qsa_ws, m.brows) || !gdn_batch_scratch_create(b.gdn) || !ple_batch_scratch_create(b.ple, m.brows)) {
        err = "window engine: batch scratch allocation failed";
        return false;
    }
    for (int r = 1; r <= kWinMaxT; ++r)
        for (int md = 0; md < 3; ++md)
            if (batch_mode_reachable(md, m.in.max_seq) && !m.capture_batch_window(r, static_cast<QsaIndexMode>(md), false, err)) return false;
    for (int r = 1; r <= kWinMaxT; ++r)
        for (int md = 0; md < 3; ++md)
            if (b.bwin[md][r]) cudaGraphUpload(b.bwin[md][r], m.s);
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("window engine: batch graph upload: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool WindowEngine::batch_bind_slot(int slot, const BatchSlotInit& init, std::string& err) {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots) { err = "window engine: batch_bind_slot: bad slot or batch family not initialised"; return false; }
    Impl::BatchState& b = *impl_->batch;
    if (b.slot[slot].bound) { err = "window engine: slot already bound"; return false; }
    // what the kernels take from the shared geometry must be the same for every slot (the slot's own hot budget comes with its tables)
    if (init.kv.dtype != b.geom.dtype || init.kv.max_pg64 != b.geom.max_pg64 || init.kv.max_blocks != b.geom.max_blocks || init.kv.idx_bps != b.geom.idx_bps ||
        init.kv.lru_blocks_per_slot != b.geom.lru_blocks_per_slot) {
        err = "window engine: the slot's KV geometry differs from the engine's";
        return false;
    }
    const QsaBatchSlot q = batch_slot_tables(init);
    GdnBatchSlot g{};
    for (int l = 0; l < kGdnLayers; ++l) {
        g.rec[l] = init.gdn_rec[l];
        g.conv[l] = init.gdn_conv[l];
    }
    cudaMemcpy(b.d_qslots + slot, &q, sizeof(q), cudaMemcpyHostToDevice);
    cudaMemcpy(b.d_gslots + slot, &g, sizeof(g), cudaMemcpyHostToDevice);
    cudaMemcpy(b.d_ple_hist + slot, &init.ple_hist, sizeof(float*), cudaMemcpyHostToDevice);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) { err = "window engine: the slot's tables did not reach the card"; return false; }   // no window waits for the default stream
    Impl::BatchState::Slot& sl = b.slot[slot];
    sl.init = init;
    if (slot != 0 && !sl.h_ring) {
        AcceptOut* d = nullptr;
        if (!host_mapped(sl.h_ring, d, kRing, err)) return false;
        sl.d_ring = d;
    }
    sl.bound = true;
    sl.begun = false;
    return true;
}

void WindowEngine::batch_unbind_slot(int slot) {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots) return;
    Impl::BatchState::Slot& sl = impl_->batch->slot[slot];
    sl.bound = sl.begun = false;
    sl.init = BatchSlotInit{};
}

bool WindowEngine::batch_rebind_kv(int slot, const KvView& kv, std::string& err) {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots || !impl_->batch->slot[slot].bound) { err = "window engine: batch_rebind_kv: slot not bound"; return false; }
    Impl& m = *impl_;
    Impl::BatchState& b = *m.batch;
    // Cycles of the slot whose results the host has not polled yet are no reason to refuse: the KV manager changed its hot budget at a point where
    // every queued window had run (set_hot_budget synchronizes), and the results wait in the slot's ring. The queued work finishes first anyway.
    if (batch_in_flight(slot) != 0) drain();
    if (kv.dtype != b.geom.dtype || kv.max_pg64 != b.geom.max_pg64 || kv.max_blocks != b.geom.max_blocks || kv.idx_bps != b.geom.idx_bps ||
        kv.lru_blocks_per_slot != b.geom.lru_blocks_per_slot) {
        err = "window engine: the slot's KV geometry differs from the engine's";
        return false;
    }
    Impl::BatchState::Slot& sl = b.slot[slot];
    sl.init.kv = kv;
    const QsaBatchSlot q = batch_slot_tables(sl.init);
    // stream-ordered: every window queued before reads the old entry, every later one the new
    const cudaError_t ce = cudaMemcpyAsync(b.d_qslots + slot, &q, sizeof(q), cudaMemcpyHostToDevice, m.s);
    if (ce == cudaSuccess) cudaStreamSynchronize(m.s);   // the source is a local
    if (ce != cudaSuccess) { err = std::string("window engine: batch_rebind_kv: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool WindowEngine::batch_start_request(int slot, const WindowRequest& r, int32_t& first_token, std::string& err) {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots || !impl_->batch->slot[slot].bound) { err = "window engine: batch_start_request: slot not bound"; return false; }
    Impl& m = *impl_;
    Impl::BatchState& b = *m.batch;
    Impl::BatchState::Slot& sl = b.slot[slot];
    if (slot == 0) {   // the primary slot is the solo path's request: one accept state
        sl.begun = false;
        return start_request(r, first_token, err);
    }
    if (r.n_stop < 0 || r.n_stop > kAccMaxStop) { err = "window engine: too many stop tokens"; return false; }
    m.reset_failure_state();
    sl.sp = r.sampling;
    const size_t need = accept_state_bytes(sl.sp);
    if (need > sl.accept_bytes) {
        if (sl.d_accept) cudaFree(sl.d_accept);
        sl.d_accept = nullptr;
        sl.accept_bytes = 0;
        if (cudaMalloc(&sl.d_accept, need) != cudaSuccess) { err = "window engine: accept state allocation failed"; return false; }
        sl.accept_bytes = need;
    }
    accept_state_init(sl.d_accept, sl.sp, m.s);
    if (r.rng_draws > 0) {
        AcceptStateHdr h{};
        f16_mt_seed(h.mt, &h.mti, sl.sp.seed);
        for (uint64_t i = 0; i < r.rng_draws; ++i) f16_mt_next(h.mt, &h.mti);
        cudaMemcpyAsync(sl.d_accept, h.mt, sizeof(h.mt) + sizeof(h.mti), cudaMemcpyHostToDevice, m.s);
        cudaStreamSynchronize(m.s);
    }
    if (sl.sp.has_penalties() && r.n_history > 0) accept_state_set_history(sl.d_accept, r.history, r.n_history, r.prompt_len, m.s, &sl.sp);
    accept_state_set_limits(sl.d_accept, r.stop_ids, r.n_stop, r.max_new, kRing, m.s);
    cudaStreamSynchronize(m.s);
    std::memset(sl.h_ring, 0, kRing * sizeof(AcceptOut));
    sl.enq = sl.polled = 0;
    sl.guard = r.guard;
    if (!sl.lp.ensure(r.logprob_top, wen_detail::kRing, err)) return false;
    if (r.guard && !m.ga.init(err)) return false;
    {
        AcceptArgs aa;
        aa.logits = m.in.d_logits;
        aa.sp = &sl.sp;
        aa.state = sl.d_accept;
        aa.d_out = &b.d_outs[slot];
        aa.mapped_out = sl.d_ring;
        aa.s = m.s;
        aa.seq = 1;
        if (!m.accept_stage(m.guard_for(sl.guard, 1), &sl.lp, aa, err)) return false;
    }
    const cudaError_t ce = cudaStreamSynchronize(m.s);
    if (ce != cudaSuccess) { err = std::string("window engine: first token: ") + cudaGetErrorString(ce); return false; }
    sl.enq = 1;
    AcceptOut out{};
    if (!batch_poll(slot, out)) { err = "window engine: first token record did not arrive"; return false; }
    first_token = out.tokens[0];
    return true;
}

bool WindowEngine::batch_begin(int slot, int32_t first_token, int pos, int32_t prev0, int32_t prev1, std::string& err) {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots || !impl_->batch->slot[slot].bound) { err = "window engine: batch_begin: slot not bound"; return false; }
    Impl& m = *impl_;
    Impl::BatchState& b = *m.batch;
    Impl::BatchState::Slot& sl = b.slot[slot];
    if (first_token < 0 || first_token >= kVocabSize) { err = "Token ID out of range: " + std::to_string(first_token); return false; }
    if (pos < 0 || pos >= m.in.max_seq) { err = "Position exceeds max_seq_len (" + std::to_string(m.in.max_seq) + ")"; return false; }
    if (!m.in.cache->enter_device_mode()) { err = "window engine: cannot enter the device-resident expert cache"; return false; }
    const BatchSlotCtl c{pos, prev0, prev1, pos};
    cudaMemcpyAsync(b.d_sctl + slot, &c, sizeof(c), cudaMemcpyHostToDevice, m.s);
    const int32_t st_[3] = {pos, prev0, prev1};   // slot 0: the solo control block too (kv_len, prev[2]): its drafter, the solo path's, reads the committed length there
    if (slot == 0) cudaMemcpyAsync(&m.d_ctl->kv_len, st_, sizeof(st_), cudaMemcpyHostToDevice, m.s);
    cudaMemcpyAsync(slot == 0 ? &m.d_out->next_anchor : &b.d_outs[slot].next_anchor, &first_token, sizeof(int32_t), cudaMemcpyHostToDevice, m.s);
    const cudaError_t ce = cudaStreamSynchronize(m.s);   // the sources are locals
    if (ce != cudaSuccess) { err = std::string("window engine: batch begin: ") + cudaGetErrorString(ce); return false; }
    sl.pos_bound = pos;
    sl.begun = true;
    return true;
}

bool WindowEngine::batch_poll(int slot, AcceptOut& out) {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots) return false;
    Impl::BatchState::Slot& sl = impl_->batch->slot[slot];
    if (slot == 0) {
        if (!sl.bound || !poll(out)) return false;
        const int T_of = impl_->cycle_T[(impl_->polled - 1) & (kRing - 1)];
        if (T_of > 0) sl.pos_bound -= T_of - out.n_keep;   // rows of a drafted window that were not kept
        return true;
    }
    if (!sl.bound || sl.polled == sl.enq) return false;
    const uint32_t seq = static_cast<uint32_t>(sl.polled + 1);
    const AcceptOut* r = sl.h_ring + ((seq - 1u) & (kRing - 1));
    if (vload(&r->seq) != seq) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    out = *r;
    const int T_of = sl.rows_of[sl.polled & (kRing - 1)];
    if (T_of > 0) sl.pos_bound -= T_of - out.n_keep;
    ++sl.polled;
    return true;
}

bool WindowEngine::batch_promote(int slot, std::string& err) {
    if (!batch_ready() || slot < 1 || slot >= kBatchMaxSlots || !impl_->batch->slot[slot].bound) { err = "window engine: batch_promote: slot not bound"; return false; }
    Impl& m = *impl_;
    Impl::BatchState::Slot& sl = m.batch->slot[slot];
    if (!sl.d_accept || sl.enq != sl.polled || m.enq != m.polled) { err = "window engine: batch_promote: the slot has no request or cycles are in flight"; return false; }
    drain();
    const size_t need = accept_state_bytes(sl.sp);
    if (need > m.accept_bytes) {
        if (m.d_accept) cudaFree(m.d_accept);
        m.d_accept = nullptr;
        m.accept_bytes = 0;
        if (cudaMalloc(&m.d_accept, need) != cudaSuccess) { err = "window engine: accept state allocation failed"; return false; }
        m.accept_bytes = need;
    }
    if (!m.lp.ensure(sl.lp.top, wen_detail::kRing, err)) return false;
    if (sl.guard && !m.ga.init(err)) return false;
    m.reset_failure_state();
    // the block is position independent (offsets from its base) and its ring length is the solo ring's (kRing): a copy continues it
    cudaMemcpyAsync(m.d_accept, sl.d_accept, need, cudaMemcpyDeviceToDevice, m.s);
    const cudaError_t ce = cudaStreamSynchronize(m.s);
    if (ce != cudaSuccess) { err = std::string("window engine: batch_promote: ") + cudaGetErrorString(ce); return false; }
    m.sp = sl.sp;
    m.guard = sl.guard;
    m.want_logits = false;
    // the accept records go on with the slot's sequence numbers; the ring is cleared so that no record of an earlier request matches one of them
    std::memset(m.h_ring, 0, kRing * sizeof(AcceptOut));
    m.enq = m.polled = sl.enq;
    m.slot_of_polled = -1;
    m.begun = false;
    sl.guard = nullptr;
    sl.begun = false;
    sl.enq = sl.polled = 0;
    return true;
}

const float* WindowEngine::batch_logprob_record(int slot, uint32_t seq) const {
    if (slot == 0) return logprob_record(seq);
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots) return nullptr;
    const Impl::BatchState::Slot& sl = impl_->batch->slot[slot];
    return sl.lp.top >= 0 ? sl.lp.host_record(seq) : nullptr;
}

int WindowEngine::batch_in_flight(int slot) const {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots) return 0;
    const Impl::BatchState::Slot& sl = impl_->batch->slot[slot];
    if (slot == 0) return static_cast<int>(impl_->enq - impl_->polled);
    return static_cast<int>(sl.enq - sl.polled);
}

void WindowEngine::batch_drain() { drain(); }

bool WindowEngine::batch_enqueue(const int* slots, int n, std::string& err, int* failed_slot, Drafter* const* commit) {
    if (failed_slot) *failed_slot = -1;
    if (!batch_ready()) { err = "window engine: batch family not initialised"; return false; }
    Impl& m = *impl_;
    Impl::BatchState& b = *m.batch;
    if (n < 1 || n > kWinMaxT) { err = "window engine: bad batch window size " + std::to_string(n); return false; }
    long long reach = 0;
    for (int i = 0; i < n; ++i) {
        const int sidx = slots[i];
        if (sidx < 0 || sidx >= kBatchMaxSlots || !b.slot[sidx].begun) { err = "window engine: batch_enqueue: slot not begun"; return false; }
        for (int j = 0; j < i; ++j)
            if (slots[j] == sidx) { err = "window engine: batch_enqueue: slot listed twice"; return false; }
        if (batch_in_flight(sidx) >= kBatchMaxInFlight) { err = "window engine: too many cycles in flight"; return false; }
        reach = std::max<long long>(reach, b.slot[sidx].pos_bound + 1);
    }
    if (m.scrub_on && m.scrub.repair_pending()) {
        cudaDeviceSynchronize();
        m.scrub.apply_repairs();
    }
    if (m.in.memory_pending && m.in.memory_pending()) {   // dynamic memory: a resize waits for a point where nothing reads the pool
        cudaDeviceSynchronize();
        m.in.memory_resize(m.s);
    }
    if (m.in.cache->file_tier()) m.in.cache->file_wake();   // a batch window posts model-file reads too: the reader thread must spin, not sleep
    if (!m.in.cache->enter_device_mode()) { err = "window engine: cannot enter the device-resident expert cache"; return false; }
    for (int i = 0; i < n; ++i) {
        Impl::BatchState::Slot& sl = b.slot[slots[i]];
        const int64_t need = std::min<int64_t>(m.in.max_seq, sl.pos_bound + 1 + static_cast<int64_t>(kWinMaxQueued) * kWinMaxT);
        if (sl.init.ensure_kv && !sl.init.ensure_kv(static_cast<int>(need), m.s, err)) {
            if (failed_slot) *failed_slot = slots[i];
            return false;
        }
    }
    BatchCycleRec& rc = b.h_cyc[b.cyc_idx & (kBatchRing - 1)];
    rc.n_seg = n;
    rc.host_mask = 0;
    for (int i = 0; i < n; ++i) {
        rc.slot[i] = slots[i];
        rc.n[i] = 1;
    }
    std::atomic_thread_fence(std::memory_order_release);
    launch_batch_gather(m.d_embed, b.d_cyc + (b.cyc_idx & (kBatchRing - 1)), b.d_ref, b.d_sctl, n, m.R, m.d_ctl, b.d_btok, b.d_tab, m.d_brec, m.d_status, m.s);
    ++b.cyc_idx;
    ++m.cycle_no;
    m.fam[m.cycle_no & (kRing - 1)].store(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.feeder_target = m.cycle_no;
    }
    m.cv.notify_one();
    cudaStreamQuery(m.s);   // WDDM: submit the gather now

    cudaError_t ce = cudaGraphLaunch(batch_graph_for(b.bwin, n, reach), m.s);
    if (ce != cudaSuccess) { err = std::string("window engine: batch graph launch: ") + cudaGetErrorString(ce); return false; }
    for (int i = 0; i < n; ++i) {   // the solo accept kernels, once per sequence: its own RNG stream, history, limits and ring
        Impl::BatchState::Slot& sl = b.slot[slots[i]];
        const bool primary = slots[i] == 0;
        TokenGuard* g = m.guard_for(primary ? m.guard : sl.guard, (primary ? m.rows_in_flight() : batch_in_flight(slots[i])) + 1);
        LpRing* lp = primary ? &m.lp : &sl.lp;
        if (!g && lp->top < 0) {
            if (primary)
                launch_accept_sample(m.in.d_logits + static_cast<size_t>(i) * kVocabSize, m.argmax + i, nullptr, 1, &m.sp, m.d_accept, m.d_out, m.d_ring, m.s);
            else
                launch_accept_sample(m.in.d_logits + static_cast<size_t>(i) * kVocabSize, m.argmax + i, nullptr, 1, &sl.sp, sl.d_accept, &b.d_outs[slots[i]], sl.d_ring, m.s);
            continue;
        }
        AcceptArgs aa;   // a constrained request and / or one that reports log probabilities
        aa.logits = m.in.d_logits + static_cast<size_t>(i) * kVocabSize;
        aa.argmax = m.argmax + i;
        aa.T = 1;
        aa.sp = primary ? &m.sp : &sl.sp;
        aa.state = primary ? m.d_accept : sl.d_accept;
        aa.d_out = primary ? m.d_out : &b.d_outs[slots[i]];
        aa.mapped_out = primary ? m.d_ring : sl.d_ring;
        aa.s = m.s;
        aa.seq = static_cast<uint32_t>((primary ? m.enq : sl.enq) + 1);
        if (!m.accept_stage(g, lp, aa, err)) return false;
    }
    launch_batch_advance(b.d_tab, b.d_ref, b.d_sctl, m.d_ctl, b.d_btok, n, m.s);
    for (int i = 0; i < n; ++i)   // each slot's drafter appends its row (the window's taps): its context stays whole for the drafted windows
        if (commit && commit[i]) commit[i]->launch_commit(slots[i] == 0 ? &m.d_out->n_keep : &b.d_outs[slots[i]].n_keep, 1, m.s);
    if (b.hook) {   // every row is kept
        BatchWindowView v;
        v.tab = b.d_tab;
        v.tokens = b.d_btok;
        v.R = m.R;
        v.keep = b.d_ones;
        v.rows = n;
        v.n_seg = n;
        v.drafted = false;
        b.hook->batch_commit(v, m.s);
    }
    for (int i = 0; i < n; ++i) {
        Impl::BatchState::Slot& sl = b.slot[slots[i]];
        if (slots[i] == 0) {
            m.cycle_T[m.enq & (kRing - 1)] = 1;
            ++m.enq;
            ++m.pos_bound;
        } else {
            sl.rows_of[sl.enq & (kRing - 1)] = 1;
            ++sl.enq;
        }
        ++sl.pos_bound;
    }
    cudaStreamQuery(m.s);   // WDDM: submit the queued work now
    ce = cudaGetLastError();
    if (ce != cudaSuccess && ce != cudaErrorNotReady) { err = std::string("window engine: ") + cudaGetErrorString(ce); return false; }
    m.st.cycles++;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// drafted batch windows
// ---------------------------------------------------------------------------------------------------------------------------------
bool WindowEngine::batch_drafts_ready() const { return batch_ready() && impl_->batch->drafts; }

bool WindowEngine::batch_init_drafts(std::string& err, bool taps) {
    if (!batch_ready()) { err = "window engine: batch_init_drafts before batch_init"; return false; }
    Impl& m = *impl_;
    Impl::BatchState& b = *m.batch;
    if (b.drafts) return true;
    if (taps && !m.in.d_aux) { err = "window engine: drafted batch windows need the DFlash2 taps"; return false; }
    const size_t aux_row = static_cast<size_t>(5) * 2048;
    if (!dalloc(b.d_seg_keep, kBatchMaxSeg, err)) return false;
    if (taps && (!dalloc(b.d_aux_slots, static_cast<size_t>(kBatchMaxSlots) * kWinMaxT * aux_row, err) || !dalloc(b.d_aux_of_slot, kBatchMaxSlots, err)))
        return false;
    if (!b.ev_seg_fork) {
        if (cudaEventCreateWithFlags(&b.ev_seg_fork, cudaEventDisableTiming) != cudaSuccess) { err = "window engine: event creation failed"; return false; }
        for (int i = 0; i < kBatchMaxSeg; ++i)
            if (cudaStreamCreateWithFlags(&b.seg_s[i], cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&b.ev_seg_join[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "window engine: stream creation failed";
                return false;
            }
    }
    if (taps) {
        uint16_t* aux[kBatchMaxSlots];
        for (int i = 0; i < kBatchMaxSlots; ++i) aux[i] = i == 0 ? m.in.d_aux : b.d_aux_slots + static_cast<size_t>(i) * kWinMaxT * aux_row;
        cudaMemcpy(b.d_aux_of_slot, aux, sizeof(aux), cudaMemcpyHostToDevice);
    }
    const auto t0 = std::chrono::steady_clock::now();
    cudaStreamSynchronize(m.s);
    size_t free0 = 0, total0 = 0;
    cudaMemGetInfo(&free0, &total0);   // (the graphs' device memory, for the log line below)
    for (auto& per_mode : b.bwin)   // the windows of a row a request are captured again with the taps
        for (auto& g : per_mode)
            if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    // a failure leaves the batch family as batch_init made it: the windows of a row a request without taps, no drafted windows
    auto undo = [&](std::string& e) {
        cudaStreamSynchronize(m.s);
        for (auto& per_mode : b.bwin)
            for (auto& g : per_mode)
                if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        for (auto& per_mode : b.bdwin)
            for (auto& g : per_mode)
                if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        for (auto& g : b.bcom)
            if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        cudaFree(b.d_aux_of_slot);
        b.d_aux_of_slot = nullptr;
        std::string e2;
        for (int r = 1; r <= kWinMaxT; ++r)
            for (int md = 0; md < 3; ++md)
                if (batch_mode_reachable(md, m.in.max_seq) && !m.capture_batch_window(r, static_cast<QsaIndexMode>(md), false, e2)) {
                    e += "; the batch windows could not be captured again: " + e2;
                    return false;
                }
        return false;
    };
    // the windows of a row a request (rows = slots <= 8), then the drafted windows of every row bucket up to the widest, each captured once
    for (int r = 1; r <= kWinMaxT; ++r)
        for (int md = 0; md < 3; ++md)
            if (batch_mode_reachable(md, m.in.max_seq) && !m.capture_batch_window(r, static_cast<QsaIndexMode>(md), false, err)) return undo(err);
    int n_modes = 0;
    for (int md = 0; md < 3; ++md) n_modes += batch_mode_reachable(md, m.in.max_seq) ? 1 : 0;
    int n_graphs = n_modes * kWinMaxT;
    size_t free_b1 = 0, free_bw = 0;   // the device memory of the smallest and of the widest bucket's graphs (the log line below)
    for (int r = 1; r <= m.brows; ++r) {
        if (!batch_graph_bucket(r, m.brows)) continue;
        size_t fa = 0, fb = 0, tot = 0;
        cudaMemGetInfo(&fa, &tot);
        for (int md = 0; md < 3; ++md)
            if (batch_mode_reachable(md, m.in.max_seq) && !m.capture_batch_window(r, static_cast<QsaIndexMode>(md), true, err)) return undo(err);
        if (!m.capture_batch_commit(r, err)) return undo(err);
        for (int md = 0; md < 3; ++md)
            if (b.bdwin[md][r]) cudaGraphUpload(b.bdwin[md][r], m.s);
        cudaGraphUpload(b.bcom[r], m.s);
        cudaStreamSynchronize(m.s);
        cudaMemGetInfo(&fb, &tot);
        if (r == 1) free_b1 = fa > fb ? fa - fb : 0;
        free_bw = fa > fb ? fa - fb : 0;
        n_graphs += n_modes + 1;
    }
    for (int r = 1; r <= kWinMaxT; ++r)
        for (int md = 0; md < 3; ++md)
            if (b.bwin[md][r]) cudaGraphUpload(b.bwin[md][r], m.s);
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("window engine: drafted batch graph upload: ") + cudaGetErrorString(ce); return false; }
    size_t free1 = 0, total1 = 0;
    cudaMemGetInfo(&free1, &total1);
    b.drafts = true;
    return true;
}

int WindowEngine::batch_rows() const { return impl_ ? impl_->brows : kWinMaxT; }
// The routed-expert window's bound (cache/expert_pool.hpp moe_window_max_rows: 64 with every expert resident, 32 spilled, 8 from the model file).
int WindowEngine::moe_rows(bool all_resident, bool file_tier) { return moe_window_max_rows(all_resident, file_tier); }
int WindowEngine::batch_round_rows(int slots) const {
    if (!impl_) return kWinMaxT;
    const bool resident = impl_->in.cache->all_lm_resident();
    return bfuzed::batch_round_rows(slots, impl_->brows, resident, moe_rows(resident, impl_->in.cache->file_tier()));
}
int WindowEngine::batch_lookup_round_rows(int slots) const { return batch_round_rows(slots); }

void WindowEngine::batch_set_commit_hook(BatchCommitHook* h) {
    if (batch_ready()) impl_->batch->hook = h;
}

WindowEngine::BatchDrafterTables WindowEngine::batch_drafter_tables() const {
    BatchDrafterTables t;
    if (!batch_ready()) return t;
    t.slots = impl_->batch->d_qslots;
    t.geom = impl_->batch->geom;
    t.qsa = &impl_->batch->qsa;
    return t;
}

WindowEngine::BatchSlotRefs WindowEngine::batch_slot_refs(int slot) const {
    BatchSlotRefs r;
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots) return r;
    const Impl& m = *impl_;
    const Impl::BatchState& b = *m.batch;
    if (slot == 0) {   // the solo path's: its drafter keeps its bindings in both families
        r.next_anchor = &m.d_out->next_anchor;
        r.n_keep = &m.d_out->n_keep;
        r.kv_len = &m.d_ctl->kv_len;
        r.pos0 = &m.d_ctl->pos0;
        r.aux = m.in.d_aux;
        return r;
    }
    r.next_anchor = &b.d_outs[slot].next_anchor;
    r.n_keep = &b.d_outs[slot].n_keep;
    r.kv_len = &b.d_sctl[slot].kv_len;
    r.pos0 = &b.d_sctl[slot].pos0;
    r.aux = b.d_aux_slots ? b.d_aux_slots + static_cast<size_t>(slot) * kWinMaxT * 5 * 2048 : nullptr;
    return r;
}

void WindowEngine::batch_set_slot_draft(int slot, const int32_t* d_draft_tokens) {
    if (!batch_ready() || slot < 0 || slot >= kBatchMaxSlots) return;
    Impl& m = *impl_;
    Impl::BatchState& b = *m.batch;
    b.h_ref[slot].draft = d_draft_tokens;
    cudaMemcpyAsync(b.d_ref + slot, &b.h_ref[slot], sizeof(BatchSlotRef), cudaMemcpyHostToDevice, m.s);
    cudaStreamSynchronize(m.s);   // the source is the host table (it may change again before the copy ran)
}

bool WindowEngine::batch_enqueue_drafted(const int* slots, const int* rows, int n, Drafter* const* commit, std::string& err, int* failed_slot,
                                         const int32_t* const* host_draft) {
    if (failed_slot) *failed_slot = -1;
    if (!batch_drafts_ready()) { err = "window engine: drafted batch windows not initialised"; return false; }
    Impl& m = *impl_;
    Impl::BatchState& b = *m.batch;
    if (n < 1 || n > kBatchMaxSeg) { err = "window engine: bad drafted batch window (" + std::to_string(n) + " segments)"; return false; }
    int R = 0;
    long long reach = 0;
    for (int i = 0; i < n; ++i) {
        const int sidx = slots[i];
        if (sidx < 0 || sidx >= kBatchMaxSlots || !b.slot[sidx].begun) { err = "window engine: batch_enqueue_drafted: slot not begun"; return false; }
        for (int j = 0; j < i; ++j)
            if (slots[j] == sidx) { err = "window engine: batch_enqueue_drafted: slot listed twice"; return false; }
        if (rows[i] < 1 || rows[i] > kBatchSegMaxRows) { err = "window engine: batch_enqueue_drafted: bad segment rows " + std::to_string(rows[i]); return false; }
        if (rows[i] > 1 && !b.h_ref[sidx].draft && !(host_draft && host_draft[i])) {
            err = "window engine: batch_enqueue_drafted: a drafted segment of a slot without a drafter";
            return false;
        }
        if (batch_in_flight(sidx) >= kBatchMaxInFlight) { err = "window engine: too many cycles in flight"; return false; }
        R += rows[i];
        reach = std::max<long long>(reach, b.slot[sidx].pos_bound + rows[i]);
    }
    if (R > m.brows || !b.bcom[R]) { err = "window engine: batch_enqueue_drafted: " + std::to_string(R) + " rows (no graph)"; return false; }
    if (reach > m.in.max_seq) { err = "window engine: batch_enqueue_drafted: past max_seq"; return false; }
    if (m.scrub_on && m.scrub.repair_pending()) {
        cudaDeviceSynchronize();
        m.scrub.apply_repairs();
    }
    if (m.in.memory_pending && m.in.memory_pending()) {
        cudaDeviceSynchronize();
        m.in.memory_resize(m.s);
    }
    if (m.in.cache->file_tier()) m.in.cache->file_wake();
    if (!m.in.cache->enter_device_mode()) { err = "window engine: cannot enter the device-resident expert cache"; return false; }
    for (int i = 0; i < n; ++i) {
        Impl::BatchState::Slot& sl = b.slot[slots[i]];
        const int64_t need = std::min<int64_t>(m.in.max_seq, sl.pos_bound + rows[i] + static_cast<int64_t>(kWinMaxQueued) * kWinMaxT);
        if (sl.init.ensure_kv && !sl.init.ensure_kv(static_cast<int>(need), m.s, err)) {
            if (failed_slot) *failed_slot = slots[i];
            return false;
        }
    }
    BatchCycleRec& rc = b.h_cyc[b.cyc_idx & (kBatchRing - 1)];
    rc.n_seg = n;
    rc.host_mask = 0;
    for (int i = 0; i < n; ++i) {
        rc.slot[i] = slots[i];
        rc.n[i] = rows[i];
        if (host_draft && host_draft[i] && rows[i] > 1) {   // prompt lookup: the segment's drafts are the host's (the gather reads them from here)
            rc.host_mask |= 1 << i;
            for (int j = 0; j + 1 < rows[i]; ++j) rc.host_draft[i][j] = host_draft[i][j];
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    launch_batch_gather(m.d_embed, b.d_cyc + (b.cyc_idx & (kBatchRing - 1)), b.d_ref, b.d_sctl, R, m.R, m.d_ctl, b.d_btok, b.d_tab, m.d_brec, m.d_status, m.s);
    ++b.cyc_idx;
    ++m.cycle_no;
    m.fam[m.cycle_no & (kRing - 1)].store(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.feeder_target = m.cycle_no;
    }
    m.cv.notify_one();
    cudaStreamQuery(m.s);   // WDDM: submit the gather now

    cudaError_t ce = cudaGraphLaunch(batch_graph_for(b.bdwin, R, reach), m.s);
    if (ce != cudaSuccess) { err = std::string("window engine: drafted batch graph launch: ") + cudaGetErrorString(ce); return false; }
    const unsigned long long* miss_ctr = m.in.cache->device_view().stats;
    cudaEventRecord(b.ev_seg_fork, m.s);   // the window's logits and taps are there: each segment's accept and drafter append go side by side
    int row0 = 0;
    for (int i = 0; i < n; ++i) {   // the solo accept kernels, once per segment over its rows: its own RNG stream, history, limits and ring
        Impl::BatchState::Slot& sl = b.slot[slots[i]];
        const bool primary = slots[i] == 0;
        const int T = rows[i];
        TokenGuard* g = m.guard_for(primary ? m.guard : sl.guard, (primary ? m.rows_in_flight() : batch_in_flight(slots[i]) * kBatchSegMaxRows) + T);
        LpRing* lp = primary ? &m.lp : &sl.lp;
        // a guarded accept (its shared GuardedAccept) or one with log probabilities stays on the engine stream; the others go side by side
        const cudaStream_t ss = (g || lp->top >= 0) ? m.s : b.seg_s[i];
        if (ss != m.s) cudaStreamWaitEvent(ss, b.ev_seg_fork, 0);
        const float* lg = m.in.d_logits + static_cast<size_t>(row0) * kVocabSize;
        const int32_t* draft = T > 1 ? b.d_btok + row0 + 1 : nullptr;
        AcceptOut* d_out = primary ? m.d_out : &b.d_outs[slots[i]];
        AcceptOut* ring = primary ? m.d_ring : sl.d_ring;
        uint64_t* state = primary ? m.d_accept : sl.d_accept;
        const SamplingParams* sp = primary ? &m.sp : &sl.sp;
        if (!g && lp->top < 0) {
            launch_accept_sample(lg, m.argmax + row0, draft, T, sp, state, d_out, ring, ss, miss_ctr ? miss_ctr + 2 : nullptr, nullptr);
        } else {
            AcceptArgs aa;   // a constrained request and / or one that reports log probabilities
            aa.logits = lg;
            aa.argmax = m.argmax + row0;
            aa.draft = draft;
            aa.T = T;
            aa.sp = sp;
            aa.state = state;
            aa.d_out = d_out;
            aa.mapped_out = ring;
            aa.s = ss;
            aa.miss_ctr = miss_ctr ? miss_ctr + 2 : nullptr;
            aa.seq = static_cast<uint32_t>((primary ? m.enq : sl.enq) + 1);
            if (!m.accept_stage(g, lp, aa, err)) return false;
        }
        // the slot's drafter appends its kept rows' taps (slots that did not draft this cycle too: their context stays whole); it reads only this
        // segment's accept record and the window's taps, and the next draft of the slot is queued behind the join. A segment on host drafts: a
        // drafter whose commit reads its own drafts gets the window's first (the gather wrote them into the token table; DFlash2: nothing to do)
        if (commit && commit[i]) {
            if (T > 1 && ((rc.host_mask >> i) & 1)) commit[i]->set_window_drafts(b.d_btok + row0 + 1, T - 1, ss);
            commit[i]->launch_commit(primary ? &m.d_out->n_keep : &b.d_outs[slots[i]].n_keep, T, ss);
        }
        if (ss != m.s) {
            cudaEventRecord(b.ev_seg_join[i], ss);
            cudaStreamWaitEvent(m.s, b.ev_seg_join[i], 0);
            cudaStreamQuery(ss);   // WDDM: submit now
        }
        row0 += T;
    }
    launch_batch_advance(b.d_tab, b.d_ref, b.d_sctl, m.d_ctl, b.d_btok, n, m.s, b.d_seg_keep);
    ce = cudaGraphLaunch(b.bcom[R], m.s);
    if (ce != cudaSuccess) { err = std::string("window engine: drafted batch commit launch: ") + cudaGetErrorString(ce); return false; }
    if (b.hook) {   // the rows each segment kept: the advance wrote them
        BatchWindowView v;
        v.tab = b.d_tab;
        v.tokens = b.d_btok;
        v.R = m.R;
        v.keep = b.d_seg_keep;
        v.rows = R;
        v.n_seg = n;
        v.drafted = true;
        b.hook->batch_commit(v, m.s);
    }
    for (int i = 0; i < n; ++i) {
        Impl::BatchState::Slot& sl = b.slot[slots[i]];
        if (slots[i] == 0) {
            m.cycle_T[m.enq & (kRing - 1)] = static_cast<uint8_t>(rows[i]);
            ++m.enq;
            m.pos_bound += rows[i];
        } else {
            sl.rows_of[sl.enq & (kRing - 1)] = static_cast<uint8_t>(rows[i]);
            ++sl.enq;
        }
        sl.pos_bound += rows[i];
    }
    cudaStreamQuery(m.s);   // WDDM: submit the queued work now
    ce = cudaGetLastError();
    if (ce != cudaSuccess && ce != cudaErrorNotReady) { err = std::string("window engine: ") + cudaGetErrorString(ce); return false; }
    m.st.cycles++;
    return true;
}

size_t WindowEngine::batch_buffer_bytes(int rows, int max_seq) {
    const size_t r = static_cast<size_t>(std::clamp(rows, kWinMaxT, kBatchMaxRows));
    // the arena's rows (window_engine.cpp init: R, mixed, inject, block_out, qkv, z, gate, beta, o, k, v, idx_qk, attn_y, router, sh_router, sh_mid,
    // sh_out, parts, ple_emb) and the arg-max
    const size_t arena_row = static_cast<size_t>(kHcDim) + kHidden + 8 + kHidden + kGdnQkvDim + kGdnValDim + 2 * kGdnHv + kGdnValDim + 512 + 512 + 640 + 4096 +
                             kNumExperts + 1 + kMoeInter + kHidden + 8 * kHidden + kHidden;
    return r * (arena_row * sizeof(float) + sizeof(int32_t)) + gdn_ws_bytes(static_cast<int>(r)) + r * qsa_window_scratch_row_bytes(max_seq) +
           hc_sync_bytes_for_rows(static_cast<int>(r)) + r * 8 * 512 * sizeof(float) + ple_batch_scratch_bytes(static_cast<int>(r)) + r * 10 * 128 * sizeof(float);
}

size_t WindowEngine::batch_graph_bytes(int rows, int max_seq) {
    constexpr size_t kGraphBytes = 4ull << 20;
    int modes = 0, buckets = 0;
    for (int md = 0; md < 3; ++md) modes += batch_mode_reachable(md, max_seq) ? 1 : 0;
    for (int r = kWinMaxT + 1; r <= std::min(rows, kBatchMaxRows); ++r) buckets += batch_graph_bucket(r, rows) ? 1 : 0;
    return static_cast<size_t>(buckets) * static_cast<size_t>(modes + 1) * kGraphBytes;
}

}  // namespace bfuzed
