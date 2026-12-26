// The window engine (runtime/window_engine.hpp). One CUDA graph per T for the forward pass, one per T >= 2 for the
// commit; gather / accept / advance are plain launches around them.
//
// Streams inside the window graph: `s` compute (attention, router, planner, resident experts);
// side[0] shared expert / GDN z / QSA k; side[1] GDN gate-beta / QSA v; side[2] indexer / victim prepick; dma fill + installed
// experts; wb deferred victim write-back. Every graph joins all of them before it ends.
#include "runtime/window_engine_impl.hpp"
#include "memory/machine_rates.hpp"   // the file-read price until the controller sets one
#include "util/console.hpp"

namespace bfuzed {
using namespace wen_detail;

// ---------------------------------------------------------------------------------------------------------------------
// graphs
// ---------------------------------------------------------------------------------------------------------------------
void WindowEngine::Impl::peer_publish(int layer, int rows) {
    if (!in.peer) return;
    cudaStreamWaitEvent(peer_s, ev_moe_fork, 0);
    peer::launch_peer_publish(peer_link, d_peer_ctl, layer, mixed, rows, groups.peer_groups, groups.n_peer, groups.peer_mask, peer_s);
    cudaEventRecord(ev_peer_join, peer_s);
}

void WindowEngine::Impl::combine(int layer, int rows) {
    if (!in.peer) {
        win_combine(parts, groups.top_w, sh_out, sh_router, inject, R, rows, s);
        return;
    }
    cudaStreamWaitEvent(s, ev_peer_join, 0);
    peer::win_combine_peer(parts, groups.top_w, sh_out, sh_router, inject, R, rows, peer_link, d_peer_ctl, layer, groups.peer_mask, peer::kPeerWaitLimitNs, s);
}

bool WindowEngine::Impl::resident_graphs_wanted() const {
    return !in.peer && in.cache->all_lm_resident();
}

bool WindowEngine::Impl::capture_window(int T, QsaIndexMode mode, std::string& err) {
    const WindowScratchScope scratch_scope(&wscratch);   // the window ops bake this instance's scratch into the graph
    struct DeadFromScope {   // the QSA resolve stage of a T > 1 window skips the dead rows (read at capture time by win_qsa_index)
        explicit DeadFromScope(const int32_t* p) { g_wen_dead_from = p; }
        ~DeadFromScope() { g_wen_dead_from = nullptr; }
    } dead_scope(dead_on && T > 1 ? &d_ctl->dead_from : nullptr);
    qsa_ws.mode = mode;   // read by win_qsa_index at capture time
    const ModelWM& m = *wm;
    const DeviceCacheView& cvw = in.cache->device_view();
    const float eps = kRmsEps;
    // while every layer expert is resident no expert ever leaves VRAM: the pool's use statistics (pool_commit) only matter for the next eviction,
    // and the graphs are captured again (with the node) before the first miss can happen. The commit graphs follow the same rule.
    bool skip_pool_commit = lean_graphs;
    bool pick_pending = false;
    bool wb_rec[2] = {false, false};

    cudaError_t ce = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { err = std::string("window engine: begin capture: ") + cudaGetErrorString(ce); return false; }

    // the kernel families this layer's routed experts need (a mixed file: only the families with a role to compute are launched)
    static const std::vector<uint8_t> kNoRoles;
    const std::vector<uint8_t>& role_mask = in.model ? in.model->layer_role_mask : kNoRoles;
    auto roles_of = [&](int layer) -> uint32_t { return static_cast<size_t>(layer) < role_mask.size() ? role_mask[static_cast<size_t>(layer)] : 0u; };
    for (int L = 0; L < kNumLayers; ++L) {
        const LayerWM& lw = m.layers[L];
        if (L == 1) {
            launch_wen_ple_wait(d_ctl, d_flag, d_staging, ple_emb, T, d_status, d_ple_stats, s);
            win_ple(m.ple, ple_emb, R, in.ple_hist, ple_ws, T, eps, s);
        }

        win_hc_read_pf(R, lw.attn_hc, lw.mlp_hc.norm, &lw.mlp_hc, mixed, inject, T, eps, s, hc_sync, d_status);
        if (in.d_aux && L >= 20 && L <= 36 && (L & 3) == 0)
            launch_capture_dflash_aux(R, mixed, in.d_aux, T, (L - 20) / 4, 1, s);

        if (lw.is_full_attn) {
            const int qi = lw.full_attn_idx;
            fork(0); fork(1); fork(2);
            win_gemv(lw.qsa.k_proj, mixed, kHidden, k, 512, T, side[0]);
            win_gemv(lw.qsa.v_proj, mixed, kHidden, v, 512, T, side[1]);
            win_gemv(lw.qsa.idx_qk_proj, mixed, kHidden, idx_qk, 640, T, side[2]);
            win_gemv(lw.qsa.q_proj, mixed, kHidden, qkv, 8192, T, s);
            win_qsa_index(lw.qsa, qi, idx_qk, in.kv, &qsa_ws, &d_ctl->pos0, T, eps, side[2]);
            join(0); join(1); join(2);
            win_qsa_attend(lw.qsa, qi, qkv, k, v, in.kv, &qsa_ws, &d_ctl->pos0, attn_y, T, eps, s);
            win_gemv(lw.qsa.o_proj, attn_y, 4096, block_out, kHidden, T, s);
        } else {
            const int gi = lw.gdn_idx;
            // qkv first (critical path: conv -> recurrence); z is only needed at out_proj
            fork(1);
            win_gdn_ab_gate_beta(mixed, lw.gdn, gate, beta, T, side[1]);
            win_gemv(lw.gdn.in_proj_qkv, mixed, kHidden, qkv, kGdnQkvDim, T, s);
            fork(0);
            win_gemv(lw.gdn.in_proj_z, mixed, kHidden, z, kGdnValDim, T, side[0]);
            join(1);
            win_gdn(in.gdn_rec + static_cast<size_t>(gi) * kGdnRecFloats, in.gdn_conv + static_cast<size_t>(gi) * kGdnConvFloats,
                    qkv, lw.gdn.conv1d, gate, beta, o, &gdn_ws[gi], T, T == 1, eps, s);
            join(0);
            win_gdn_outproj(lw.gdn.out_proj, o, z, lw.gdn.norm, block_out, T, eps, s);
        }

        const WeightMatrix& next_norm = L + 1 < kNumLayers ? m.layers[L + 1].attn_hc.norm : m.final_hc.norm;
        const int par = L & 1;
        win_hc_write_read_pf(R, block_out, lw.mlp_hc, next_norm, L + 1 < kNumLayers ? &m.layers[L + 1].attn_hc : &m.final_hc, mixed, inject, T, eps, s, hc_sync, d_status);

        // ---- MoE: shared expert on a side stream, router -> planner on the compute stream ----
        fork(0);
        win_shared_gateup(lw, mixed, sh_mid, T, side[0]);
        win_shared_down(lw, sh_mid, sh_out, T, side[0]);
        if (pick_pending) { cudaStreamWaitEvent(s, ev_pick, 0); pick_pending = false; }
        // the plan picks ring entries: the write-back of layer L - 2 must be done with them
        if (wb_rec[par]) cudaStreamWaitEvent(s, ev_wb[par], 0);
        win_router_plan(lw, mixed, router, sh_router, cvw, L, T, pc, groups, s);   // router + planner in one launch
        cudaEventRecord(ev_moe_fork, s);
        peer_publish(L, T);
        if (lean_graphs) {
            // every layer expert is in VRAM: the plan has no miss to fill, no victim to pick, nothing to write back
            win_experts_layer_after_plan(groups, roles_of(L), mixed, parts, T, s);
            join(0);
            combine(L, T);
            continue;
        }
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
        win_experts_layer(groups, roles_of(L), 1, mixed, parts, T, dma);       // installed misses, after their fill
        cudaEventRecord(ev_moe_join, dma);
        // resident experts never wait for a fill; the gate/up kernel is a programmatic dependent of the router+planner launch
        win_experts_layer_after_plan(groups, roles_of(L), mixed, parts, T, s);
        cudaStreamWaitEvent(s, ev_moe_join, 0);
        join(0);
        combine(L, T);
    }

    if (T == 1) {
        // one row is always kept: the commits that GDN does in place run beside the LM head
        fork(0);
        if (pick_pending) cudaStreamWaitEvent(side[0], ev_pick, 0);
        ple_commit(in.ple_hist, ple_ws, &d_ctl->one, 1, side[0]);
        qsa_commit_all(in.kv, &qsa_ws, &d_ctl->one, 1, side[0]);
        if (!skip_pool_commit) pool.commit_stats(cvw, &d_ctl->one, 1, side[0]);
    }
    win_final_lm(R, m.final_hc, m.lm_head, in.d_logits, argmax, T, s);
    if (T == 1) join(0);

    // no fill / write-back / prepick stays in flight past the graph
    for (int p = 0; p < 2; ++p)
        if (wb_rec[p]) cudaStreamWaitEvent(s, ev_wb[p], 0);
    if (pick_pending) cudaStreamWaitEvent(s, ev_pick, 0);

    return finish_capture(win[mode][T], mode == kQsaIndexLong ? &st.graph_nodes[T] : nullptr, "window", T, err);
}

bool WindowEngine::Impl::capture_commit(int T, std::string& err) {
    cudaError_t ce = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { err = std::string("window engine: begin capture: ") + cudaGetErrorString(ce); return false; }
    const int32_t* n_keep = &d_out->n_keep;
    fork(0);
    ple_commit(in.ple_hist, ple_ws, n_keep, T, side[0]);
    qsa_commit_all(in.kv, &qsa_ws, n_keep, T, side[0]);
    bool stats = !lean_graphs;
    if (stats) pool.commit_stats(in.cache->device_view(), n_keep, T, side[0]);
    gdn_commit_all(in.gdn_rec, in.gdn_conv, gdn_ws, n_keep, T, s);
    join(0);
    launch_wen_advance(d_ctl, n_keep, s);
    return finish_capture(com[T], nullptr, "commit", T, err);
}

// The commit of a T-row window as one linear chain on `st` (no fork / join). The four state commits are independent of each other
// (com[T] ran three of them on a side branch), so the order does not matter; kv_len advances last, as in com[T].
void WindowEngine::Impl::record_commit_linear(int T, cudaStream_t st) {
    const int32_t* n_keep = &d_out->n_keep;
    if (T >= 2) {
        ple_commit(in.ple_hist, ple_ws, n_keep, T, st);
        qsa_commit_all(in.kv, &qsa_ws, n_keep, T, st);
        pool.commit_stats(in.cache->device_view(), n_keep, T, st);
        gdn_commit_all(in.gdn_rec, in.gdn_conv, gdn_ws, n_keep, T, st);
    }
    launch_wen_advance(d_ctl, n_keep, st);
}

// ---------------------------------------------------------------------------------------------------------------------
// PLE feeder: serves the windows in order, one at a time (the next gather cannot run before this window's PLE wait ended).
// ---------------------------------------------------------------------------------------------------------------------
void WindowEngine::Impl::feeder_main() {
    host_prio_apply_thread();
    PleReader& ple = *in.ple;
    int32_t next = 1;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop.load() || feeder_target >= next; });
        }
        if (stop.load()) return;
        uint32_t spins = 0;
        // the window family of this cycle (set by the host before it released the feeder): a batch window publishes its rows in h_brec
        const bool batch_cycle = fam[next & (kRing - 1)].load(std::memory_order_relaxed) != 0;
        const int32_t* cycle_word = batch_cycle ? &h_brec->cycle : &h_rec->cycle;
        while (vload(cycle_word) < next) {
            if (stop.load(std::memory_order_relaxed)) return;
            _mm_pause();
            if ((++spins & 0x3FFFu) == 0u) std::this_thread::yield();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const int32_t cycle = vload(cycle_word);
        if (batch_cycle) {   // rows of independent sequences: each has its own two previous tokens, one flag when all rows landed
            const int n = std::clamp<int>(h_brec->R, 1, brows);
            int32_t btok[kBatchMaxRows], bp0[kBatchMaxRows], bp1[kBatchMaxRows];
            for (int t = 0; t < n; ++t) {
                btok[t] = h_brec->tok[t];
                bp0[t] = h_brec->prev0[t];
                bp1[t] = h_brec->prev1[t];
            }
            std::string be;
            const uint32_t ticket = ple.issue_rows_n(btok, bp0, bp1, n, h_staging, h_flag, cycle, be);
            const bool bok = be.empty() && ple.finish_rows(ticket, be);
            if (!bok) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    feeder_err = "PLE: " + be;
                }
                feeder_failed.store(true);
                *reinterpret_cast<volatile int32_t*>(h_flag) = cycle;   // release the GPU; check() reports the error
            }
            next = cycle + 1;
            continue;
        }
        const int T = std::clamp<int>(h_rec->T, 1, kWinMaxT);
        int32_t tok[kWinMaxT];
        for (int t = 0; t < T; ++t) tok[t] = h_rec->tok[t];
        const int32_t prev0 = h_rec->prev0, prev1 = h_rec->prev1;

        std::string e;
        bool ok = true;
        if (T == 1) {
            // direct mode: the I/O worker stores the flag itself the moment the rows landed
            const uint32_t ticket = ple.issue_rows(tok[0], prev0, prev1, h_staging, h_flag, cycle, e);
            ok = e.empty() && ple.finish_rows(ticket, e);
        } else if (ple_tuning().batch_flag.load(std::memory_order_relaxed)) {
            // the I/O worker stores the flag the moment the last row landed: no feeder wake-up on the critical path
            const uint32_t ticket = ple.issue_batch(tok, T, prev0, prev1, h_staging, h_flag, cycle, e);
            ok = e.empty() && ple.finish_rows(ticket, e);
        } else {
            ok = ple.fetch_batch_sync(tok, T, prev0, prev1, h_staging, e);
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(h_flag) = cycle;
        }
        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(mu);
                feeder_err = "PLE: " + e;
            }
            feeder_failed.store(true);
            *reinterpret_cast<volatile int32_t*>(h_flag) = cycle;   // release the GPU; check() reports the error
        }
        next = cycle + 1;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// init / release
// ---------------------------------------------------------------------------------------------------------------------
bool WindowEngine::Impl::init(const WindowEngineInit& i, std::string& err) {
    in = i;
    if (!in.model || !in.cache || !in.ple || !in.gdn_rec || !in.gdn_conv || !in.idx_tail || !in.ple_hist || !in.rope_cos ||
        !in.rope_sin || !in.d_logits || in.max_seq <= 0) {
        err = "window engine: incomplete init arguments";
        return false;
    }
    if (!in.cache->device_capable() || !pool_supported(in.cache->device_view())) {
        err = "window engine: needs the device-resident expert cache";
        return false;
    }
    wm = &in.model->wm;
    pc.max_installs = 8;
    pc.admit = in.admit;
    dead_on = in.dead_from_lambda > 0.0f;

    s = in.stream;
    if (!s) {
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) { err = "window engine: stream creation failed"; return false; }
        own_stream = true;
    }
    for (cudaStream_t* q : {&side[0], &side[1], &side[2], &dma, &wb}) {
        if (cudaStreamCreateWithFlags(q, cudaStreamNonBlocking) != cudaSuccess) { err = "window engine: stream creation failed"; return false; }
    }
    for (cudaEvent_t* e : {&ev_fork[0], &ev_fork[1], &ev_fork[2], &ev_join[0], &ev_join[1], &ev_join[2], &ev_moe_fork, &ev_moe_join,
                           &ev_pick, &ev_wb_fork, &ev_wb[0], &ev_wb[1]}) {
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) { err = "window engine: event creation failed"; return false; }
    }
    for (cudaEvent_t& e : ev_log) {
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { err = "window engine: event creation failed"; return false; }
    }

    // window buffers: [brows][stride] each (brows = the widest batch window's rows; 8 without one: batch_window_rows). A second card's expert
    // tier keeps 8 rows (its ring and peer combine take 8 rows).
    brows = in.peer ? kWinMaxT : std::clamp(in.batch_rows, kWinMaxT, kBatchMaxRows);
    struct Buf { float** p; size_t row; };
    const Buf bufs[] = {{&R, kHcDim},        {&mixed, kHidden},   {&inject, 8},        {&block_out, kHidden}, {&qkv, kGdnQkvDim},
                        {&z, kGdnValDim},    {&gate, kGdnHv},     {&beta, kGdnHv},     {&o, kGdnValDim},      {&k, 512},
                        {&v, 512},           {&idx_qk, 640},      {&attn_y, 4096},     {&router, kNumExperts},{&sh_router, 1},
                        {&sh_mid, kMoeInter},{&sh_out, kHidden},  {&parts, 8 * kHidden}, {&ple_emb, kHidden}};
    auto aligned = [](size_t n) { return (n + 255) & ~size_t(255); };
    size_t total = 0;
    for (const Buf& b : bufs) total += aligned(b.row * static_cast<size_t>(brows));
    cudaError_t ce = cudaMalloc(&arena, total * sizeof(float));
    if (ce == cudaSuccess) ce = cudaMemset(arena, 0, total * sizeof(float));
    if (ce != cudaSuccess) { err = std::string("window engine: buffers: ") + cudaGetErrorString(ce); return false; }
    size_t off = 0;
    for (const Buf& b : bufs) { *b.p = arena + off; off += aligned(b.row * static_cast<size_t>(brows)); }

    if (cudaMalloc(&argmax, static_cast<size_t>(brows) * sizeof(int32_t)) != cudaSuccess || cudaMalloc(&d_ctl, sizeof(WenCtl)) != cudaSuccess ||
        cudaMalloc(&d_out, sizeof(AcceptOut)) != cudaSuccess || cudaMalloc(&ple_ws, sizeof(PleWindowScratch)) != cudaSuccess ||
        cudaMalloc(&d_ple_stats, sizeof(WenPleStats)) != cudaSuccess) {
        err = "window engine: control buffers allocation failed";
        return false;
    }
    if (!hc_sync_create(&hc_sync, brows)) { err = "window engine: HC exchange state allocation failed"; return false; }
    if (!window_scratch_create(wscratch, brows)) { err = "window engine: window scratch allocation failed"; return false; }
    wscratch_ok = true;
    pc.row_p = d_ctl->rowp;
    static_assert(offsetof(WenCtl, cum_marg_misses) == offsetof(WenCtl, dead_from) + sizeof(int32_t), "PlanArgs reaches cum_marg_misses as dead_from + 1");
    static_assert(offsetof(WenCtl, cum_file_misses) == offsetof(WenCtl, dead_from) + (1 + kPoolMaxT) * sizeof(int32_t),
                  "PlanArgs reaches cum_file_misses as dead_from + 1 + kPoolMaxT");
    if (dead_on) {
        pc.dead_from = &d_ctl->dead_from;
        pc.dead_from_lambda = in.dead_from_lambda;
        pc.c_miss_us = &d_ctl->c_miss_us;
        pc.t_tok_ms = in.t_tok_ms > 0.0f ? in.t_tok_ms : 4.0f;
        pc.c_file_us = &d_ctl->c_file_us;
    }
    WenCtl c0{};
    c0.prev[0] = c0.prev[1] = -1;
    pf_ptr_[0] = wm->ple.key_proj.blob_for(wm->ple.key_proj.codec());
    pf_bytes_[0] = wm->ple.key_proj.stored_bytes();
    pf_ptr_[1] = wm->ple.value_proj.blob_for(wm->ple.value_proj.codec());
    pf_bytes_[1] = wm->ple.value_proj.stored_bytes();
    for (int i = 0; i < 2; ++i) { c0.pf_ptr[i] = pf_ptr_[i]; c0.pf_bytes[i] = pf_bytes_[i]; }
    c0.one = 1;
    c0.dead_from = kWinMaxT;
    c0.c_miss_us = 50.0f;
    c0.c_file_us = static_cast<float>(kFallbackFileQd1Ms * 1000.0);
    for (float& p : c0.rowp) p = 1.0f;
    cudaMemcpy(d_ctl, &c0, sizeof(c0), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, sizeof(AcceptOut));
    cudaMemset(ple_ws, 0, sizeof(PleWindowScratch));
    cudaMemset(d_ple_stats, 0, sizeof(WenPleStats));
    if (!gdn_ws_alloc(gdn_ws, err, brows)) return false;
    gdn_ws_ok = true;
    if (!qsa_window_scratch_create(qsa_ws, in.max_seq, in.rope_cos, in.rope_sin, in.idx_tail, brows)) {
        err = "window engine: QSA scratch allocation failed";
        return false;
    }
    qsa_ws.rope_map = in.rope_map;
    qsa_ws_ok = true;
    if (!alloc_expert_groups(groups, err, brows)) return false;   // the plan of the widest batch window
    groups.codec = static_cast<uint8_t>(wm->expert_codec);   // the file's routed-expert codec (the window kernels dispatch on it)
    if (!wm_expert_kernels_ready(wm->expert_codec)) {
        err = std::string("window engine: the routed-expert codec ") + expert_codec_name(wm->expert_codec) +
              " of this model file has no window kernels in this build yet (not available yet)";
        return false;
    }
    if (in.peer) {
        if (cudaMalloc(&d_peer_ctl, sizeof(peer::PeerCtl)) != cudaSuccess || cudaMemset(d_peer_ctl, 0, sizeof(peer::PeerCtl)) != cudaSuccess ||
            cudaStreamCreateWithFlags(&peer_s, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&ev_peer_join, cudaEventDisableTiming) != cudaSuccess) {
            err = "window engine: second-GPU tier buffers failed";
            return false;
        }
        peer_link = in.peer->main_link();
    }

    if (!host_mapped(h_staging, d_staging, static_cast<size_t>(brows) * kHidden, err) || !host_mapped(h_flag, d_flag, 1, err) ||
        !host_mapped(h_status, d_status, 1, err) || !host_mapped(h_rec, d_rec, 1, err) || !host_mapped(h_ring, d_ring, kRing, err) ||
        !host_mapped(h_cmiss, d_cmiss, 2, err) || !host_mapped(h_hdraft, d_hdraft, static_cast<size_t>(kRing) * 8, err) ||
        !host_mapped(h_hconf, d_hconf, static_cast<size_t>(kRing) * 8, err))
        return false;
    reinterpret_cast<volatile float*>(h_cmiss)[0] = 50.0f;
    reinterpret_cast<volatile float*>(h_cmiss)[1] = static_cast<float>(kFallbackFileQd1Ms * 1000.0);
    wscratch.hc_sync = hc_sync;       // the final HC of win_final_lm reports into the same state / status word
    wscratch.hc_status = d_status;

    // zero-copy embedding table (4 KiB per token)
    void* emb = const_cast<uint16_t*>(in.model->embed_tokens_host.data());
    const size_t emb_bytes = in.model->embed_tokens_host.size() * sizeof(uint16_t);
    ce = cudaHostRegister(emb, emb_bytes, cudaHostRegisterMapped);
    if (ce == cudaSuccess) embed_registered = true;
    else if (ce == cudaErrorHostMemoryAlreadyRegistered) { cudaGetLastError(); ce = cudaSuccess; }
    void* dp = nullptr;
    if (ce == cudaSuccess) ce = cudaHostGetDevicePointer(&dp, emb, 0);
    if (ce != cudaSuccess) { err = std::string("window engine: cannot map embed_tokens: ") + cudaGetErrorString(ce); return false; }
    d_embed = static_cast<const uint16_t*>(dp);

    if (cudaEventCreate(&ev_t0) != cudaSuccess || cudaEventCreate(&ev_t1) != cudaSuccess) {
        err = "window engine: event creation failed";
        return false;
    }
    lean_graphs = resident_graphs_wanted();
    for (int T = 1; T <= kWinMaxT; ++T) {
        for (int md = 0; md < 3; ++md)
            if (!capture_window(T, static_cast<QsaIndexMode>(md), err)) return false;
        if (T >= 2 && !capture_commit(T, err)) return false;
    }
    for (int T = 1; T <= kWinMaxT; ++T) {
        for (int md = 0; md < 3; ++md) cudaGraphUpload(win[md][T], s);
        if (com[T]) cudaGraphUpload(com[T], s);
    }
    // device-wide: the buffers above were zeroed on the default stream, which is not ordered with the engine's streams
    ce = cudaDeviceSynchronize();
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("window engine: graph upload: ") + cudaGetErrorString(ce); return false; }

    // Scrub: after the cache has its device tables and every graph is captured (the scrub threads use relaxed capture mode, but
    // there is no reason to overlap them with the capture phase). It begins with start_scrub().
    ScrubOptions sopt = in.scrub;
    if (sopt.enabled) {
        std::string se;
        if (!scrub.init(*in.model, in.cache, sopt, se)) { err = "window engine: integrity scrub: " + se; return false; }
        if (const size_t cap = in.ple->cache_capacity(); cap > 0) {
            PleCacheView pv;
            pv.capacity = cap;
            PleReader* ple = in.ple;
            pv.check_slot = [ple](size_t slot, uint32_t* row, uint32_t* crc, uint8_t* dmg) { return ple->cache_check(slot, row, crc, dmg); };
            scrub.set_ple_cache(pv);
        }
        scrub_on = true;
    }

    feeder = std::thread([this] { feeder_main(); });
    return true;
}

void WindowEngine::Impl::release() {
    if (s) cudaStreamSynchronize(s);
    if (s && d_ple_stats) {
        collect_ple_stats();
    }
    lp.release();
    release_batch();
    if (scrub_on) {   // before the cache / model are released; stop() writes the summary line to the event log by itself
        scrub.stop();
        scrub_on = false;
    }
    if (feeder.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true);
        }
        cv.notify_all();
        feeder.join();
    }
    for (auto& gm : win) for (auto& g : gm) if (g) cudaGraphExecDestroy(g);
    for (auto& g : com) if (g) cudaGraphExecDestroy(g);
    if (embed_registered) cudaHostUnregister(const_cast<uint16_t*>(in.model->embed_tokens_host.data()));
    for (void* h : {static_cast<void*>(h_staging), static_cast<void*>(h_flag), static_cast<void*>(h_status),
                    static_cast<void*>(h_rec), static_cast<void*>(h_ring), static_cast<void*>(h_logits), static_cast<void*>(h_cmiss),
                    static_cast<void*>(h_hdraft), static_cast<void*>(h_hconf)})
        if (h) cudaFreeHost(h);
    free_expert_groups(groups);
    if (d_peer_ctl) cudaFree(d_peer_ctl);
    if (peer_s) cudaStreamDestroy(peer_s);
    if (ev_peer_join) cudaEventDestroy(ev_peer_join);
    if (qsa_ws_ok) qsa_window_scratch_destroy(qsa_ws);
    if (wscratch_ok) { window_scratch_destroy(wscratch); wscratch_ok = false; }
    if (hc_sync) { hc_sync_destroy(hc_sync); hc_sync = nullptr; }
    if (gdn_ws_ok) gdn_ws_free(gdn_ws);
    for (void* d : {static_cast<void*>(arena), static_cast<void*>(argmax), static_cast<void*>(d_ctl), static_cast<void*>(d_out),
                    static_cast<void*>(ple_ws), static_cast<void*>(d_ple_stats), static_cast<void*>(d_accept)})
        if (d) cudaFree(d);
    for (cudaEvent_t e : {ev_fork[0], ev_fork[1], ev_fork[2], ev_join[0], ev_join[1], ev_join[2], ev_moe_fork, ev_moe_join, ev_pick,
                          ev_wb_fork, ev_wb[0], ev_wb[1]})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_log) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : {ev_t0, ev_t1}) if (e) cudaEventDestroy(e);
    for (cudaStream_t q : {side[0], side[1], side[2], dma, wb}) if (q) cudaStreamDestroy(q);
    if (own_stream && s) cudaStreamDestroy(s);
    cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------------------------------------------------
WindowEngine::WindowEngine() = default;
WindowEngine::~WindowEngine() { release(); }

bool WindowEngine::init(const WindowEngineInit& i, std::string& err) {
    release();
    impl_ = new Impl;
    impl_->healthy = [this](std::string& e) { return check(e); };
    if (!impl_->init(i, err) || !set_request(WindowRequest{}, err)) {
        release();
        return false;
    }
    return true;
}

void WindowEngine::release() {
    if (!impl_) return;
    impl_->release();
    delete impl_;
    impl_ = nullptr;
}

cudaStream_t WindowEngine::stream() const { return impl_ ? impl_->s : nullptr; }

void WindowEngine::final_lm_row(const float* R_row, int32_t* d_argmax, cudaStream_t s) {
    if (!impl_) return;
    const WindowScratchScope scratch_scope(&impl_->wscratch);
    win_final_lm(R_row, impl_->wm->final_hc, impl_->wm->lm_head, impl_->in.d_logits, d_argmax, 1, s);
}

bool WindowEngine::recapture_windows(std::string& err) {
    if (!impl_) { err = "window engine: not initialised"; return false; }
    drain();
    Impl& m = *impl_;
    cudaStreamSynchronize(m.s);
    for (auto& per_mode : m.win)
        for (auto& g : per_mode) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (int T = 1; T <= kWinMaxT; ++T)
        for (int md = 0; md < 3; ++md)
            if (!m.capture_window(T, static_cast<QsaIndexMode>(md), err)) return false;
    for (int T = 2; T <= kWinMaxT; ++T) {   // the commit graphs carry the pool statistics node only while the window graphs are lean
        if (m.com[T]) { cudaGraphExecDestroy(m.com[T]); m.com[T] = nullptr; }
        if (!m.capture_commit(T, err)) return false;
    }
    for (int T = 1; T <= kWinMaxT; ++T) {
        for (int md = 0; md < 3; ++md) cudaGraphUpload(m.win[md][T], m.s);
        if (m.com[T]) cudaGraphUpload(m.com[T], m.s);
    }
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("window engine: recapture: ") + cudaGetErrorString(ce); return false; }
    for (int T = 0; T <= kWinMaxT; ++T) { m.st.gpu_ms_window[T] = 0.0; m.gpu_samples[T] = 0; }
    m.gpu_sample_T = 0;
    ++m.st.recaptures;
    return true;
}

bool WindowEngine::set_request(const WindowRequest& r, std::string& err) {
    if (!impl_) { err = "window engine: not initialised"; return false; }
    Impl& m = *impl_;
    drain();
    m.reset_failure_state();   // a prior HC timeout / PLE failure must never deadlock or fail the next request (drained: the stream is idle)
    if (r.n_stop < 0 || r.n_stop > kAccMaxStop) { err = "window engine: too many stop tokens"; return false; }
    m.sp = r.sampling;
    const size_t need = accept_state_bytes(m.sp);
    if (need > m.accept_bytes) {
        if (m.d_accept) cudaFree(m.d_accept);
        m.d_accept = nullptr;
        m.accept_bytes = 0;
        if (cudaMalloc(&m.d_accept, need) != cudaSuccess) { err = "window engine: accept state allocation failed"; return false; }
        m.accept_bytes = need;
    }
    accept_state_init(m.d_accept, m.sp, m.s);
    if (r.rng_draws > 0) {
        AcceptStateHdr h{};
        f16_mt_seed(h.mt, &h.mti, m.sp.seed);
        for (uint64_t i = 0; i < r.rng_draws; ++i) f16_mt_next(h.mt, &h.mti);
        static_assert(offsetof(AcceptStateHdr, mti) == offsetof(AcceptStateHdr, mt) + sizeof(h.mt));
        cudaMemcpyAsync(m.d_accept, h.mt, sizeof(h.mt) + sizeof(h.mti), cudaMemcpyHostToDevice, m.s);
        cudaStreamSynchronize(m.s);
    }
    if (m.sp.has_penalties() && r.n_history > 0) accept_state_set_history(m.d_accept, r.history, r.n_history, r.prompt_len, m.s, &m.sp);
    accept_state_set_limits(m.d_accept, r.stop_ids, r.n_stop, r.max_new, kRing, m.s);
    cudaStreamSynchronize(m.s);
    std::memset(m.h_ring, 0, kRing * sizeof(AcceptOut));
    m.enq = m.polled = 0;
    m.slot_of_polled = -1;
    m.req_prev1 = r.n_history >= 2 ? r.history[r.n_history - 2] : -1;
    m.req_prev0 = r.n_history >= 3 ? r.history[r.n_history - 3] : -1;
    m.want_logits = r.want_logits;
    m.guard = r.guard;
    if (!m.lp.ensure(r.logprob_top, wen_detail::kRing, err)) return false;
    if (r.guard && !m.ga.init(err)) return false;
    if (m.want_logits && !m.h_logits) {
        const size_t bytes = static_cast<size_t>(kLogSlots) * kWinMaxT * kVocabSize * sizeof(float);
        if (cudaHostAlloc(reinterpret_cast<void**>(&m.h_logits), bytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "window engine: cannot allocate the pinned logits ring";
            return false;
        }
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("window engine: set_request: ") + cudaGetErrorString(ce); return false; }
    return true;
}

void WindowEngine::end_request() {
    if (!impl_) return;
    impl_->guard = nullptr;
    impl_->lp.top = -1;
}

bool WindowEngine::start_request(const WindowRequest& r, int32_t& first_token, std::string& err) {
    if (!set_request(r, err)) return false;
    Impl& m = *impl_;
    // history = the prompt: the two tokens before the anchor are its last two
    m.req_prev1 = r.n_history >= 1 ? r.history[r.n_history - 1] : -1;
    m.req_prev0 = r.n_history >= 2 ? r.history[r.n_history - 2] : -1;
    {
        AcceptArgs aa;
        aa.logits = m.in.d_logits;
        aa.sp = &m.sp;
        aa.state = m.d_accept;
        aa.d_out = m.d_out;
        aa.mapped_out = m.d_ring;
        aa.s = m.s;
        aa.seq = 1;
        if (!m.accept_stage(m.guard_for(m.guard, 1), &m.lp, aa, err)) return false;
    }
    const cudaError_t ce = cudaStreamSynchronize(m.s);
    if (ce != cudaSuccess) { err = std::string("window engine: first token: ") + cudaGetErrorString(ce); return false; }
    m.enq = 1;                              // that record is accept cycle 1
    m.cycle_T[0] = 0;                       // it holds no window rows
    AcceptOut out{};
    if (!poll(out)) { err = "window engine: first token record did not arrive"; return false; }
    first_token = out.tokens[0];
    m.slot_of_polled = -1;
    return true;
}

bool WindowEngine::begin(int32_t first_token, int pos, std::string& err) {
    if (!impl_) { err = "window engine: not initialised"; return false; }
    return begin(first_token, pos, impl_->req_prev0, impl_->req_prev1, err);
}

bool WindowEngine::begin(int32_t first_token, int pos, int32_t prev0, int32_t prev1, std::string& err) {
    if (!impl_) { err = "window engine: not initialised"; return false; }
    Impl& m = *impl_;
    if (first_token < 0 || first_token >= kVocabSize) { err = "Token ID out of range: " + std::to_string(first_token); return false; }
    if (pos < 0 || pos >= m.in.max_seq) { err = "Position exceeds max_seq_len (" + std::to_string(m.in.max_seq) + ")"; return false; }
    drain();
    m.reset_failure_state();
    if (m.in.memory_pending && m.in.memory_pending()) {   // between requests: the cheapest place for a resize
        cudaDeviceSynchronize();
        m.in.memory_resize(m.s);
    }
    if (!m.in.cache->enter_device_mode()) { err = "window engine: cannot enter the device-resident expert cache"; return false; }
    const int32_t st_[3] = {pos, prev0, prev1};   // kv_len, prev[2]
    static_assert(offsetof(WenCtl, prev) == offsetof(WenCtl, kv_len) + sizeof(int32_t));
    cudaMemcpyAsync(&m.d_ctl->kv_len, st_, sizeof(st_), cudaMemcpyHostToDevice, m.s);
    cudaMemcpyAsync(&m.d_out->next_anchor, &first_token, sizeof(int32_t), cudaMemcpyHostToDevice, m.s);
    const cudaError_t ce = cudaStreamSynchronize(m.s);   // the sources are locals
    if (ce != cudaSuccess) { err = std::string("window engine: begin: ") + cudaGetErrorString(ce); return false; }
    m.pos_bound = pos;
    if (!m.grow_kv(m.pos_bound, err)) return false;
    m.begun = true;
    return true;
}

bool WindowEngine::enqueue_cycle(int T, Drafter* drafter, std::string& err, const int32_t* host_draft, const float* host_conf) {
    if (!impl_ || !impl_->begun) { err = "window engine: begin() first"; return false; }
    Impl& m = *impl_;
    if (T < 1 || T > kWinMaxT || (T > 1 && !drafter)) { err = "window engine: bad window size " + std::to_string(T); return false; }
    if (host_draft && (T < 2 || !host_conf)) { err = "window engine: host drafts need a window of 2+ rows and their chances"; return false; }
    const uint64_t cap = m.want_logits ? kLogSlots : kWinMaxQueued;
    if (m.enq - m.polled >= cap) { err = "window engine: too many cycles in flight"; return false; }
    // A damaged blob the scrub confirmed is rewritten from the model file at this quiescent point (every stream drained). The check
    // is one relaxed atomic load; a repair is rare and costs a pipeline bubble of a few ms.
    if (m.scrub_on && m.scrub.repair_pending()) {
        cudaDeviceSynchronize();
        m.scrub.apply_repairs();
    }
    if (m.in.memory_pending && m.in.memory_pending()) {   // dynamic VRAM: a resize waits for a point where nothing reads the pool
        cudaDeviceSynchronize();
        m.in.memory_resize(m.s);
    }
    if (m.in.cache->file_tier()) m.in.cache->file_wake();   // the reader thread spins while cycles run
    if (m.in.peer_scrub && m.in.peer_scrub->repair_pending()) {
        cudaDeviceSynchronize();
        m.in.peer->wait_idle(err);
        m.in.peer_scrub->apply_repairs();
    }
    // no-op in steady state; after a host-side use of the expert cache (prefill) it re-uploads the tables
    if (!m.in.cache->enter_device_mode()) { err = "window engine: cannot enter the device-resident expert cache"; return false; }
    if (m.in.peer_adapt && m.in.peer_adapt->due(m.cycle_no)) {
        cudaDeviceSynchronize();
        std::string aerr;
        if (m.in.peer_adapt->round(m.cycle_no, aerr) < 0) { err = "window engine: peer placement: " + aerr; return false; }
    }

    if (!m.grow_kv(m.pos_bound + T, err)) return false;
    if (m.lean_graphs && !m.in.cache->all_lm_resident()) {
        // A layer expert left VRAM (a tail take outgrew the surplus): the plan can miss from now on, so the graphs with the fill /
        // write-back / victim-pick nodes are captured again and stay. Nothing of this window is launched yet.
        m.lean_graphs = false;
        if (!recapture_windows(err)) return false;
    }
    if (drafter && T > 1) drafter->launch_draft(T - 1, m.s);
    const int32_t* draft = drafter ? drafter->d_draft_tokens() : nullptr;
    const float* draft_conf = drafter ? drafter->d_draft_conf() : nullptr;
    if (host_draft) {   // the gather reads them from mapped memory; the slot is not written again before this cycle has run (kRing > kWinMaxQueued)
        const size_t at = static_cast<size_t>((m.cycle_no + 1) & static_cast<uint64_t>(kRing - 1)) * 8;
        for (int j = 0; j + 1 < T; ++j) {
            m.h_hdraft[at + static_cast<size_t>(j)] = host_draft[j];
            m.h_hconf[at + static_cast<size_t>(j)] = host_conf[j];
        }
        std::atomic_thread_fence(std::memory_order_release);
        draft = m.d_hdraft + at;
        draft_conf = m.d_hconf + at;
    }
    launch_wen_gather(m.d_embed, &m.d_out->next_anchor, draft, draft_conf, T, m.R, m.d_ctl, m.d_rec, m.d_status, m.s,
                      m.dead_on && T > 1 ? m.d_cmiss : nullptr, m.dead_on && T > 1 ? m.d_cmiss + 1 : nullptr);
    if (host_draft && drafter) drafter->set_window_drafts(&m.d_ctl->tok[1], T - 1, m.s);   // the gather wrote them; the commit comes later on this stream
    // The feeder is released BEFORE the window graph is launched: a launch may block until the GPU consumes earlier work
    // (WDDM command queue), and the GPU stops at the PLE wait until the feeder has served this window.
    ++m.cycle_no;
    m.fam[m.cycle_no & (kRing - 1)].store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.feeder_target = m.cycle_no;
    }
    m.cv.notify_one();
    cudaStreamQuery(m.s);   // WDDM: submit the gather now

    m.collect_gpu_sample();
    const bool sample = m.gpu_sample_T == 0 && (m.st.cycles % kGpuSampleEvery) == kGpuSampleEvery / 2;
    if (sample) cudaEventRecord(m.ev_t0, m.s);
    const auto t0 = std::chrono::steady_clock::now();
    // the window graph whose index kernels cover the longest row this window can reach (pos_bound = host upper bound of the committed length)
    cudaError_t ce = cudaGraphLaunch(m.win[qsa_index_mode_for_reach(m.pos_bound + T)][T], m.s);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (ce != cudaSuccess) { err = std::string("window engine: graph launch: ") + cudaGetErrorString(ce); return false; }
    m.st.launches[T]++;
    m.st.launch_us[T] += (us - m.st.launch_us[T]) / static_cast<double>(m.st.launches[T]);
    if (sample) {
        cudaEventRecord(m.ev_t1, m.s);
        m.gpu_sample_T = T;
    }

    const int slot = static_cast<int>(m.enq % kLogSlots);
    if (m.want_logits) {
        cudaMemcpyAsync(m.h_logits + static_cast<size_t>(slot) * kWinMaxT * kVocabSize, m.in.d_logits,
                        static_cast<size_t>(T) * kVocabSize * sizeof(float), cudaMemcpyDeviceToHost, m.s);
        cudaEventRecord(m.ev_log[slot], m.s);
    }
    // stats[2] = expert misses planned so far (plan time, all layers): the record carries it, the controller prices window rows from its delta
    const unsigned long long* miss_ctr = m.in.cache->device_view().stats;
    TokenGuard* const guard = m.guard_for(m.guard, m.rows_in_flight() + T);
    if (!guard && m.lp.top < 0) {
        launch_accept_sample(m.in.d_logits, m.argmax, &m.d_ctl->tok[1], T, &m.sp, m.d_accept, m.d_out, m.d_ring, m.s,
                             miss_ctr ? miss_ctr + 2 : nullptr, m.dead_on && T > 1 ? &m.d_ctl->dead_from : nullptr);
    } else {   // a constrained request and / or one that reports log probabilities
        AcceptArgs aa;
        aa.logits = m.in.d_logits;
        aa.argmax = m.argmax;
        aa.draft = &m.d_ctl->tok[1];
        aa.T = T;
        aa.sp = &m.sp;
        aa.state = m.d_accept;
        aa.d_out = m.d_out;
        aa.mapped_out = m.d_ring;
        aa.s = m.s;
        aa.miss_ctr = miss_ctr ? miss_ctr + 2 : nullptr;
        aa.dead_from = m.dead_on && T > 1 ? &m.d_ctl->dead_from : nullptr;
        aa.seq = static_cast<uint32_t>(m.enq + 1);
        if (!m.accept_stage(guard, &m.lp, aa, err)) return false;
    }
    bool drafter_done = false;             // the drafter's commit was part of the fused graph
    if (drafter && m.fused_commit && drafter->launch_commit_fused(&m.d_out->n_keep, T, m.s)) {
        drafter_done = true;               // target commit + drafter commit were ONE graph launch (fork-free)
    } else if (T >= 2) {
        cudaGraphLaunch(m.com[T], m.s);
    } else {
        launch_wen_advance(m.d_ctl, &m.d_out->n_keep, m.s);
    }
    if (drafter && !drafter_done) drafter->launch_commit(&m.d_out->n_keep, T, m.s);

    m.cycle_T[m.enq & (kRing - 1)] = static_cast<uint8_t>(T);
    m.pos_bound += T;
    ++m.enq;
    cudaStreamQuery(m.s);   // WDDM: submit the queued work now
    ce = cudaGetLastError();
    if (ce != cudaSuccess && ce != cudaErrorNotReady) { err = std::string("window engine: ") + cudaGetErrorString(ce); return false; }
    m.st.cycles++;
    return true;
}

void WindowEngine::set_miss_cost_us(float us) {
    if (impl_ && impl_->h_cmiss) reinterpret_cast<volatile float*>(impl_->h_cmiss)[0] = us > 0.0f ? us : 0.0f;
}

void WindowEngine::set_file_cost_us(float us) {
    if (impl_ && impl_->h_cmiss) reinterpret_cast<volatile float*>(impl_->h_cmiss)[1] = us > 0.0f ? us : 0.0f;
}

bool WindowEngine::poll(AcceptOut& out) {
    if (!impl_) return false;
    Impl& m = *impl_;
    if (m.polled == m.enq) return false;
    const uint32_t seq = static_cast<uint32_t>(m.polled + 1);
    const AcceptOut* r = m.h_ring + ((seq - 1u) & (kRing - 1));
    if (vload(&r->seq) != seq) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    const int slot = static_cast<int>(m.polled % kLogSlots);
    if (m.want_logits && cudaEventQuery(m.ev_log[slot]) != cudaSuccess) return false;
    out = *r;
    m.slot_of_polled = m.want_logits ? slot : -1;
    const int T_of = m.cycle_T[m.polled & (kRing - 1)];
    if (T_of > 0) m.pos_bound -= T_of - out.n_keep;   // rows that were not kept
    if (m.dead_on && T_of > 1) {
        ++m.dead_drafted;
        if (out.pad0 != 0u) { ++m.dead_cut; m.dead_rows += static_cast<uint64_t>(T_of) - out.pad0; }
    }
    ++m.polled;
    m.st.tokens += static_cast<uint64_t>(out.n_keep);
    return true;
}

bool WindowEngine::peek(int i, AcceptOut& out) const {
    if (!impl_ || i < 0) return false;
    const Impl& m = *impl_;
    if (m.polled + static_cast<uint64_t>(i) >= m.enq) return false;
    const uint32_t seq = static_cast<uint32_t>(m.polled + static_cast<uint64_t>(i) + 1);
    const AcceptOut* r = m.h_ring + ((seq - 1u) & (kRing - 1));
    if (vload(&r->seq) != seq) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    out = *r;
    return true;
}

const float* WindowEngine::logprob_record(uint32_t seq) const {
    return impl_ && impl_->lp.top >= 0 ? impl_->lp.host_record(seq) : nullptr;
}

uint64_t WindowEngine::guard_refusals() const { return impl_ ? impl_->ga.refusals() : 0; }
double WindowEngine::guard_mask_seconds() const { return impl_ ? impl_->ga.mask_seconds() : 0.0; }

const float* WindowEngine::polled_logits() const {
    if (!impl_ || impl_->slot_of_polled < 0) return nullptr;
    return impl_->h_logits + static_cast<size_t>(impl_->slot_of_polled) * kWinMaxT * kVocabSize;
}

void WindowEngine::run_pending_memory_work() {
    if (!impl_ || !impl_->in.memory_pending || !impl_->in.memory_pending()) return;
    drain();
    cudaDeviceSynchronize();
    impl_->in.memory_resize(impl_->s);
}

void WindowEngine::idle_work() {
    if (!impl_) return;
    Impl& m = *impl_;
    if (m.scrub_on && m.scrub.repair_pending()) {
        drain();
        cudaDeviceSynchronize();
        m.scrub.apply_repairs();
    }
    if (std::string err; m.in.peer_scrub && m.in.peer_scrub->repair_pending() && m.in.peer->wait_idle(err)) m.in.peer_scrub->apply_repairs();
    run_pending_memory_work();
}

bool WindowEngine::verify_weights(std::string& why) {
    if (!impl_) return true;
    Impl& m = *impl_;
    drain();
    cudaDeviceSynchronize();
    if (m.scrub_on) {
        m.in.cache->enter_device_mode();                      // else the tables say nothing about the experts
        if (!m.scrub.verify(why)) return false;
    }
    if (m.in.peer_scrub && !m.in.peer_scrub->verify()) {
        why = "a part of the model on the second card is not what it was";
        return false;
    }
    return true;
}

bool WindowEngine::check(std::string& err) {
    if (!impl_) { err = "window engine: not initialised"; return false; }
    Impl& m = *impl_;
    const cudaError_t qe = cudaStreamQuery(m.s);
    if (qe != cudaSuccess && qe != cudaErrorNotReady) { err = std::string("window engine: CUDA stream failed: ") + cudaGetErrorString(qe); return false; }
    if (m.feeder_failed.load()) {
        std::lock_guard<std::mutex> lk(m.mu);
        err = "window engine: " + m.feeder_err;
        return false;
    }
    if (m.in.external_error) {
        const std::string ext = m.in.external_error();
        if (!ext.empty()) { err = ext; return false; }
    }
    if (m.in.peer) {
        if (m.in.peer->lost()) { err = "the second card stopped answering: " + m.in.peer->lost_reason(); return false; }
        uint32_t timeouts = 0;
        cudaMemcpy(&timeouts, &m.d_peer_ctl->timeouts, sizeof(timeouts), cudaMemcpyDeviceToHost);
        if (timeouts != 0) {
            peer::PeerCtl c{};
            cudaMemcpy(&c, m.d_peer_ctl, sizeof(c), cudaMemcpyDeviceToHost);
            err = "a wait for the second card timed out; ring " + std::to_string(c.ring) + ", timeouts " +
                  std::to_string(c.timeouts) + ", first: kind " + std::to_string(c.fail[0]) + " layer " + std::to_string(c.fail[1]) + " ring " + std::to_string(c.fail[2]) + " seen " + std::to_string(c.fail[3]) + "; " + m.in.peer->describe();
            return false;
        }
    }
    const int32_t status = vload(m.h_status);
    if (status == 1) { err = "the drive with the PLE table did not answer for a second. It is too slow or busy with another program; the table can lie on another drive (--ple)."; return false; }
    if (status == 2) { err = "window engine: token out of range"; return false; }
    if (status == kHcStatusWait) { err = "a kernel waited too long for the one before it (hyper-connections); the reply of this request is lost"; return false; }
    if (status != 0) { err = "window engine: device status " + std::to_string(status); return false; }
    return true;
}

void WindowEngine::record_commit(int T, cudaStream_t s) {
    if (impl_ && T >= 1 && T <= kWinMaxT) impl_->record_commit_linear(T, s);
}

void WindowEngine::drain() {
    if (impl_ && impl_->s) {
        cudaStreamSynchronize(impl_->s);
        impl_->collect_gpu_sample();
        impl_->collect_ple_stats();
    }
}

WindowDeviceRefs WindowEngine::refs() const {
    WindowDeviceRefs r;
    if (!impl_) return r;
    const Impl& m = *impl_;
    r.next_anchor = &m.d_out->next_anchor;
    r.n_keep = &m.d_out->n_keep;
    r.kv_len = &m.d_ctl->kv_len;
    r.pos0 = &m.d_ctl->pos0;
    r.R = m.R;
    r.aux = m.in.d_aux;
    r.logits = m.in.d_logits;
    r.argmax = m.argmax;
    r.embed_mapped = m.d_embed;
    return r;
}

void WindowEngine::start_scrub() { if (scrub_on()) impl_->scrub.start(); }
bool WindowEngine::scrub_on() const { return impl_ && impl_->scrub_on; }
ScrubStats WindowEngine::scrub_stats() const { return scrub_on() ? impl_->scrub.stats() : ScrubStats{}; }

const WindowEngineStats& WindowEngine::stats() const {
    static const WindowEngineStats none;
    return impl_ ? impl_->st : none;
}

}  // namespace bfuzed
