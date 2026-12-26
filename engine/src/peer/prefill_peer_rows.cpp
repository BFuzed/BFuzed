// Prefill rows share of the second card (see peer/peer_rows.hpp): for the experts the second card owns, it multiplies the chunk's token rows with its own
// copy of the expert and returns FP32 rows into the main card's `parts` at the positions the main card would have written them. The main card
// then combines in the unchanged order. The expert kernels are the main card's own, so the rows are bit-identical to a single-card run.
#include "engine.hpp"
#include "peer/peer_rows.hpp"
#include "per_device.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>

namespace bfuzed {
namespace {
constexpr size_t kGuElems = 1024ull * 2048ull;
constexpr size_t kDnElems = 2048ull * 512ull;

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------------
// open / close / self-test
// ---------------------------------------------------------------------------------------------------------------------------------------------
bool BFuzedEngine::peer_rows_selftest(std::string& report) {
    auto& r = peer_rows_;
    // up to three experts the card owns
    std::vector<int> gids;
    for (int gid : cache_.peer_gids()) {
        if (peer_adapt_.placement().slot_of(gid) >= 0) gids.push_back(gid);
        if (gids.size() == 3) break;
    }
    const int ne = static_cast<int>(gids.size());
    if (ne == 0) { report = "no expert on the second card"; return true; }
    const int N = std::max(1, std::min(130, r.chunk / std::max(1, ne)));
    const int rows = N * ne;
    // deterministic BF16 input rows (values in [-1, 1))
    std::vector<uint16_t> hx(static_cast<size_t>(N) * kHidden);
    uint32_t s = 0x2545F491u;
    for (auto& v : hx) {
        s = s * 1664525u + 1013904223u;
        const float f = static_cast<float>(static_cast<int>(s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        v = static_cast<uint16_t>(bits >> 16);
    }
    std::vector<int32_t> hrt(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i) hrt[static_cast<size_t>(i)] = i % N;
    int counts[kPfgMaxExp];
    for (int e = 0; e < ne; ++e) counts[e] = N;
    // the blobs, read back from the second card's arena
    std::vector<std::vector<uint8_t>> blobs(static_cast<size_t>(ne));
    PfmDecodeJob jm{}, jp{};
    jm.codec = jp.codec = static_cast<uint8_t>(model_.expert_codec());
    jm.n = jp.n = ne;
    uint8_t* d_blob = nullptr;
    uint16_t *m_gu = nullptr, *m_dn = nullptr, *m_x = nullptr, *m_mid = nullptr;
    int32_t* m_rt = nullptr;
    float* m_out = nullptr;
    bool ok = true;
    auto cleanup = [&]() {
        cudaFree(d_blob); cudaFree(m_gu); cudaFree(m_dn); cudaFree(m_x); cudaFree(m_mid); cudaFree(m_rt); cudaFree(m_out);
        cudaGetLastError();
    };
    {
        const size_t stride = model_.max_expert_slot_bytes;
        ok = cudaMalloc(&d_blob, stride * static_cast<size_t>(ne)) == cudaSuccess && cudaMalloc(&m_gu, ne * kGuElems * 2) == cudaSuccess &&
             cudaMalloc(&m_dn, ne * kDnElems * 2) == cudaSuccess && cudaMalloc(&m_x, hx.size() * 2) == cudaSuccess &&
             cudaMalloc(&m_mid, static_cast<size_t>(rows) * 512 * 2) == cudaSuccess && cudaMalloc(&m_rt, hrt.size() * 4) == cudaSuccess &&
             cudaMalloc(&m_out, static_cast<size_t>(rows) * kHidden * 4) == cudaSuccess;
        if (!ok) { report = "no room for the self-test buffers on the main card"; cleanup(); return false; }
        for (int e = 0; e < ne; ++e) {
            const auto& ent = model_.expert_table[static_cast<size_t>(gids[static_cast<size_t>(e)])];
            const int ps = peer_adapt_.placement().slot_of(gids[static_cast<size_t>(e)]);
            const size_t bytes = static_cast<size_t>(ent.dn_offset) + ent.dn_bytes;
            blobs[static_cast<size_t>(e)].resize(bytes);
            if (cudaMemcpy(blobs[static_cast<size_t>(e)].data(), peer_.arena() + static_cast<size_t>(ps) * peer_.stride(), bytes, cudaMemcpyDefault) != cudaSuccess) {
                report = "cannot read an expert back from the second card"; cleanup(); return false;
            }
            cudaMemcpy(d_blob + static_cast<size_t>(e) * stride, blobs[static_cast<size_t>(e)].data(), bytes, cudaMemcpyHostToDevice);
            jm.gu[e] = d_blob + static_cast<size_t>(e) * stride + ent.gu_offset;
            jm.dn[e] = d_blob + static_cast<size_t>(e) * stride + ent.dn_offset;
            jp.gu[e] = peer_.arena() + static_cast<size_t>(ps) * peer_.stride() + ent.gu_offset;
            jp.dn[e] = peer_.arena() + static_cast<size_t>(ps) * peer_.stride() + ent.dn_offset;
        }
        cudaMemcpy(m_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(m_rt, hrt.data(), hrt.size() * 4, cudaMemcpyHostToDevice);
        const uint16_t* wgu[kPfgMaxExp];
        const uint16_t* wdn[kPfgMaxExp];
        for (int e = 0; e < ne; ++e) { wgu[e] = m_gu + e * kGuElems; wdn[e] = m_dn + e * kDnElems; }
        PfgGroup gg, gd;
        pfg_build_group(gg, ne, counts, wgu, 64);
        pfg_build_group(gd, ne, counts, wdn, 64);
        launch_pfm_decode(jm, m_gu, m_dn, nullptr);
        launch_pfg_gate_up(gg, m_x, m_rt, m_mid, nullptr);
        launch_pfg_down(gd, m_mid, m_out, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { report = "main card self-test kernels failed"; cleanup(); return false; }
    }
    std::vector<float> a(static_cast<size_t>(rows) * kHidden), b(static_cast<size_t>(rows) * kHidden);
    cudaMemcpy(a.data(), m_out, a.size() * 4, cudaMemcpyDeviceToHost);
    cleanup();
    {
        peer::OnDevice on(r.device);
        cudaMemcpy(r.d_mixed, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(r.d_row_tok, hrt.data(), hrt.size() * 4, cudaMemcpyHostToDevice);
        const uint16_t* wgu[kPfgMaxExp];
        const uint16_t* wdn[kPfgMaxExp];
        for (int e = 0; e < ne; ++e) { wgu[e] = r.d_gu[0] + e * kGuElems; wdn[e] = r.d_dn[0] + e * kDnElems; }
        PfgGroup gg, gd;
        pfg_build_group(gg, ne, counts, wgu, 64);
        pfg_build_group(gd, ne, counts, wdn, 64);
        launch_pfm_decode(jp, r.d_gu[0], r.d_dn[0], r.s_c);
        launch_pfg_gate_up(gg, r.d_mixed, r.d_row_tok, r.d_mid, r.s_c);
        launch_pfg_down(gd, r.d_mid, r.d_parts[0], r.s_c);
        if (cudaStreamSynchronize(r.s_c) != cudaSuccess) { report = "second card self-test kernels failed"; cudaGetLastError(); return false; }
        cudaMemcpy(b.data(), r.d_parts[0], b.size() * 4, cudaMemcpyDeviceToHost);
    }
    if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], 4) != 0;
        report = std::to_string(bad) + " of " + std::to_string(a.size()) + " words differ between the cards";
        return false;
    }
    report = std::to_string(ne) + " experts x " + std::to_string(N) + " rows identical";
    return true;
}

void BFuzedEngine::peer_rows_open() {
    peer_rows_ok_ = false;
    if (!peer_on_) return;
    std::string err;
    if (!peer_rows_.open(peer_.device(), kMainDevice, pf_chunk_, model_.max_expert_slot_bytes, err)) {
        console::detail("  [peer] prefill rows: off (%s); the second card's experts are staged through host memory\n", console::reason(err));
        return;
    }
    std::string rep;
    if (!peer_rows_selftest(rep)) {
        console::detail("  [peer] prefill rows: off (the cards' prefill kernels differ: %s); the second card's experts are staged\n", console::reason(rep));
        peer_rows_.close();
        return;
    }
    peer_rows_ok_ = true;
    const auto& r = peer_rows_;
    console::detail("  [peer] prefill rows: on (chunks up to %d tokens; second card %.0f MiB, pinned %.0f MiB; self-test %s; links GB/s: main out/in %.1f/%.1f, second card out/in %.1f/%.1f)\n",
                 r.chunk, r.device_bytes / 1048576.0, r.host_bytes / 1048576.0, console::ours(rep), r.main_d2h_gbps, r.main_h2d_gbps, r.peer_d2h_gbps, r.peer_h2d_gbps);
}

void BFuzedEngine::peer_rows_close() {
    peer_rows_ok_ = false;
    peer_rows_.close();
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// the per-chunk choice
// ---------------------------------------------------------------------------------------------------------------------------------------------
// Rows or staging, per expert the second card owns, decided once per chunk: the rows path moves n_rows * 8 KB over the second card's link, staging moves the
// blob (4.5 MB) over the same link, so the expert goes the cheaper way (n_rows predicted from the routing of the last chunks). The input rows (4 KB per
// token and layer, sent once) are paid when at least one expert of the layer goes as rows.
bool BFuzedEngine::peer_rows_choose(int T, int owned) {
    if (!peer_rows_ok_ || !pfv2_) return false;
    const auto& r = peer_rows_;
    const size_t total = static_cast<size_t>(kNumLayers) * kNumExperts;
    if (T >= 1024 && owned > 0 && !pfv2_->in_warmup) {   // (a smaller chunk reads only the experts its rows ask for: their rows cost less than they do)
        double bytes = 0;   // that the main card reads if the second card computes nothing
        for (size_t gid = 0; gid < total; ++gid)
            if (!cache_.peek_slot_base(static_cast<int>(gid))) bytes += static_cast<double>(model_.expert_table[gid].total_bytes);
        const peer::PromptWay first = peer::first_prompt_way(T, bytes / kNumLayers, pf_calib_.h2d_bw_gbs, pf_work_tps(), kNumLayers);
        peer_way_ = prompt_ways_.next(T, first);
        if (peer_way_ == peer::PromptWay::Read) {
            peer_rows_mask_.assign(total, 0);
            peer_rows_stat_experts_ = 0;
            return false;
        }
    }
    if (peer_rows_mask_.size() != total) peer_rows_mask_.assign(total, 0);
    if (peer_freq_.size() != total) peer_freq_.assign(total, -1.0f);   // (no profile prior: the calibration run's routing did not match real prompts)
    std::fill(peer_rows_mask_.begin(), peer_rows_mask_.end(), 0);
    peer_rows_stat_experts_ = 0;
    peer_rows_stat_rows_ = 0;
    constexpr double gamma = 0.6;   // rows only when they move clearly fewer bytes than the blob (rows are not prefetched ahead of the layer, blobs are)
    const double blob = static_cast<double>(model_.max_expert_slot_bytes);
    int n_rows = 0;
    double rows_mb = 0, stage_mb = 0;   // per layer, predicted
    if (T <= r.chunk && owned > 0) {
        for (size_t gid = 0; gid < total; ++gid) {
            if (!peer_owns(static_cast<int>(gid))) continue;
            const double f = peer_freq_[gid];
            const double est = (f >= 0 ? f : 8.0 / kNumExperts) * T;                 // predicted rows of the expert in this chunk
            const double touched = 1.0 - std::exp(-est);                              // chance the chunk reaches it at all
            const bool rows = est * kHidden * 4 < gamma * blob;
            peer_rows_mask_[gid] = rows ? 1 : 0;
            n_rows += rows;
            rows_mb += (rows ? est * kHidden * 4 : 0) / 1e6;
            stage_mb += (rows ? 0 : touched * blob) / 1e6;
        }
        rows_mb /= kNumLayers;
        stage_mb /= kNumLayers;
    }
    // the input rows are a fixed cost per layer: the saving in bytes must clearly cover them
    const double in_mb = static_cast<double>(T) * kHidden * 2 / 1e6;
    double saved_mb = 0;
    for (size_t gid = 0; gid < total; ++gid) if (peer_rows_mask_[gid]) saved_mb += (blob - std::max(0.0, (peer_freq_[gid] >= 0 ? peer_freq_[gid] : 8.0 / kNumExperts) * T * kHidden * 4)) / 1e6;
    saved_mb /= kNumLayers;
    const bool on = n_rows > 0 && saved_mb > 2.0 * in_mb;
    if (!on) std::fill(peer_rows_mask_.begin(), peer_rows_mask_.end(), 0);
    auto& p = *pfv2_;
    if (p.chunk_idx < 0)
        console::detail("  [peer] prefill chunk of %d tokens: %s (second card owns %d experts: %d as rows, per layer rows %.0f MB + input %.0f MB, staged blobs %.0f MB)\n", T,
                     on ? "rows + staged blobs" : "staged blobs only", owned, on ? n_rows : 0, on ? rows_mb : 0.0, on ? in_mb : 0.0, on ? stage_mb : 0.0);
    return on;
}

void BFuzedEngine::peer_way_time(int layer, int T) {
    if (!peer_rows_ok_ || T < 1024 || !pfv2_ || pfv2_->in_warmup) return;
    constexpr int kFrom = 2, kTo = kNumLayers - 1;
    const auto now = std::chrono::steady_clock::now();
    if (layer == kFrom) peer_way_from_ = now;
    else if (layer == kTo) prompt_ways_.measured(T, peer_way_, std::chrono::duration<double, std::micro>(now - peer_way_from_).count() / (kTo - kFrom) / T);
}

// What the routing of this layer was: the prediction of the next chunks (moving average per expert).
void BFuzedEngine::peer_rows_learn(int layer, int T, const int32_t* off) {
    if (!peer_rows_ok_ || T < 512 || (pfv2_ && pfv2_->in_warmup)) return;   // (the start-up warm-up routes unrepresentative tokens)
    const size_t total = static_cast<size_t>(kNumLayers) * kNumExperts;
    if (peer_freq_.size() != total) peer_freq_.assign(total, -1.0f);
    for (int e = 0; e < kNumExperts; ++e) {
        float& f = peer_freq_[static_cast<size_t>(layer) * kNumExperts + e];
        const float now = static_cast<float>(off[e + 1] - off[e]) / static_cast<float>(T);
        f = f < 0 ? now : 0.5f * f + 0.5f * now;
    }
}

// The second card copies the group's experts into pinned host memory (its own stream, large pieces, ahead of time); the caller then reads them from there.
const uint8_t* BFuzedEngine::peer_blob_prestage(int gseq, const PfExpertSrc* srcs, int n) {
    auto& r = peer_rows_;
    const int hs = gseq % peer::kBlobSlots;
    {
        peer::OnDevice on(r.device);
        cudaStreamWaitEvent(r.s_blob, r.m_ev_hfree[hs], 0);   // this card has taken the slot's previous group
        for (int j = 0; j < n; ++j)
            if (srcs[j].peer && !srcs[j].vram_base)
                cudaMemcpyAsync(r.h_blob[hs] + static_cast<size_t>(j) * r.blob_stride, srcs[j].host, srcs[j].host_bytes, cudaMemcpyDeviceToHost, r.s_blob);
        cudaEventRecord(r.ev_hfull[hs], r.s_blob);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) console::detail("[peer] blob prestage group %d: %s\n", gseq, console::ours(cudaGetErrorString(e)));
    }
    cudaStreamWaitEvent(pfv2_->copy_stream, r.ev_hfull[hs], 0);   // the copy to this card starts when the group is in the ring slot
    return r.h_blob[hs];
}

void BFuzedEngine::peer_blob_release(int gseq) {
    auto& r = peer_rows_;
    const int hs = gseq % peer::kBlobSlots;
    cudaEventRecord(r.m_ev_hfree[hs], pfv2_->copy_stream);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// per layer
// ---------------------------------------------------------------------------------------------------------------------------------------------
// After the layer's routing is queued on the compute stream: send the mixed rows and the routing ids to the second card and route there too.
void BFuzedEngine::pfv2_peer_rows_send(int layer, int T) {
    auto& r = peer_rows_;
    auto& p = *pfv2_;
    PfWs& w = p.w;
    r.layer_parity ^= 1;
    uint8_t* mask = r.h_mask[r.layer_parity];
    for (int e = 0; e < kNumExperts; ++e) mask[e] = peer_rows_mask_[static_cast<size_t>(layer) * kNumExperts + e];
    const int P = T * kTopK;
    cudaStreamWaitEvent(r.m_tx, p.ev_route, 0);
    cudaStreamWaitEvent(r.m_tx, r.ev_in, 0);   // the second card has taken the previous layer's host blocks
    cudaMemcpyAsync(r.h_mixed, w.mixed_bf16, static_cast<size_t>(T) * kHidden * 2, cudaMemcpyDeviceToHost, r.m_tx);
    cudaMemcpyAsync(r.h_top, w.top_ids, static_cast<size_t>(P) * 4, cudaMemcpyDeviceToHost, r.m_tx);
    cudaEventRecord(r.m_ev_sent, r.m_tx);
    peer::OnDevice on(r.device);
    cudaStreamWaitEvent(r.s_in, r.m_ev_sent, 0);
    cudaStreamWaitEvent(r.s_in, r.ev_c_last, 0);   // the previous layer's work on the second card is done with its buffers
    cudaMemcpyAsync(r.d_mixed, r.h_mixed, static_cast<size_t>(T) * kHidden * 2, cudaMemcpyHostToDevice, r.s_in);
    cudaMemcpyAsync(r.d_top, r.h_top, static_cast<size_t>(P) * 4, cudaMemcpyHostToDevice, r.s_in);
    cudaMemcpyAsync(r.d_mask, mask, 256, cudaMemcpyHostToDevice, r.s_in);
    cudaEventRecord(r.ev_in, r.s_in);
    cudaStreamWaitEvent(r.s_c, r.ev_in, 0);
    peer::launch_peer_rows_filter(r.d_top, r.d_mask, r.d_top_f, P, r.s_c);
    launch_pfm_count(r.d_top_f, P, r.d_cnt, r.s_c);
    launch_pfm_scan(r.d_cnt, r.d_off, r.s_c);
    launch_pfm_compact(r.d_top_f, r.d_top_w, P, r.d_off, r.d_row_tok, r.d_row_w, r.d_slot_of, r.s_c);
    cudaEventRecord(r.ev_c_last, r.s_c);
}

// Queues the second card's expert work of the layer and the return of its rows into `parts` (runs on a worker thread, next to the main card's own
// expert launches). `off` = the main card's row offsets of the layer.
bool BFuzedEngine::pfv2_peer_rows_run(int layer, const int32_t* off, std::string& err) {
    auto& r = peer_rows_;
    auto& p = *pfv2_;
    PfWs& w = p.w;
    const uint8_t* mask = r.h_mask[r.layer_parity];
    auto cnt = [&](int e) { return off[e + 1] - off[e]; };
    int offp[kNumExperts + 1];   // row offsets in the second card's compact row list (its experts only, expert order)
    int a = 0;
    for (int e = 0; e < kNumExperts; ++e) { offp[e] = a; if (mask[e]) a += cnt(e); }
    offp[kNumExperts] = a;
    std::vector<std::vector<int>> groups;
    {
        std::vector<int> cur;
        for (int e = 0; e < kNumExperts; ++e) {
            if (!mask[e] || cnt(e) == 0) continue;
            cur.push_back(e);
            if (static_cast<int>(cur.size()) == peer::kRowsMaxGroup) { groups.push_back(std::move(cur)); cur.clear(); }
        }
        if (!cur.empty()) groups.push_back(std::move(cur));
    }
    const int rcap = std::min(p.rcap, r.chunk);
    for (const auto& ex : groups) { peer_rows_stat_experts_ += static_cast<int>(ex.size()); for (int e : ex) peer_rows_stat_rows_ += cnt(e) * kHidden * 4.0 / 1e6; }
    if (layer == kNumLayers - 1 && p.chunk_idx == 0)
        console::detail("  [peer] prefill rows of the chunk: %d expert-layers computed on the second card, %.0f MB of rows returned (%.0f MB per layer)\n", peer_rows_stat_experts_, peer_rows_stat_rows_, peer_rows_stat_rows_ / kNumLayers);
    for (const auto& ex : groups) {
        const int n = static_cast<int>(ex.size());
        const int slot = static_cast<int>(r.group_seq++ % peer::kRowsDecodeRing);
        {
            peer::OnDevice on(r.device);
            cudaStreamWaitEvent(r.s_dec, r.ev_done[slot], 0);
            PfmDecodeJob job{};
            job.codec = static_cast<uint8_t>(model_.expert_codec());
            job.n = n;
            for (int j = 0; j < n; ++j) {
                const int gid = layer * kNumExperts + ex[static_cast<size_t>(j)];
                const auto& ent = model_.expert_table[static_cast<size_t>(gid)];
                const uint8_t* base = peer_.arena() + static_cast<size_t>(peer_adapt_.placement().slot_of(gid)) * peer_.stride();
                job.gu[j] = base + ent.gu_offset;
                job.dn[j] = base + ent.dn_offset;
            }
            launch_pfm_decode(job, r.d_gu[slot], r.d_dn[slot], r.s_dec);
            cudaEventRecord(r.ev_dec[slot], r.s_dec);
            cudaStreamWaitEvent(r.s_c, r.ev_dec[slot], 0);
        }
        int i = 0;
        while (i < n) {
            int i1 = i, rows = 0;
            while (i1 < n && rows + cnt(ex[static_cast<size_t>(i1)]) <= rcap) { rows += cnt(ex[static_cast<size_t>(i1)]); ++i1; }
            if (i1 == i) { err = "prefill rows: expert rows exceed the row capacity"; return false; }
            const int ps = static_cast<int>(r.pass_seq++ % peer::kRowsRing);
            const int r0p = offp[ex[static_cast<size_t>(i)]];
            {
                peer::OnDevice on(r.device);
                cudaStreamWaitEvent(r.s_c, r.ev_tx[ps], 0);   // the return copy of this slot's previous pass has finished
                int counts[kPfgMaxExp];
                const uint16_t* wgu[kPfgMaxExp];
                const uint16_t* wdn[kPfgMaxExp];
                for (int q = i; q < i1; ++q) {
                    counts[q - i] = cnt(ex[static_cast<size_t>(q)]);
                    wgu[q - i] = r.d_gu[slot] + static_cast<size_t>(q) * kGuElems;
                    wdn[q - i] = r.d_dn[slot] + static_cast<size_t>(q) * kDnElems;
                }
                PfgGroup gg, gd;
                pfg_build_group(gg, i1 - i, counts, wgu, 64);
                pfg_build_group(gd, i1 - i, counts, wdn, 64);
                launch_pfg_gate_up(gg, r.d_mixed, r.d_row_tok + r0p, r.d_mid, r.s_c);
                launch_pfg_down(gd, r.d_mid, r.d_parts[ps], r.s_c);
                cudaEventRecord(r.ev_pass[ps], r.s_c);
                if (i1 >= n) cudaEventRecord(r.ev_done[slot], r.s_c);   // the decode slot is free again after the group's last pass
                cudaStreamWaitEvent(r.s_out, r.ev_pass[ps], 0);
                cudaStreamWaitEvent(r.s_out, r.m_ev_rx[ps], 0);   // the main card has taken this host block's previous rows
                cudaMemcpyAsync(r.h_rows[ps], r.d_parts[ps], static_cast<size_t>(rows) * kHidden * 4, cudaMemcpyDeviceToHost, r.s_out);
                cudaEventRecord(r.ev_tx[ps], r.s_out);
            }
            cudaStreamWaitEvent(r.m_rx, r.ev_tx[ps], 0);
            for (int q = i; q < i1; ++q) {
                const int e = ex[static_cast<size_t>(q)];
                cudaMemcpyAsync(w.parts + static_cast<size_t>(off[e]) * kHidden, r.h_rows[ps] + static_cast<size_t>(offp[e] - r0p) * kHidden,
                                static_cast<size_t>(cnt(e)) * kHidden * 4, cudaMemcpyHostToDevice, r.m_rx);
            }
            cudaEventRecord(r.m_ev_rx[ps], r.m_rx);
            i = i1;
        }
    }
    {
        peer::OnDevice on(r.device);
        cudaEventRecord(r.ev_c_last, r.s_c);
    }
    cudaEventRecord(r.m_ev_rows, r.m_rx);
    return cudaGetLastError() == cudaSuccess || (err = "prefill rows: a CUDA call failed while queuing the second card's work", false);
}

}  // namespace bfuzed
