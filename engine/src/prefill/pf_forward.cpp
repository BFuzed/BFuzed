// The prefill layer loop (one chunk of T tokens through all 40 layers).
// Same model math as the reference batch path, restructured for bandwidth:
//   - the residual write of a block is applied by the next hyper-connection's norm kernel (and so is the weighted sum of the
//     routed experts and the shared expert);
//   - HC down + inject are one GEMM; the up GEMM computes the gated stream mean in its epilogue (no xn / up FP32 buffers);
//   - GDN qkv | z | a | b are one GEMM; conv, SiLU and L2 norm are one pass.
// Everything lives in the leased workspace (PfWs); persistent state is the engine's (KV, indexer, GDN, conv, PLE history).
#include "../engine.hpp"
#include "../draft/dflash_tap.hpp"
#include "../weights/hcc_access.hpp"
#include "pf_ops.hpp"
#include "weights/dense16.hpp"
#include "pf_blocks.hpp"
#include "pf_qsa.hpp"

#include <algorithm>
#include <cstring>
#include <future>
#include <immintrin.h>

namespace bfuzed {
bool BFuzedEngine::pf_forward_chunk(const int32_t* tokens, int T, int start_pos, int32_t prev0, int32_t prev1,
                                     bool capture_dflash_aux, bool compute_last_logits, int32_t* out_next_token,
                                     std::string& err) {
    PrefillV2& p = *pfv2_;
    PfWs& w = p.w;
    const cudaStream_t s = stream_compute_;
    const std::lock_guard<std::mutex> copies_stay(peer_ram_mu_);   // (every copy out of them has landed when the chunk returns)
    bool ok = true;

    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= kVocabSize) { err = "Batch token ID out of range: " + std::to_string(tokens[t]); return false; }
        // a picture's cell takes the picture's row in place of the token's embedding
        const uint16_t* pic = pf_media_ ? pf_media_->row(start_pos + t) : nullptr;
        if (pf_media_ && !pic && pf_media_->in_part(start_pos + t)) { err = "prefill: an image's rows are missing"; return false; }
        std::memcpy(h_pf_emb_pinned_ + static_cast<size_t>(t) * kHidden,
                    pic ? pic : model_.embed_tokens_host.data() + static_cast<size_t>(tokens[t]) * kHidden, kHidden * sizeof(uint16_t));
    }
    // PLE rows come from the prompt read-ahead; a caller without one gets them fetched during layer 0
    const bool readahead = p.ple.active;
    std::future<bool> ple_fut;
    std::string ple_err;
    if (!readahead) {
        ple_fut = std::async(std::launch::async, [&]() { return ple_.fetch_batch_sync(tokens, T, prev0, prev1, h_pf_ple_pinned_, ple_err); });
    }
    cudaMemcpyAsync(w.attn_bf16, h_pf_emb_pinned_, static_cast<size_t>(T) * kHidden * sizeof(uint16_t), cudaMemcpyHostToDevice, s);
    launch_embed_to_hc_batch(w.attn_bf16, w.R, T, kHidden, kHcStreams, s);

    const size_t gdn_state_stride = static_cast<size_t>(kGdnHeadDim) * kGdnHv * kGdnHeadDim;
    const size_t gdn_conv_stride = 3ull * kGdnQkvDim;
    const size_t idx_tail_stride = 4ull * kQsaIdxDim;
    const size_t merged_bytes = static_cast<size_t>(kPfProjStride) * kHidden * sizeof(uint16_t);

    // ---- weight operands: compressed matrices are decoded into the merged-weight scratch ----
    auto operand = [&](const uint16_t* W, int rows, int cols) -> const uint16_t* {
        if (hc_comp_raw_dropped()) {
            const uint16_t* r = hc_comp_gemm_operand(W, w.merged_w, merged_bytes, s);
            if (r != W) return r;
        }
        if (dense16_find(W)) { launch_dense16_decompress(W, w.merged_w, rows, cols, s); return w.merged_w; }
        if (const BFuzedQDense* qd = bfuzedq_dense_find(W)) {   // codec 5 kept coded: the engine's one decoder
            wm_decompress(WeightMatrix(W, qd->rows, qd->cols, Codec::BFuzedQ, qd->bytes), w.merged_w, s);
            return w.merged_w;
        }
        return W;
    };
    auto place = [&](const uint16_t* W, int rows, int cols, size_t at_row) {   // W -> merged_w rows [at_row, at_row + rows)
        uint16_t* dst = w.merged_w + at_row * cols;
        const size_t bytes = static_cast<size_t>(rows) * cols * sizeof(uint16_t);
        if (hc_comp_raw_dropped()) {
            const uint16_t* r = hc_comp_gemm_operand(W, dst, bytes, s);
            if (r != W) { if (r != dst) cudaMemcpyAsync(dst, r, bytes, cudaMemcpyDeviceToDevice, s); return; }
        }
        if (dense16_find(W)) launch_dense16_decompress(W, dst, rows, cols, s);
        else if (const BFuzedQDense* qd = bfuzedq_dense_find(W)) wm_decompress(WeightMatrix(W, qd->rows, qd->cols, Codec::BFuzedQ, qd->bytes), dst, s);
        else cudaMemcpyAsync(dst, W, bytes, cudaMemcpyDeviceToDevice, s);
    };
    auto gemm = [&](const uint16_t* W, const uint16_t* X, float* Y, int N, int K) {   // Y[T][N] = X[T][K] W[N][K]^T
        if (ok && !p.lt.gemm(W, X, Y, T, N, K, s)) { ok = false; err = "prefill: GEMM failed (N=" + std::to_string(N) + ")"; }
    };

    pf::PendingWrite pending;
    int capture_slot = -1;   // DFlash2 tap (modes other than 1): the residual after layer L, i.e. once the next write is applied
    auto flush = [&](const uint16_t* w_norm) {
        pf::launch_hc_write_norm(w.R, pending, w_norm, w.inv_rms, w.xn_bf16, T, kRmsEps, s);
        pending = pf::PendingWrite{};
        if (capture_slot >= 0) {
            launch_capture_dflash_aux(w.R, nullptr, d_pf_dflash_aux_, T, capture_slot, cfg_.dflash_tap_mode, s);
            capture_slot = -1;
        }
    };
    // hyper-connection read: apply the pending write, normalize, down + inject, up + gate -> mixed
    auto hc_read = [&](const HcWeights& hc, float* mixed_f32) {
        flush(hc.hc_norm);
        if (hc.inject) {
            place(hc.down, kHcLowRank, kHcDim, 0);
            place(hc.inject, kHcStreams, kHcDim, kHcLowRank);
            gemm(w.merged_w, w.xn_bf16, w.lo, kHcLowRank + kHcStreams, kHcDim);
            pf::launch_hc_lo(w.lo, kHcLowRank + kHcStreams, w.lo_bf16, w.inject, T, s);
        } else {
            gemm(operand(hc.down, kHcLowRank, kHcDim), w.xn_bf16, w.lo, kHcLowRank, kHcDim);
            pf::launch_hc_lo(w.lo, kHcLowRank, w.lo_bf16, nullptr, T, s);
        }
        pf::launch_hc_up_gate(w.lo_bf16, operand(hc.up, kHcDim, kHcLowRank), w.R, w.inv_rms, hc.hc_norm, w.mixed_bf16, mixed_f32, T, s);
    };

    for (int L = 0; L < kNumLayers && ok; ++L) {
        const auto& lw = model_.layers[L];
        pfv2_prefetch_layer(L, T);

        if (L == 1) {   // per-layer embedding: 1024-tok slices overlap GPU slice k with SSD read k+1; causal d_ple_hist_ is exact
            flush(nullptr);
            constexpr int kPleSlice = 1024;
            if (!readahead && !ple_fut.get()) { err = ple_err; return false; }
            for (int t0 = 0; t0 < T && ok; t0 += kPleSlice) {
                const int ts = std::min(kPleSlice, T - t0);
                if (readahead) {
                    if (!pf_ple_take(p.ple, tokens + t0, ts, w.ple_f32, s, err)) return false;
                } else {
                    cudaMemcpyAsync(w.ple_f32, h_pf_ple_pinned_ + static_cast<size_t>(t0) * kPleEmbedDim,
                                    static_cast<size_t>(ts) * kPleEmbedDim * sizeof(float), cudaMemcpyHostToDevice, s);
                }
                launch_f32_to_bf16(w.ple_f32, w.ple_bf16, ts * kPleEmbedDim, s);
                if (ok && !p.lt.gemm(operand(model_.ple_weights.key_proj, kHcDim, kPleEmbedDim), w.ple_bf16, w.proj, ts, kHcDim, kPleEmbedDim, s)) {
                    ok = false; err = "prefill: GEMM failed (N=" + std::to_string(kHcDim) + ")";
                }
                if (ok && !p.lt.gemm(operand(model_.ple_weights.value_proj, kHidden, kPleEmbedDim), w.ple_bf16, w.block_out, ts, kHidden, kPleEmbedDim, s)) {
                    ok = false; err = "prefill: GEMM failed (N=" + std::to_string(kHidden) + ")";
                }
                if (!ok) break;
                // scratch: key norm in place; query norm in act; gated and its norm in dedicated 1024-tok ple_ws
                launch_ple_postops_batch(w.R + static_cast<size_t>(t0) * kHcDim, d_ple_hist_, w.proj, w.block_out,
                                         model_.ple_weights.norm_key, model_.ple_weights.norm_query,
                                         model_.ple_weights.norm_conv, model_.ple_weights.conv1d, w.proj, w.act, w.ple_ws,
                                         w.ple_ws + static_cast<size_t>(ts) * kHcDim, ts, kRmsEps, s);
            }
        }

        // ---- attention / GDN ----
        const bool tap1 = capture_dflash_aux && cfg_.dflash_tap_mode == 1 && (L == 20 || L == 24 || L == 28 || L == 32 || L == 36);
        hc_read(lw.attn_hc, tap1 ? w.mixed_f32 : nullptr);
        if (tap1) launch_capture_dflash_aux(w.R, w.mixed_f32, d_pf_dflash_aux_, T, (L - 20) / 4, 1, s);

        if (lw.is_full_attn) {
            const int qi = lw.full_attn_idx;
            gemm(operand(lw.qsa.q_proj, 8192, kHidden), w.mixed_bf16, w.proj, 8192, kHidden);
            gemm(operand(lw.qsa.k_proj, 512, kHidden), w.mixed_bf16, w.qsa_k, 512, kHidden);
            gemm(operand(lw.qsa.v_proj, 512, kHidden), w.mixed_bf16, w.qsa_v, 512, kHidden);
            gemm(operand(lw.qsa.idx_qk_proj, 640, kHidden), w.mixed_bf16, w.idx_qk, 640, kHidden);
            pf::QsaChunk q;
            q.q_full = w.proj; q.k_in = w.qsa_k; q.v_in = w.qsa_v; q.idx_qk = w.idx_qk;
            q.q_norm = lw.qsa.q_norm; q.k_norm = lw.qsa.k_norm; q.idx_q_norm = lw.qsa.idx_q_norm; q.idx_k_norm = lw.qsa.idx_k_norm;
            q.cos_tab = d_rope_cos_; q.sin_tab = d_rope_sin_; q.rope = rope_cur_->device();
            q.idx_tail = d_idx_k_tail_ + static_cast<size_t>(qi) * idx_tail_stride;
            q.q_rot = w.act; q.idx_q_rot = w.idx_qrot; q.sel = w.idx_sel;
            q.scores = w.idx_scores; q.scores_floats = w.idx_scores_floats;
            q.out_bf16 = w.attn_bf16; q.start_pos = start_pos; q.T = T;
            // this phase leaves the ends of proj (12,352 floats a row, 8,192 used) and act (8,192, 4,096 used) free: 1,024 bytes a token of the cache each, 262,144 tokens with a chunk of 16,384
            const size_t rows = static_cast<size_t>(p.chunk), used = static_cast<size_t>(T);
            q.k_words = reinterpret_cast<uint16_t*>(w.proj + used * 8192);
            q.v_words = reinterpret_cast<uint16_t*>(w.act + used * 4096);
            q.words_tokens = static_cast<int>(std::min(rows * kPfProjStride - used * 8192, rows * kGdnQkvDim - used * 4096) / 256);
            pf::launch_qsa_prefill_tc(kv_view_, kv_paged_, qi, q, kRmsEps, s);
            gemm(operand(lw.qsa.o_proj, kHidden, 4096), w.attn_bf16, w.block_out, kHidden, 4096);
        } else {
            const int gi = lw.gdn_idx;
            place(lw.gdn.in_proj_qkv, kGdnQkvDim, kHidden, 0);
            place(lw.gdn.in_proj_z, kGdnValDim, kHidden, kGdnQkvDim);
            place(lw.gdn.in_proj_a, kGdnHv, kHidden, kGdnQkvDim + kGdnValDim);
            place(lw.gdn.in_proj_b, kGdnHv, kHidden, kGdnQkvDim + kGdnValDim + kGdnHv);
            gemm(w.merged_w, w.mixed_bf16, w.proj, kPfProjStride, kHidden);
            float* conv_st = st_conv_[gi];
            float* rec_st = st_rec_[gi];
            pf::launch_gdn_prep(w.proj, kPfProjStride, conv_st, lw.gdn.conv1d, w.act, T, kRmsEps, s);
            pf::launch_gdn_conv_state(w.proj, kPfProjStride, conv_st, T, s);
            pf::launch_gdn_gate_beta(w.proj, kPfProjStride, kGdnQkvDim + kGdnValDim, lw.gdn.A_log, lw.gdn.dt_bias, w.gate, w.beta, T, s);
            launch_gdn_chunked(rec_st, w.act, w.gate, w.beta, w.gdn_o, T, w.gdn_scratch, s);
            pf::launch_gdn_out(w.gdn_o, w.proj, kPfProjStride, kGdnQkvDim, lw.gdn.norm, w.attn_bf16, T, kRmsEps, s);
            gemm(operand(lw.gdn.out_proj, kHidden, kGdnValDim), w.attn_bf16, w.block_out, kHidden, kGdnValDim);
        }
        pending.kind = pf::PendingWrite::Block;
        pending.block_out = w.block_out;
        pending.inject = w.inject;

        // ---- MoE ----
        hc_read(lw.mlp_hc, nullptr);
        gemm(operand(lw.router_gate, kNumExperts, kHidden), w.mixed_bf16, w.router, kNumExperts, kHidden);
        launch_router_top8_batch(w.router, w.top_ids, w.top_w, T, s);
        pfv2_route(T);
        place(lw.sh_gate, kMoeInter, kHidden, 0);   // shared expert on the tensor cores while the routing counts come back
        place(lw.sh_up, kMoeInter, kHidden, kMoeInter);
        gemm(w.merged_w, w.mixed_bf16, w.sh_gu, 2 * kMoeInter, kHidden);
        launch_pfm_silu(w.sh_gu, w.sh_mid, T, s);
        gemm(operand(lw.sh_down, kHidden, kMoeInter), w.sh_mid, w.sh_out, kHidden, kMoeInter);
        gemm(operand(lw.sh_router, 1, kHidden), w.mixed_bf16, w.sh_router, 1, kHidden);
        if (!pfv2_experts(L, T, err)) return false;
        pending.kind = pf::PendingWrite::Moe;
        pending.parts = w.parts;
        pending.slot_of = w.slot_of;
        pending.top_w = w.top_w;
        pending.sh_out = w.sh_out;
        pending.sh_router = w.sh_router;
        pending.inject = w.inject;
        if (capture_dflash_aux && cfg_.dflash_tap_mode != 1 && (L == 19 || L == 23 || L == 27 || L == 31 || L == 35)) capture_slot = (L - 19) / 4;
    }
    if (!ok) return false;
    if (embed_tap_) {
        // embedding: the final hyper-connection mixer of every row (the LM head's input), read back by the tap; `proj` is free scratch here
        hc_read(model_.final_hc, w.proj);
        embed_tap_collect(w.proj, T, s);
        if (embed_tap_->failed) { err = embed_tap_->err; return false; }
    } else {
        flush(nullptr);   // the last MoE write (the final HC mixer is win_final_lm)
    }

    if (compute_last_logits) {
        // final HC + LM head of the last row: the window engine's own win_final_lm (the decode path's kernels, its own scratch) -> logits row 0 of
        // d_logits_ and the arg-max straight into the mapped token word
        we_.final_lm_row(w.R + static_cast<size_t>(T - 1) * kHcDim, d_next_tok_mapped_, s);
        cudaStreamSynchronize(s);
        *out_next_token = *static_cast<volatile int32_t*>(h_next_tok_mapped_);
    } else {
        cudaStreamSynchronize(s);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("CUDA prefill error: ") + cudaGetErrorString(ce); return false; }
    return true;
}

}  // namespace bfuzed
