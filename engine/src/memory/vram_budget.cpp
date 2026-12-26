// Card-independent VRAM/KV/Prefill budget planner.
// Solves for the coupled (S, B*, C*, spare) from the free memory F of the card, so that every size of card keeps its headroom, the expert floor and the
// prefill workspace.
#include "memory/vram_budget.hpp"
#include "kv/kv_dtype.hpp"
#include "memory/step_cost.hpp"
#include "prefill_ws.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bfuzed {
namespace {
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr uint64_t kDefaultSlotBytes = 4513280ull;   // ~4.304 MiB Dict3B expert slot stride
constexpr int kKvPageTok = 64;
constexpr int kWinQueued = 16;   // kWinMaxQueued
constexpr int kWinMaxRows = 8;   // kWinMaxT
constexpr int kSinksTok = 8192;
constexpr int kRingLruTok = 16384;
constexpr uint64_t kColdSlabBytes = 64ull << 20;
// Fixed overhead of entering tiered KV mode (qsa_resolve_plan and the qsa_stage_copy sync of 10 layers, cold-KV eviction during prefill), as bytes over the link.
constexpr double kTieredFixedBytes = 12.0 * 1024.0 * 1024.0;

// Calibrated miss curve m(E): expected expert misses per token as a function of expert VRAM slots E out of N.
// About 295 misses a token with 218 experts on the card (a context of 1M tokens), 35 with 4,500, 20 with 5,300; drafting has 1.15 to 1.3 times as many.
double expert_misses_per_tok(int E, int N, int draft_mode) {
    if (N <= 0 || E >= N) return 0.0;
    const double u = 1.0 - static_cast<double>(std::max(0, E)) / static_cast<double>(N);
    const double base = 320.0 * std::pow(u, 3.8);
    const double mult = (draft_mode == 2) ? 1.30 : (draft_mode == 1 ? 1.15 : 1.0);
    return base * mult;
}

// Calibrated KV RAM-block miss curve f(B): expected 4-token RAM block fetches per token across n_L layers
// when Hot-KV holds H tokens out of context L.
// Policy 1 keeps a ring of the latest tokens, policy 2 an LRU of the blocks that were selected, which misses a fraction of what the ring does. Drafted
// windows (rejected rows included) touch a tenth more distinct blocks for a committed token.
double kv_ram_blocks_per_tok(int hot_tokens, int max_seq, int n_kv_layers, int policy, int draft_mode) {
    if (hot_tokens >= max_seq || max_seq <= 2048) return 0.0;
    const double total_blks = static_cast<double>(n_kv_layers) * 512.0;
    const double spec_kv_mult = (draft_mode == 2) ? 1.15 : (draft_mode == 1 ? 1.08 : 1.0);
    const double ratio = static_cast<double>(std::max(0, hot_tokens)) / static_cast<double>(std::max(1, max_seq));
    if (policy == 2) {
        // Policy 2: 8K sinks + recency ring + 4-tok Selection-LRU CLOCK cache.
        const int ring_tok = std::min(hot_tokens, (hot_tokens > kSinksTok + kRingLruTok) ? (kSinksTok + kRingLruTok)
                                                                                         : std::max(kSinksTok, (hot_tokens * 2) / 3));
        const int lru_tok = std::max(0, hot_tokens - ring_tok);
        const double lru_blks = static_cast<double>(lru_tok) / 4.0;
        const double ring_ratio = static_cast<double>(ring_tok) / static_cast<double>(std::max(1, max_seq));
        const double ring_miss = std::clamp(0.95 - 0.95 * std::pow(std::clamp(ring_ratio, 0.0, 1.0), 0.55), 0.0, 1.0);
        const double lru_scale = (draft_mode == 2) ? 1536.0 : (draft_mode == 1 ? 1152.0 : 768.0);
        double lru_keep = 1.0 / (1.0 + std::pow(lru_blks / lru_scale, 0.82));
        if (draft_mode > 0) {
            const double ws_min = (draft_mode == 2) ? 2800.0 : 2000.0;
            if (lru_blks < ws_min) {
                const double frac = (ws_min - lru_blks) / ws_min;
                lru_keep = std::min(1.0, lru_keep * (1.0 + 1.5 * frac * frac));
            }
        }
        const double miss_frac = std::clamp(ring_miss * lru_keep, 0.0, 1.0);
        return total_blks * miss_frac * spec_kv_mult;
    }
    // Policy 1: 8K sinks + sliding recency ring.
    const double sink_cov = (hot_tokens >= kSinksTok) ? 0.05 : 0.05 * (static_cast<double>(hot_tokens) / kSinksTok);
    const double rec_cov = (1.0 - sink_cov) * std::pow(std::clamp(ratio, 0.0, 1.0), 0.55);
    const double miss_frac = std::clamp(1.0 - sink_cov - rec_cov, 0.0, 1.0);
    return total_blks * miss_frac * spec_kv_mult;
}

// How much slower the gathered blocks of a form cross the link than one long copy.
// A pair: between those by the bytes of its block, as the copy sees bytes and no forms (the smaller a block, the more of its time is the request itself).
double kv_gather_bw_penalty(int kv_dtype) {
    constexpr double kNvfp4 = 1.59, kFp8 = 1.08, kWords = 1.06;
    if (!kv_is_pair(kv_dtype)) return kv_dtype == 3 ? kNvfp4 : (kv_dtype == 2 ? kFp8 : kWords);
    const double b = kv_block_bytes(kv_dtype);
    return b <= 4096.0 ? kNvfp4 + (kFp8 - kNvfp4) * (b - 2304.0) / (4096.0 - 2304.0) : kFp8 + (kWords - kFp8) * (b - 4096.0) / 4096.0;
}

int ceil_div_i(int a, int b) {
    if (a <= 0 || b <= 0) return 0;
    return static_cast<int>((static_cast<int64_t>(a) + b - 1) / b);
}

int slots_for_kv_tokens(int tokens, int n_kv_layers, int pages_per_slot) {
    if (tokens <= 0 || pages_per_slot <= 0) return 0;
    const int pg_per_layer = ceil_div_i(tokens, kKvPageTok);
    const int64_t total_pg = static_cast<int64_t>(pg_per_layer) * n_kv_layers;
    return static_cast<int>((total_pg + pages_per_slot - 1) / pages_per_slot);
}

int kv_tokens_of_slots(int slots, int n_kv_layers, int pages_per_slot) {
    if (slots <= 0 || n_kv_layers <= 0 || pages_per_slot <= 0) return 0;
    const int64_t pg_per_layer = (static_cast<int64_t>(slots) * pages_per_slot) / n_kv_layers;
    return static_cast<int>(pg_per_layer * kKvPageTok);
}

double cold_ram_upper_gib(int max_seq, int hot_tokens, int n_kv_layers, int kv_dtype) {
    if (hot_tokens >= max_seq) return 0.0;
    const uint64_t cold_tok = static_cast<uint64_t>(max_seq - std::max(0, hot_tokens));
    const uint64_t bytes_per_tok = static_cast<uint64_t>(n_kv_layers) * static_cast<uint64_t>(kv_block_bytes(kv_dtype) / 4);
    const uint64_t raw = cold_tok * bytes_per_tok;
    // Round up to 64 MiB slabs + 1 background-preallocated slab.
    const uint64_t slabs = (raw + kColdSlabBytes - 1) / kColdSlabBytes + 1;
    return static_cast<double>(slabs * kColdSlabBytes) / kGiB;
}

}  // namespace

int kv_block_bytes_layer_host(int kv_dtype) {
    return kv_block_bytes(kv_dtype);
}

int kv_page64_bytes_layer_host(int kv_dtype) {
    return 16 * kv_block_bytes_layer_host(kv_dtype);
}

int kv_indexer_tokens_per_slot(uint64_t slot_bytes, int n_kv_layers) {
    if (slot_bytes == 0) slot_bytes = kDefaultSlotBytes;
    if (n_kv_layers <= 0) n_kv_layers = 10;
    const uint64_t blks = slot_bytes / (static_cast<uint64_t>(n_kv_layers) * 512ull);
    return static_cast<int>(blks * 4ull);
}

int kv_hot_pages_per_slot(int kv_dtype, uint64_t slot_bytes) {
    if (slot_bytes == 0) slot_bytes = kDefaultSlotBytes;
    return static_cast<int>(slot_bytes / static_cast<uint64_t>(kv_page64_bytes_layer_host(kv_dtype)));
}

int kv_pf_workspace_slots(int chunk, int max_seq, int draft_mode, uint64_t slot_bytes) {
    if (slot_bytes == 0) slot_bytes = kDefaultSlotBytes;
    // The size of the lease comes from the lease's own layout description (prefill_v2.cpp, pf_workspace_bytes): a second
    // hand-copied estimate was 156 slots short at C=16384 (703 vs 859), so borrow_tail was refused and the chunk halved.
    PfWsShape s;
    s.tmax = std::max(1, max_seq);
    s.chunk_cap = std::max(1, chunk);
    s.max_seq = std::max(1, max_seq);
    s.dflash = draft_mode == 2;
    s.dflash_tap1 = s.dflash;   // conservative: tap mode 1 (the default) keeps the FP32 mixed copy too
    s.stage_stride = slot_bytes;
    const uint64_t total = pf_workspace_bytes(s, s.chunk_cap);
    return static_cast<int>((total + slot_bytes - 1) / slot_bytes);
}

int kv_default_policy() {
    // the LRU of selected blocks: a fraction of the ring's reads from RAM in long conversations, in the same memory
    return 2;
}

VramPlan plan_vram(const VramInputs& in) {
    VramPlan p{};
    const uint64_t slot_bytes = in.slot_bytes ? in.slot_bytes : kDefaultSlotBytes;
    const uint64_t exp_slot_bytes = in.avg_expert_bytes ? in.avg_expert_bytes : slot_bytes;
    const double s_gib = static_cast<double>(slot_bytes) / kGiB;
    const double e_gib = static_cast<double>(exp_slot_bytes) / kGiB;
    const double e_gb = static_cast<double>(exp_slot_bytes) / 1e9;
    const double exp_to_page = static_cast<double>(exp_slot_bytes) / static_cast<double>(slot_bytes);
    const int n_L = in.n_kv_layers > 0 ? in.n_kv_layers : 10;
    const int N = in.total_experts > 0 ? in.total_experts : 10240;
    const int N_pages = (exp_slot_bytes == slot_bytes) ? N : static_cast<int>(std::ceil(static_cast<double>(N) * exp_to_page));
    auto experts_in_pages = [&](int pages) -> int {
        if (exp_slot_bytes == slot_bytes) return std::min(N, std::max(0, pages));
        return std::min(N, static_cast<int>(std::floor(static_cast<double>(std::max(0, pages)) / exp_to_page)));
    };
    const int max_seq = std::max(1, in.max_seq);
    const double kappa = std::clamp(in.kappa_per_pinned_gib, 0.0, 0.25);
    const double phi = std::clamp(in.expert_floor_frac, 0.1, 0.95);
    const int pf_floor = std::max(64, in.pf_expert_floor);
    const int policy = (in.kv_policy == 0) ? kv_default_policy() : in.kv_policy;
    const double BW = in.pcie_h2d_gbps > 1.0 ? in.pcie_h2d_gbps : 45.0;
    const double R_comp = in.pf_comp_tps > 100.0 ? in.pf_comp_tps : 15000.0;
    const double b_blk_bytes = static_cast<double>(kv_block_bytes_layer_host(in.kv_dtype));

    const int tpi = std::max(4, kv_indexer_tokens_per_slot(slot_bytes, n_L));
    const int I_max = ceil_div_i(max_seq, tpi);
    const int pps = std::max(1, kv_hot_pages_per_slot(in.kv_dtype, slot_bytes));
    const int B_all = std::max(1, slots_for_kv_tokens(max_seq, n_L, pps));

    const double avail_gib = std::max(0.0, in.free_gib - in.desktop_margin_gib - in.post_cache_gib);

    auto pick_prefill_chunk = [&](int E_avail) -> int {
        const int c_cap = std::max(1, std::min(in.max_pf_chunk > 0 ? in.max_pf_chunk : 16384, max_seq));
        int cands[16];
        int nc = 0;
        auto add_cand = [&](int c) {
            if (c < 1 || c > c_cap) return;
            for (int i = 0; i < nc; ++i) if (cands[i] == c) return;
            cands[nc++] = c;
        };
        add_cand(c_cap);
        for (int c = 16384; c >= 64; c >>= 1) add_cand(c);
        if (nc == 0) add_cand(c_cap);

        int best_c = cands[nc - 1];   // smallest fallback
        double best_tput = -1.0;
        bool found_feasible = false;
        for (int i = 0; i < nc; ++i) {
            const int C = cands[i];
            const int w_pf = kv_pf_workspace_slots(C, max_seq, in.draft_mode, slot_bytes);
            const int E_pf = E_avail - w_pf;
            if (E_pf < pf_floor) continue;
            const double comp_s = static_cast<double>(C) / R_comp;
            const int E_pf_exp = experts_in_pages(E_pf);
            const double pcie_s = (static_cast<double>(std::max(0, N - E_pf_exp)) * e_gb) / BW;
            const double tput = static_cast<double>(C) / std::max(comp_s, pcie_s);
            if (!found_feasible || tput > best_tput) {
                found_feasible = true;
                best_tput = tput;
                best_c = C;
            }
        }
        return best_c;
    };

    // Fixed-point solve for (S, B*, C*, spare, cold_ram_gib).
    int S = 0;
    int B_star = std::min(B_all, 64);
    int hot_tok = kv_tokens_of_slots(B_star, n_L, pps);
    int C_star = std::max(1, std::min(in.max_pf_chunk > 0 ? in.max_pf_chunk : 16384, max_seq));
    int spare = I_max + B_star + kv_pf_workspace_slots(C_star, max_seq, in.draft_mode, slot_bytes) + 128;
    double cold_gib = cold_ram_upper_gib(max_seq, hot_tok, n_L, in.kv_dtype);
    int ring_min = kSinksTok + C_star + kWinQueued * kWinMaxRows + 128;
    int E_floor = 512;
    bool all_fits = false;

    for (int iter = 0; iter < 10; ++iter) {
        // S * s_gib + kappa * (max(0, N * e_gib - S * s_gib) + s_gib * spare + cold_gib) = avail_gib
        const double total_exp_gib = static_cast<double>(N) * e_gib;
        const double rhs_part = avail_gib - kappa * (total_exp_gib + s_gib * static_cast<double>(spare) + cold_gib);
        const double denom = s_gib * (1.0 - kappa);
        int S_new = (rhs_part > 0.0 && denom > 0.0) ? static_cast<int>(std::floor(rhs_part / denom)) : 0;
        if (static_cast<double>(S_new) * s_gib > total_exp_gib) {
            // All experts fit in VRAM (ram_experts = 0): S * s_gib + kappa * (s_gib * spare + cold_gib) = avail_gib.
            const double rhs_full = avail_gib - kappa * (s_gib * static_cast<double>(spare) + cold_gib);
            S_new = rhs_full > 0.0 ? static_cast<int>(std::floor(rhs_full / s_gib)) : 0;
        }
        // Never allocate more VRAM pages than all experts (at real class bytes) + max KV + indexer slots needed.
        const int w_pf_cap = (exp_slot_bytes == slot_bytes) ? 0 : (kv_pf_workspace_slots(C_star, max_seq, in.draft_mode, slot_bytes) + 16);
        const int S_cap = N_pages + I_max + B_all + w_pf_cap;
        if (S_new > S_cap) S_new = S_cap;
        if (S_new < 0) S_new = 0;
        S = S_new;

        const int S_av = std::max(0, S - I_max);
        E_floor = std::max(512, static_cast<int>(std::ceil(phi * static_cast<double>(S_av))));
        if (E_floor > S_av) E_floor = S_av;

        // First pick C* conservatively from current expert estimate, then optimize B*.
        const int E_est = std::max(0, S_av - std::min(B_star, S_av));
        C_star = pick_prefill_chunk(std::max(E_floor, E_est));
        ring_min = kSinksTok + C_star + kWinQueued * kWinMaxRows + 128;

        if (in.kv_hot_tokens_override > 0) {
            const int req_tok = std::max(kKvPageTok, ceil_div_i(in.kv_hot_tokens_override, kKvPageTok) * kKvPageTok);
            const int B_req = std::max(1, slots_for_kv_tokens(req_tok, n_L, pps));
            const int B_max_hard = std::max(1, S_av - 64);
            B_star = std::min(B_req, B_max_hard);
            hot_tok = std::min(req_tok, kv_tokens_of_slots(B_star, n_L, pps));
            if (hot_tok < kKvPageTok) hot_tok = kKvPageTok;
            all_fits = (hot_tok >= max_seq);
        } else {
            const int B_hi = std::max(1, S_av - E_floor);
            const int B_lo_req = std::max(1, slots_for_kv_tokens(std::min(max_seq, ring_min), n_L, pps));
            const int B_lo = std::min(B_lo_req, B_hi);
            const int B_search_hi = std::min(B_all, B_hi);

            if (B_search_hi <= B_lo) {
                B_star = B_search_hi;
            } else {
                // Equal-marginal-PCIe-bytes objective: minimize m(S_av - B) * exp_slot_bytes + f(B) * b_blk + fixed tiered step cost.
                int best_B = B_lo;
                double best_bytes = 1e30;
                for (int B = B_lo; B <= B_search_hi; ++B) {
                    const int E = S_av - B;
                    const int E_exp = experts_in_pages(E);
                    const int htok = (B >= B_all) ? max_seq : kv_tokens_of_slots(B, n_L, pps);
                    const double exp_bytes = expert_misses_per_tok(E_exp, N, in.draft_mode) * static_cast<double>(exp_slot_bytes);
                    const double kv_bytes = kv_ram_blocks_per_tok(htok, max_seq, n_L, policy, in.draft_mode) *
                                            b_blk_bytes * kv_gather_bw_penalty(in.kv_dtype);
                    const double fixed_pen = (htok < max_seq) ? kTieredFixedBytes : 0.0;
                    const double tot = exp_bytes + kv_bytes + fixed_pen;
                    if (tot < best_bytes) {
                        best_bytes = tot;
                        best_B = B;
                    }
                }
                B_star = best_B;
            }
            hot_tok = kv_tokens_of_slots(B_star, n_L, pps);
            all_fits = (hot_tok >= max_seq);
        }

        // Re-pick C* with the exact expert slots at max_seq.
        const int E_at_max = std::max(0, S_av - B_star);
        C_star = pick_prefill_chunk(E_at_max);
        ring_min = kSinksTok + C_star + kWinQueued * kWinMaxRows + 128;

        const int w_pf = kv_pf_workspace_slots(C_star, max_seq, in.draft_mode, slot_bytes);
        spare = I_max + B_star + w_pf + 128;
        cold_gib = all_fits ? 0.0 : cold_ram_upper_gib(max_seq, hot_tok, n_L, in.kv_dtype);
    }

    // Final safety check: enforce S*s + kappa*P(S) <= F - M - R strictly.
    while (S > 0) {
        const double ram_exp_gib = std::max(0.0, static_cast<double>(N) * e_gib - static_cast<double>(S) * s_gib);
        const double p_s = ram_exp_gib + s_gib * static_cast<double>(spare) + cold_gib;
        if (static_cast<double>(S) * s_gib + kappa * p_s <= avail_gib + 1e-9) break;
        --S;
    }

    const int S_av = std::max(0, S - I_max);
    E_floor = std::max(512, static_cast<int>(std::ceil(phi * static_cast<double>(S_av))));
    if (E_floor > S_av) E_floor = S_av;
    if (in.kv_hot_tokens_override <= 0) {
        const int B_hi = std::max(1, S_av - E_floor);
        if (B_star > B_hi) {
            B_star = B_hi;
            hot_tok = kv_tokens_of_slots(B_star, n_L, pps);
            all_fits = (hot_tok >= max_seq);
            cold_gib = all_fits ? 0.0 : cold_ram_upper_gib(max_seq, hot_tok, n_L, in.kv_dtype);
        }
    } else if (B_star > S_av) {
        B_star = std::max(0, S_av);
        hot_tok = kv_tokens_of_slots(B_star, n_L, pps);
        all_fits = (hot_tok >= max_seq);
    }

    const int E_at_max = std::max(0, S_av - B_star);
    C_star = pick_prefill_chunk(E_at_max);
    ring_min = kSinksTok + C_star + kWinQueued * kWinMaxRows + 128;
    const int w_pf_final = kv_pf_workspace_slots(C_star, max_seq, in.draft_mode, slot_bytes);
    spare = I_max + B_star + w_pf_final + 128;

    p.pool_slots = S;
    p.indexer_slots_max = I_max;
    p.hot_kv_slots = B_star;
    p.hot_kv_tokens = hot_tok;
    p.expert_slots_at_max = E_at_max;
    p.expert_floor = E_floor;
    p.ring_min_tokens = ring_min;
    p.prefill_chunk = C_star;
    p.spare_ram_slots = spare;
    p.cold_kv_ram_max_gib = cold_gib;
    p.all_vram_fits = all_fits;
    {
        const int E_exp = experts_in_pages(E_at_max);
        const int htok_eff = all_fits ? max_seq : hot_tok;
        const double exp_bytes = expert_misses_per_tok(E_exp, N, in.draft_mode) * static_cast<double>(exp_slot_bytes);
        const double kv_bytes = kv_ram_blocks_per_tok(htok_eff, max_seq, n_L, policy, in.draft_mode) *
                                b_blk_bytes * kv_gather_bw_penalty(in.kv_dtype);
        p.est_decode_bytes_per_tok = exp_bytes + kv_bytes + (all_fits ? 0.0 : kTieredFixedBytes);
        p.experts_at_max = E_exp;
        p.est_kv_bytes_per_tok = kv_bytes + (all_fits ? 0.0 : kTieredFixedBytes);
    }

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "F=%.2fGiB S=%d I=%d B*=%d(%dtok%s) E@max=%d(floor=%d) C*=%d(W=%d) spare=%d coldRAM<=%.2fGiB",
                  in.free_gib, p.pool_slots, p.indexer_slots_max, p.hot_kv_slots, p.hot_kv_tokens,
                  p.all_vram_fits ? ",allVRAM" : ",tiered", p.expert_slots_at_max, p.expert_floor,
                  p.prefill_chunk, w_pf_final, p.spare_ram_slots, p.cold_kv_ram_max_gib);
    p.note = buf;
    return p;
}

namespace {
// The inputs of the step-cost model (memory/step_cost.hpp) for one of the plans the gates compare: no file tier, no write-backs (both sides have
// the same RAM tier). The host link: the measured rate for the gate, else the planner's, else a PCIe 4 x16 link.
StepCostIn step_in_of(const VramInputs& in, const VramPlan& p) {
    StepCostIn s;
    s.rates.card_gbps = in.card_mem_gbps;
    s.rates.card_sms = in.card_sms;
    s.rates.h2d_gbps = in.host_link_gbps > 1.0 ? in.host_link_gbps : (in.pcie_h2d_gbps > 1.0 ? in.pcie_h2d_gbps : 45.0);
    s.total_experts = in.total_experts > 0 ? in.total_experts : 10240;
    s.resident_experts = static_cast<double>(p.experts_at_max + std::max(0, in.peer_experts));   // the second card's experts are no RAM misses
    s.expert_bytes = static_cast<double>(in.avg_expert_bytes ? in.avg_expert_bytes : (in.slot_bytes ? in.slot_bytes : 4513280ull));
    s.kv_bytes_per_tok = p.est_kv_bytes_per_tok;
    return s;
}
}  // namespace

bool vram_draft_loses_to_plain(const VramInputs& in_draft, const VramPlan& p_draft,
                               const VramInputs& in_plain, const VramPlan& p_plain,
                               double* est_draft_ms_out, double* est_plain_ms_out) {
    // Per-token time of both modes (ms) from the step-cost model: the compute of a plain step / a drafted cycle on this card and the host-link traffic
    // of its RAM misses. Both use this card and link (the plain side's inputs).
    StepCostIn s_draft = step_in_of(in_plain, p_draft);
    s_draft.resident_experts = static_cast<double>(p_draft.experts_at_max + std::max(0, in_draft.peer_experts));
    const StepCostIn s_plain = step_in_of(in_plain, p_plain);
    const double ms_plain = step_cost_plain(s_plain, 1).ms_tok;
    const double ms_draft = step_cost_drafted(s_draft, StepDraft::Dflash2).ms_tok;
    if (est_plain_ms_out) *est_plain_ms_out = ms_plain;
    if (est_draft_ms_out) *est_draft_ms_out = ms_draft;
    if (p_draft.pool_slots < vram_must_slots(in_draft, p_draft) &&
        p_plain.pool_slots >= vram_must_slots(in_plain, p_plain)) {
        return true;
    }
    return ms_draft > ms_plain * 1.02;
}

DenseRawPrice vram_price_dense_raw(const VramInputs& in_c, const VramPlan& p_c, const VramInputs& in_r, const VramPlan& p_r, const DenseRawIn& d) {
    // What raw dense weights change per window: (1) every window reads their extra bytes at the card's memory speed; (2) a drafted window does not decode the
    // codec-5 tensors in its kernels: timed on the card, for some cards hide it under the reads and others do not; (3) their slots are not there for the
    // experts: the misses that costs are priced with the gate's miss curve times a factor, for the gate's roofline hides most of them and this decision
    // does not. With every expert resident both ways (3) is zero.
    constexpr double kMissReal = 1.8;
    const bool draft = in_c.draft_mode != 0;
    const double bw_b_per_ms = (in_c.host_link_gbps > 1.0 ? in_c.host_link_gbps : (in_c.pcie_h2d_gbps > 1.0 ? in_c.pcie_h2d_gbps : 45.0)) * 1e6;
    const double N = static_cast<double>(in_c.total_experts > 0 ? in_c.total_experts : 10240);
    const double e_bytes = static_cast<double>(in_c.avg_expert_bytes ? in_c.avg_expert_bytes : (in_c.slot_bytes ? in_c.slot_bytes : 4513280ull));
    const double mult = draft ? 1.25 * 1.9 : 1.0;   // misses per window of a drafted cycle (see the gate)
    auto miss_ms = [&](const VramInputs& in, const VramPlan& p) {
        const double E = static_cast<double>(p.experts_at_max + std::max(0, in.peer_experts));
        return kMissReal * mult * gate_misses_per_tok(E, N) * e_bytes / bw_b_per_ms;
    };
    DenseRawPrice r;
    const double mem_b_per_ms = in_c.card_mem_gbps > 1.0 ? in_c.card_mem_gbps * 1e6 : 0.0;
    r.measured = draft && d.have_measure && d.q_sample_mib > 0.0 && mem_b_per_ms > 0.0;
    // Without a measurement of a drafted window the decode cost is unknown: the extra read of the codec-5 tensors is not priced against it either.
    const double read_mib = r.measured ? d.extra_read_mib - d.q_extra_read_mib : d.extra_read_mib;   // the measured kernels already read the raw form
    r.read_ms = mem_b_per_ms > 0.0 ? read_mib * 1048576.0 / mem_b_per_ms : 0.0;
    if (r.measured) r.kernel_ms = (d.q_sample_ms_coded - d.q_sample_ms_raw) * d.q_stored_mib / d.q_sample_mib;
    r.ms_comp = miss_ms(in_c, p_c) + r.kernel_ms;   // the compute of a window is the same in both: only the differences are priced
    r.ms_raw = miss_ms(in_r, p_r) + r.read_ms;
    // A drafted window with codec-5 tensors and no measurement, or a card whose bandwidth is unknown: keep them coded.
    r.raw = (draft && d.q_stored_mib > 0.0 && !r.measured) || mem_b_per_ms <= 0.0 ? false : r.ms_raw < r.ms_comp;
    return r;
}

double moe_window_extra_gib(int rows, bool exl3) {
    const int r = std::min(64, std::max(8, rows));
    const int chunks = (r + 7) / 8;
    const double x2 = exl3 ? static_cast<double>(std::max(0, chunks - 2)) * static_cast<double>(kMoeX2ChunkBytes) : 0.0;
    const double groups = static_cast<double>(r - 8) * 8.0 * (32.0 + 8.0);   // groups + top_w / top_ids of the extra rows
    return (x2 + groups) / kGiB;
}

int vram_must_slots(const VramInputs& in, const VramPlan& plan) {
    const uint64_t slot_bytes = in.slot_bytes ? in.slot_bytes : kDefaultSlotBytes;
    const int pf_floor = std::max(64, in.pf_expert_floor);
    const int w_pf = kv_pf_workspace_slots(64, std::max(1, in.max_seq), in.draft_mode, slot_bytes);
    return plan.indexer_slots_max + std::max(512, pf_floor + w_pf) + 1;
}

}  // namespace bfuzed
