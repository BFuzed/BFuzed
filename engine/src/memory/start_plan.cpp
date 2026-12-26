#include "memory/start_plan.hpp"

#include "cache/size_classes.hpp"
#include "kv/kv_dtype.hpp"
#include "memory/memory_probe.hpp"
#include "peer/peer_plan.hpp"
#include "peer/peer_rows.hpp"
#include "runtime/batch_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bfuzed {
namespace {
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

}  // namespace

// The drafters on top of the two parts of the driver: DFlash2 0.34 GiB with FP8 weights (its
// 261 MiB of weights, state, the kernels and its prefill warm-up; 0.80 GiB with BF16 weights), MTP 0.15 GiB (its 128 MiB head, state and
// kernels; its KV lives in the pool pages, layer 10 of the 11-layer page, and is taken from the expert slots by use).
// Several requests at once with DFlash2 (runtime/batch_draft.hpp): FP8 weights draft in one batched pass, whose scratch (4 requests' blocks, 14.9 MiB
// with the 32K proposal head) and the records of slots 1..7 (0.3 MiB each) come at the server's start; a slot's drafter window (10 MiB) is pool pages
// of its state, taken with its request. BF16 weights keep a whole drafter instance per slot 1..7 (its window, scratch and handles, ~19 MiB each).
double post_cache_reserve_gib(const EngineConfig& cfg) {
    double r = kWindowGraphsGiB + kFullCardReserveGiB;
    if (cfg.draft_mode == SpecMode::DFLASH2) r += cfg.draft_fp8 ? 0.34 : 0.80;
    if (cfg.draft_mode == SpecMode::DFLASH2 && cfg.parallel_hint != 1) {
        const int others = (cfg.parallel_hint > 1 ? std::min(cfg.parallel_hint, 8) : 8) - 1;
        r += cfg.draft_fp8 ? (15.0 + 0.3 * others) / 1024.0 : 19.0 * others / 1024.0;
    }
    if (cfg.draft_mode == SpecMode::MTP) r += 0.16;
    // Several requests at once with MTP (draft/mtp_batch.hpp): the slots' contexts, the pass of 8 rows and the commit pass of the widest window (~13 MiB
    // at 64 rows) and the pass graphs
    if (cfg.draft_mode == SpecMode::MTP && cfg.parallel_hint != 1) r += 16.0 / 1024.0;
    return r;
}

// Every slot's whole segment (8 rows) side by side, up to the rows a round takes (batch_round_rows: every expert on the card -> the expert side's widest window; experts in RAM -> the device-planned
// rows, kBatchSpillRows). 8 = one window = the solo sizes: a request alone (--parallel 1), a run without a drafter (a batch window holds a row a request),
// a second card, or experts in RAM.
int engine_batch_rows(const EngineConfig& cfg, bool all_resident) {
    const int slots = cfg.parallel_hint > 0 ? std::min(cfg.parallel_hint, kBatchMaxSlots) : kBatchMaxSlots;
    if (slots < 2 || cfg.draft_mode == SpecMode::NONE || cfg.gpu_peer) return kWinMaxT;   // (DFlash2 and MTP draft in a batch)
    const int moe = WindowEngine::moe_rows(all_resident, false);
    return batch_window_rows(slots, kBatchSegRows, std::clamp(all_resident ? moe : std::min(moe, kBatchSpillRows), kWinMaxT, kBatchMaxRows));
}

// The window buffers, the KV staging set's decode stage: 512 blocks a row,
// the drafted graphs of the buckets past 8 rows, the expert plan's buffers and EXL3 workspace (memory/vram_budget.hpp moe_window_extra_gib), and the
// logits when they are not allocated yet. A batch of several requests always has a staging set: the primary's when its KV may spill, else the one
// the secondary slots share (BatchPort::init), so the decode stage's rows are counted either way.
double batch_rows_extra_gib(const EngineConfig& cfg, int rows, bool with_logits, bool exl3) {
    if (rows <= kWinMaxT) return 0.0;
    double b = static_cast<double>(WindowEngine::batch_buffer_bytes(rows, cfg.max_seq_len) - WindowEngine::batch_buffer_bytes(kWinMaxT, cfg.max_seq_len));
    if (with_logits) b += static_cast<double>(rows - kWinMaxT) * static_cast<double>(kVocabSize) * sizeof(float);
    b += static_cast<double>(rows - kWinMaxT) * 512.0 * static_cast<double>(kv_block_bytes_layer_host(static_cast<int>(cfg.kv_dtype)));
    b += static_cast<double>(WindowEngine::batch_graph_bytes(rows, cfg.max_seq_len));
    return b / (1024.0 * 1024.0 * 1024.0) + moe_window_extra_gib(rows, exl3);
}

int plan_batch_rows(const EngineConfig& cfg, VramInputs in, bool exl3, int second_card, bool& whole) {
    const int most = engine_batch_rows(cfg, true), least = engine_batch_rows(cfg, false);
    const double base = in.post_cache_gib;
    const auto all_stay = [&](int rows) {
        in.post_cache_gib = base + batch_rows_extra_gib(cfg, rows, true, exl3);
        return plan_vram(in).experts_at_max + second_card >= in.total_experts;
    };
    whole = most > least && all_stay(most);
    if (whole || most <= least) return std::max(most, least);
    in.max_seq = std::min(in.max_seq, kBatchRoomyTokens);
    const int some = std::min(most, kBatchRoomyRows);
    return all_stay(some) ? some : least;
}

ExpertClassBudget expert_class_budget_from_sizes(const std::vector<uint64_t>& sz, uint64_t max_stride_override) {
    ExpertClassBudget b{};
    if (sz.empty()) return b;
    const SizeClasses sc = choose_expert_classes(sz);
    b.n_classes = std::max(1, sc.count());
    if (b.n_classes == 1) {
        b.max_stride = max_stride_override ? max_stride_override : sc.bytes[0];
        b.total_cls_bytes = static_cast<uint64_t>(sz.size()) * b.max_stride;
        b.avg_bytes = b.max_stride;
        return b;
    }
    b.max_stride = max_stride_override ? max_stride_override : sc.bytes[0];
    for (size_t g = 0; g < sz.size(); ++g) {
        const int c = sc.of[g];
        if (c >= 0 && c < sc.count()) b.total_cls_bytes += sc.bytes[static_cast<size_t>(c)];
    }
    b.avg_bytes = b.total_cls_bytes / static_cast<uint64_t>(sz.size());
    return b;
}

bool read_expert_table(const std::string& path, bool want_mtp, std::vector<BFuzedExpertEntry>& et) {
    BFuzedHeader hd{};
    std::vector<BFuzedDenseEntry> dense;
    if (!read_file_tables(path, hd, et, dense)) { et.clear(); return false; }
    et.resize(static_cast<size_t>(want_mtp && hd.n_expert_layers >= kNumExpertLayers ? kNumExpertLayers : kNumLayers) * kNumExperts);
    return true;
}

namespace {
ExpertClassBudget budget_of(const std::vector<BFuzedExpertEntry>& et) {
    std::vector<uint64_t> sz(et.size(), 0);
    uint64_t max_s = 0;
    for (size_t g = 0; g < et.size(); ++g) {
        sz[g] = align4k(et[g].total_bytes);
        max_s = std::max(max_s, sz[g]);
    }
    return expert_class_budget_from_sizes(sz, max_s);
}
}  // namespace

bool read_expert_class_budget(const std::string& path, bool want_mtp, ExpertClassBudget& out) {
    std::vector<BFuzedExpertEntry> et;
    if (!read_expert_table(path, want_mtp, et)) return false;
    out = budget_of(et);
    return out.max_stride > 0;
}

CardInputs card_inputs(const EngineConfig& cfg, const ExpertClassBudget& experts, double free_gib, double pinned_gib, int prefill_chunk, bool exl3, int second_card) {
    CardInputs c;
    const bool mtp = cfg.draft_mode == SpecMode::MTP;
    const bool may_spill = (cfg.kv_hot_tokens > 0 || cfg.max_seq_len > 16384);
    c.acc_groups = (cfg.max_seq_len <= 65536) ? 64 : (free_gib >= 20.0 ? 1024 : 512);
    const double acc_gib = may_spill ? (static_cast<double>(c.acc_groups) * 132.0 / (1024.0 * 1024.0)) : 0.0;
    c.stage_gib = may_spill ? (std::max(0.075, 0.095 - 0.04 * (1.0 - kv_block_bytes(cfg.kv_dtype) / 8192.0)) + acc_gib)   // the decode stage holds 4,096 blocks: 0.095 for words
                            : 0.015;
    c.tables_gib = kPinnedVramPerGiB * pinned_gib;
    VramInputs& vin = c.in;
    vin.free_gib = free_gib;
    vin.desktop_margin_gib = MemPolicy{}.vram_margin_gib;
    vin.post_cache_gib = post_cache_reserve_gib(cfg) + c.stage_gib + c.tables_gib;   // + the batch window's rows past 8 (choose_batch_rows)
    vin.kappa_per_pinned_gib = 0.0;   // (the page tables are in post_cache_gib, bounded above)
    vin.slot_bytes = experts.max_stride;
    vin.avg_expert_bytes = experts.avg_bytes;
    vin.total_experts = (mtp ? kNumExpertLayers : kNumLayers) * kNumExperts;
    vin.n_kv_layers = mtp ? kKvLayersWithMtp : kQsaLayers;
    vin.kv_dtype = cfg.kv_dtype;
    vin.max_seq = cfg.max_seq_len;
    vin.draft_mode = static_cast<int>(cfg.draft_mode);
    vin.kv_policy = cfg.kv_policy;
    vin.kv_hot_tokens_override = cfg.kv_hot_tokens;
    vin.expert_floor_frac = cfg.expert_floor_frac;
    vin.pf_expert_floor = cfg.pf_expert_floor;
    vin.max_pf_chunk = prefill_chunk;
    return c;
}

// The window's buffers, the logits and the KV decode stage are sized for these rows (window_init, batch_round_rows).
void choose_batch_rows(CardInputs& card, const EngineConfig& cfg, bool exl3, int second_card) {
    card.batch_rows = plan_batch_rows(cfg, card.in, exl3, second_card, card.resident);
    card.in.post_cache_gib += batch_rows_extra_gib(cfg, card.batch_rows, true, exl3);
}

MustsResult vram_musts(const VramInputs& in, uint64_t free, uint64_t held, uint64_t cap) {
    VramInputs vi = in;
    vi.desktop_margin_gib = static_cast<double>(free > cap ? free - cap : 0) / kGiB;
    const VramPlan p = plan_vram(vi);
    const int must = vram_must_slots(vi, p);
    MustsResult m;
    const uint64_t slot_bytes = vi.slot_bytes ? vi.slot_bytes : 4513280ull;
    m.short_bytes = p.pool_slots >= must ? 0 : static_cast<uint64_t>(must - p.pool_slots) * slot_bytes;
    m.need_bytes = cap + m.short_bytes + held;
    char d[220];
    std::snprintf(d, sizeof(d), "%.1f GB for the weights that have to be there and the buffers, the rest for the fewest experts that work with --ctx-size %d (%d of them)", static_cast<double>(held) / kGiB, in.max_seq, must);
    m.detail = d;
    return m;
}

uint64_t spare_experts_ram(const ExpertClassBudget& cb, uint64_t stride, uint64_t pool_bytes, int spare_slots) {
    const uint64_t spare = static_cast<uint64_t>(std::max(spare_slots, 256)) * stride;
    if (cb.n_classes <= 1) return spare;
    const uint64_t scratch_b = 16ull * stride;
    const uint64_t avail_vram = pool_bytes > scratch_b ? pool_bytes - scratch_b : 0;
    const uint64_t surplus_b = avail_vram > cb.total_cls_bytes ? avail_vram - cb.total_cls_bytes : 0;
    return (spare > surplus_b ? spare - surplus_b : 0) + 64ull * stride;
}

MustsResult ram_musts(const RamNeeds& n, uint64_t cap, uint64_t pinned) {
    MustsResult m;
    const uint64_t pinned_need = n.experts + n.cold;
    m.need_bytes = pinned_need + n.other;
    const uint64_t short_total = cap >= m.need_bytes ? 0 : m.need_bytes - cap;
    const uint64_t short_pin = pinned >= pinned_need ? 0 : pinned_need - pinned;
    m.short_bytes = std::max(short_total, short_pin);
    char buf[240];
    std::snprintf(buf, sizeof(buf), "%.1f GB for the experts that have to be there, %.1f GB for long conversations, %.1f GB for the word table, caches and what comes later", static_cast<double>(n.experts) / kGiB,
                  static_cast<double>(n.cold) / kGiB, static_cast<double>(n.other) / kGiB);
    m.detail = buf;
    return m;
}

uint64_t experts_outside(const ExpertClassBudget& cb, uint64_t total, uint64_t pool_bytes, uint64_t second_card) {
    uint64_t out = 0;
    if (cb.n_classes <= 1) {
        const uint64_t vram_slots = cb.max_stride ? pool_bytes / cb.max_stride : 0;
        out = total > vram_slots ? total - vram_slots : 0;
    } else {
        const uint64_t scratch_b = 16ull * cb.max_stride;
        const uint64_t pool_b = pool_bytes > scratch_b ? pool_bytes - scratch_b : 0;
        if (pool_b >= cb.total_cls_bytes) return 0;
        const double f = cb.total_cls_bytes ? static_cast<double>(pool_b) / static_cast<double>(cb.total_cls_bytes) : 1.0;
        out = static_cast<uint64_t>(std::ceil((1.0 - f) * static_cast<double>(total)));
    }
    return out > second_card ? out - second_card : 0;
}

uint64_t experts_in_ram(const ExpertClassBudget& cb, uint64_t outside, uint64_t pool_bytes, int spare_slots, uint64_t cold, uint64_t other, const RamBudget& ram) {
    const uint64_t stride_b = cb.max_stride, exp_b = cb.avg_bytes ? cb.avg_bytes : stride_b;
    if (ram.cap == UINT64_MAX || exp_b == 0) return outside;
    const uint64_t pool_b = pool_bytes > 16ull * stride_b ? pool_bytes - 16ull * stride_b : 0;
    const uint64_t surplus_b = (cb.n_classes > 1 && pool_b > cb.total_cls_bytes) ? (pool_b - cb.total_cls_bytes) : 0;
    const uint64_t spare_raw = static_cast<uint64_t>(std::max(spare_slots, 256)) * stride_b;
    const uint64_t spare_need = cb.n_classes > 1 ? ((spare_raw > surplus_b ? spare_raw - surplus_b : 0) + 64ull * stride_b) : spare_raw;
    const uint64_t room_total = ram.cap > other ? ram.cap - other : 0;
    const uint64_t room = std::min(room_total, ram.pinned_cap);
    return std::min(room > cold + spare_need ? (room - cold - spare_need) / exp_b : 0, outside);
}

// ---------------------------------------------------------------------------------------------------------------------
// a start without the start
// ---------------------------------------------------------------------------------------------------------------------

bool read_start_sizes(const std::string& path, bool mtp, StartSizes& s) {
    std::vector<BFuzedExpertEntry> et;
    s.mtp = mtp;
    if (!read_ram_need_base(path, mtp, s.base) || !read_expert_table(path, mtp, et) || !probe_dense_raw(path, mtp, s.dense)) return false;
    s.experts = budget_of(et);
    s.expert_bytes = 0;
    for (const BFuzedExpertEntry& x : et) s.expert_bytes += x.total_bytes;
    s.exl3 = et.front().codec_id == kCodecBFuzedQ;
    return s.experts.max_stride > 0;
}

StartFacts start_facts(const EngineConfig& cfg) {
    StartFacts f;
    int here = 0, cards = 0, major = 0, minor = 0;
    cudaGetDevice(&here);
    card_free(f.card);
    if ((cfg.gpu_peer || cfg.gpu_auto.on) && cudaGetDeviceCount(&cards) == cudaSuccess && cards > 1 && cudaSetDevice(1) == cudaSuccess) card_free(f.second);
    cudaSetDevice(here);
    std::string note;
    if (!probe_host(here, f.host, note)) f.host = {};
    f.sm86 = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, here) == cudaSuccess && cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, here) == cudaSuccess && major == 8 && minor == 6;
    cudaGetLastError();
    return f;
}

namespace {
// What lies on the card beside the weights by the time the pool is sized: the kernels, the products' library, the states of a conversation, the logits, scratch.
constexpr uint64_t kBuffers = 330ull << 20;

uint64_t second_buffers(const EngineConfig& cfg) {
    return peer::PeerPlanInput{}.buffers_bytes + peer::PeerRows::device_bytes_for(std::max(kPrefillMaxChunk, std::min(cfg.prefill_chunk, cfg.max_seq_len)));
}

// The second card's part: how many experts it holds, when it is asked for or when two cards are predicted to be faster.
int second_card(const EngineConfig& cfg, const StartSizes& s, const StartFacts& f, int main_slots) {
    if ((!cfg.gpu_peer && !cfg.gpu_auto.on) || !f.second.total) return 0;
    peer::PeerPlanInput in;
    in.slot_bytes = s.experts.max_stride;
    in.buffers_bytes = second_buffers(cfg);
    const uint64_t free = free_by_both(f.second, 768ull << 20);
    in.peer.vram_free = cfg.peer_vram_spec.given ? std::min<uint64_t>(free, mem_spec_bytes(cfg.peer_vram_spec, f.second.total) + in.reserve_bytes) : free;
    const int room = std::min(peer::peer_room_slots(in), 40 * kNumExperts);
    if (cfg.gpu_peer) return room;
    peer::CardsInput c;
    c.total_experts = static_cast<int>(s.base.n_experts);
    c.avg_expert_bytes = static_cast<double>(s.experts.avg_bytes);
    c.main_experts = static_cast<double>(std::max(0, main_slots - 16)) * static_cast<double>(s.experts.max_stride) / c.avg_expert_bytes;
    c.main_gbps = cfg.gpu_auto.main_gbps, c.peer_gbps = cfg.gpu_auto.peer_gbps, c.link_gbps = cfg.gpu_auto.link_gbps;
    c.rows = cfg.draft_mode == SpecMode::DFLASH2 ? 8 : cfg.draft_mode == SpecMode::MTP ? 2 : 1;
    c.peer_experts = room;
    const peer::CardsPrediction p = peer::predict_cards(c);
    return !p.fits_one && p.use_two && room >= 16 ? room : 0;
}

}  // namespace

PlannedStart plan_start(const EngineConfig& asked, const StartSizes& s, const StartFacts& f) {
    PlannedStart r;
    EngineConfig cfg = asked;
    const MemPolicy policy = [&] { MemPolicy p; p.ram_reserve = cfg.ram_reserve_spec; return p; }();
    const uint64_t total = s.base.n_experts, reserve = static_cast<uint64_t>(kFullCardReserveGiB * kGiB);
    const int chunk = std::max(kPrefillMaxChunk, std::min(cfg.prefill_chunk, cfg.max_seq_len));

    // the card, when the dense weights are there: kept as they are stored, but on cards of compute capability 8.6, which read them faster decoded
    r.dense = s.dense.card_bytes;
    if (cfg.dense_raw || cfg.lora || (f.sm86 && cfg.draft_mode == SpecMode::DFLASH2 && s.dense.q_stored_bytes)) r.dense += s.dense.raw_bytes - std::min(s.dense.raw_bytes, s.dense.stored_bytes) + s.dense.hc_extra_bytes;
    r.held = r.dense + kBuffers + static_cast<uint64_t>(cfg.max_seq_len) * kQsaRotDim * sizeof(float) + cfg.vision_vram_bytes;
    CardFree left = f.card;
    left.own -= std::min(left.own, r.held), left.card -= std::min(left.card, r.held);
    r.free = free_by_both(f.card, reserve);
    const uint64_t free = free_by_both(left, reserve);

    const auto shorter = [&](PlannedStart::Short of, uint64_t bytes, const std::string& why) {
        r.fits = false, r.of = of, r.short_bytes = bytes, r.why = why;
        return r;
    };
    // the rows of a plan are those of a second card too: whether there is one follows from what the main one holds
    const double pinned = static_cast<double>(s.experts.total_cls_bytes) / kGiB + 4;
    int second = cfg.gpu_peer ? second_card(cfg, s, f, 0) : 0;
    CardInputs card = card_inputs(cfg, s.experts, static_cast<double>(free) / kGiB, pinned, chunk, s.exl3, second);
    if (!second && cfg.gpu_auto.on && (second = second_card(cfg, s, f, plan_vram(card.in).expert_slots_at_max)) > 0) {
        cfg.gpu_peer = true;
        card = card_inputs(cfg, s.experts, static_cast<double>(free) / kGiB, pinned, chunk, s.exl3, second);
    }

    // --vram, or what is free less a margin, against what cannot be done without. A drafter that finds no room beside it is left out.
    DeviceProbe dev;
    dev.free = free, dev.total = f.card.total;
    VramBudget budget;
    const auto resolved = [&](const VramInputs& in, std::string& err) {
        MemSpec spec = cfg.vram_spec;
        if (spec.given) {
            const uint64_t want = mem_spec_bytes(spec, dev.total);
            if (want <= r.held) {
                err = "--vram allows " + format_mem(want) + ", and the weights that have to be in VRAM and the buffers take " + format_mem(r.held) + ".";
                r.short_bytes = r.held - want;
                return false;
            }
            spec.percent = false;
            spec.value = static_cast<double>(want - r.held) / kGiB;
        }
        MustsResult last;
        const bool ok = resolve_vram(spec, dev, policy, [&](uint64_t cap) { return last = vram_musts(in, free, r.held, cap); }, budget, err);
        r.short_bytes = ok ? 0 : last.short_bytes;
        return ok;
    };
    std::string err, first;
    r.draft = cfg.draft_mode;
    bool ok = resolved(card.in, err);
    if (ok) {
        card.in.desktop_margin_gib = budget.margin_gib;
        choose_batch_rows(card, cfg, s.exl3, second);
        r.vram = plan_vram(card.in);
        ok = r.vram.pool_slots >= vram_must_slots(card.in, r.vram);
    }
    if (!ok && cfg.draft_mode != SpecMode::NONE) {
        first = err;
        const uint64_t lacks = r.short_bytes;
        cfg.draft_mode = SpecMode::NONE;
        card = card_inputs(cfg, s.experts, static_cast<double>(free) / kGiB, pinned, chunk, s.exl3, second);
        err.clear();
        if ((ok = resolved(card.in, err))) {
            if (!asked.draft_auto) return shorter(PlannedStart::Short::Vram, lacks, first);                           // somebody has chosen it: no start without it
            r.draft = SpecMode::NONE;
            card.in.desktop_margin_gib = budget.margin_gib;
            r.vram = plan_vram(card.in);
        }
    }
    if (!ok) return shorter(PlannedStart::Short::Vram, r.short_bytes, err.empty() ? first : err);
    r.behind = static_cast<uint64_t>((card.in.post_cache_gib - kFullCardReserveGiB) * kGiB);
    r.pool = static_cast<uint64_t>(r.vram.pool_slots) * s.experts.max_stride;
    if (cfg.vram_cache_gb > 0) r.pool = static_cast<uint64_t>(cfg.vram_cache_gb * kGiB);

    // RAM
    const uint64_t later = static_cast<uint64_t>(policy.ram_later_gib * kGiB);
    RamNeeds need;
    need.experts = spare_experts_ram(s.experts, s.experts.max_stride, r.pool, r.vram.spare_ram_slots);
    need.cold = static_cast<uint64_t>(r.vram.cold_kv_ram_max_gib * kGiB);
    need.other = s.base.embed_bytes + static_cast<uint64_t>(cfg.ple_cache_rows) * kPleRowBytes + (512ull << 20) + cfg.vision_host_bytes + later;
    r.ram_other = need.other, r.ram_cold = need.cold, r.ram_spare = need.experts;
    if (f.host.total) {
        MustsResult last;
        if (!resolve_ram(cfg.ram_spec, f.host, policy, [&](uint64_t cap, uint64_t locked) { return last = ram_musts(need, cap, locked); }, r.ram, err)) {
            r.locked = need.experts + need.cold > f.host.pin_room && need.experts + need.cold - f.host.pin_room >= last.short_bytes;
            return shorter(PlannedStart::Short::Ram, last.short_bytes, err);
        }
    } else {
        r.ram.cap = r.ram.pinned_cap = UINT64_MAX;
    }

    const uint64_t outside = experts_outside(s.experts, total, r.pool, static_cast<uint64_t>(second));
    r.in_ram = experts_in_ram(s.experts, outside, r.pool, r.vram.spare_ram_slots, need.cold, need.other, r.ram);
    r.in_file = outside - r.in_ram;
    if (r.in_file && s.experts.n_classes > 1) {               // while experts are read from the file, every size of slot keeps some places free for them (ExpertCache::load_exclusive)
        const uint64_t floors = 256 * s.experts.max_stride + 64 * static_cast<uint64_t>(s.experts.n_classes - 1) * s.experts.avg_bytes, fewer = std::min(r.in_ram, floors / s.experts.avg_bytes);
        r.in_ram -= fewer, r.in_file += fewer;
        r.ram_spare += fewer * s.experts.avg_bytes;
    }
    if (r.in_file && cfg.draft_auto && r.draft != SpecMode::NONE) {
        EngineConfig plain = asked;
        plain.draft_mode = SpecMode::NONE;
        plain.draft_auto = false;
        r = plan_start(plain, s, f);
        r.draft_reads_file = true;
        return r;
    }
    r.on_second = std::min<uint64_t>(static_cast<uint64_t>(second), total - outside);
    r.second_held = second ? static_cast<uint64_t>(second) * s.experts.max_stride + second_buffers(cfg) : 0;
    r.on_card = total - outside - r.on_second;
    r.fits = true;
    return r;
}

int auto_context(const EngineConfig& cfg, const StartSizes& s, const StartFacts& f) {
    constexpr int kShort = kAutoContexts[std::size(kAutoContexts) - 1];
    const auto with = [&](int context, const StartFacts& facts) {
        EngineConfig c = cfg;
        c.max_seq_len = context;
        return plan_start(c, s, facts);
    };
    const PlannedStart least = with(kShort, f);
    if (!least.fits) return kShort;
    // The figures are estimates: a longer one has to fit with a gigabyte less of RAM, so that a start that finds a little less than was thought still reads nothing more from the file.
    StartFacts careful = f;
    for (uint64_t* const free : {&careful.host.avail_phys, &careful.host.avail_commit}) *free -= std::min<uint64_t>(*free, 1ull << 30);
    for (const int context : kAutoContexts) {
        const PlannedStart p = context == kShort ? least : with(context, careful);
        if (p.fits && p.in_file <= least.in_file && p.draft == least.draft) return context;
    }
    return kShort;
}

}  // namespace bfuzed
