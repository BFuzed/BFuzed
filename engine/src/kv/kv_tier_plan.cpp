#include "kv/kv_tier_plan.hpp"

#include <algorithm>

#include "memory/vram_budget.hpp"

namespace bfuzed {
KvTierGeometry kv_tier_geometry(uint64_t sb, const KvTierConfig& c) {
    KvTierGeometry g;
    g.slot_bytes = sb;
    g.n_layers = c.n_layers > 0 ? c.n_layers : kQsaLayers;
    g.max_seq = std::max(64, c.max_seq);
    g.block_bytes = kv_block_bytes_layer_host(c.kv_dtype);
    g.page64_bytes = kv_page64_bytes_layer_host(c.kv_dtype);
    g.pages_per_slot = std::max(1, kv_hot_pages_per_slot(c.kv_dtype, sb));
    const int tpi = std::max(4, kv_indexer_tokens_per_slot(sb, g.n_layers));
    g.idx_bps = tpi / 4;
    g.max_blocks = (g.max_seq + 3) / 4;
    g.max_pg64 = (g.max_seq + kKvPageTokens - 1) / kKvPageTokens;
    g.max_idx_slots = (g.max_blocks + g.idx_bps - 1) / g.idx_bps;

    // Partition Hot-KV slots between Ring (64-tok pages) and optional Policy-2 Selection-LRU (4-tok blocks).
    const int n_L = g.n_layers;
    const int total_hot_slots = std::max(1, c.hot_kv_slots);
    g.lru_bps = std::max(1, static_cast<int>(sb / static_cast<uint64_t>(g.block_bytes)));
    if (c.policy == 2 && !c.all_vram_fits) {
        int ring_tok_want = 8192 + 16384;   // 8K sinks + 16K ring
        if (c.hot_kv_tokens_cap > 0) {
            ring_tok_want = std::min(ring_tok_want, std::max(128, (c.hot_kv_tokens_cap / 2 / 64) * 64));
        }
        const int ring_pg_want = (ring_tok_want + 63) / 64;
        int b_ring_need = std::max(1, static_cast<int>((static_cast<int64_t>(ring_pg_want) * n_L + g.pages_per_slot - 1) / g.pages_per_slot));
        // On tight budgets (e.g. 16 GB cards), cap ring at ~2/3 of hot slots so Policy-2 Selection-LRU stays active.
        if (b_ring_need >= total_hot_slots && total_hot_slots >= 4) {
            b_ring_need = std::max(1, (total_hot_slots * 2) / 3);
        }
        if (total_hot_slots > b_ring_need) {
            g.b_ring_slots = b_ring_need;
            g.b_lru_slots = total_hot_slots - g.b_ring_slots;
            g.lru_cap = std::min(65534, static_cast<int>((static_cast<int64_t>(g.b_lru_slots) * g.lru_bps) / n_L));
            if (c.hot_kv_tokens_cap > 0) {
                const int cap_blks = std::max(64, (c.hot_kv_tokens_cap - ring_pg_want * 64) / 4);
                g.lru_cap = std::min(g.lru_cap, cap_blks);
                // a capped LRU uses only the slots its blocks fill: the rest of the budget would be taken from the pool and never touched
                const int used_slots = static_cast<int>((static_cast<int64_t>(g.lru_cap) * n_L + g.lru_bps - 1) / g.lru_bps);
                g.b_lru_slots = std::max(1, std::min(g.b_lru_slots, used_slots));
            }
        } else {
            g.b_ring_slots = total_hot_slots;
            g.b_lru_slots = 0;
            g.lru_cap = 0;
        }
    } else {
        g.b_ring_slots = total_hot_slots;
        g.b_lru_slots = 0;
        g.lru_cap = 0;
    }

    g.hot_pg64_cap = static_cast<int>((static_cast<int64_t>(g.b_ring_slots) * g.pages_per_slot) / n_L);
    if (c.hot_kv_tokens_cap > 0) {
        const int cap_pg = (g.b_lru_slots > 0) ? std::max(2, ((c.hot_kv_tokens_cap / 2) + 63) / 64)
                                               : std::max(2, (c.hot_kv_tokens_cap + 63) / 64);
        g.hot_pg64_cap = std::min(g.hot_pg64_cap, cap_pg);
    }
    if (g.hot_pg64_cap < 2) g.hot_pg64_cap = 2;
    g.sink_pg64 = std::min(8192 / kKvPageTokens, g.hot_pg64_cap / 2);
    g.ring_pg64 = std::max(1, g.hot_pg64_cap - g.sink_pg64);
    g.can_spill = !c.all_vram_fits || (g.max_pg64 > g.hot_pg64_cap);
    return g;
}

KvTierDemand kv_tier_demand(const KvTierGeometry& g, int need_tokens) {
    KvTierDemand d;
    if (need_tokens <= 0) return d;
    const int n_L = g.n_layers;
    const int clamped = std::min(need_tokens, g.max_seq);
    const int need_blocks = (clamped + 3) / 4;
    d.idx_slots = (need_blocks + g.idx_bps - 1) / g.idx_bps;
    const int need_pg64 = (clamped + kKvPageTokens - 1) / kKvPageTokens;
    auto slots_of_pages = [&](int64_t pages) { return static_cast<int>((pages + g.pages_per_slot - 1) / g.pages_per_slot); };
    if (need_pg64 <= g.hot_pg64_cap) {   // fits in the Hot-KV pages: no spill, no LRU, no cold slab
        d.hot_slots = std::min(g.b_ring_slots, slots_of_pages(static_cast<int64_t>(need_pg64) * n_L));
        return d;
    }
    d.hot_slots = std::min(g.b_ring_slots, slots_of_pages(static_cast<int64_t>(g.hot_pg64_cap) * n_L));
    d.lru_slots = g.b_lru_slots;
    d.cold_pages = need_pg64 - g.hot_pg64_cap;
    const uint64_t raw = static_cast<uint64_t>(d.cold_pages) * static_cast<uint64_t>(n_L) * static_cast<uint64_t>(g.page64_bytes);
    d.cold_bytes = ((raw + kKvColdSlabBytes - 1) / kKvColdSlabBytes + 1) * kKvColdSlabBytes;
    return d;
}

bool kv_hot_division(const std::vector<KvHotAsk>& asks, int budget, std::vector<int>& caps) {
    caps.clear();
    const size_t n = asks.size();
    // what every slot is sure to get: a fixed cap as it is, else its floor (or its need when that is smaller)
    auto least = [](const KvHotAsk& a) { return a.fixed >= 0 ? a.fixed : std::min(std::max(0, a.need), std::max(0, a.floor)); };
    int64_t sure = 0, wanted = 0;
    for (const KvHotAsk& a : asks) {
        sure += least(a);
        wanted += a.fixed >= 0 ? a.fixed : std::max(0, a.need);
    }
    if (sure > budget) return false;
    caps.resize(n);
    if (wanted <= budget) {   // the needs fit: everybody gets its need
        for (size_t i = 0; i < n; ++i) caps[i] = asks[i].fixed >= 0 ? asks[i].fixed : std::max(0, asks[i].need);
        return true;
    }
    // the highest common level whose caps fit: cap(level) = min(need, max(least, level)) grows with the level
    auto cap_at = [&](const KvHotAsk& a, int level) { return a.fixed >= 0 ? a.fixed : std::min(std::max(0, a.need), std::max(least(a), level)); };
    auto total_at = [&](int level) {
        int64_t t = 0;
        for (const KvHotAsk& a : asks) t += cap_at(a, level);
        return t;
    };
    int lo = 0, hi = 0;
    for (const KvHotAsk& a : asks) hi = std::max(hi, std::max(0, a.need));
    while (lo < hi) {   // total_at(lo) <= budget always holds (total_at(0) == sure)
        const int mid = lo + (hi - lo + 1) / 2;
        if (total_at(mid) <= budget) lo = mid;
        else hi = mid - 1;
    }
    int64_t left = budget - total_at(lo);
    for (size_t i = 0; i < n; ++i) caps[i] = cap_at(asks[i], lo);
    // the remainder of the integer level: one pool slot each to the slots still below their need that sit at the level, in slot order
    for (size_t i = 0; i < n && left > 0; ++i) {
        const KvHotAsk& a = asks[i];
        if (a.fixed >= 0 || caps[i] >= a.need || caps[i] != lo) continue;
        ++caps[i];
        --left;
    }
    return true;
}

int kv_hot_need(uint64_t slot_bytes, const KvTierConfig& base, int tokens) {
    const KvTierDemand d = kv_tier_demand(kv_tier_geometry(slot_bytes, base), tokens);
    return d.hot_slots + d.lru_slots;
}

KvTierConfig kv_config_for_cap(const KvTierConfig& base, int cap, int need) {
    if (cap >= need) return base;
    KvTierConfig c = base;
    c.hot_kv_slots = std::max(1, cap);
    c.all_vram_fits = false;
    return c;
}

KvShare kv_share_hot(uint64_t slot_bytes, const KvTierConfig& base, const std::vector<KvShareSlot>& slots, int64_t room, int limit) {
    KvShare r;
    const KvTierGeometry gb = kv_tier_geometry(slot_bytes, base);
    std::vector<KvHotAsk> asks;
    int64_t fixed_hot = 0;
    for (const KvShareSlot& s : slots) {
        const int need = kv_hot_need(slot_bytes, base, s.tokens);
        const int fixed = kv_tier_demand(gb, s.tokens).idx_slots + s.state_slots;
        KvHotAsk a;
        a.need = need;
        a.floor = std::min(need, kKvMinHotSlots);
        if (!s.divisible) {
            a.fixed = need;
            fixed_hot += need;
        }
        asks.push_back(a);
        r.need.push_back(need);
        r.fixed.push_back(fixed);
        room += s.held - fixed;
    }
    if (limit > 0) room = std::min<int64_t>(room, fixed_hot + limit);
    if (!kv_hot_division(asks, static_cast<int>(std::clamp<int64_t>(room, 0, 1 << 30)), r.cap)) return r;
    for (size_t i = 0; i < slots.size(); ++i) {
        const KvTierGeometry gc = kv_tier_geometry(slot_bytes, kv_config_for_cap(base, r.cap[i], r.need[i]));
        int reserved = r.fixed[i] + r.cap[i];
        uint64_t cold = 0;
        if (slots[i].now_tokens >= 0) {   // what it must back now under its cap: its indexer, its state, its hot pages and their cold rest
            const int now = std::min(slots[i].now_tokens, slots[i].tokens);
            const KvTierDemand d = kv_tier_demand(gc, now);
            reserved = kv_tier_demand(gb, now).idx_slots + slots[i].state_slots + std::min(r.cap[i], d.hot_slots + d.lru_slots);
            cold = d.cold_bytes;
        } else {
            cold = kv_tier_demand(gc, slots[i].tokens).cold_bytes;
        }
        r.reserved.push_back(reserved);
        r.promised += std::max(0, reserved - slots[i].held);
        r.yield += std::max(0, slots[i].held - reserved);
        r.cold.push_back(cold);
        r.cold_total += cold;
    }
    r.ok = true;
    return r;
}

}  // namespace bfuzed
