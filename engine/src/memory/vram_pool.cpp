// One VRAM pool of equal slots, shared by expert slots and KV/indexer slots (memory/vram_pool.hpp).
// Taken slot p lives in expert slot (slot_count - 1 - p): the KV side is always the tail of the pool, so every victim scan
// stops at the first KV slot. A valuable expert found in a tail slot moves down; the least valuable one leaves.
#include "memory/vram_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>

#include "cache/pool_state.hpp"
#include "expert_cache.hpp"
#include "kv/kv_tiers.hpp"
#include "kv/paged_kv.hpp"
#include "memory/slot_ledger.hpp"
#include "memory/vram_kernels.hpp"
#include "memory/vmm.hpp"
#include "memory/vmm_arena.hpp"

namespace bfuzed {
namespace {
constexpr int kMinExpertSlots = 64;   // the planner's floor (cache/pool_state.hpp: pool_supported)
constexpr int kRamMargin = 64;        // reclaimable RAM slots that must stay free for evictions in flight

// The KV side's room: the pages whose experts the reclaimable RAM slots can take (exact per size class), less the prefill lease's reserve. The
// lease's pages sit right below the KV's, so the per-class check of KV + lease together is the check of `pages + reserve` pages.
int kv_room(const ExpertCache& c, int mapped_pg, int lease_reserve) {
    return std::max(0, c.max_kv_pages_for(mapped_pg, kMinExpertSlots, kRamMargin) - std::max(0, lease_reserve));
}
}  // namespace

struct VramPool::Impl {
    ExpertCache* cache = nullptr;
    KvTierManager* tier_mgr = nullptr;
    std::function<void()> on_begin;
    std::function<void()> on_end;
    int dtype = 0;
    int tpp = 0;
    int max_pages = 0;
    int floor_slots = 0;
    int lease_reserve = 0;                 // reclaimable RAM slots kept for the prefill workspace lease (set_lease_reserve)
    uint64_t page_bytes = 0;
    uint8_t** d_table = nullptr;
    SlotLedger ledger;
    OwnerId own = 0;                       // the pool's own owner, for a pool without a manager
    OwnerId primary = 0;                   // the attached manager's owner (else `own`)
    std::map<OwnerId, PoolRelocatable*> holders;
    FixedArena fixed;                      // segmented pool: the slots of Fixed owners
    bool fixed_open = false;
    std::map<OwnerId, std::vector<uint8_t*>> fixed_pieces;
};

VramPool::VramPool() = default;

VramPool::~VramPool() {
    if (impl_) {
        if (impl_->d_table) cudaFree(impl_->d_table);
        delete impl_;
    }
}

bool VramPool::init(ExpertCache& cache, int kv_dtype, std::string& err, int n_layers) {
    if (!cache.device_capable() || !pool_supported(cache.device_view())) {
        err = "VramPool: needs the device-resident expert cache";
        return false;
    }
    if (!impl_) impl_ = new Impl;
    Impl& m = *impl_;
    if (m.d_table) { cudaFree(m.d_table); m.d_table = nullptr; }
    m.cache = &cache;
    m.tier_mgr = nullptr;
    m.dtype = kv_dtype;
    m.page_bytes = cache.slot_bytes();
    m.tpp = kv_tokens_per_page(kv_dtype, m.page_bytes, n_layers);
    cache.set_kv_reserved_slots(0);
    m.max_pages = kv_room(cache, cache.mapped_pages(), m.lease_reserve);
    m.ledger = SlotLedger(m.max_pages);
    m.holders.clear();
    m.own = m.ledger.create_owner("pool", Placement::Movable);
    m.primary = m.own;
    if (m.tpp < 4) { err = "VramPool: a slot is too small for one KV page"; return false; }
    const size_t tbl_cap = static_cast<size_t>(std::max(cache.capacity_slots(), cache.capacity_pages()));
    if (cudaMalloc(&m.d_table, tbl_cap * sizeof(uint8_t*)) != cudaSuccess) {
        err = "VramPool: page table allocation failed";
        return false;
    }
    cudaMemset(m.d_table, 0, tbl_cap * sizeof(uint8_t*));
    return true;
}

void VramPool::attach_tier_manager(KvTierManager* mgr, OwnerId owner) {
    if (!impl_) return;
    impl_->tier_mgr = mgr;
    impl_->primary = mgr && owner ? owner : impl_->own;
}

uint64_t VramPool::page_bytes() const { return impl_ ? impl_->page_bytes : 0; }
int VramPool::kv_pages() const { return impl_ ? impl_->ledger.taken() : 0; }
int VramPool::taken_slots() const { return impl_ ? impl_->ledger.taken() : 0; }
int VramPool::max_slots() const { return impl_ ? impl_->max_pages : 0; }
int VramPool::free_slots() const { return impl_ ? impl_->ledger.free_slots() : 0; }

int VramPool::grantable_slots() const {
    if (!impl_ || !impl_->cache) return 0;
    const Impl& m = *impl_;
    const int free = m.ledger.free_slots();
    const int holes = m.ledger.holes();   // slots below the high-water mark: no expert leaves for them
    if (free <= holes) return free;
    ExpertCache& c = *m.cache;
    const int P = c.mapped_pages();
    const int old_hw = m.ledger.high_water();
    const int old_na = c.expert_slots();
    const int floor_na = std::max(kMinExpertSlots, c.min_class_floor());
    if (old_na <= floor_na) return holes;
    const int lowest = c.lowest_evictable_slot(old_na, floor_na, 0);   // acquire_slots' own check (margin 0)
    auto expert_end = [&](int count) {
        const int new_hw = old_hw + std::max(0, count - holes);
        return new_hw > old_hw ? c.slots_in_prefix(static_cast<uint64_t>(std::max(0, P - new_hw)) * m.page_bytes) : old_na;
    };
    int lo = holes, hi = free;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (expert_end(mid) >= lowest) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}
int VramPool::slots_of(OwnerId owner) const { return impl_ ? impl_->ledger.slots_of(owner) : 0; }

OwnerId VramPool::create_owner(const std::string& tag, Placement placement, PoolRelocatable* holder) {
    if (!impl_) return 0;
    const OwnerId id = impl_->ledger.create_owner(tag, placement);
    if (holder) impl_->holders[id] = holder;
    return id;
}

void VramPool::destroy_owner(OwnerId owner) {
    if (!impl_ || owner == 0) return;
    if (impl_->fixed_open) {
        auto it = impl_->fixed_pieces.find(owner);
        if (it != impl_->fixed_pieces.end()) { impl_->fixed.free_pieces(it->second); impl_->fixed_pieces.erase(it); }
    }
    impl_->ledger.release_owner(owner);
    impl_->ledger.destroy_owner(owner);
    impl_->holders.erase(owner);
    if (impl_->primary == owner) impl_->primary = impl_->own;
}

bool VramPool::merge_owner(OwnerId from, OwnerId to) {
    if (!impl_) return false;
    std::string err;
    return impl_->ledger.merge_owner(from, to, err);
}

bool VramPool::acquire_slots(OwnerId owner, int count, std::vector<uint8_t*>& out_ptrs, cudaStream_t s, std::string& err) {
    out_ptrs.clear();
    if (count <= 0) return true;
    if (!impl_ || !impl_->cache) { err = "VramPool::acquire_slots: not initialised"; return false; }
    Impl& m = *impl_;
    if (!m.ledger.has_owner(owner)) { err = "VramPool::acquire_slots: unknown owner"; return false; }
    if (m.cache->segmented() && m.ledger.placement(owner) == Placement::Fixed) return acquire_fixed(owner, count, out_ptrs, s, err);
    const int need = m.ledger.taken() + count;
    if (need > m.max_pages) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "VramPool::acquire_slots: need %d total slots (have %d, +%d), max %d (expert slots %d, RAM spares %d)",
                      need, m.ledger.taken(), count, m.max_pages, m.cache->slot_count(), m.cache->ram_spares_at_load());
        err = buf;
        return false;
    }
    ExpertCache& c = *m.cache;
    if (c.workspace_borrowed()) {
        err = "VramPool::acquire_slots: a prefill workspace is borrowed (grow KV before borrow_tail)";
        return false;
    }
    struct Guard {
        Impl& m;
        Guard(Impl& mm) : m(mm) { if (m.on_begin) m.on_begin(); }
        ~Guard() { if (m.on_end) m.on_end(); }
    } guard(m);

    ExpertCache::LayoutWrite lw(c);
    if (!c.enter_device_mode()) { err = "VramPool::acquire_slots: cannot enter device mode"; return false; }
    // Pre-check floor and live per-class RAM spares BEFORE mutating the ledger or taking any expert slot.
    const int old_hw = m.ledger.high_water();
    const int new_hw = old_hw + std::max(0, count - m.ledger.holes());
    const int P = c.mapped_pages();
    const int old_na = c.expert_slots();
    const int new_na = new_hw > old_hw ? c.slots_in_prefix(static_cast<uint64_t>(std::max(0, P - new_hw)) * m.page_bytes) : old_na;
    if (new_hw > old_hw) {
        if (new_na < std::max(kMinExpertSlots, c.min_class_floor())) {
            err = "VramPool::acquire_slots: growing KV would cross the expert size-class floor";
            return false;
        }
        if (new_na < old_na && !c.can_evict_slots_dev(new_na, old_na, 0)) {
            err = "VramPool::acquire_slots: not enough reclaimable RAM spares for the evicted expert slots";
            return false;
        }
    }
    std::vector<int> pos;
    int grown_from = 0;
    if (!m.ledger.acquire(owner, count, pos, grown_from, err)) return false;
    const DeviceCacheView& v = c.device_view();
    out_ptrs.reserve(pos.size());
    for (int s_idx = old_na - 1; s_idx >= new_na; --s_idx) launch_kv_take_slot(v, s_idx, new_na, s);
    for (int p : pos) out_ptrs.push_back(c.page_ptr(p));
    if (m.ledger.high_water() > grown_from) {
        c.set_active_slots(new_na, m.ledger.high_water());
        if (new_na < old_na) pool_rescan(c.device_view(), s);
    }
    cudaError_t ce = cudaGetLastError();
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) {
        err = std::string("VramPool::acquire_slots: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void VramPool::release_owner(OwnerId owner, cudaStream_t s) {
    if (impl_ && impl_->fixed_open) {   // the pieces of a Fixed owner of a segmented pool: free them (the segments stay with the arena until a lend asks for them)
        auto it = impl_->fixed_pieces.find(owner);
        if (it != impl_->fixed_pieces.end()) {
            cudaStreamSynchronize(s);
            impl_->fixed.free_pieces(it->second);
            impl_->fixed_pieces.erase(it);
            return;
        }
    }
    if (!impl_ || !impl_->cache || impl_->ledger.slots_of(owner) == 0) return;
    Impl& m = *impl_;
    ExpertCache& c = *m.cache;
    struct Guard {
        Impl& m;
        Guard(Impl& mm) : m(mm) { if (m.on_begin) m.on_begin(); }
        ~Guard() { if (m.on_end) m.on_end(); }
    } guard(m);

    ExpertCache::LayoutWrite lw(c);
    const int old_high = m.ledger.high_water();
    m.ledger.release_owner(owner);
    if (!m.tier_mgr && m.d_table && owner == m.own) {
        launch_kv_page_table(m.d_table, 0, old_high, nullptr, 0, s);
    }
    // everything goes back once nobody holds a slot; otherwise only a block of trailing free slots (no thrash between sequences)
    const int returned = m.ledger.trim(m.ledger.taken() == 0 ? 0 : 16);
    if (returned > 0) {
        const int new_na = c.slots_in_prefix(static_cast<uint64_t>(std::max(0, c.mapped_pages() - m.ledger.high_water())) * m.page_bytes);
        c.set_active_slots(new_na, m.ledger.high_water());
        if (c.in_device_mode()) {
            launch_pool_set_active(c.device_view(), new_na, s);
            pool_rescan(c.device_view(), s);
        }
    }
    cudaStreamSynchronize(s);
}

int VramPool::release_slots(OwnerId owner, const std::vector<uint8_t*>& slot_ptrs, cudaStream_t s) {
    if (!impl_ || !impl_->cache || slot_ptrs.empty() || impl_->ledger.slots_of(owner) == 0) return 0;
    Impl& m = *impl_;
    if (m.fixed_open && m.fixed_pieces.count(owner) != 0) return 0;   // a Fixed owner of a segmented pool holds arena pieces, not tail slots
    ExpertCache& c = *m.cache;
    struct Guard {
        Impl& m;
        Guard(Impl& mm) : m(mm) { if (m.on_begin) m.on_begin(); }
        ~Guard() { if (m.on_end) m.on_end(); }
    } guard(m);

    ExpertCache::LayoutWrite lw(c);
    // the positions of the named slots among the owner's (an address names one position: page_ptr is one-to-one over the mapped pages)
    std::vector<uint8_t*> want(slot_ptrs);
    std::sort(want.begin(), want.end());
    std::vector<int> pos;
    for (int p = 0; p < m.ledger.high_water(); ++p)
        if (m.ledger.owner_at(p) == owner && std::binary_search(want.begin(), want.end(), c.page_ptr(p))) pos.push_back(p);
    const int n = m.ledger.release_positions(owner, pos);
    // as release_owner: everything goes back once nobody holds a slot, otherwise only a block of trailing free slots; holes stay for reuse
    const int returned = m.ledger.trim(m.ledger.taken() == 0 ? 0 : 16);
    if (returned > 0) {
        const int new_na = c.slots_in_prefix(static_cast<uint64_t>(std::max(0, c.mapped_pages() - m.ledger.high_water())) * m.page_bytes);
        c.set_active_slots(new_na, m.ledger.high_water());
        if (c.in_device_mode()) {
            launch_pool_set_active(c.device_view(), new_na, s);
            pool_rescan(c.device_view(), s);
        }
    }
    cudaStreamSynchronize(s);
    return n;
}

void VramPool::set_floor_slots(int n) { if (impl_) impl_->floor_slots = n; }
void VramPool::set_lease_reserve(int slots) {
    if (!impl_ || !impl_->cache) return;
    Impl& m = *impl_;
    m.lease_reserve = std::max(0, slots);
    m.max_pages = std::max(m.ledger.taken(), kv_room(*m.cache, m.cache->mapped_pages(), m.lease_reserve));
    m.ledger.set_max_slots(m.max_pages);
}
int VramPool::segments_total() const {
    if (!impl_ || !impl_->cache || !impl_->cache->segmented()) return 0;
    return impl_->cache->arena().segments() - (impl_->fixed_open ? impl_->fixed.segments_attached() : 0);   // what the pool itself could map
}
int VramPool::segments_mapped() const {
    if (!impl_ || !impl_->cache || !impl_->cache->segmented()) return 0;
    VmmArena& a = impl_->cache->arena();
    int n = 0;
    while (n < a.segments() && a.is_mapped(n)) ++n;
    return n;
}

namespace {
// Tells every Movable owner which of its slots moved. `from` / `to` are expert-slot bases; one call per owner.
void notify_moves(const std::map<OwnerId, PoolRelocatable*>& holders, const std::map<OwnerId, std::vector<SlotMove>>& by_owner, cudaStream_t s) {
    for (const auto& kv : by_owner) {
        auto it = holders.find(kv.first);
        if (it != holders.end() && it->second) it->second->on_slots_moved(kv.second.data(), static_cast<int>(kv.second.size()), s);
    }
}
}  // namespace

int VramPool::holes() const { return impl_ ? impl_->ledger.holes() : 0; }

bool VramPool::compact(cudaStream_t s, int& moved, int& returned, std::string& err) {
    moved = returned = 0;
    if (!impl_ || !impl_->cache) { err = "VramPool::compact: not initialised"; return false; }
    Impl& m = *impl_;
    ExpertCache& c = *m.cache;
    if (m.ledger.holes() == 0) return true;   // packed already (trailing free slots of a packed region went back with their release)
    if (c.workspace_borrowed()) { err = "VramPool::compact: a prefill workspace is lent out"; return false; }
    auto movable = [&](OwnerId o) {
        if (m.ledger.placement(o) != Placement::Movable) return false;
        auto it = m.holders.find(o);
        return it != m.holders.end() && it->second != nullptr;
    };
    SlotLedger::ResizePlan plan;
    m.ledger.plan_compact(plan, movable);
    struct Guard {
        Impl& m;
        Guard(Impl& mm) : m(mm) { if (m.on_begin) m.on_begin(); }
        ~Guard() { if (m.on_end) m.on_end(); }
    } guard(m);
    ExpertCache::LayoutWrite lw(c);
    if (!c.enter_device_mode()) { err = "VramPool::compact: cannot enter device mode"; return false; }
    cudaError_t ce = cudaSuccess;
    if (!plan.moves.empty()) {
        // a move's source is past the packed size and its target a hole before it: no copy reads a slot another one writes
        std::map<OwnerId, std::vector<SlotMove>> by_owner;
        for (const auto& mv : plan.moves) {
            uint8_t* from = c.page_ptr(mv.from);
            uint8_t* to = c.page_ptr(mv.to);
            cudaMemcpyAsync(to, from, m.page_bytes, cudaMemcpyDeviceToDevice, s);
            by_owner[m.ledger.owner_at(mv.from)].push_back(SlotMove{from, to});
        }
        ce = cudaStreamSynchronize(s);
        if (ce != cudaSuccess) { err = std::string("VramPool::compact: ") + cudaGetErrorString(ce); return false; }
        notify_moves(m.holders, by_owner, s);
        m.ledger.apply_compact(plan);
        moved = static_cast<int>(plan.moves.size());
    }
    returned = m.ledger.trim(0);
    if (returned > 0) {
        const int new_na = c.slots_in_prefix(static_cast<uint64_t>(std::max(0, c.mapped_pages() - m.ledger.high_water())) * m.page_bytes);
        c.set_active_slots(new_na, m.ledger.high_water());
        if (c.in_device_mode()) {
            launch_pool_set_active(c.device_view(), new_na, s);
            pool_rescan(c.device_view(), s);
        }
    }
    ce = cudaGetLastError();
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) { err = std::string("VramPool::compact: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool VramPool::lend_segments(int count, cudaStream_t s, ResizeResult& out, std::string& err) {
    out = ResizeResult{};
    if (!impl_ || !impl_->cache) { err = "VramPool::lend_segments: not initialised"; return false; }
    Impl& m = *impl_;
    ExpertCache& c = *m.cache;
    if (!c.segmented()) { err = "the pool is not segmented (--dynamic-vram)"; return false; }
    if (c.workspace_borrowed()) { err = "a prefill workspace is lent out"; return false; }
    struct Guard {
        Impl& m;
        Guard(Impl& mm) : m(mm) { if (m.on_begin) m.on_begin(); }
        ~Guard() { if (m.on_end) m.on_end(); }
    } guard(m);
    ExpertCache::LayoutWrite lw(c);
    int freed = 0;
    if (m.fixed_open) {   // idle segments of the fixed arena go first: nothing lives in them, nothing has to move
        cudaDeviceSynchronize();
        VmmArena::Handle h = 0;
        while (freed < count && m.fixed.detach_top(h)) { vmm::release_handle(h); ++freed; }
    }
    if (freed >= count) { out.segments = freed; return true; }
    ResizeResult r;
    if (!lend_core(count - freed, s, r, err, nullptr)) {
        if (freed == 0) return false;
        err.clear();
        out.segments = freed;
        return true;
    }
    out = r;
    out.segments += freed;
    return true;
}

bool VramPool::lend_core(int count, cudaStream_t s, ResizeResult& out, std::string& err, std::vector<unsigned long long>* keep) {
    out = ResizeResult{};
    if (!impl_ || !impl_->cache) { err = "VramPool::lend_segments: not initialised"; return false; }
    Impl& m = *impl_;
    ExpertCache& c = *m.cache;
    if (!c.segmented()) { err = "the pool is not segmented (--dynamic-vram)"; return false; }
    if (c.workspace_borrowed()) { err = "a prefill workspace is lent out"; return false; }
    VmmArena& a = c.arena();
    const int mapped = segments_mapped();
    if (count <= 0 || count > mapped) { err = "no such number of mapped segments"; return false; }
    const uint64_t stride = m.page_bytes;
    const uint64_t new_prefix = std::min(a.seg_offset(mapped - count), c.pool_bytes());
    const int P = c.mapped_pages();
    const int P2 = static_cast<int>(std::min<uint64_t>(new_prefix / stride, static_cast<uint64_t>(P)));
    const int n = P - P2;
    if (P2 < m.floor_slots) { err = "the pool would fall under the slots the configuration needs"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    if (!c.enter_device_mode()) { err = "cannot enter device mode"; return false; }
    SlotLedger::ResizePlan plan;
    const int old_na = c.expert_slots();
    int new_na = old_na;
    if (n > 0) {
        m.ledger.plan_lend(n, plan);
        for (const auto& mv : plan.moves) {
            const OwnerId o = m.ledger.owner_at(mv.from);
            auto it = m.holders.find(o);
            if (it == m.holders.end() || !it->second) { err = "slots of an owner that cannot be moved are in the way"; return false; }
        }
        const uint64_t new_ab = static_cast<uint64_t>(std::max(0, P2 - plan.new_high_water)) * stride;
        new_na = c.slots_in_prefix(new_ab);
        if (new_na < std::max(kMinExpertSlots, c.min_class_floor())) {
            err = "the pool would fall under the expert size-class floor";
            return false;
        }
        if (new_na < old_na && !c.can_evict_slots_dev(new_na, old_na, kRamMargin + m.lease_reserve)) {
            err = "the RAM pool cannot take the experts that would leave the card";
            return false;
        }
        if (plan.new_high_water > kv_room(c, P2, m.lease_reserve)) {
            err = "the KV side would not fit";
            return false;
        }
    }
    if (n > 0) {
        const DeviceCacheView& v = c.device_view();
        for (int s_idx = old_na - 1; s_idx >= new_na; --s_idx) launch_kv_take_slot(v, s_idx, new_na, s);
        std::map<OwnerId, std::vector<SlotMove>> by_owner;
        for (const auto& mv : plan.moves) {
            uint8_t* from = c.page_ptr(mv.from);
            uint8_t* to = c.page_ptr(mv.to);
            cudaMemcpyAsync(to, from, stride, cudaMemcpyDeviceToDevice, s);
            by_owner[m.ledger.owner_at(mv.from)].push_back(SlotMove{from, to});
        }
        cudaError_t ce = cudaStreamSynchronize(s);
        if (ce != cudaSuccess) { err = std::string("VramPool::lend_segments: ") + cudaGetErrorString(ce); return false; }
        notify_moves(m.holders, by_owner, s);
        m.ledger.apply_lend(n, plan);
        c.set_mapped_bytes(new_prefix);
        c.set_active_slots(new_na, m.ledger.high_water());
        launch_pool_set_active(c.device_view(), new_na, s);
        pool_rescan(c.device_view(), s);
        ce = cudaStreamSynchronize(s);
        if (ce != cudaSuccess) { err = std::string("VramPool::lend_segments: ") + cudaGetErrorString(ce); return false; }
    } else {
        c.set_mapped_bytes(new_prefix);
    }
    if (keep) {   // the physical memory stays alive for the caller (the fixed arena)
        cudaDeviceSynchronize();
        for (int i = mapped - 1; i >= mapped - count; --i) {
            VmmArena::Handle h = 0;
            if (a.detach_segment(i, h)) keep->push_back(h);
        }
    } else {
        a.shrink_to(new_prefix);
    }
    m.max_pages = kv_room(c, c.mapped_pages(), m.lease_reserve);
    m.ledger.set_max_slots(m.max_pages);
    out.slots = n;
    out.segments = count;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool VramPool::unlend_segments(int count, cudaStream_t s, ResizeResult& out, std::string& err) {
    out = ResizeResult{};
    if (!impl_ || !impl_->cache) { err = "VramPool::unlend_segments: not initialised"; return false; }
    Impl& m = *impl_;
    ExpertCache& c = *m.cache;
    if (!c.segmented()) { err = "the pool is not segmented (--dynamic-vram)"; return false; }
    if (c.workspace_borrowed()) { err = "a prefill workspace is lent out"; return false; }
    struct Guard {
        Impl& m;
        Guard(Impl& mm) : m(mm) { if (m.on_begin) m.on_begin(); }
        ~Guard() { if (m.on_end) m.on_end(); }
    } guard(m);
    ExpertCache::LayoutWrite lw(c);
    return unlend_core(count, s, out, err, nullptr);
}

bool VramPool::acquire_fixed(OwnerId owner, int count, std::vector<uint8_t*>& out_ptrs, cudaStream_t s, std::string& err) {
    Impl& m = *impl_;
    ExpertCache& c = *m.cache;
    if (c.workspace_borrowed()) { err = "VramPool::acquire_slots: a prefill workspace is borrowed (grow KV before borrow_tail)"; return false; }
    struct Guard {
        Impl& m;
        Guard(Impl& mm) : m(mm) { if (m.on_begin) m.on_begin(); }
        ~Guard() { if (m.on_end) m.on_end(); }
    } guard(m);
    ExpertCache::LayoutWrite lw(c);
    VmmArena& a = c.arena();
    if (!m.fixed_open) {
        const uint64_t seg = a.segments() > 1 ? a.seg_offset(1) : a.total_bytes();
        if (!m.fixed.open(a.total_bytes(), c.slot_bytes(), seg, err)) return false;
        m.fixed_open = true;
    }
    std::vector<uint8_t*> got;
    while (!m.fixed.alloc(count, got)) {   // not enough pieces: lend one more segment of the pool to the arena
        std::vector<unsigned long long> keep;
        ResizeResult r;
        const int top = segments_mapped() - 1;
        if (top > 0 && a.seg_size(top) != a.seg_size(0) && !lend_core(1, s, r, err, nullptr)) {   // the short last segment cannot be a piece of the arena: it goes back to the system
            err = "the slots of the parallel sequences need VRAM the pool cannot give: " + err;
            return false;
        }
        if (!lend_core(1, s, r, err, &keep)) { err = "the slots of the parallel sequences need VRAM the pool cannot give: " + err; return false; }
        for (unsigned long long h : keep) {
            if (!m.fixed.attach(h, err)) { vmm::release_handle(h); return false; }
        }
    }
    std::vector<uint8_t*>& mine = m.fixed_pieces[owner];
    mine.insert(mine.end(), got.begin(), got.end());
    out_ptrs = got;
    return true;
}

bool VramPool::unlend_core(int count, cudaStream_t s, ResizeResult& out, std::string& err, std::vector<unsigned long long>* reuse) {
    out = ResizeResult{};
    if (!impl_ || !impl_->cache) { err = "VramPool::unlend_segments: not initialised"; return false; }
    Impl& m = *impl_;
    ExpertCache& c = *m.cache;
    if (!c.segmented()) { err = "the pool is not segmented (--dynamic-vram)"; return false; }
    if (c.workspace_borrowed()) { err = "a prefill workspace is lent out"; return false; }
    VmmArena& a = c.arena();
    const int mapped = segments_mapped();
    count = std::min(count, a.segments() - mapped - (m.fixed_open ? m.fixed.segments_attached() : 0));
    if (reuse) count = std::min(count, static_cast<int>(reuse->size()));
    if (count <= 0) { err = "every segment is mapped already"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    cudaDeviceSynchronize();
    int got = 0;
    for (int i = 0; i < count; ++i) {
        const bool ok = reuse && i < static_cast<int>(reuse->size()) ? a.attach_segment(mapped + i, (*reuse)[static_cast<size_t>(i)], err) : a.map_segment(mapped + i, err);
        if (!ok) break;
        ++got;
    }
    if (got == 0) return false;
    const uint64_t stride = m.page_bytes;
    const uint64_t new_prefix = std::min(a.mapped_prefix_bytes(), c.pool_bytes());
    const int P = c.mapped_pages();
    const int P2 = static_cast<int>(std::min<uint64_t>(new_prefix / stride, static_cast<uint64_t>(c.capacity_pages())));
    const int n = P2 - P;
    c.set_mapped_bytes(new_prefix);
    if (n > 0) {
        if (!c.enter_device_mode()) { err = "cannot enter device mode"; return false; }
        SlotLedger::ResizePlan plan;
        m.ledger.plan_unlend(n, plan);
        std::map<OwnerId, std::vector<SlotMove>> by_owner;
        for (const auto& mv : plan.moves) {
            uint8_t* from = c.page_ptr(mv.from);
            uint8_t* to = c.page_ptr(mv.to);
            cudaMemcpyAsync(to, from, stride, cudaMemcpyDeviceToDevice, s);
            by_owner[m.ledger.owner_at(mv.from - n)].push_back(SlotMove{from, to});
        }
        cudaError_t ce = cudaStreamSynchronize(s);
        if (ce != cudaSuccess) { err = std::string("VramPool::unlend_segments: ") + cudaGetErrorString(ce); return false; }
        notify_moves(m.holders, by_owner, s);
        m.ledger.apply_unlend(n, plan);
        const int new_na = c.slots_in_prefix(static_cast<uint64_t>(std::max(0, P2 - m.ledger.high_water())) * stride);
        c.set_active_slots(new_na, m.ledger.high_water());
        launch_pool_set_active(c.device_view(), new_na, s);
        pool_rescan(c.device_view(), s);
        ce = cudaStreamSynchronize(s);
        if (ce != cudaSuccess) { err = std::string("VramPool::unlend_segments: ") + cudaGetErrorString(ce); return false; }
    }
    m.max_pages = kv_room(c, c.mapped_pages(), m.lease_reserve);
    m.ledger.set_max_slots(m.max_pages);
    out.slots = std::max(0, n);
    out.segments = got;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool VramPool::ensure_kv(int need_tokens, cudaStream_t s, std::string& err) {
    if (!impl_ || !impl_->cache) { err = "VramPool::ensure_kv: not initialised"; return false; }
    Impl& m = *impl_;
    if (m.tier_mgr) {
        return m.tier_mgr->ensure_kv(need_tokens, s, err);
    }
    const int need = static_cast<int>((static_cast<int64_t>(need_tokens) + m.tpp - 1) / m.tpp);
    const int have = m.ledger.slots_of(m.own);
    if (need <= have) return true;
    if (need > m.max_pages) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "VramPool: %d tokens need %d KV pages, the pool can give %d (%d tokens): %.0f MiB short (expert slots %d, RAM spares %d)",
                      need_tokens, need, m.max_pages, m.max_pages * m.tpp, (need - m.max_pages) * (m.page_bytes / 1048576.0),
                      m.cache->slot_count(), m.cache->ram_spares_at_load());
        err = buf;
        return false;
    }
    std::vector<uint8_t*> got;
    if (!acquire_slots(m.own, need - have, got, s, err)) return false;
    // the page table of a pool without a manager maps page p to the slot at position p (the taken region is contiguous: this path has one owner)
    ExpertCache& c = *m.cache;
    ExpertCache::LayoutWrite lw(c);
    launch_kv_page_table(m.d_table, have, need, c.page_ptr(0), m.page_bytes, s);
    cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) { err = std::string("VramPool::ensure_kv: ") + cudaGetErrorString(ce); return false; }
    return true;
}

void VramPool::release_kv(cudaStream_t s) {
    if (!impl_ || !impl_->cache) return;
    if (impl_->tier_mgr) {
        impl_->tier_mgr->reset_sequence(s);
        return;
    }
    release_owner(impl_->own, s);
}

}  // namespace bfuzed
