// KvTierManager implementation.
// Manages:
//   - Slot-granular 100% VRAM IndexerPool (never spilled to RAM)
//   - Decoupled 64-token KV pages (16 contiguous 4-token blocks per page)
//   - Bounded Hot-KV VRAM tier (Sinks + Recency Ring + optional Policy-2 4-tok Selection-LRU)
//   - Background-preallocated 64 MiB pinned-RAM Cold-KV slabs (persisted across reset_sequence, freed on release)
//   - Fixed-address device page tables sized for max_seq at init (zero realloc, zero CUDA graph recapture)
#include "kv/kv_tiers.hpp"

#include "kv/cold_slab_pool.hpp"
#include "kv/kv_tier_plan.hpp"
#include "memory/vram_budget.hpp"
#include "memory/vram_pool.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace bfuzed {
namespace {
constexpr size_t kOpRingMin = 4096;

std::mutex g_pin_yield_mu;
std::function<bool(uint64_t)> g_pin_yield;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// The slab source of the engine: page-locked, device-mapped host memory. When the page-lock room is full (the RAM pool's optional copies and the other
// pinned buffers share it) the engine gives RAM back (optional copies first) and the allocation is tried again, a few times, before it is final.
class CudaHostSlabSource final : public ColdSlabSource {
public:
    bool take(size_t bytes, ColdSlab& out, std::string& err, const std::function<bool()>& stopping) override {
        void* hp = nullptr;
        uint8_t* dp = nullptr;
        cudaError_t ce = cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        for (int attempt = 0; ce != cudaSuccess && attempt < 3; ++attempt) {
            cudaGetLastError();
            std::function<bool(uint64_t)> yield;
            {
                std::lock_guard<std::mutex> yk(g_pin_yield_mu);
                yield = g_pin_yield;
            }
            if (stopping()) break;
            if (!yield || !yield(bytes)) break;
            hp = nullptr;
            ce = cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        }
        if (ce == cudaSuccess) {
            ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp), hp, 0);
            if (ce != cudaSuccess) {
                cudaFreeHost(hp);
                hp = nullptr;
            }
        }
        if (ce != cudaSuccess) {
            err = std::string("ColdSlabPool: 64 MiB cudaHostAllocMapped failed: ") + cudaGetErrorString(ce);
            return false;
        }
        out = ColdSlab{hp, dp, 0};
        return true;
    }
    void give(ColdSlab& slab) override {
        if (slab.h_ptr) cudaFreeHost(slab.h_ptr);
        slab = ColdSlab{};
    }
};

}  // namespace

ColdSlabSource* default_cold_slab_source() {
    static CudaHostSlabSource source;
    return &source;
}

struct KvTierManager::Impl {
    VramPool* pool = nullptr;
    OwnerId owner = 0;                   // this manager's owner of pool slots
    uint64_t slot_bytes = 0;

    KvTierConfig cfg{};
    KvView view{};

    int page64_bytes = 0;
    int block_bytes = 0;
    int pages_per_slot = 0;
    int idx_bps = 0;
    int max_pg64 = 0;
    int max_blocks = 0;
    int max_idx_slots = 0;

    // Hot-KV budget split
    int b_ring_slots = 0;        // max VRAM slots for 64-tok Hot-KV (sinks + ring)
    int b_lru_slots = 0;         // max VRAM slots for Policy-2 4-tok Selection-LRU
    int hot_pg64_cap = 0;        // max 64-tok VRAM pages per layer (sinks + ring)
    int sink_pg64 = 0;           // pinned sink pages per layer [0, sink_pg64)
    int ring_pg64 = 0;           // recency ring pages per layer

    // Dynamic growth state (reset on reset_sequence)
    int cur_idx_slots = 0;
    int cur_hot_vram_slots = 0;
    bool lru_slots_acquired = false;
    int cur_pg64 = 0;
    bool host_has_ram = false;
    std::vector<uint8_t*> free_hot_pages;   // sliced VRAM 64-tok pages ready to hand out

    // Device tables (allocated once at init, sized for max_seq)
    uint8_t** d_page_ptr = nullptr;         // [n_layers * max_pg64]
    uint8_t* d_page_is_ram = nullptr;       // [n_layers * max_pg64]
    uint32_t* d_has_ram = nullptr;          // [n_layers]
    uint8_t** d_idx_slot_base = nullptr;    // [max_idx_slots]

    // Policy-2 LRU device tables
    uint8_t** d_lru_slot_base = nullptr;    // [b_lru_slots]
    uint16_t* d_hot_slot = nullptr;         // [n_layers * max_blocks]
    int32_t* d_lru_tag = nullptr;           // [n_layers * lru_cap_per_layer]
    uint8_t* d_lru_ref = nullptr;           // [n_layers * lru_cap_per_layer]
    uint32_t* d_lru_hand = nullptr;         // [n_layers]

    // Staging buffers (decode + prefill KV-slab)
    uint8_t* d_decode_stage = nullptr;
    uint8_t* d_prefill_stage = nullptr;
    int32_t* d_pf_blk2stg = nullptr;
    int32_t* d_pf_stg_blks = nullptr;
    uint32_t* d_pf_n_staged = nullptr;
    uint32_t* d_pf_bitset = nullptr;
    uint32_t* d_pf_slab_meta = nullptr;
    uint32_t* h_pf_slab_meta = nullptr;
    float* d_pf_acc = nullptr;
    float* d_pf_ml = nullptr;
    int pf_acc_groups = 0;
    unsigned long long* d_tier_stats = nullptr;

    // Pinned host mirrors for async table updates & eviction ops
    uint8_t** h_page_ptr = nullptr;         // [n_layers * max_pg64]
    uint8_t* h_page_is_ram = nullptr;       // [n_layers * max_pg64]
    uint8_t** h_idx_slot_base = nullptr;    // [max_idx_slots]
    uint8_t** h_lru_slot_base = nullptr;    // [b_lru_slots]
    KvEvictOp* h_op_ring = nullptr;         // mapped pinned host ring for KvEvictOp
    KvEvictOp* d_op_ring = nullptr;
    size_t op_ring_cap = 0;
    size_t op_ring_head = 0;

    // The device tables are uploaded from these pinned mirrors with cudaMemcpyAsync, which reads a pinned source when the copy RUNS, not when it
    // is queued. An entry that a queued upload may still read is rewritten only after that upload has run: the event of the last upload, waited
    // on first (a step that only appends entries, or an eviction step after a settled stream, never waits).
    cudaEvent_t mirror_ev = nullptr;
    cudaStream_t mirror_stream = nullptr;
    bool mirror_pending = false;
    void settle_mirrors() {
        if (!mirror_pending) return;
        cudaEventSynchronize(mirror_ev);
        mirror_pending = false;
    }
    void mirrors_uploaded(cudaStream_t s) {
        if (mirror_pending && s != mirror_stream) settle_mirrors();   // one pending upload event covers every queued upload
        if (mirror_ev && cudaEventRecord(mirror_ev, s) == cudaSuccess) {
            mirror_stream = s;
            mirror_pending = true;
        } else {
            cudaStreamSynchronize(s);
        }
    }

    // Cold-KV 64 MiB pinned-RAM slab pool (persists across reset_sequence)
    ColdSlabPool slabs;
    uint64_t pages_back = 0;   // layer pages a larger hot budget brought back into VRAM (stats)

    bool acquire_vram_slots(int count, std::vector<uint8_t*>& out, cudaStream_t s, std::string& err) {
        out.clear();
        if (count <= 0) return true;
        return pool->acquire_slots(owner, count, out, s, err);
    }

    bool ensure_op_ring(size_t need, std::string& err) {
        if (need <= op_ring_cap && h_op_ring) return true;
        size_t cap = std::max(kOpRingMin, op_ring_cap ? op_ring_cap * 2 : kOpRingMin);
        while (cap < need) cap *= 2;
        if (h_op_ring) {
            cudaDeviceSynchronize();
            cudaFreeHost(h_op_ring);
            h_op_ring = nullptr;
            d_op_ring = nullptr;
        }
        cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&h_op_ring), cap * sizeof(KvEvictOp), cudaHostAllocMapped);
        if (ce == cudaSuccess) ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_op_ring), h_op_ring, 0);
        if (ce != cudaSuccess) {
            err = std::string("KvTierManager: op ring alloc failed: ") + cudaGetErrorString(ce);
            return false;
        }
        op_ring_cap = cap;
        op_ring_head = 0;
        return true;
    }

    bool ensure_free_hot_pages(size_t need_pages, cudaStream_t s, std::string& err) {
        if (free_hot_pages.size() >= need_pages) return true;
        const size_t short_pages = need_pages - free_hot_pages.size();
        const int need_slots = static_cast<int>((short_pages + pages_per_slot - 1) / pages_per_slot);
        if (cur_hot_vram_slots + need_slots > b_ring_slots) {
            err = "KvTierManager: Hot-KV VRAM slot budget exceeded";
            return false;
        }
        std::vector<uint8_t*> ptrs;
        if (!acquire_vram_slots(need_slots, ptrs, s, err)) return false;
        add_hot_slots(ptrs);
        return true;
    }

    // Pool slots taken for Hot-KV pages: their pages join the free list.
    void add_hot_slots(const std::vector<uint8_t*>& ptrs) {
        const int need_slots = static_cast<int>(ptrs.size());
        cur_hot_vram_slots += need_slots;
        std::vector<uint8_t*> fresh;
        fresh.reserve(static_cast<size_t>(need_slots) * pages_per_slot);
        for (uint8_t* base : ptrs) {
            for (int p = 0; p < pages_per_slot; ++p) {
                fresh.push_back(base + static_cast<size_t>(p) * page64_bytes);
            }
        }
        free_hot_pages.insert(free_hot_pages.end(), fresh.begin(), fresh.end());
    }

    bool init_common(uint64_t sb, const KvTierConfig& c, std::string& err) {
        slot_bytes = sb;
        cfg = c;
        // The split of the configuration into indexer / Hot-KV / Selection-LRU slots and 64-token pages (kv/kv_tier_plan.hpp: the admission
        // control prices requests with the same function).
        const KvTierGeometry g = kv_tier_geometry(sb, c);
        const int n_L = g.n_layers;
        const int max_seq = g.max_seq;
        block_bytes = g.block_bytes;
        page64_bytes = g.page64_bytes;
        pages_per_slot = g.pages_per_slot;
        idx_bps = g.idx_bps;
        max_blocks = g.max_blocks;
        max_pg64 = g.max_pg64;
        max_idx_slots = g.max_idx_slots;
        const int lru_bps = g.lru_bps;
        const int lru_cap = g.lru_cap;
        b_ring_slots = g.b_ring_slots;
        b_lru_slots = g.b_lru_slots;
        hot_pg64_cap = g.hot_pg64_cap;
        sink_pg64 = g.sink_pg64;
        ring_pg64 = g.ring_pg64;

        const size_t pt_entries = static_cast<size_t>(n_L) * max_pg64;
        auto dev_alloc = [](auto*& p, size_t n) { return cudaMalloc(&p, n * sizeof(*p)) == cudaSuccess; };
        auto host_alloc = [](auto*& p, size_t n) { return cudaHostAlloc(&p, n * sizeof(*p), cudaHostAllocDefault) == cudaSuccess; };

        bool ok = dev_alloc(d_page_ptr, pt_entries) &&
                  dev_alloc(d_page_is_ram, pt_entries) &&
                  dev_alloc(d_has_ram, n_L) &&
                  dev_alloc(d_idx_slot_base, max_idx_slots) &&
                  dev_alloc(d_tier_stats, 4) &&
                  host_alloc(h_page_ptr, pt_entries) &&
                  host_alloc(h_page_is_ram, pt_entries) &&
                  host_alloc(h_idx_slot_base, max_idx_slots);
        if (!ok) {
            err = "KvTierManager: device/host page table allocation failed";
            return false;
        }
        cudaMemset(d_page_ptr, 0, pt_entries * sizeof(uint8_t*));
        cudaMemset(d_page_is_ram, 0, pt_entries);
        cudaMemset(d_has_ram, 0, static_cast<size_t>(n_L) * sizeof(uint32_t));
        cudaMemset(d_idx_slot_base, 0, static_cast<size_t>(max_idx_slots) * sizeof(uint8_t*));
        cudaMemset(d_tier_stats, 0, 4 * sizeof(unsigned long long));
        std::memset(h_page_ptr, 0, pt_entries * sizeof(uint8_t*));
        std::memset(h_page_is_ram, 0, pt_entries);
        std::memset(h_idx_slot_base, 0, static_cast<size_t>(max_idx_slots) * sizeof(uint8_t*));
        if (cudaEventCreateWithFlags(&mirror_ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "KvTierManager: page table upload event creation failed";
            return false;
        }

        if (!ensure_op_ring(kOpRingMin, err)) return false;

        if (b_lru_slots > 0 && lru_cap > 0) {
            ok = dev_alloc(d_lru_slot_base, b_lru_slots) &&
                 host_alloc(h_lru_slot_base, b_lru_slots) &&
                 dev_alloc(d_hot_slot, static_cast<size_t>(n_L) * max_blocks) &&
                 dev_alloc(d_lru_tag, static_cast<size_t>(n_L) * lru_cap) &&
                 dev_alloc(d_lru_ref, static_cast<size_t>(n_L) * lru_cap) &&
                 dev_alloc(d_lru_hand, n_L);
            if (!ok) {
                err = "KvTierManager: Policy-2 LRU table allocation failed";
                return false;
            }
            cudaMemset(d_lru_slot_base, 0, static_cast<size_t>(b_lru_slots) * sizeof(uint8_t*));
            launch_kv_reset_lru(d_hot_slot, d_lru_tag, d_lru_ref, d_lru_hand, n_L, max_blocks, lru_cap, nullptr);
        }

        // Allocate decode + prefill VRAM staging buffers whenever cold spill is possible.
        const bool can_spill = !c.all_vram_fits || (max_pg64 > hot_pg64_cap);
        if (can_spill && c.share_staging && c.share_staging->d_prefill_stage) {
            // The staging set of another manager (the primary's): every window and every prefill call of the engine runs on one stream, a decode
            // staging range is written and read inside one window and the prefill staging state is restored to its initial value after each
            // slab, so one set serves every sequence. Nothing is allocated here and nothing is freed.
            const KvView& sv = *c.share_staging;
            view.d_decode_stage = sv.d_decode_stage;
            view.d_prefill_stage = sv.d_prefill_stage;
            view.prefill_stage_bytes = sv.prefill_stage_bytes;
            view.d_pf_blk2stg = sv.d_pf_blk2stg;
            view.d_pf_stg_blks = sv.d_pf_stg_blks;
            view.d_pf_n_staged = sv.d_pf_n_staged;
            view.d_pf_bitset = sv.d_pf_bitset;
            view.d_pf_slab_meta = sv.d_pf_slab_meta;
            view.h_pf_slab_meta = sv.h_pf_slab_meta;
            view.d_pf_acc = sv.d_pf_acc;
            view.d_pf_ml = sv.d_pf_ml;
            view.pf_acc_groups = sv.pf_acc_groups;
            slabs.start();
        } else if (can_spill) {
            const size_t dec_bytes = static_cast<size_t>(std::max(8, c.decode_stage_rows) * 512) * static_cast<size_t>(block_bytes);   // 512 blocks a window row
            const size_t pf_bytes = std::max<size_t>(c.prefill_stage_bytes, static_cast<size_t>(4096) * block_bytes);
            const int bitset_words = (max_blocks + 31) / 32;
            const size_t meta_elems = static_cast<size_t>(2 + 2 * kMaxPfSlabs);
            pf_acc_groups = c.prefill_acc_groups > 0 ? c.prefill_acc_groups : (max_seq <= 65536 ? 64 : 512);
            const size_t acc_floats = static_cast<size_t>(pf_acc_groups) * 2ull * 32ull * 128ull * 4ull;
            const size_t ml_floats = static_cast<size_t>(pf_acc_groups) * 2ull * 128ull * 4ull;
            ok = (cudaMalloc(&d_decode_stage, dec_bytes) == cudaSuccess) &&
                 (cudaMalloc(&d_prefill_stage, pf_bytes) == cudaSuccess) &&
                 dev_alloc(d_pf_blk2stg, max_blocks) &&
                 dev_alloc(d_pf_stg_blks, max_blocks) &&
                 dev_alloc(d_pf_n_staged, 1) &&
                 dev_alloc(d_pf_bitset, bitset_words) &&
                 dev_alloc(d_pf_slab_meta, meta_elems) &&
                 host_alloc(h_pf_slab_meta, meta_elems) &&
                 dev_alloc(d_pf_acc, acc_floats) &&
                 dev_alloc(d_pf_ml, ml_floats);
            if (!ok) {
                err = "KvTierManager: staging buffer allocation failed";
                return false;
            }
            launch_kv_fill_i32(d_pf_blk2stg, -1, max_blocks, nullptr);
            cudaMemset(d_pf_n_staged, 0, sizeof(uint32_t));
            cudaMemset(d_pf_bitset, 0, static_cast<size_t>(bitset_words) * sizeof(uint32_t));
            view.d_decode_stage = d_decode_stage;
            view.d_prefill_stage = d_prefill_stage;
            view.prefill_stage_bytes = pf_bytes;
            view.d_pf_blk2stg = d_pf_blk2stg;
            view.d_pf_stg_blks = d_pf_stg_blks;
            view.d_pf_n_staged = d_pf_n_staged;
            view.d_pf_bitset = d_pf_bitset;
            view.d_pf_slab_meta = d_pf_slab_meta;
            view.h_pf_slab_meta = h_pf_slab_meta;
            view.d_pf_acc = d_pf_acc;
            view.d_pf_ml = d_pf_ml;
            view.pf_acc_groups = pf_acc_groups;
            slabs.start();
        }

        // Populate KvView (all device pointers fixed for lifetime -> zero CUDA graph recapture).
        view.dtype = c.kv_dtype;
        view.tpp = kKvPageTokens;
        view.layer_bytes = static_cast<uint64_t>(page64_bytes);
        view.page_bytes = static_cast<uint64_t>(n_L) * static_cast<uint64_t>(page64_bytes);
        view.page_base = d_page_ptr;    // non-null => KvAddrPaged active across all callers
        view.max_pages = max_pg64;

        view.kv_page_ptr = d_page_ptr;
        view.kv_page_is_ram = d_page_is_ram;
        view.d_has_ram = d_has_ram;
        view.idx_slot_base = d_idx_slot_base;
        view.n_layers = n_L;
        view.max_pg64 = max_pg64;
        view.idx_bps = idx_bps;
        view.idx_layer_bytes = static_cast<uint64_t>(idx_bps) * 512ull;
        view.max_idx_slots = max_idx_slots;
        view.max_blocks = max_blocks;

        view.lru_slot_base = d_lru_slot_base;
        view.lru_blocks_per_slot = lru_bps;
        view.lru_cap_per_layer = lru_cap;
        view.d_hot_slot = d_hot_slot;
        view.d_lru_tag = d_lru_tag;
        view.d_lru_ref = d_lru_ref;
        view.d_lru_hand = d_lru_hand;
        view.host_has_ram = &host_has_ram;
        view.d_tier_stats = d_tier_stats;

        cudaDeviceSynchronize();
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("KvTierManager::init: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    void log_and_reset_stats(cudaStream_t s) {
        const KvForms forms = kv_pair_of(cfg.kv_dtype);
        const bool listed = forms.k == KvForm::Bfuzed16 || forms.v == KvForm::Bfuzed16;
        if (!d_tier_stats || (!host_has_ram && !listed)) return;
        unsigned long long st[4] = {};
        if (s) cudaStreamSynchronize(s);
        if (cudaMemcpy(st, d_tier_stats, sizeof(st), cudaMemcpyDeviceToHost) == cudaSuccess && st[0] > 0) {
            const double blks_per_layer = static_cast<double>(st[1]) / static_cast<double>(st[0]);
            const double mib_per_step = blks_per_layer * static_cast<double>(cfg.n_layers) * static_cast<double>(block_bytes) / 1048576.0;
        }
        if (st[3] > 0) console::detail("  [kv] %llu values of this conversation's cache had no room in the list of their bfuzed16 row and are stored as nearly zero: it is not bf16 bit for bit\n", st[3]);
        cudaMemsetAsync(d_tier_stats, 0, sizeof(st), s);
    }

    void cleanup() {
        log_and_reset_stats(nullptr);
        slabs.destroy();
        auto fdev = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto fhost = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        fdev(d_page_ptr); fdev(d_page_is_ram); fdev(d_has_ram); fdev(d_idx_slot_base); fdev(d_tier_stats);
        fdev(d_lru_slot_base); fdev(d_hot_slot); fdev(d_lru_tag); fdev(d_lru_ref); fdev(d_lru_hand);
        fdev(d_decode_stage); fdev(d_prefill_stage);
        fdev(d_pf_blk2stg); fdev(d_pf_stg_blks); fdev(d_pf_n_staged);
        fdev(d_pf_bitset); fdev(d_pf_slab_meta); fdev(d_pf_acc); fdev(d_pf_ml);
        fhost(h_pf_slab_meta);
        fhost(h_page_ptr); fhost(h_page_is_ram); fhost(h_idx_slot_base); fhost(h_lru_slot_base);
        fhost(h_op_ring); d_op_ring = nullptr; op_ring_cap = 0; op_ring_head = 0;
        if (mirror_ev) { cudaEventDestroy(mirror_ev); mirror_ev = nullptr; }
        mirror_stream = nullptr;
        mirror_pending = false;
        free_hot_pages.clear();
        pool = nullptr;
        view = KvView{};
        cur_idx_slots = cur_hot_vram_slots = cur_pg64 = 0;
        lru_slots_acquired = false;
        host_has_ram = false;
    }

    // A hot budget that changes while the sequence lives (set_hot_budget): the sizes of the Selection-LRU tables made at init, which bound
    // every later geometry (taken at the first change, when the geometry is still the one of init).
    bool lru_tables_known = false;
    int lru_slots_cap = 0;       // entries of d_lru_slot_base / h_lru_slot_base
    int lru_cap_alloc = 0;       // blocks per layer of d_lru_tag / d_lru_ref
};

KvTierManager::KvTierManager() = default;
KvTierManager::~KvTierManager() { release(); }

void KvTierManager::release() {
    if (!impl_) return;
    if (impl_->pool) {
        impl_->pool->attach_tier_manager(nullptr);
        if (impl_->owner) impl_->pool->destroy_owner(impl_->owner);
    }
    impl_->cleanup();
    delete impl_;
    impl_ = nullptr;
}

OwnerId KvTierManager::owner() const { return impl_ ? impl_->owner : 0; }

bool KvTierManager::init(VramPool& pool, const KvTierConfig& cfg, std::string& err) {
    release();
    impl_ = new Impl;
    impl_->pool = &pool;
    impl_->owner = pool.create_owner("kv", Placement::Movable, this);
    if (!impl_->init_common(pool.page_bytes(), cfg, err)) {
        release();
        return false;
    }
    pool.attach_tier_manager(this, impl_->owner);
    return true;
}

void KvTierManager::reset_sequence(cudaStream_t s) {
    if (!impl_) return;
    Impl& m = *impl_;
    m.log_and_reset_stats(s);
    if (m.pool) m.pool->release_owner(m.owner, s);

    m.cur_idx_slots = 0;
    m.cur_hot_vram_slots = 0;
    m.lru_slots_acquired = false;
    m.cur_pg64 = 0;
    m.host_has_ram = false;
    m.free_hot_pages.clear();
    m.slabs.reset_usage();   // keep pinned-RAM cold slabs allocated across sequences!

    m.settle_mirrors();   // the mirrors are cleared below
    const size_t pt_entries = static_cast<size_t>(m.cfg.n_layers) * m.max_pg64;
    std::memset(m.h_page_ptr, 0, pt_entries * sizeof(uint8_t*));
    std::memset(m.h_page_is_ram, 0, pt_entries);
    cudaMemsetAsync(m.d_has_ram, 0, static_cast<size_t>(m.cfg.n_layers) * sizeof(uint32_t), s);
    if (m.d_hot_slot && m.view.lru_cap_per_layer > 0) {
        launch_kv_reset_lru(m.d_hot_slot, m.d_lru_tag, m.d_lru_ref, m.d_lru_hand,
                            m.cfg.n_layers, m.max_blocks, m.view.lru_cap_per_layer, s);
    }
}

void KvTierManager::trim_cold(int keep_slabs) {
    if (impl_) impl_->slabs.trim(static_cast<size_t>(std::max(0, keep_slabs)));
}

bool KvTierManager::reserve_cold(uint64_t bytes, const std::function<void()>& service, std::string& err) {
    return reserve_cold(bytes, service, ColdReserveOptions{}, err);
}

bool KvTierManager::reserve_cold(uint64_t bytes, const std::function<void()>& service, const ColdReserveOptions& opt, std::string& err) {
    if (!impl_) return true;
    if (bytes == 0 || impl_->cfg.all_vram_fits) {   // nothing to lock: a request that needs no cold KV holds nothing either
        if (opt.hold) impl_->slabs.set_hold(0);
        return true;
    }
    return impl_->slabs.reserve(static_cast<size_t>((bytes + kKvColdSlabBytes - 1) / kKvColdSlabBytes), service, opt, err);
}

void KvTierManager::on_slots_moved(const SlotMove* moves, int n, cudaStream_t s) {
    if (!impl_ || n <= 0) return;
    Impl& m = *impl_;
    const uint64_t sb = m.slot_bytes;
    // the moved slots by address (a compaction moves hundreds; every page-table entry looks its slot up)
    std::vector<SlotMove> by_from(moves, moves + n);
    std::sort(by_from.begin(), by_from.end(), [](const SlotMove& a, const SlotMove& b) { return a.from < b.from; });
    auto remap = [&](uint8_t*& p) {
        if (!p) return;
        auto it = std::upper_bound(by_from.begin(), by_from.end(), p, [](const uint8_t* q, const SlotMove& mv) { return q < mv.from; });
        if (it == by_from.begin()) return;
        --it;
        if (p < it->from + sb) p = it->to + (p - it->from);
    };
    m.settle_mirrors();   // the mirror entries are rewritten below
    const size_t pt_entries = static_cast<size_t>(m.cfg.n_layers) * m.max_pg64;
    for (size_t i = 0; i < pt_entries; ++i) if (!m.h_page_is_ram[i]) remap(m.h_page_ptr[i]);
    for (int i = 0; i < m.cur_idx_slots; ++i) remap(m.h_idx_slot_base[i]);
    if (m.lru_slots_acquired) for (int i = 0; i < m.b_lru_slots; ++i) remap(m.h_lru_slot_base[i]);
    for (uint8_t*& p : m.free_hot_pages) remap(p);
    cudaMemcpyAsync(m.d_page_ptr, m.h_page_ptr, pt_entries * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
    if (m.cur_idx_slots > 0)
        cudaMemcpyAsync(m.d_idx_slot_base, m.h_idx_slot_base, static_cast<size_t>(m.cur_idx_slots) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
    if (m.lru_slots_acquired && m.b_lru_slots > 0)
        cudaMemcpyAsync(m.d_lru_slot_base, m.h_lru_slot_base, static_cast<size_t>(m.b_lru_slots) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
    m.mirrors_uploaded(s);
}

void KvTierManager::invalidate_lru_from(int start_pos, cudaStream_t s) {
    if (!impl_ || !impl_->d_hot_slot || impl_->view.lru_cap_per_layer <= 0) return;
    Impl& m = *impl_;
    launch_kv_invalidate_lru_from(m.d_hot_slot, m.d_lru_tag, m.d_lru_ref,
                                  m.cfg.n_layers, m.view.lru_cap_per_layer, m.max_blocks,
                                  std::max(0, start_pos >> 2), s);
}

bool KvTierManager::ensure_kv(int need_tokens, cudaStream_t s, std::string& err) {
    if (!impl_) { err = "KvTierManager::ensure_kv: not initialised"; return false; }
    Impl& m = *impl_;
    if (need_tokens <= 0) return true;
    const int clamped_tok = std::min(need_tokens, m.cfg.max_seq);
    const int n_L = m.cfg.n_layers;

    // ---- 1. IndexerPool (100% VRAM, slot-granular, lazy) ----
    const int need_blocks = (clamped_tok + 3) / 4;
    const int need_idx = (need_blocks + m.idx_bps - 1) / m.idx_bps;
    if (need_idx > m.cur_idx_slots) {
        const int add = need_idx - m.cur_idx_slots;
        std::vector<uint8_t*> ptrs;
        if (!m.acquire_vram_slots(add, ptrs, s, err)) return false;
        for (int i = 0; i < add; ++i) m.h_idx_slot_base[m.cur_idx_slots + i] = ptrs[i];
        cudaMemcpyAsync(m.d_idx_slot_base + m.cur_idx_slots, m.h_idx_slot_base + m.cur_idx_slots,
                        static_cast<size_t>(add) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
        m.cur_idx_slots = need_idx;
    }

    // ---- 2. Decoupled 64-token KV pages ----
    const int need_pg64 = (clamped_tok + kKvPageTokens - 1) / kKvPageTokens;
    if (need_pg64 <= m.cur_pg64) {
        return true;
    }

    // Case A: Fits completely inside Hot-KV VRAM (zero spill, zero staging copy).
    if (need_pg64 <= m.hot_pg64_cap) {
        const int add_pg = need_pg64 - m.cur_pg64;
        if (!m.ensure_free_hot_pages(static_cast<size_t>(add_pg) * n_L, s, err)) return false;
        for (int L = 0; L < n_L; ++L) {
            const size_t base = static_cast<size_t>(L) * m.max_pg64;
            for (int pg = m.cur_pg64; pg < need_pg64; ++pg) {
                uint8_t* vp = m.free_hot_pages.back();
                m.free_hot_pages.pop_back();
                m.h_page_ptr[base + pg] = vp;
                m.h_page_is_ram[base + pg] = 0;
            }
            cudaMemcpyAsync(m.d_page_ptr + base + m.cur_pg64, m.h_page_ptr + base + m.cur_pg64,
                            static_cast<size_t>(add_pg) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(m.d_page_is_ram + base + m.cur_pg64, m.h_page_is_ram + base + m.cur_pg64,
                            static_cast<size_t>(add_pg), cudaMemcpyHostToDevice, s);
        }
        m.mirrors_uploaded(s);
        m.cur_pg64 = need_pg64;
        // Pre-warm Cold-KV slab 0 asynchronously when approaching spill threshold.
        if (!m.cfg.all_vram_fits && need_pg64 >= (m.hot_pg64_cap * 3) / 4) {
            m.slabs.request_prealloc(1);
        }
        return true;
    }

    // Case B: Context exceeds Hot-KV capacity -> tiered placement (Sinks [0, sink_pg64) + tail ring [ring_start, need_pg64) in VRAM,
    // middle [sink_pg64, ring_start) in Cold-KV pinned-RAM slabs).
    // A step that cannot be completed changes nothing, so the sequence asks again later:
    // its cold pages are taken first and given back when anything after them is refused (a cold slab the RAM did not give, a short pool), then the
    // pool slots (a refused take changes nothing), and only then are the tables changed.
    const int ring_start = need_pg64 - m.ring_pg64;   // guaranteed > m.sink_pg64 because need_pg64 > hot_pg64_cap
    const int old_cur = m.cur_pg64;
    const int cold_lo = std::max(old_cur, m.sink_pg64);   // brand-new middle pages [cold_lo, ring_start) go straight to Cold-KV RAM
    // Count how many existing pages (< cur_pg64) need to be evicted from VRAM -> RAM, how many brand-new VRAM pages we need, and the cold pages.
    size_t fresh_vram_needed = 0, n_evict_all = 0, n_cold = 0;
    for (int L = 0; L < n_L; ++L) {
        const size_t base = static_cast<size_t>(L) * m.max_pg64;
        int n_evict_L = 0;
        for (int pg = m.sink_pg64; pg < std::min(old_cur, ring_start); ++pg) {
            if (m.h_page_is_ram[base + pg] == 0 && m.h_page_ptr[base + pg] != nullptr) ++n_evict_L;
        }
        int n_new_vram_L = 0;
        if (old_cur < m.sink_pg64) n_new_vram_L += (m.sink_pg64 - old_cur);
        const int new_ring_lo = std::max(old_cur, ring_start);
        if (new_ring_lo < need_pg64) n_new_vram_L += (need_pg64 - new_ring_lo);
        if (n_new_vram_L > n_evict_L) fresh_vram_needed += static_cast<size_t>(n_new_vram_L - n_evict_L);
        n_evict_all += static_cast<size_t>(n_evict_L);
        n_cold += static_cast<size_t>(n_evict_L) + static_cast<size_t>(std::max(0, ring_start - cold_lo));
    }
    // 1. the step's cold pages
    const ColdSlabPool::Mark cold_mark = m.slabs.mark();
    std::vector<uint8_t*> ram_pages(n_cold, nullptr);
    for (size_t i = 0; i < n_cold; ++i) {
        bool ok = true;
        if (ok) ok = m.slabs.alloc_page(static_cast<size_t>(m.page64_bytes), ram_pages[i], err);
        if (!ok) {
            m.slabs.rewind(cold_mark);
            m.slabs.revive();   // the next ask goes to the source again (which gives RAM back first)
            return false;
        }
    }
    auto refuse = [&] {
        m.slabs.rewind(cold_mark);
        return false;
    };
    // 2. the pool slots: the Selection-LRU (taken whole when the sequence first spills) and the fresh Hot-KV pages; the op ring
    if (m.b_lru_slots > 0 && !m.lru_slots_acquired) {
        std::vector<uint8_t*> ptrs;
        if (!m.acquire_vram_slots(m.b_lru_slots, ptrs, s, err)) return refuse();
        for (int i = 0; i < m.b_lru_slots; ++i) m.h_lru_slot_base[i] = ptrs[i];
        cudaMemcpyAsync(m.d_lru_slot_base, m.h_lru_slot_base,
                        static_cast<size_t>(m.b_lru_slots) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
        m.lru_slots_acquired = true;
    }
    if (fresh_vram_needed > 0 && !m.ensure_free_hot_pages(fresh_vram_needed, s, err)) return refuse();
    if (n_evict_all > 0 && !m.ensure_op_ring(n_evict_all, err)) return refuse();

    // 3. Build evictions + bulk assignments per layer (nothing is refused from here on). An eviction rewrites the mirror entry of a page that an
    // earlier step may have uploaded and whose upload may not have run yet (a VRAM page assigned by the bulk upload alone, no eviction op): the
    // device would take the cold page before the work queued in between wrote the VRAM page, and the eviction copy would then overwrite the cold
    // page with the unwritten one.
    std::vector<KvEvictOp> evict_ops;
    evict_ops.reserve(n_evict_all);
    size_t next_ram = 0;
    m.settle_mirrors();
    bool uploaded = false;
    for (int L = 0; L < n_L; ++L) {
        const size_t base = static_cast<size_t>(L) * m.max_pg64;
        // Collect existing VRAM pages in [sink_pg64, min(old_cur, ring_start)) to evict, and new VRAM pages to assign.
        std::vector<int> evict_pgs;
        for (int pg = m.sink_pg64; pg < std::min(old_cur, ring_start); ++pg) {
            if (m.h_page_is_ram[base + pg] == 0 && m.h_page_ptr[base + pg] != nullptr) evict_pgs.push_back(pg);
        }
        std::vector<int> new_vram_pgs;
        for (int pg = old_cur; pg < m.sink_pg64; ++pg) new_vram_pgs.push_back(pg);
        for (int pg = std::max(old_cur, ring_start); pg < need_pg64; ++pg) new_vram_pgs.push_back(pg);

        // Pair recycled VRAM slots from evict_pgs -> new_vram_pgs via stream-ordered KvEvictOp!
        const size_t n_pair = std::min(evict_pgs.size(), new_vram_pgs.size());
        for (size_t i = 0; i < evict_pgs.size(); ++i) {
            const int epg = evict_pgs[i];
            const int npg = (i < n_pair) ? new_vram_pgs[i] : -1;
            uint8_t* vram_p = m.h_page_ptr[base + epg];
            uint8_t* ram_p = ram_pages[next_ram++];
            evict_ops.push_back(KvEvictOp{L, epg, npg, 0, vram_p, ram_p});
            m.h_page_ptr[base + epg] = ram_p;
            m.h_page_is_ram[base + epg] = 1;
            if (npg >= 0) {
                m.h_page_ptr[base + npg] = vram_p;
                m.h_page_is_ram[base + npg] = 0;
            } else {
                m.free_hot_pages.push_back(vram_p);
            }
        }
        // Remaining new VRAM pages take fresh VRAM pages from free_hot_pages.
        for (size_t i = n_pair; i < new_vram_pgs.size(); ++i) {
            const int npg = new_vram_pgs[i];
            uint8_t* vp = m.free_hot_pages.back();
            m.free_hot_pages.pop_back();
            m.h_page_ptr[base + npg] = vp;
            m.h_page_is_ram[base + npg] = 0;
        }
        // Brand-new unwritten middle pages [max(old_cur, sink_pg64), ring_start) go directly to Cold-KV RAM (zero copy!).
        for (int pg = cold_lo; pg < ring_start; ++pg) {
            m.h_page_ptr[base + pg] = ram_pages[next_ram++];
            m.h_page_is_ram[base + pg] = 1;
        }

        // Upload newly assigned range [old_cur, need_pg64) if there were non-evict-paired new pages.
        // Note: if every new page was paired with an evict_op, kv_evict_copy_kernel updates both evict_pg and new_pg on GPU!
        const bool only_evict_paired = (cold_lo >= ring_start) && (n_pair == new_vram_pgs.size());
        if (!only_evict_paired) {
            const int bulk_n = need_pg64 - old_cur;
            cudaMemcpyAsync(m.d_page_ptr + base + old_cur, m.h_page_ptr + base + old_cur,
                            static_cast<size_t>(bulk_n) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(m.d_page_is_ram + base + old_cur, m.h_page_is_ram + base + old_cur,
                            static_cast<size_t>(bulk_n), cudaMemcpyHostToDevice, s);
            uploaded = true;
        }
    }
    if (uploaded) m.mirrors_uploaded(s);

    if (!evict_ops.empty()) {   // (the ring holds them: ensure_op_ring above)
        if (m.op_ring_head + evict_ops.size() > m.op_ring_cap) m.op_ring_head = 0;
        std::memcpy(m.h_op_ring + m.op_ring_head, evict_ops.data(), evict_ops.size() * sizeof(KvEvictOp));
        launch_kv_evict_copy(m.d_page_ptr, m.d_page_is_ram, m.d_has_ram,
                             m.d_op_ring + m.op_ring_head, static_cast<int>(evict_ops.size()),
                             m.max_pg64, m.page64_bytes, s);
        m.op_ring_head = (m.op_ring_head + evict_ops.size()) % m.op_ring_cap;
    }

    if (!m.host_has_ram) {
        m.host_has_ram = true;
        // Ensure d_has_ram[L] = 1 even when bulk cold-RAM pages were assigned with zero evict_ops (e.g. initial 1M prefill).
        launch_kv_fill_i32(reinterpret_cast<int32_t*>(m.d_has_ram), 1, n_L, s);
    }

    m.cur_pg64 = need_pg64;
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("KvTierManager::ensure_kv: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

const KvView& KvTierManager::view() const {
    static const KvView kEmpty{};
    return impl_ ? impl_->view : kEmpty;
}

size_t KvTierManager::page_image_bytes() const {
    if (!impl_) return 0;
    return static_cast<size_t>(kQsaLayers) * (static_cast<size_t>(impl_->page64_bytes) + 16u * 512u);
}

size_t KvTierManager::swap_image_bytes() const {
    if (!impl_) return 0;
    return static_cast<size_t>(impl_->cfg.n_layers) * (static_cast<size_t>(impl_->page64_bytes) + 16u * 512u);
}

// One page image <-> the page tables (the first `layers` layers of every page). Pages and indexer slots are device or pinned-host memory: with
// unified addressing one copy kind serves both.
bool KvTierManager::copy_images(bool to_host, int page0, int page1, uint8_t* host, int layers, cudaStream_t s, std::string& err) const {
    if (!impl_) { err = "KvTierManager: not initialised"; return false; }
    const Impl& m = *impl_;
    if (page0 < 0 || page1 < page0 || page1 > m.cur_pg64) { err = "KvTierManager: page image range is not allocated"; return false; }
    if (layers < 1 || layers > m.cfg.n_layers) { err = "KvTierManager: page image of more layers than the manager has"; return false; }
    if (to_host) cudaStreamSynchronize(s);   // the tables and the pages must be settled (the last eviction copies done)
    const size_t kv_bytes = static_cast<size_t>(m.page64_bytes);
    uint8_t* p = host;
    for (int pg = page0; pg < page1; ++pg) {
        for (int layer = 0; layer < layers; ++layer) {
            uint8_t* page = m.h_page_ptr[static_cast<size_t>(layer) * m.max_pg64 + pg];
            if (!page) { err = "KvTierManager: page image of an unallocated page"; return false; }
            if (to_host) cudaMemcpyAsync(p, page, kv_bytes, cudaMemcpyDefault, s);
            else cudaMemcpyAsync(page, p, kv_bytes, cudaMemcpyDefault, s);
            p += kv_bytes;
            // the 16 four-token blocks of this page, in runs that share one indexer slot
            int b = pg * 16;
            const int b_end = b + 16;
            while (b < b_end) {
                const int slot = b / m.idx_bps, in_slot = b % m.idx_bps;
                const int run = std::min(b_end - b, m.idx_bps - in_slot);
                const size_t n = static_cast<size_t>(run) * 512u;
                if (slot >= m.cur_idx_slots) {   // blocks of an indexer slot not taken yet (past every position the sequence asked for: an
                    if (to_host) std::memset(p, 0, n);   // indexer slot holds more blocks than a page): nothing lives there to keep
                    p += n;
                    b += run;
                    continue;
                }
                uint8_t* src = m.h_idx_slot_base[slot] + static_cast<size_t>(layer) * m.view.idx_layer_bytes + static_cast<size_t>(in_slot) * 512u;
                if (to_host) cudaMemcpyAsync(p, src, n, cudaMemcpyDefault, s);
                else cudaMemcpyAsync(src, p, n, cudaMemcpyDefault, s);
                p += n;
                b += run;
            }
        }
    }
    cudaStreamSynchronize(s);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("KvTierManager: page image copy failed: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool KvTierManager::export_pages(int page0, int page1, uint8_t* dst, cudaStream_t s, std::string& err) const {
    return copy_images(true, page0, page1, dst, kQsaLayers, s, err);
}

bool KvTierManager::import_pages(int page0, int page1, const uint8_t* src, cudaStream_t s, std::string& err) {
    if (!copy_images(false, page0, page1, const_cast<uint8_t*>(src), kQsaLayers, s, err)) return false;
    invalidate_lru_from(page0 * 64, s);
    return true;
}

bool KvTierManager::export_swap_pages(int page0, int page1, uint8_t* dst, cudaStream_t s, std::string& err) const {
    return copy_images(true, page0, page1, dst, impl_ ? impl_->cfg.n_layers : kQsaLayers, s, err);
}

bool KvTierManager::import_swap_pages(int page0, int page1, const uint8_t* src, cudaStream_t s, std::string& err) {
    if (!copy_images(false, page0, page1, const_cast<uint8_t*>(src), impl_ ? impl_->cfg.n_layers : kQsaLayers, s, err)) return false;
    invalidate_lru_from(page0 * 64, s);
    return true;
}

bool KvTierManager::has_ram_pages() const {
    return impl_ ? impl_->host_has_ram : false;
}

KvTierStats KvTierManager::stats() const {
    KvTierStats st{};
    if (!impl_) return st;
    const Impl& m = *impl_;
    st.indexer_slots = m.cur_idx_slots;
    st.hot_vram_slots = m.cur_hot_vram_slots;
    st.lru_vram_slots = m.lru_slots_acquired ? m.b_lru_slots : 0;
    st.hot_pages_per_layer = m.hot_pg64_cap;
    st.allocated_pages = m.cur_pg64;
    st.cold_slabs_allocated = m.slabs.slab_count();
    st.cold_ram_used_bytes = m.slabs.used_bytes();
    st.has_ram_pages = m.host_has_ram;
    st.pages_back = m.pages_back;
    return st;
}

void kv_set_pin_yield_hook(std::function<bool(uint64_t)> hook) {
    std::lock_guard<std::mutex> lk(g_pin_yield_mu);
    g_pin_yield = std::move(hook);
}

// ---- A hot budget that changes while the sequence lives ----

namespace {
// The base of the pool slot an address lies in. The slots of a pool sit on one grid of slot_bytes steps (VramPool page p at
// pool + (mapped_pages - 1 - p) * slot_bytes), so one known slot base anchors all.
uint8_t* slot_base_on_grid(uint8_t* p, const uint8_t* anchor, uint64_t slot_bytes) {
    const int64_t sb = static_cast<int64_t>(slot_bytes);
    int64_t off = static_cast<int64_t>(reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(anchor)) % sb;
    if (off < 0) off += sb;
    return p - off;
}
}  // namespace

int KvTierManager::hot_budget_slots() const { return impl_ ? impl_->b_ring_slots + impl_->b_lru_slots : 0; }

int KvTierManager::held_hot_pages() const {
    if (!impl_ || impl_->cfg.n_layers <= 0) return 0;
    const Impl& m = *impl_;
    return static_cast<int>((static_cast<int64_t>(m.cur_hot_vram_slots) * m.pages_per_slot) / m.cfg.n_layers);
}

uint64_t KvTierManager::cold_bytes_for(int tokens, int hot_pages) const {
    if (!impl_ || tokens <= 0) return 0;
    const Impl& m = *impl_;
    const int hot = hot_pages >= 0 ? hot_pages : m.hot_pg64_cap;
    const int need_pg = (std::min(tokens, m.cfg.max_seq) + kKvPageTokens - 1) / kKvPageTokens;
    if (need_pg <= hot) return 0;
    const uint64_t raw = static_cast<uint64_t>(need_pg - hot) * static_cast<uint64_t>(m.cfg.n_layers) * static_cast<uint64_t>(m.page64_bytes);
    return ((raw + kKvColdSlabBytes - 1) / kKvColdSlabBytes + 1) * kKvColdSlabBytes;
}

bool KvTierManager::hold_hot_budget(int need_tokens, std::string& err) {
    if (!impl_) { err = "KvTierManager::hold_hot_budget: not initialised"; return false; }
    Impl& m = *impl_;
    if (m.cfg.all_vram_fits || !m.view.d_decode_stage || !m.view.d_prefill_stage) {
        err = "KvTierManager::hold_hot_budget: the manager cannot spill (no staging set)";
        return false;
    }
    const int clamped = std::min(std::max(0, need_tokens), m.cfg.max_seq);
    if (((clamped + 3) / 4 + m.idx_bps - 1) / m.idx_bps > m.cur_idx_slots) {   // the indexer has no cold tier: a held budget does not help it
        err = "KvTierManager::hold_hot_budget: the indexer needs another pool slot";
        return false;
    }
    cudaDeviceSynchronize();   // nothing in flight reads the geometry while it changes
    if (!m.lru_tables_known) {   // (as set_hot_budget: the Selection-LRU tables of init bound every later geometry)
        m.lru_slots_cap = m.d_lru_slot_base ? m.b_lru_slots : 0;
        m.lru_cap_alloc = m.d_lru_tag ? m.view.lru_cap_per_layer : 0;
        m.lru_tables_known = true;
    }
    bool changed = false;
    // a sequence that does not spill yet: its pages all lie in the slots it holds (cur_pg64 <= held_hot_pages), so the sinks + ring of a cap of
    // held_hot_pages keep every page where it is, and the tiered growth beyond them recycles the ring's pages inside the same slots
    const int cap_pg = held_hot_pages();
    if (!m.host_has_ram && m.cur_pg64 <= m.hot_pg64_cap && cap_pg >= 4 && cap_pg >= m.cur_pg64 && cap_pg < m.hot_pg64_cap) {
        m.hot_pg64_cap = cap_pg;
        m.sink_pg64 = std::min(8192 / kKvPageTokens, cap_pg / 2);
        m.ring_pg64 = std::max(1, cap_pg - m.sink_pg64);
        m.b_ring_slots = m.cur_hot_vram_slots;
        changed = true;
    }
    if (m.b_lru_slots > 0 && !m.lru_slots_acquired) {   // a Selection-LRU not taken yet would ask the pool for its slots at the first spill
        m.b_lru_slots = 0;
        m.view.lru_cap_per_layer = 0;
        changed = true;
    }
    if (!changed) {
        err = "KvTierManager::hold_hot_budget: the sequence already goes on within the slots it holds";
        return false;
    }
    return true;
}

bool KvTierManager::reserve_slots(int tokens, cudaStream_t s, std::string& err) {
    if (!impl_) { err = "KvTierManager::reserve_slots: not initialised"; return false; }
    Impl& m = *impl_;
    if (tokens <= 0) return true;
    const int clamped = std::min(tokens, m.cfg.max_seq);
    const int n_L = m.cfg.n_layers;
    // the indexer pool: positional, so its table entries can be written before the positions are
    const int need_idx = ((clamped + 3) / 4 + m.idx_bps - 1) / m.idx_bps;
    if (need_idx > m.cur_idx_slots) {
        const int add = need_idx - m.cur_idx_slots;
        std::vector<uint8_t*> ptrs;
        if (!m.acquire_vram_slots(add, ptrs, s, err)) return false;
        for (int i = 0; i < add; ++i) m.h_idx_slot_base[m.cur_idx_slots + i] = ptrs[i];
        cudaMemcpyAsync(m.d_idx_slot_base + m.cur_idx_slots, m.h_idx_slot_base + m.cur_idx_slots, static_cast<size_t>(add) * sizeof(uint8_t*),
                        cudaMemcpyHostToDevice, s);
        m.cur_idx_slots = need_idx;
    }
    // the Hot-KV pages: the whole sequence while it fits, else the sinks + the recency ring (a spilling sequence recycles the ring's pages)
    const int keep_pg = (clamped + kKvPageTokens - 1) / kKvPageTokens;
    const size_t want_pages = static_cast<size_t>(n_L) * static_cast<size_t>(std::min(keep_pg, m.hot_pg64_cap));
    const size_t held_pages = static_cast<size_t>(m.cur_hot_vram_slots) * static_cast<size_t>(m.pages_per_slot);
    if (want_pages > held_pages && !m.ensure_free_hot_pages(m.free_hot_pages.size() + (want_pages - held_pages), s, err)) return false;
    // the Selection-LRU, which a sequence takes whole when it first spills
    if (keep_pg > m.hot_pg64_cap && m.b_lru_slots > 0 && !m.lru_slots_acquired && m.h_lru_slot_base) {
        std::vector<uint8_t*> ptrs;
        if (!m.acquire_vram_slots(m.b_lru_slots, ptrs, s, err)) return false;
        for (int i = 0; i < m.b_lru_slots; ++i) m.h_lru_slot_base[i] = ptrs[i];
        cudaMemcpyAsync(m.d_lru_slot_base, m.h_lru_slot_base, static_cast<size_t>(m.b_lru_slots) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
        m.lru_slots_acquired = true;
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("KvTierManager::reserve_slots: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool KvTierManager::set_hot_budget(const KvTierConfig& hot, int keep_tokens, cudaStream_t s, std::string& err) {
    if (!impl_) { err = "KvTierManager::set_hot_budget: not initialised"; return false; }
    Impl& m = *impl_;
    if (hot.kv_dtype != m.cfg.kv_dtype || hot.n_layers != m.cfg.n_layers || hot.max_seq != m.cfg.max_seq || hot.policy != m.cfg.policy) {
        err = "KvTierManager::set_hot_budget: the configuration differs from the manager's in more than its hot budget";
        return false;
    }
    if (!m.view.d_decode_stage || !m.view.d_prefill_stage) {
        err = "KvTierManager::set_hot_budget: the manager has no staging set (it was created with a configuration that never spills)";
        return false;
    }
    if (!m.lru_tables_known) {   // the geometry is still the one of init: its Selection-LRU tables bound every later one
        m.lru_slots_cap = m.d_lru_slot_base ? m.b_lru_slots : 0;
        m.lru_cap_alloc = m.d_lru_tag ? m.view.lru_cap_per_layer : 0;
        m.lru_tables_known = true;
    }
    const KvTierGeometry g = kv_tier_geometry(m.slot_bytes, hot);
    const bool g_lru = g.b_lru_slots > 0 && g.lru_cap > 0;
    if (g_lru && (g.lru_cap > m.lru_cap_alloc || g.b_lru_slots > m.lru_slots_cap)) {
        err = "KvTierManager::set_hot_budget: the Selection-LRU tables are smaller than this budget needs";
        return false;
    }
    cudaDeviceSynchronize();   // the pages, the tables and their host mirrors are settled; nothing reads them until this returns
    const int n_L = m.cfg.n_layers;
    const int cur = m.cur_pg64;
    const int keep_pg = std::max(cur, (std::min(std::max(0, keep_tokens), m.cfg.max_seq) + kKvPageTokens - 1) / kKvPageTokens);
    const bool spill_now = cur > g.hot_pg64_cap;
    auto in_hot_set = [&](int pg) { return !spill_now || pg < g.sink_pg64 || pg >= cur - g.ring_pg64; };

    // ---- 1. take everything first (cold pages for the pages that leave VRAM, the op ring, new Selection-LRU slots): nothing has changed if one fails
    struct Demotion {
        size_t idx;
        int layer, pg;
        uint8_t* vram;
        uint8_t* ram;
    };
    std::vector<Demotion> demote;
    for (int L = 0; L < n_L; ++L) {
        const size_t base = static_cast<size_t>(L) * m.max_pg64;
        for (int pg = 0; pg < cur; ++pg) {
            const size_t i = base + static_cast<size_t>(pg);
            if (m.h_page_is_ram[i] == 0 && m.h_page_ptr[i] != nullptr && !in_hot_set(pg)) demote.push_back(Demotion{i, L, pg, m.h_page_ptr[i], nullptr});
        }
    }
    // (the pool slots first: a refusal of the pool then leaves nothing taken; the cold pages after them go back to their mark on a refusal)
    const bool has_ram_after = m.host_has_ram || !demote.empty();
    const int held_lru = m.lru_slots_acquired ? m.b_lru_slots : 0;
    const int want_lru = g_lru && (has_ram_after || keep_pg > g.hot_pg64_cap) ? g.b_lru_slots : 0;
    std::vector<uint8_t*> lru_new;
    if (want_lru > held_lru && !m.acquire_vram_slots(want_lru - held_lru, lru_new, s, err)) return false;
    // the Hot-KV slots the reservation of the new budget needs beyond the ones held (a larger budget; step 4 takes nothing more then): a budget the
    // pool cannot give now changes nothing, the sequence keeps the cap it holds and goes on (its pages beyond it the tiered way)
    std::vector<uint8_t*> hot_new;
    auto give_back_taken = [&] {
        std::vector<uint8_t*> taken = lru_new;
        taken.insert(taken.end(), hot_new.begin(), hot_new.end());
        if (m.pool && !taken.empty()) m.pool->release_slots(m.owner, taken, s);
    };
    {
        const size_t res_pages = static_cast<size_t>(n_L) * static_cast<size_t>(std::min(keep_pg, g.hot_pg64_cap));
        const size_t held_pages = static_cast<size_t>(m.cur_hot_vram_slots) * static_cast<size_t>(m.pages_per_slot);
        if (res_pages > held_pages) {
            const int add = static_cast<int>((res_pages - held_pages + m.pages_per_slot - 1) / m.pages_per_slot);
            bool ok = m.cur_hot_vram_slots + add <= g.b_ring_slots;
            if (!ok) err = "KvTierManager: Hot-KV VRAM slot budget exceeded";
            else ok = m.acquire_vram_slots(add, hot_new, s, err);
            if (!ok) {
                hot_new.clear();
                give_back_taken();
                return false;
            }
        }
    }
    const ColdSlabPool::Mark cold_mark = m.slabs.mark();
    for (Demotion& d : demote)
        if (!m.slabs.alloc_page(static_cast<size_t>(m.page64_bytes), d.ram, err)) {
            m.slabs.rewind(cold_mark);
            m.slabs.revive();
            give_back_taken();
            return false;
        }
    if (!demote.empty() && !m.ensure_op_ring(demote.size(), err)) {
        m.slabs.rewind(cold_mark);
        give_back_taken();
        return false;
    }

    // ---- 2. the new geometry; the pages that leave VRAM: the tables name their cold pages, the copies and the device tables follow on the stream
    const int old_lru_cap = m.view.lru_cap_per_layer;
    const int old_b_lru = m.b_lru_slots;
    m.b_ring_slots = g.b_ring_slots;
    m.b_lru_slots = g.b_lru_slots;
    m.hot_pg64_cap = g.hot_pg64_cap;
    m.sink_pg64 = g.sink_pg64;
    m.ring_pg64 = g.ring_pg64;   // (cfg stays the one of init: whether this manager may spill and lock cold slabs does not change)
    if (!demote.empty()) {
        std::vector<KvEvictOp> ops;
        ops.reserve(demote.size());
        for (const Demotion& d : demote) {
            ops.push_back(KvEvictOp{d.layer, d.pg, -1, 0, d.vram, d.ram});
            m.h_page_ptr[d.idx] = d.ram;
            m.h_page_is_ram[d.idx] = 1;
            m.free_hot_pages.push_back(d.vram);
        }
        if (m.op_ring_head + ops.size() > m.op_ring_cap) m.op_ring_head = 0;
        std::memcpy(m.h_op_ring + m.op_ring_head, ops.data(), ops.size() * sizeof(KvEvictOp));
        launch_kv_evict_copy(m.d_page_ptr, m.d_page_is_ram, m.d_has_ram, m.d_op_ring + m.op_ring_head, static_cast<int>(ops.size()), m.max_pg64,
                             m.page64_bytes, s);
        m.op_ring_head = (m.op_ring_head + ops.size()) % m.op_ring_cap;
        m.host_has_ram = true;
    }
    // the Selection-LRU only caches copies of cold blocks: a new size starts empty
    if (g.lru_cap != old_lru_cap || g.b_lru_slots != old_b_lru) {
        if (g_lru && m.d_hot_slot) launch_kv_reset_lru(m.d_hot_slot, m.d_lru_tag, m.d_lru_ref, m.d_lru_hand, n_L, m.max_blocks, g.lru_cap, s);
        m.view.lru_cap_per_layer = g_lru ? g.lru_cap : 0;
    }
    std::vector<uint8_t*> give_back;
    if (want_lru > held_lru) {
        for (int i = 0; i < want_lru - held_lru; ++i) m.h_lru_slot_base[held_lru + i] = lru_new[static_cast<size_t>(i)];
        cudaMemcpyAsync(m.d_lru_slot_base + held_lru, m.h_lru_slot_base + held_lru, static_cast<size_t>(want_lru - held_lru) * sizeof(uint8_t*),
                        cudaMemcpyHostToDevice, s);
    } else {
        for (int i = want_lru; i < held_lru; ++i) give_back.push_back(m.h_lru_slot_base[i]);
    }
    m.lru_slots_acquired = want_lru > 0;

    // ---- 3. the Hot-KV slots the reservation does not need go back whole: pages move out of the emptiest slots until enough slots are free
    const size_t need_pages = static_cast<size_t>(n_L) * static_cast<size_t>(std::min(keep_pg, m.hot_pg64_cap));
    const int need_slots = static_cast<int>((need_pages + m.pages_per_slot - 1) / m.pages_per_slot);
    int surplus = m.cur_hot_vram_slots - need_slots;
    const uint8_t* anchor = m.pool && m.cur_idx_slots > 0 ? m.h_idx_slot_base[0] : nullptr;
    if (m.pool && surplus > 0 && anchor) {
        struct SlotUse {
            uint8_t* base = nullptr;
            std::vector<uint8_t*> free_pages;
            std::vector<size_t> used;   // table entries whose page lies in the slot
        };
        std::vector<SlotUse> slots;     // sorted by base
        auto slot_of = [&](uint8_t* p) -> SlotUse& {
            uint8_t* b = slot_base_on_grid(p, anchor, m.slot_bytes);
            auto it = std::lower_bound(slots.begin(), slots.end(), b, [](const SlotUse& u, uint8_t* x) { return u.base < x; });
            if (it == slots.end() || it->base != b) {
                it = slots.insert(it, SlotUse{});
                it->base = b;
            }
            return *it;
        };
        for (uint8_t* p : m.free_hot_pages) slot_of(p).free_pages.push_back(p);
        for (int L = 0; L < n_L; ++L) {
            const size_t base = static_cast<size_t>(L) * m.max_pg64;
            for (int pg = 0; pg < cur; ++pg) {
                const size_t i = base + static_cast<size_t>(pg);
                if (m.h_page_is_ram[i] == 0 && m.h_page_ptr[i] != nullptr) slot_of(m.h_page_ptr[i]).used.push_back(i);
            }
        }
        // every page of a Hot-KV slot is either free or in use, so the slots found are the slots held; anything else would name wrong slots
        bool whole = static_cast<int>(slots.size()) == m.cur_hot_vram_slots;
        for (const SlotUse& u : slots) whole = whole && static_cast<int>(u.free_pages.size() + u.used.size()) == m.pages_per_slot;
        std::vector<uint8_t*> hot_back;
        while (whole && surplus > 0 && !slots.empty()) {
            size_t victim = 0;   // the slot with the fewest pages in use
            for (size_t k = 1; k < slots.size(); ++k)
                if (slots[k].used.size() < slots[victim].used.size()) victim = k;
            size_t free_elsewhere = 0;
            for (size_t k = 0; k < slots.size(); ++k)
                if (k != victim) free_elsewhere += slots[k].free_pages.size();
            if (slots[victim].used.size() > free_elsewhere) break;   // (cannot happen while slots beyond the reservation are held)
            for (size_t i : slots[victim].used) {   // each page in use moves to a free page of another slot (device to device, the same bytes)
                size_t dst = slots.size();
                for (size_t k = 0; k < slots.size(); ++k)
                    if (k != victim && !slots[k].free_pages.empty() && (dst == slots.size() || slots[k].used.size() > slots[dst].used.size())) dst = k;
                uint8_t* q = slots[dst].free_pages.back();
                slots[dst].free_pages.pop_back();
                cudaMemcpyAsync(q, m.h_page_ptr[i], static_cast<size_t>(m.page64_bytes), cudaMemcpyDeviceToDevice, s);
                m.h_page_ptr[i] = q;
                slots[dst].used.push_back(i);
            }
            hot_back.push_back(slots[victim].base);
            slots.erase(slots.begin() + static_cast<std::ptrdiff_t>(victim));
            --surplus;
        }
        if (whole) {
            m.free_hot_pages.clear();
            for (const SlotUse& u : slots) m.free_hot_pages.insert(m.free_hot_pages.end(), u.free_pages.begin(), u.free_pages.end());
            m.cur_hot_vram_slots -= static_cast<int>(hot_back.size());
            give_back.insert(give_back.end(), hot_back.begin(), hot_back.end());
        } else {
            console::detail("  [kv-tiers] the Hot-KV pages do not fill whole pool slots: the hot budget shrank without giving slots back\n");
        }
    }
    // the device page tables follow the host ones (after the eviction copies and the page moves, on the same stream)
    if (!demote.empty() || !give_back.empty()) {
        for (int L = 0; L < n_L && cur > 0; ++L) {
            const size_t base = static_cast<size_t>(L) * m.max_pg64;
            cudaMemcpyAsync(m.d_page_ptr + base, m.h_page_ptr + base, static_cast<size_t>(cur) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(m.d_page_is_ram + base, m.h_page_is_ram + base, static_cast<size_t>(cur), cudaMemcpyHostToDevice, s);
        }
    }
    cudaDeviceSynchronize();
    if (m.pool && !give_back.empty()) {
        const int n = m.pool->release_slots(m.owner, give_back, s);
        if (n != static_cast<int>(give_back.size()))
            console::detail("  [kv-tiers] %zu pool slots were to go back after a smaller hot budget, the pool took %d\n", give_back.size(), n);
    }
    if (!hot_new.empty()) m.add_hot_slots(hot_new);   // (taken in step 1)

    // ---- 4. what the reservation needs beyond what is held (a larger budget): taken now, not in the middle of the stream
    const bool reserved = reserve_slots(keep_pg * kKvPageTokens, s, err);
    // ---- 5. a larger budget: the cold pages of its hot set come back into the free Hot-KV pages (the same bytes; as many as those pages hold
    // when the reservation above could not be completed)
    rehot_hot_set(s);
    if (!reserved) return false;
    cudaDeviceSynchronize();
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("KvTierManager::set_hot_budget: ") + cudaGetErrorString(ce); return false; }
    return true;
}

// The hot set of the current geometry: every page while the sequence fits the Hot-KV pages (cur_pg64 <= hot_pg64_cap), else the sinks and the
// recency ring (ensure_kv's tiered step keeps exactly these in VRAM and evicts any other VRAM page at its next growth, so a page brought back
// outside them would go cold again). Its cold pages go into free Hot-KV pages, the newest first (the ring's tail, then the sinks), as far as the
// free pages go. The page tables follow on the stream; when no cold page is left the layer flags go back to all-VRAM and the Selection-LRU (it
// caches copies of cold blocks only) starts empty. Where a page lives changes no result.
int KvTierManager::rehot_hot_set(cudaStream_t s) {
    if (!impl_) return 0;
    Impl& m = *impl_;
    if (!m.host_has_ram || m.free_hot_pages.empty()) return 0;
    cudaDeviceSynchronize();   // the pages, the tables and their host mirrors are settled; nothing reads them until this returns
    m.settle_mirrors();
    const int n_L = m.cfg.n_layers;
    const int cur = m.cur_pg64;
    const bool spill = cur > m.hot_pg64_cap;
    std::vector<int> order;   // pages of the hot set, newest first
    order.reserve(static_cast<size_t>(std::min(cur, m.hot_pg64_cap)));
    if (!spill) {
        for (int pg = cur - 1; pg >= 0; --pg) order.push_back(pg);
    } else {
        for (int pg = cur - 1; pg >= std::max(m.sink_pg64, cur - m.ring_pg64); --pg) order.push_back(pg);
        for (int pg = std::min(m.sink_pg64, cur) - 1; pg >= 0; --pg) order.push_back(pg);
    }
    int moved = 0;
    for (const int pg : order) {
        for (int L = 0; L < n_L && !m.free_hot_pages.empty(); ++L) {
            const size_t i = static_cast<size_t>(L) * m.max_pg64 + static_cast<size_t>(pg);
            if (m.h_page_is_ram[i] == 0 || m.h_page_ptr[i] == nullptr) continue;
            uint8_t* q = m.free_hot_pages.back();   // the page's bytes into a free Hot-KV page (pinned RAM -> VRAM, the same bytes)
            m.free_hot_pages.pop_back();
            cudaMemcpyAsync(q, m.h_page_ptr[i], static_cast<size_t>(m.page64_bytes), cudaMemcpyDefault, s);
            m.h_page_ptr[i] = q;
            m.h_page_is_ram[i] = 0;
            ++moved;
        }
        if (m.free_hot_pages.empty()) break;
    }
    if (moved == 0) return 0;
    bool any_ram = false;   // a cold page left anywhere (outside the hot set, or the free pages ran out)
    for (int L = 0; L < n_L && !any_ram; ++L) {
        const size_t base = static_cast<size_t>(L) * m.max_pg64;
        for (int pg = 0; pg < cur; ++pg)
            if (m.h_page_is_ram[base + static_cast<size_t>(pg)] != 0) { any_ram = true; break; }
    }
    for (int L = 0; L < n_L && cur > 0; ++L) {   // the device page tables follow the host ones, on the same stream
        const size_t base = static_cast<size_t>(L) * m.max_pg64;
        cudaMemcpyAsync(m.d_page_ptr + base, m.h_page_ptr + base, static_cast<size_t>(cur) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(m.d_page_is_ram + base, m.h_page_is_ram + base, static_cast<size_t>(cur), cudaMemcpyHostToDevice, s);
    }
    if (!any_ram) {
        cudaMemsetAsync(m.d_has_ram, 0, static_cast<size_t>(n_L) * sizeof(uint32_t), s);
        if (m.d_hot_slot && m.view.lru_cap_per_layer > 0)
            launch_kv_reset_lru(m.d_hot_slot, m.d_lru_tag, m.d_lru_ref, m.d_lru_hand, n_L, m.max_blocks, m.view.lru_cap_per_layer, s);
        m.host_has_ram = false;
    }
    cudaDeviceSynchronize();   // the host mirrors may be rewritten by the next step at once
    m.pages_back += static_cast<uint64_t>(moved);
    return moved;
}

bool KvTierManager::rehot_cold_pages(cudaStream_t s, std::string& err) {
    if (!impl_) { err = "KvTierManager::rehot_cold_pages: not initialised"; return false; }
    Impl& m = *impl_;
    if (!m.host_has_ram) return true;
    if (m.cur_pg64 > m.hot_pg64_cap) { err = "KvTierManager::rehot_cold_pages: the hot budget does not cover the sequence"; return false; }
    cudaDeviceSynchronize();   // the pages, the tables and their host mirrors are settled; nothing reads them until this returns
    const int n_L = m.cfg.n_layers;
    const int cur = m.cur_pg64;
    std::vector<size_t> cold;
    for (int L = 0; L < n_L; ++L) {
        const size_t base = static_cast<size_t>(L) * m.max_pg64;
        for (int pg = 0; pg < cur; ++pg) {
            const size_t i = base + static_cast<size_t>(pg);
            if (m.h_page_is_ram[i] != 0 && m.h_page_ptr[i] != nullptr) cold.push_back(i);
        }
    }
    if (cold.size() > m.free_hot_pages.size()) {
        err = "KvTierManager::rehot_cold_pages: " + std::to_string(cold.size()) + " cold pages and " + std::to_string(m.free_hot_pages.size()) +
              " free Hot-KV pages";
        return false;
    }
    for (const size_t i : cold) {   // the page's bytes into a free Hot-KV page (pinned RAM -> VRAM, the same bytes)
        uint8_t* q = m.free_hot_pages.back();
        m.free_hot_pages.pop_back();
        cudaMemcpyAsync(q, m.h_page_ptr[i], static_cast<size_t>(m.page64_bytes), cudaMemcpyDefault, s);
        m.h_page_ptr[i] = q;
        m.h_page_is_ram[i] = 0;
    }
    for (int L = 0; L < n_L && cur > 0; ++L) {   // the device page tables follow the host ones, on the same stream
        const size_t base = static_cast<size_t>(L) * m.max_pg64;
        cudaMemcpyAsync(m.d_page_ptr + base, m.h_page_ptr + base, static_cast<size_t>(cur) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(m.d_page_is_ram + base, m.h_page_is_ram + base, static_cast<size_t>(cur), cudaMemcpyHostToDevice, s);
    }
    cudaMemsetAsync(m.d_has_ram, 0, static_cast<size_t>(n_L) * sizeof(uint32_t), s);
    if (m.d_hot_slot && m.view.lru_cap_per_layer > 0)   // the Selection-LRU only caches copies of cold blocks: none is left
        launch_kv_reset_lru(m.d_hot_slot, m.d_lru_tag, m.d_lru_ref, m.d_lru_hand, n_L, m.max_blocks, m.view.lru_cap_per_layer, s);
    m.host_has_ram = false;
    cudaDeviceSynchronize();
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("KvTierManager::rehot_cold_pages: ") + cudaGetErrorString(ce); return false; }
    return true;
}

// ---- One manager takes over the sequence of another ----

bool KvTierManager::can_adopt(const KvTierManager& src_mgr, std::string& err) const {
    if (!impl_ || !src_mgr.impl_ || &src_mgr == this) { err = "KvTierManager::adopt: not initialised"; return false; }
    const Impl& m = *impl_;
    const Impl& o = *src_mgr.impl_;
    if (!m.pool || m.pool != o.pool) { err = "KvTierManager::adopt: the managers do not share one pool"; return false; }
    if (m.cur_pg64 != 0 || m.cur_idx_slots != 0 || m.cur_hot_vram_slots != 0 || m.lru_slots_acquired || m.pool->slots_of(m.owner) != 0) {
        err = "KvTierManager::adopt: this manager still holds a sequence";
        return false;
    }
    // the tables are copied entry for entry and the kernels index them with this manager's geometry: it must be the same
    const bool same = m.cfg.kv_dtype == o.cfg.kv_dtype && m.cfg.n_layers == o.cfg.n_layers && m.slot_bytes == o.slot_bytes && m.page64_bytes == o.page64_bytes &&
                      m.block_bytes == o.block_bytes && m.pages_per_slot == o.pages_per_slot && m.idx_bps == o.idx_bps && m.max_pg64 == o.max_pg64 &&
                      m.max_blocks == o.max_blocks && m.max_idx_slots == o.max_idx_slots && m.b_ring_slots == o.b_ring_slots && m.b_lru_slots == o.b_lru_slots &&
                      m.hot_pg64_cap == o.hot_pg64_cap && m.sink_pg64 == o.sink_pg64 && m.ring_pg64 == o.ring_pg64 &&
                      m.view.lru_cap_per_layer == o.view.lru_cap_per_layer && m.view.lru_blocks_per_slot == o.view.lru_blocks_per_slot;
    if (!same) { err = "KvTierManager::adopt: the sequence's KV geometry (its hot budget) differs from this manager's"; return false; }
    const int lru_slots = m.lru_tables_known ? m.lru_slots_cap : (m.d_lru_slot_base ? m.b_lru_slots : 0);
    const int lru_cap = m.lru_tables_known ? m.lru_cap_alloc : (m.d_lru_tag ? m.view.lru_cap_per_layer : 0);
    if ((o.lru_slots_acquired && (!m.h_lru_slot_base || lru_slots < o.b_lru_slots)) || (o.view.lru_cap_per_layer > 0 && (!m.d_hot_slot || lru_cap < o.view.lru_cap_per_layer))) {
        err = "KvTierManager::adopt: this manager's Selection-LRU tables are smaller than the sequence's";
        return false;
    }
    if (o.host_has_ram && (!m.view.d_decode_stage || !m.view.d_prefill_stage)) {
        err = "KvTierManager::adopt: the sequence has cold pages and this manager has no staging set";
        return false;
    }
    return true;
}

bool KvTierManager::adopt(KvTierManager& src_mgr, cudaStream_t s, std::string& err) {
    if (!can_adopt(src_mgr, err)) return false;
    Impl& m = *impl_;
    Impl& o = *src_mgr.impl_;
    cudaDeviceSynchronize();   // the other sequence's page moves and tables are settled; nothing reads either until this returns
    if (!m.pool->merge_owner(o.owner, m.owner)) { err = "KvTierManager::adopt: the pool could not hand the sequence's slots over"; return false; }
    if (!m.slabs.adopt(o.slabs)) {
        m.pool->merge_owner(m.owner, o.owner);   // this manager held none before: every slot goes back
        err = "KvTierManager::adopt: the cold slabs could not be handed over";
        return false;
    }
    const int n_L = m.cfg.n_layers;
    const size_t pt = static_cast<size_t>(n_L) * static_cast<size_t>(m.max_pg64);
    // host mirrors, then the device tables (the same bytes, into this manager's arrays: the graphs that read them keep their addresses)
    std::memcpy(m.h_page_ptr, o.h_page_ptr, pt * sizeof(uint8_t*));
    std::memcpy(m.h_page_is_ram, o.h_page_is_ram, pt);
    std::memcpy(m.h_idx_slot_base, o.h_idx_slot_base, static_cast<size_t>(m.max_idx_slots) * sizeof(uint8_t*));
    cudaMemcpyAsync(m.d_page_ptr, o.d_page_ptr, pt * sizeof(uint8_t*), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(m.d_page_is_ram, o.d_page_is_ram, pt, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(m.d_has_ram, o.d_has_ram, static_cast<size_t>(n_L) * sizeof(uint32_t), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(m.d_idx_slot_base, o.d_idx_slot_base, static_cast<size_t>(m.max_idx_slots) * sizeof(uint8_t*), cudaMemcpyDeviceToDevice, s);
    if (o.lru_slots_acquired && o.b_lru_slots > 0) {
        std::memcpy(m.h_lru_slot_base, o.h_lru_slot_base, static_cast<size_t>(o.b_lru_slots) * sizeof(uint8_t*));
        cudaMemcpyAsync(m.d_lru_slot_base, o.d_lru_slot_base, static_cast<size_t>(o.b_lru_slots) * sizeof(uint8_t*), cudaMemcpyDeviceToDevice, s);
    }
    const int lru_cap = o.view.lru_cap_per_layer;
    if (lru_cap > 0 && o.d_hot_slot && m.d_hot_slot) {   // the Selection-LRU's blocks are copies in the slots above: its state comes along
        cudaMemcpyAsync(m.d_hot_slot, o.d_hot_slot, static_cast<size_t>(n_L) * m.max_blocks * sizeof(uint16_t), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(m.d_lru_tag, o.d_lru_tag, static_cast<size_t>(n_L) * lru_cap * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(m.d_lru_ref, o.d_lru_ref, static_cast<size_t>(n_L) * lru_cap, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(m.d_lru_hand, o.d_lru_hand, static_cast<size_t>(n_L) * sizeof(uint32_t), cudaMemcpyDeviceToDevice, s);
    }
    m.cur_idx_slots = o.cur_idx_slots;
    m.cur_hot_vram_slots = o.cur_hot_vram_slots;
    m.lru_slots_acquired = o.lru_slots_acquired;
    m.cur_pg64 = o.cur_pg64;
    m.host_has_ram = o.host_has_ram;
    m.free_hot_pages = std::move(o.free_hot_pages);
    // the other manager holds nothing now (its owner has no slot left, its slabs are here)
    o.free_hot_pages.clear();
    o.cur_idx_slots = o.cur_hot_vram_slots = o.cur_pg64 = 0;
    o.lru_slots_acquired = false;
    o.host_has_ram = false;
    std::memset(o.h_page_ptr, 0, pt * sizeof(uint8_t*));
    std::memset(o.h_page_is_ram, 0, pt);
    std::memset(o.h_idx_slot_base, 0, static_cast<size_t>(o.max_idx_slots) * sizeof(uint8_t*));
    cudaMemsetAsync(o.d_has_ram, 0, static_cast<size_t>(n_L) * sizeof(uint32_t), s);
    const cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) { err = std::string("KvTierManager::adopt: ") + cudaGetErrorString(ce); return false; }
    return true;
}

}  // namespace bfuzed
