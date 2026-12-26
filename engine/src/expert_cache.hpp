#pragma once

#include "cache/device_cache_view.hpp"
#include "cache/file_reader.hpp"
#include "cache/file_stager.hpp"
#include "cache/plan_refusals.hpp"
#include "cache/size_classes.hpp"
#include "cache/ssd_slots.hpp"
#include "memory/layout_epoch.hpp"
#include "memory/vmm_arena.hpp"
#include "model_loader.hpp"
#include "util/activity.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace bfuzed {
struct ExpertCacheStats {
    uint64_t total_lookups = 0;
    uint64_t vram_hits = 0;
    uint64_t ram_misses = 0;
    uint64_t pcie_bytes_transferred = 0;
    uint64_t misses_scored = 0;     // misses at layers >= 2
    int capacity_slots = 0;
    int occupied_slots = 0;
    uint64_t ram_pool_bytes = 0;    // size of the RAM pool (experts not in VRAM + spares)
    int ram_pool_slots = 0;
    int ram_spare_slots = 0;
    uint64_t ram_optional_bytes = 0;  // reclaimable RAM above the protected reserve at load (the optional live copies): what the engine can give back for other uses
    int vram_resident_experts = 0;
    uint64_t evictions = 0;         // VRAM evictions (device + host path)
    uint64_t evictions_written = 0; // ... of which needed a real write-back to RAM (the rest took their stale-valid RAM slot back)
    uint64_t bypassed = 0;          // admission control: misses computed from their RAM copy without being promoted
    uint64_t misses_committed = 0;  // planner (device path): misses of windows that have been committed (a layer's expert counted once per window)
    uint64_t misses_rejected = 0;   // ... of which no committed row asked for the expert (pure speculation cost)
    uint64_t evict_failures = 0;    // an expert had to leave its slot for a KV page and no reclaimable RAM slot of its class was left (a bug if > 0)
};

struct CacheOptions {
    int peer_experts = 0;                // experts the second GPU owns: the hottest of those outside VRAM; they get no RAM slot (the peer's arena holds them)
    int ram_expert_limit = 0x7FFFFFFF;   // experts outside VRAM that may be held in RAM; the rest stay in the model file (SSD tier)
    bool segmented = false;         // the pool is one address range backed by segments that can be given back (--dynamic-vram)
    uint64_t segment_bytes = 256ull << 20;   // size of one segment of the segmented pool
    bool retry_smaller = true;      // a refused pool allocation is retried at 3/4 of the size (false: an explicit budget fails instead)
    bool ssd_cached = true;         // the SSD tier reads the model file through the OS file cache (false: around it)
    bool file_armed = false;        // arm the SSD tier also when RAM holds every expert outside VRAM (it starts empty): a RAM give-back (--dynamic-ram) can then leave the coldest RAM experts in the model file
    int ssd_window_reads = 0;       // SSD tier: the reads the widest decode window can post (ssd_window_reads): the trim keeps that many read slots free
    uint64_t pinned_cap_bytes = 0;  // most page-locked RAM the pool may take (0 = no limit known)
    uint64_t pool_budget_bytes = 0; // RAM the pool (experts + reclaimable slots) may take at exact class bytes; optional reclaimable slots shrink to fit (0 = no limit known)
    int reserve_spare_slots = 0;    // the protected working reserve of the reclaimable slots (loans, KV, prefill, class floors), in slot_bytes() units; the rest is optional
    bool background = false;        // init() does not wait until the experts are there (ExpertCache::loaded)
    int spare_slots = 2048;         // reclaimable RAM slots in slot_bytes() units (covers worst-case KV + prefill workspace tail + stale homes)
    float fast_half_life = 8.0f;    // half-lives (in decode steps) of the two decayed counts, and the weight of the fast one
    float slow_half_life = 64.0f;
    float fast_weight = 0.1f;
    bool admit = false;             // misses whose score does not beat the victim's stay where they are
    Activity* activity = nullptr;   // whether requests run: the thread that reads for the windows sleeps while none does (null: they always do)
    std::function<void()> wake;     // chunks that were prepared for a take-back are ready: the engine's thread may be asleep
};

// The share (percent) of the routing that lands on the `n_file_experts` coldest experts of the profile (the ones that stay in the model file
// when RAM cannot hold them) of a model with `n_layers` expert layers; -1 when there is no profile.
double expert_file_routing_share_pct(int n_file_experts, int n_layers);

// Dynamic VRAM cache for compressed BFuzed experts with decayed-frequency eviction.
// Transfers compressed bytes over PCIe on a dedicated DMA stream (`stream_dma`) to overlap with
// Shared Expert + VRAM Hit computation on `stream_compute`.
//
// Memory tiers: every expert lives in exactly one place, a VRAM slot or a RAM pool slot, and the two swap on promotion.
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // `vram_budget_gb <= 0` auto-sizes to available free VRAM minus a headroom.
    // Reads the expert blobs from the model file here (once each: into the VRAM slot or the RAM pool).
    bool init(const LoadedModel& model, double vram_budget_gb, std::string& err, const CacheOptions& opt = CacheOptions{});
    // With CacheOptions::background the experts still come, read by threads of their own, when init() is back: everything that knows where they lie may be made meanwhile, nothing may use or move one. loaded()
    // waits for them; false: they could not be read.
    bool loaded(std::string& err);
    void release();

    // Single-expert lookup/load for Chunked Prefill / Graphed Verify (returns gu_ptr, dn_ptr; sets `was_miss`)
    bool ensure_expert(int layer,
                       int expert_id,
                       cudaStream_t stream_dma,
                       const uint8_t*& gu_ptr_out,
                       const uint8_t*& dn_ptr_out,
                       bool& was_miss,
                       std::string& err);

    // Read-only residency probe (prefill): VRAM slot base of `gid` (= layer * 256 + expert) or nullptr when the
    // expert is not resident. Touches neither the LRU nor the stats. Pulls the host mirror from the device if needed.
    const uint8_t* peek_slot_base(int gid) {
        if (dev_active_) leave_device_mode();
        const int s = expert_to_slot_[gid];
        return s >= 0 ? slot_base(s) : nullptr;
    }

    // The layer experts of the pool's last slots, the last slot first, at most `n`: those whose slots KV pages and a prompt's workspace take first.
    std::vector<int> tail_residents(int n) {
        if (dev_active_) leave_device_mode();
        std::vector<int> r;
        for (int s = num_active_.load() - 1; s >= 0 && static_cast<int>(r.size()) < n; --s)
            if (const int g = slot_to_expert_[static_cast<size_t>(s)]; g >= 0 && g < kNumLayers * kNumExperts) r.push_back(g);
        return r;
    }

    // Prefill workspace borrowing (the experts of the borrowed slots go back to their RAM pool slot -- a flip when the
    // stale-valid copy is still there, else a synchronous write-back; nullptr if the RAM pool cannot take them): hands out the memory of the LAST
    // `n` cache slots as a contiguous block. The slots become free slots (index >= used_slots_), so the memory returns to the cache by
    // itself once the caller stops using it -- there is no explicit "return". Call only while no decode/verify step is in flight.
    // `min_experts` = expert slots that must stay on the expert side (the prefill's expert floor): 16 GB cards need the
    // headroom, so there is no fixed cap of num_active_/2.
    uint8_t* borrow_tail(int n, int min_experts = 256) {
        if (n <= 0 || n > lendable_slots(min_experts)) return nullptr;
        LayoutWrite lw(*this);
        uint8_t* p = borrow_tail_exclusive(n);
        if (p) ws_borrowed_ = true;
        return p;
    }
    // A loan of the last slots of the expert side to a borrower that returns them (the vision encoder's region): lend_tail records which
    // expert sat in each slot and borrows the slots as borrow_tail does; return_tail puts every recorded expert back into its own slot (the
    // bytes come from where the borrow sent them: its RAM slot, or the model file) and restores the fill level, so the slot map and the
    // contents of the expert side are what they were before the loan. Call only while no decode / verify step is in flight.
    struct TailLoan {
        int lo = 0, hi = 0;               // the evicted expert slots [lo, hi) (may be empty when the loan fits in the surplus)
        int used_before = 0;              // fill level of the expert side before the loan
        std::vector<int32_t> gids;        // expert of each slot in [lo, hi) (-1: empty)
        uint8_t* base = nullptr;
        bool active() const { return base != nullptr; }
    };
    bool lend_tail(int n, int min_experts, TailLoan& loan);
    bool return_tail(TailLoan& loan, cudaStream_t s, std::string& err);
    // Whole slot_bytes() units a borrow / loan can take from the end of active_bytes() without crossing max(min_experts, class floor).
    int lendable_slots(int min_experts) const;
    // Whether borrow_tail(n, min_experts) would find a RAM place for every expert it sends back (nothing is changed; leaves the device mode).
    bool can_borrow_tail(int n, int min_experts);
    // The page unit of the pool's tail (KV pages, workspace, lent segments): class 0's (the largest class's) slot size.
    size_t slot_bytes() const { return slot_stride_; }
    // ---- size classes, largest-first (class 0 = largest .. class_count()-1 = smallest): an expert of class c fits in any slot of class <= c ----
    int class_count() const { return geom_.n; }
    int class_first(int c) const { return geom_.first[c]; }
    int slot_class(int slot) const { return class_of_index(geom_, slot); }
    int expert_class(int gid) const { return expert_cls_[static_cast<size_t>(gid)]; }
    int ram_slot_class(int ram_index) const { return ram_class_of(ram_index); }
    // Minimum active expert slots required by the largest class's per-layer floor (0 for a single-class pool).
    int min_class_floor() const { return (geom_.n > 1 && !pre_floor_.empty()) ? pre_floor_[0] : 0; }
    // Total pool bytes (slots + surplus), surplus bytes, and byte end of the first `count` slots.
    uint64_t pool_bytes() const { return pool_bytes_; }
    uint64_t prefix_end_bytes(int count) const;
    // Slots (counted from slot 0) that lie entirely inside the first `bytes` of the pool (the whole range for one class: bytes / slot_bytes()).
    int slots_in_prefix(uint64_t bytes) const;
    // Whole-page KV grid anchored to mapped_bytes() / slot_bytes(): page p lives at pool + (mapped_pages() - 1 - p) * slot_bytes().
    uint64_t mapped_bytes() const { return mapped_bytes_; }
    int capacity_pages() const { return slot_stride_ ? static_cast<int>(pool_bytes_ / slot_stride_) : 0; }
    int mapped_pages() const { return slot_stride_ ? static_cast<int>(mapped_bytes_ / slot_stride_) : 0; }
    uint64_t active_bytes() const { return static_cast<uint64_t>(std::max(0, mapped_pages() - kv_reserved_pages_)) * slot_stride_; }
    uint8_t* page_ptr(int p) const { return vram_pool_ + static_cast<uint64_t>(mapped_pages() - 1 - p) * slot_stride_; }
    void set_mapped_bytes(uint64_t bytes);
    void set_active_slots(int na, int kv_pages);
    int max_kv_pages_for(int mapped_pg, int min_experts, int ram_margin) const;
    bool can_evict_slots_dev(int new_na, int old_na, int ram_margin);
    // The lowest expert end in [floor_na, old_na] for which can_evict_slots_dev(end, old_na, ram_margin) holds now (the live reclaimable RAM slots
    // and the slots that hold an expert; one device read): how far the KV side can grow without a RAM place it cannot have.
    int lowest_evictable_slot(int old_na, int floor_na, int ram_margin);
    bool all_lm_resident() const { return all_lm_resident_.load(std::memory_order_relaxed); }
    // RAM tier: can RAM pool slot `ram_index` hold expert `gid` (its class <= the expert's, i.e. stride >= expert's class stride)?
    bool ram_slot_holds(int ram_index, int gid) const { return ram_class_of(ram_index) <= expert_cls_[static_cast<size_t>(gid)]; }
    uint64_t ram_slot_bytes(int ram_index) const { return geom_.stride[ram_class_of(ram_index)]; }
    // The pool as the KV side sees it: slots minus the ones lent back to the driver.
    int slot_count() const { return num_slots_ - lent_slots_; }
    int capacity_slots() const { return num_slots_; }   // slots the pool was created with
    bool segmented() const { return segmented_; }
    VmmArena& arena() { return pool_arena_; }
    // ---- Dynamic RAM: the RAM pool is made of chunks of kRamChunkSlots slots; chunks can be given back to the system and taken again ----
    // Call with the device idle. Retiring a chunk first moves what lives in it: its experts are copied to reclaimable slots that stay when they
    // all fit there; with the SSD tier armed the hottest of them are copied while the floor allows and the others stay in the model file
    // (cache/ram_retire.hpp). The reclaimable slots that stay never go below the protected reserve (with experts in the file: the keep levels of
    // the reads), nor below what `needs` asks for. Returns how many chunks were retired / restored (0 with `err` set when none could be).
    struct RetireNeeds {
        int lease_pages = 0;          // one prompt chunk's workspace lease (slot_bytes() pages): the experts it would displace keep a place each, + 16;
                                      // only while no expert lives in the model file (then the file takes what a lease displaces)
        int lease_min_experts = 0;    // the lease's expert floor (it can take no more than lendable_slots(lease_min_experts) pages)
        uint64_t cold_bytes = 0;      // cold KV promised to the running requests and not yielded yet: reclaimable bytes on top of the slots above
    };
    int retire_ram_chunks(int want, const RetireNeeds& needs, std::string& err);
    int restore_ram_chunks(int want, std::string& err);
    // Taking chunks back is done in two steps: stage_ram_chunks() allocates and locks up to `want` retired chunks on a helper thread while
    // decode keeps running (no idle device needed), restore_ram_chunks() then only swaps the staged chunks in. A restore with nothing staged
    // stages first and waits. Returns true when the helper is idle, i.e. everything that could be staged is ready (or staging failed).
    bool stage_ram_chunks(int want);
    int ram_chunks_staged() const;
    int ram_chunks_retired() const { return chunks_retired_; }
    // What the last retire / restore cost: wall time, memory (un)locking share of it, experts copied or dropped, bytes copied.
    struct RamMove { double ms = 0, lock_ms = 0, background_ms = 0; int relocated = 0, dropped = 0; uint64_t copied_bytes = 0; };
    const RamMove& last_ram_move() const { return last_ram_move_; }
    // Reads of the model file the planner has asked for since the start.
    uint32_t file_reads_posted() const { return h_req_wr_ ? *reinterpret_cast<volatile uint32_t*>(h_req_wr_) : 0; }
    int ram_chunks_total() const { return static_cast<int>(ram_chunks_.size()); }
    uint64_t ram_chunk_bytes() const;   // the mean size of a chunk (chunks of different size classes differ)
    uint64_t ram_optional_bytes() const { return stats_.ram_optional_bytes; }   // the optional live copies at load: RAM that can go back without touching the protected reserve

    // ---- SSD tier: experts that live only in the model file ----
    // file_tier(): an expert lives only in the model file (from the load when RAM cannot hold every expert outside VRAM, or since a RAM give-back
    // left some there); every rule of the tier applies. file_armed(): the request ring, the reader and its thread exist, so a give-back may leave
    // experts in the file; while armed and empty every path is the one without a tier (the planner's switch is DeviceCacheView::file_live).
    bool file_tier() const { return file_tier_; }
    bool file_armed() const { return file_armed_; }
    int file_only_experts() const { return n_file_only_; }
    // Window engine: a cycle is about to run (keeps the reader's thread spinning for the reads that cycle will post).
    void file_wake() { file_wake_ns_.store(steady_ns(), std::memory_order_relaxed); }
    // Checked at every window enqueue (mapped words only, no device access): true when a trim is due -- the planner flagged that a FIFO of
    // reclaimable RAM slots fell below its alarm level or that a read took a listed expert's slot, and the last trim is long enough ago or the
    // reads since the lists were refilled near their budget (ssd_trim_due). Stays true until trim_ram_tier runs.
    bool file_trim_due();
    // A failed read, or a wait that ran out of time, is reported once here ("" when all is well).
    std::string file_error();
    // Returns reclaimable slots to the FIFOs by dropping the RAM-tier experts that score lowest and were not used in the last few steps (they live
    // in the file anyway), up to each FIFO's high-water mark (SsdTrimPolicy). Call with the device idle. Returns how many slots it freed.
    int trim_ram_tier();
    // Host reads for the prefill and the warm-up: the blob of `gid` is read into a pinned bounce slot; the caller copies it on a stream
    // and then calls file_release(token, that stream). nullptr + err on a failed read. A blob that file_post announced is already on its
    // way: the call waits for that read only.
    const uint8_t* file_stage(int gid, int& token, std::string& err);
    void file_release(int token, cudaStream_t after);
    // The prefill announces the experts it will stage from the model file, in the order of its file_stage calls: their reads go out
    // together (the drive's depth), as many as there are bounce slots, the rest as slots come back. file_post_clear drops what was
    // announced and not taken (the end of a chunk).
    void file_post(const int* gids, int n);
    void file_post_clear();

    void end_borrow() { LayoutWrite lw(*this); borrowed_lo_ = -1; ws_borrowed_ = false; }   // the workspace is no longer in use: its slots are ordinary free slots again
    // After end_borrow(), when the layer experts all sat in VRAM before the lease: brings every expert the lease displaced back into the
    // (now free) slots, so the expert side is exactly what it was before the lease (the resident-graph decode path stays valid). The experts come
    // from their RAM copies (or the model file), no statistics or frequency counters change. Returns true when nothing was to do or all came back; false (+ err)
    // on a copy error. When fewer free slots than displaced experts exist, nothing is done and the caller's normal warm-up fills what it can.
    bool restore_displaced_experts(cudaStream_t s, int& restored, std::string& err);
    // The KV side gave slots back (sequences that ended, VramPool::compact): the best-scoring experts that are not on the card and have a RAM copy go
    // into the free slots of a class that holds them (its own class first, then the next larger one); a resident expert never leaves for this.
    // Without it the freed slots, the smallest classes at the pool's end, refill only by decode misses of those classes. Host, between windows.
    bool refill_free_slots(cudaStream_t s, int& restored, std::string& err);
    // Re-reads the residency of every layer expert and returns whether all of them sit in VRAM (the flag may be stale after host-side fills).
    bool refresh_lm_resident() { refresh_all_lm_resident(); return all_lm_resident(); }

    // Prefill: installs `gid` (not resident; its compressed blob sits in the prefill staging ring at `src_vram`, `bytes` long)
    // into the lowest-score slot below the borrowed workspace whose expert belongs to a layer < `layer_limit` (those are not referenced by any
    // staged / decoded job still in flight), evicting it the normal way (clean when its stale-valid home is intact, else queued D2H of the
    // victim on `s`), then copies the blob D2D on `s`. No PCIe read: the blob was streamed for the prefill anyway. `p` seeds the frequency
    // counts. Admission control: refused when the victim scores at least as high as the newcomer. Returns true when installed.
    bool admit_swap(int gid, float p, const uint8_t* src_vram, size_t bytes, cudaStream_t s);
    // One scan per layer instead of one per admission (a scan prices every slot: 2 exp2 each): ranks the victims below the workspace whose
    // experts belong to layers < `layer_limit` by (score + dirty penalty) and keeps the `max_n` lowest for the admit_swap calls of this layer.
    void admit_prepare(int layer_limit, int max_n);
    // Seeds the decayed use counts of `gid` with the steady state of "routed to a fraction p of all tokens".
    void seed_freq(int gid, float p) {
        fast_[gid] = p * opt_.fast_half_life * 1.4427f;
        slow_[gid] = p * opt_.slow_half_life * 1.4427f;
        last_[gid] = window_;
    }

    // ---- KV pages (memory/vram_pool): the tail slots [num_active, slot_count) belong to the KV side ----
    int expert_slots() const { return num_active_.load(); }
    bool workspace_borrowed() const { return ws_borrowed_; }
    int ram_spares_at_load() const { return spare_cap_; }
    uint8_t* slot_base(int s) const { return class_slot_ptr(vram_pool_, geom_, s); }
    // Host bookkeeping only: the caller (VramPool) has already moved the experts of those slots away.
    void set_kv_reserved_slots(int n) {
        const uint64_t ab = static_cast<uint64_t>(std::max(0, mapped_pages() - n)) * slot_stride_;
        set_active_slots(slots_in_prefix(ab), n);
    }
    int empty_slots() const {   // slots holding no expert (host mirror; call outside decode)
        int n = 0;
        const int na = num_active_.load();
        for (int s = 0; s < na; ++s) n += (slot_to_expert_[s] < 0);
        return n;
    }

    // ---- Layout epoch: seqlock between every layout mutation and the integrity scrub ----
    // A layout mutation (borrow_tail / end_borrow / set_kv_reserved_slots / enter / leave_device_mode / the scrub's apply_repairs, or a VramPool
    // resize that wraps itself in a LayoutWrite) changes which expert lives in which slot, where the RAM copy is, and how many slots are experts.
    // The scrub samples layout_epoch().read_begin() before it reads a slot and discards the result unless read_ok() holds after it. While a writer
    // is inside, `quiesce(true)` has locked the scrub's GPU mutex (no CRC kernel in flight), `quiesce(false)` releases it. Writers nest (depth
    // counted under a recursive mutex: only the outermost bumps the epoch / runs the callback) and serialize.
    const LayoutEpoch& layout_epoch() const { return layout_epoch_; }
    // Registered by IntegrityScrub::start(), cleared by stop(). Null = no scrub. Not callable from inside a LayoutWrite.
    void set_layout_quiesce(std::function<void(bool)> fn) {
        std::lock_guard<std::recursive_mutex> lk(layout_mtx_);
        layout_quiesce_ = std::move(fn);
    }
    // Explicit pair for callers that cannot use the RAII guard (IntegrityScrub::pause_vram_resize / resume_vram_resize).
    void layout_begin() {
        layout_mtx_.lock();
        if (layout_depth_++ == 0) {
            layout_epoch_.begin_write();
            if (layout_quiesce_) layout_quiesce_(true);
        }
    }
    void layout_end() {
        if (--layout_depth_ == 0) {
            layout_epoch_.end_write();
            if (layout_quiesce_) layout_quiesce_(false);
        }
        layout_mtx_.unlock();
    }
    class LayoutWrite {
    public:
        explicit LayoutWrite(ExpertCache& c) : c_(c) { c_.layout_begin(); }
        ~LayoutWrite() { c_.layout_end(); }
        LayoutWrite(const LayoutWrite&) = delete;
        LayoutWrite& operator=(const LayoutWrite&) = delete;
    private:
        ExpertCache& c_;
    };

    ExpertCacheStats stats() const;
    void reset_stats();

    // ---- Device-resident cache (decode path). The device tables (expert->slot, CLOCK ref bits, ...)
    // become authoritative while `enter_device_mode()` is active; any host entry point (ensure_expert /
    // stats) transparently pulls the state back first, so both paths stay consistent.
    bool init_device(std::string& err);              // allocates tables; false if not all layers have device aliases
    bool device_capable() const { return dev_ready_; }

    // ---- second-GPU expert tier ----
    // The experts the second card owns (CacheOptions::peer_experts), hottest first: neither in VRAM, nor in RAM, nor served from the file.
    const std::vector<int>& peer_gids() const { return peer_gids_; }
    bool peer_owned(int gid) const { return gid >= 0 && gid < static_cast<int>(peer_owned_.size()) && peer_owned_[static_cast<size_t>(gid)] != 0; }
    // A swap with the peer: RAM pool slot `ram_index`, which holds `gid_old`, now holds `gid_new` (its bytes were written by the caller).
    // Device mode only, device idle: the device tables change (ramix, loc, holder).
    bool reassign_ram_slot(int ram_index, int gid_old, int gid_new);
    // Host address of a RAM-pool expert's blob (null when the expert is in VRAM).
    const uint8_t* ram_blob(int gid) const;
    // Use counts and tier tables as the device holds them (copies, device mode only; call with the device idle): the adaptive placement of the
    // second-GPU tier reads them.
    struct TierSnapshot {
        std::vector<int32_t> e2s, ramix, last;   // VRAM slot / RAM pool index / last window of use, per gid (-1: none)
        std::vector<float> fast, slow;           // decayed use counts, as of `last`
        int window = 0;
        float ifh = 0, ish = 0;                  // decay exponents per window
    };
    bool snapshot_tiers(TierSnapshot& out) const;
    const uint8_t* ram_blob_at(int ram_index) const { return ram_host_[static_cast<size_t>(ram_index)]; }
    // Per-gid slot of the expert on the peer card (device table, -1 = not peer-owned); the planner reads it through the view.
    void set_peer_slot_table(const int32_t* d_table) { dview_.peer_slot = d_table; }
    bool enter_device_mode();                        // host -> device state upload (if not already active)
    void leave_device_mode();                        // device -> host state download (if active)
    bool in_device_mode() const { return dev_active_.load(); }
    const DeviceCacheView& device_view() const { return dview_; }

    // ---- Expert location contract (prefill / other readers) ----
    // location(gid) (gid = layer*256 + expert): DEVICE pointer of the expert's current copy, valid for the whole slot
    // (add BFuzedExpertEntry::gu_offset / dn_offset): the VRAM slot when resident, else its RAM pool slot
    // (device alias of pinned memory). Readers must NOT insert/evict/swap; the call
    // pulls the device-resident state back to the host first (like ensure_expert). Valid until the next decode/verify step.
    const uint8_t* location(int gid);
    int n_expert_layers() const { return n_layers_; }

private:
    bool load_exclusive(std::string& err);
    void settle();                                 // no thread reads experts any more
    bool file_reader_start(std::string& err);
    uint8_t* borrow_tail_exclusive(int n);
    int acquire_freq_slot(int incoming_gid);
    // Balanced exchange (host mirror of pooldev::victim_dest_class / xchg_slack_ok): the RAM class an eviction of `old_gid` consumes (-1:
    // none) and whether it can leave; whether a deficit exchange (consumes class d, returns class r > d) keeps every prefix above its floor.
    int victim_dest_class_host(int old_gid, bool& leave) const;
    bool xchg_slack_ok_host(int d, int r) const;
    bool plan_class_slots(uint64_t target_bytes, std::vector<int>& n_per_class, uint64_t& pool_bytes_out, std::string& err) const;
    void refresh_all_lm_resident();
    bool can_leave_vram(int old_gid) const;   // clean (stale-valid RAM copy), or a reclaimable RAM slot of a class that holds it, or the SSD tier
    float host_score(int gid) const;
    void host_touch(int gid);
    // moves the victim (`old_gid`, may be -1) of `slot` to a spare RAM slot (queued D2H on `stream`) and
    // returns the host source of `gid`, whose RAM slot becomes a spare. Updates the host mirrors.
    const uint8_t* exclusive_swap_host(int gid, int slot, int old_gid, cudaStream_t stream);
    void free_device();
    void fetch_device_stats(unsigned long long (&out)[16]) const;

    std::atomic<bool> dev_active_{false};          // read by the scrub threads (device tables authoritative)
    bool dev_ready_ = false;
    DeviceCacheView dview_{};
    unsigned long long dev_stats_reset_[16] = {};   // device counters are cumulative; baseline at reset
    std::string placement_policy_;                  // the initial placement actually applied
    int free_at_reset_[kMaxSlotClasses] = {};      // free RAM places per class when the statistics were last reset (the start of a decode)
    bool xchg_on_ = false;                         // balanced exchange active (several size classes)
    int xchg_floor_[kMaxSlotClasses] = {};         // protected free RAM places per class (a deficit exchange may not take a prefix below their sum)
    uint64_t host_xchg_balanced_ = 0, host_xchg_deficit_ = 0, host_xchg_refused_ = 0;   // host paths (prefill): balanced picks, deficit picks, admissions refused
    uint8_t* dev_blob_ = nullptr;                  // single allocation backing all device tables
    int victim_old_ = -1;
    // acquire_freq_slot: the incoming expert (a slot of class >= its class is needed) -- host paths pick victims of an eligible class only                          // gid evicted by the last acquire_freq_slot (-1: the slot was free)
    std::vector<std::pair<float, int>> admit_q_;   // (score + dirty penalty, slot), ascending: the victims of the current layer's admissions
    std::vector<char> admit_used_;                 // entries of admit_q_ already taken
    size_t admit_qi_ = 0;

    const LoadedModel* model_ = nullptr;
    uint8_t* vram_pool_ = nullptr;
    size_t slot_stride_ = 0;                       // class 0's (the largest class's) slot size
    SizeClasses classes_;                          // slot size classes of the expert table, descending (index 0 = largest)
    SlotClassGeom geom_{};                         // VRAM slot classes: [class 0 (largest) | ... | class K-1 (smallest) | surplus]
    std::vector<int> pre_floor_;                   // [c] max over loaded layers of experts with class <= c
    uint64_t pool_bytes_ = 0;                      // total VRAM pool bytes (slots + surplus; multiple of slot_stride_)
    uint64_t expert_region_bytes_ = 0;             // sum of class slot bytes (<= pool_bytes_)
    uint64_t mapped_bytes_ = 0;                    // currently mapped bytes of the pool (<= pool_bytes_)
    int kv_reserved_pages_ = 0;                    // KV high-water mark in slot_stride_ pages
    std::atomic<bool> all_lm_resident_{false};     // true while all 40*256 LM experts reside in VRAM
    bool displaced_all_resident_ = false;           // every layer expert was resident when the lease took its slots
    std::vector<int32_t> displaced_;                // experts the last workspace lease evicted (every lease records them; see restore_displaced_experts)
    std::vector<uint8_t> expert_cls_;              // gid -> class (largest index whose slot holds the expert; fits in slot class <= it)
    int num_slots_ = 0;
    int lent_slots_ = 0;                           // top slots whose memory was returned to the driver (segmented pool)
    bool segmented_ = false;
    VmmArena pool_arena_;                          // segmented pool: the address range
    uint8_t* scratch_own_ = nullptr;               // segmented pool: the victim scratch ring is its own allocation
    int used_slots_ = 0;

    // Maps (layer * 256 + expert) -> slot index or -1
    std::vector<int32_t> expert_to_slot_;
    // Maps slot index -> (layer * 256 + expert) or -1
    std::vector<int32_t> slot_to_expert_;

    ExpertCacheStats stats_{};

    // ---- tiers / frequency state (host mirror; the device copies are authoritative while dev_active_) ----
    CacheOptions opt_{};
    int n_layers_ = kNumLayers;                    // expert layers loaded (40, or 41 with the MTP layer)
    std::atomic<int> num_active_{0};               // expert side of the pool (slots [0, num_active_)); the KV side sits above. Read by the scrub threads.
    LayoutEpoch layout_epoch_;
    std::recursive_mutex layout_mtx_;              // serializes layout writers; guards layout_depth_ / layout_quiesce_
    int layout_depth_ = 0;
    std::function<void(bool)> layout_quiesce_;
    int borrowed_lo_ = -1;                         // first slot of the prefill workspace while borrowed (-1: none)
    bool ws_borrowed_ = false;                     // a prefill workspace is lent out
    std::vector<const uint8_t*> loc_host_;         // gid -> device pointer (see location())
    std::vector<int32_t> ramix_;                   // gid -> RAM pool slot (-1 = VRAM resident)
    std::vector<uint8_t*> ram_host_;               // RAM pool slot -> host pointer
    std::vector<uint8_t*> ram_dev_;                // RAM pool slot -> device alias
    std::vector<void*> ram_chunks_;
    SlotClassGeom ramgeom_{};                      // RAM pool slot index -> class (first[] only; strides = geom_.stride)
    std::vector<int> chunk_lo_;                    // RAM chunk c = pool slots [chunk_lo_[c], chunk_lo_[c + 1]) (one size class each, <= kRamChunkSlots slots)
    int ram_class_of(int ri) const { return class_of_index(ramgeom_, ri); }
    int chunk_class(int c) const { return class_of_index(ramgeom_, chunk_lo_[static_cast<size_t>(c)]); }
    size_t chunk_slots(int c) const { return static_cast<size_t>(chunk_lo_[static_cast<size_t>(c) + 1] - chunk_lo_[static_cast<size_t>(c)]); }
    size_t chunk_bytes(int c) const { return chunk_slots(c) * geom_.stride[chunk_class(c)]; }
    // The reclaimable RAM slots: one FIFO per RAM slot class (largest-first: a slot of class k holds any expert of class >= k), in spare_q_.
    struct Ring { int off = 0, cap = 1, head = 0, len = 0; };
    std::vector<Ring> rings_;
    std::vector<int> spare_cap_c_;                 // load-time (and post-retire/restore) spare capacity per class
    std::vector<int> spare_reserve_c_;             // the protected working reserve per class (KV, prefill, loans, class floors): a give-back never takes the FIFOs below it
    int spare_total() const { int n = 0; for (const auto& r : rings_) n += r.len; return n; }
    int ring_pick(int c) const { for (int k = c; k >= 0; --k) if (rings_[static_cast<size_t>(k)].len > 0) return k; return -1; }
    void ring_push(int k, int slot) {
        Ring& r = rings_[static_cast<size_t>(k)];
        const int tp = r.off + (r.head + r.len) % r.cap;
        spare_q_[static_cast<size_t>(tp)] = slot;
        qpos_[static_cast<size_t>(slot)] = tp;
        ++r.len;
    }
    int ring_pop(int k) {
        Ring& r = rings_[static_cast<size_t>(k)];
        const int sp = spare_q_[static_cast<size_t>(r.off + r.head)];
        r.head = (r.head + 1) % r.cap;
        --r.len;
        return sp;
    }
    void ring_remove(int k, int pos) {   // the stale slot at absolute position pos leaves FIFO k (the youngest entry fills the hole)
        Ring& r = rings_[static_cast<size_t>(k)];
        const int tp = r.off + (r.head + r.len - 1) % r.cap;
        const int t = spare_q_[static_cast<size_t>(tp)];
        spare_q_[static_cast<size_t>(pos)] = t;
        qpos_[static_cast<size_t>(t)] = pos;
        --r.len;
    }
    std::vector<int> file_keep_c_;                 // per FIFO: below this many reclaimable slots a victim is dropped (SSD tier)
    std::vector<int> file_floor_c_;                // per FIFO: the slots the widest window can take (a trim keeps this many free; ssd_read_floor)
    struct StagedChunk { int idx = -1; void* buf = nullptr; void* dev = nullptr; double ms = 0; };
    mutable std::mutex stage_mu_;
    std::vector<StagedChunk> staged_;              // locked chunks waiting to be swapped in (guarded by stage_mu_)
    std::string stage_err_;
    std::thread stage_thread_;
    std::atomic<bool> stage_busy_{false};
    void drop_staged();
    std::vector<int32_t> spare_q_;                 // the FIFOs of free RAM slots
    std::vector<float> fast_, slow_;               // decayed use counts per gid
    std::vector<int32_t> last_;                    // window of the last use per gid
    int window_ = 0;
    std::vector<uint32_t> slot_epoch_;             // host freq path: slots used by the current layer / pass
    uint32_t cur_epoch_ = 1;
    int last_layer_ = -1;
    uint8_t** d_ram_ptr_ = nullptr;

    // scratch ring (the last kScratchEntries slots of the VRAM pool) staging victims for the deferred write-back
    static constexpr int kScratchEntries = 16;
    uint8_t* scratch_ = nullptr;
    int n_scratch_ = 0;
    // SSD tier
    static int64_t steady_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static constexpr int kRamChunkSlots = 128;     // RAM pool slots per allocation
    int spare_cap_ = 0;                            // reclaimable slots of the largest class the pool can count on (its FIFO at load; follows retire / restore)
    int chunks_retired_ = 0;
    std::vector<int> retired_order_;               // chunks given back, cheapest first (most costly last): a take-back goes the other way round
    RamMove last_ram_move_;
    bool ram_ptr_dirty_ = false;                   // the device table of RAM slot aliases changed (a chunk was restored)
    bool file_open(std::string& err);
    bool lease_ring_fits(int n) const;
    // Tail slots [lo, end) of a workspace lease: a large expert there that finds no RAM place of its class or a larger one moves into the slot of
    // the coldest smaller expert outside the tail (or a free slot), and that expert goes to RAM, where its own class has room. Host maps,
    // exclusive mode, device idle (borrow_tail_exclusive). Returns the experts moved.
    int rebalance_lease_tail(int lo, int end);
    // The class each expert a workspace lease of `pages` pages would displace takes a place of (cache/ram_retire.hpp lease_floor_prefix); host tables.
    void lease_place_keys(int pages, int min_experts, std::vector<int>& keys) const;
    void file_close();
    void file_feeder_main();
    // The tier follows where the experts live (quiescent point, host tables current): it is entered when an expert first lives only in the file
    // (the keep levels and the read floor of a load with an SSD tier, the host reads opened) and left when none does any more (back to the paths
    // without a tier, the host reads' pinned slots freed). file_tier_enter fails (and changes nothing) when the host reads cannot be opened.
    bool file_tier_enter(std::string& err);
    void file_tier_follow();
    void file_live_upload();                       // DeviceCacheView::file_live from file_tier_ / file_keep_c_ (device idle)
    std::vector<int> peer_gids_;
    std::vector<uint8_t> peer_owned_;
    bool file_tier_ = false;
    bool file_armed_ = false;
    int n_file_only_ = 0;
    int file_keep_ = 0;
    int32_t* d_file_live_ = nullptr;               // DeviceCacheView::file_live (inside dev_blob_)
    ModelFileReader file_reader_;                       // the planner's requests (done word = h_req_done_)
    FileStager file_stager_;                            // host reads (prefill, warm-up) into the bounce slots
    std::thread reader_;                           // of the experts, while they still come
    std::atomic<bool> read_stop_{false};
    std::string read_err_;
    std::thread file_feeder_;
    std::atomic<bool> file_feeder_stop_{false};
    std::atomic<bool> file_live_now_{false};       // the feeder's copy of file_tier_: while the armed tier is empty no read can be posted, it waits
    std::mutex file_feeder_mu_;
    std::condition_variable file_feeder_cv_;
    std::atomic<int64_t> file_wake_ns_{0};
    FileReq* h_req_ring_ = nullptr;                // mapped host memory
    uint32_t* h_req_wr_ = nullptr;
    uint32_t* h_req_done_ = nullptr;
    int32_t* h_file_status_ = nullptr;
    FileReq* d_req_ring_ = nullptr;
    uint32_t* d_req_wr_ = nullptr;
    uint32_t* d_req_done_ = nullptr;
    int32_t* d_file_status_ = nullptr;
    uint8_t* h_bounce_ = nullptr;                  // pinned bounce slots of the host reads
    // A dense prefill group stages up to 16 experts and the reader keeps 8 in flight: 32 slots keep the drive busy while the copies of
    // the slots used last are still queued behind the compute.
    static constexpr int kBounceSlots = 32;
    cudaEvent_t bounce_ev_[kBounceSlots] = {};
    bool file_stage_open(std::string& err);       // the bounce slots, their events and the host reader
    void file_stage_close();
    bool reported_file_error_ = false;
    // SSD tier, the trim bookkeeping (cache/ssd_slots.hpp): what each FIFO gave out between two trims and the peak it sets, when a trim is due, and
    // the experts that gave their slot up when a read found none free
    SsdTrimConfig trim_cfg_;
    std::vector<SsdFifoTrack> trim_track_;          // per FIFO
    std::vector<int> trim_slots_seen_;              // RAM slots per class at the last trim: a give-back / take-back in between re-bases the bookkeeping
    int64_t trim_last_ns_ = 0;                      // the last trim (or the start of the bookkeeping)
    bool trim_latched_ = false;                     // a due trim, until trim_ram_tier runs
    uint32_t trim_reads_refill_ = 0;                // reads posted when the sacrificial list was last refilled
    long long trim_budget_ = 0;                     // the slots the lists can give out from that refill (ssd_read_budget)
    double trim_drain_ = 1.0;                       // slots the lists give out per read posted, as of that refill (ssd_drain_per_read)
    double trim_reads_sum_ = 0.0;                   // reads posted between trims, summed with the demand's decay
    uint32_t trim_reads_trim_ = 0;                  // reads posted at the last trim
    uint32_t trim_reads_prev_ = 0;                  // reads posted at the previous due check
    double trim_reads_peak_ = 0.0;                  // the most reads between two due checks, decaying: what the windows in flight may still post
    std::vector<int32_t> sac_img_;                  // the sacrificial list as uploaded (per class: how many of its entries gave their slot up)
    void trim_reset();                              // the bookkeeping starts again (release)
    void trim_begin();                              // the first list refill: the policy's constants and the FIFOs' starting levels
    void trim_note_refill(const std::vector<int>& listed);   // the lists were refilled (`listed` entries per class): the read budget from now on
    void trim_book_taken();                         // leaving device mode: the listed experts that gave their slot up, per class of the slot
    int n_stolen_total_ = 0;
    bool stolen_logged_ = false;
    bool scan_logged_ = false;                     // the lists ran dry once and pooldev::ram_take_any served a read (logged once)
    int32_t* d_sac_ = nullptr;                     // DeviceCacheView::sac (inside dev_blob_)
    void upload_sacrificial();                     // the coldest RAM-tier experts per slot class, for the planner's last resort (device idle, host tables current)
    void recount_file_only();
    // lazy RAM-slot reuse: see DeviceCacheView::holder/home/qpos
    std::vector<int32_t> holder_, home_, qpos_;
    uint64_t host_evictions_ = 0, host_evictions_written_ = 0;
};

}  // namespace bfuzed
