#pragma once
// Tiered KV Manager (IndexerPool 100% VRAM + 64-tok Hot-KV VRAM + lazy 64 MiB pinned-RAM Cold slabs
// + optional 4-tok Selection-LRU + decode/prefill sparse VRAM staging kernels).
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "kv/cold_slab_pool.hpp"
#include "kv/paged_kv.hpp"
#include "memory/pool_owner.hpp"

namespace bfuzed {
class VramPool;

// Configuration for KvTierManager (derived from VramPlan + EngineConfig).
struct KvTierConfig {
    int kv_dtype = 0;                 // the tag of kv/kv_dtype.hpp: 0 bf16, 1 fp16, 2 fp8, 3 nvfp4, else a pair
    int n_layers = kQsaLayers;        // 10 (plain/DF2) or 11 (MTP)
    int max_seq = 4096;
    int hot_kv_slots = 64;            // B*: max VRAM slots budgeted for Hot-KV (ring + optional LRU)
    int hot_kv_tokens_cap = 0;        // >0 caps Hot-KV token capacity (e.g. --kv-hot-tokens 4096)
    int policy = 1;                   // 1 = Ring (sinks + recency ring), 2 = Selection-LRU (sinks + 16K ring + 4-tok CLOCK)
    bool all_vram_fits = false;       // true => skip allocating decode/prefill staging buffers when no spill possible
    size_t prefill_stage_bytes = kKvPrefillStageBytes;   // 48 MiB
    int prefill_acc_groups = 0;          // 0 => auto (64 for <=64K, 512/1024 for long ctx)
    const KvView* share_staging = nullptr;   // another manager's view: use its decode / prefill staging set instead of allocating one (a secondary sequence slot)
    int decode_stage_rows = 8;        // window rows the decode staging buffer serves (512 blocks a row): the engine's widest batch window (kv/kv_batch.hpp)
};

// Eviction / page-table update descriptor executed by kv_evict_copy_kernel (stream-ordered, zero host sync).
struct KvEvictOp {
    int32_t layer;
    int32_t evict_pg;       // old page moving from VRAM -> RAM (copy_src -> ram_dst)
    int32_t new_pg;         // new page taking over copy_src in VRAM (-1 if no new page)
    int32_t pad;
    uint8_t* vram_ptr;      // VRAM 64-tok page address
    uint8_t* ram_ptr;       // mapped pinned-RAM 64-tok page address
};

// Decode sparse staging plan (filled by qsa_resolve_plan_kernel, consumed by qsa_stage_copy_kernel).
struct QsaStagePlan {
    uint32_t n_copies;
    uint32_t pad[3];
    const uint8_t* src[8 * 512];
    uint8_t* dst[8 * 512];
};

// Runtime diagnostics for tiered KV.
struct KvTierStats {
    int indexer_slots = 0;
    int hot_vram_slots = 0;
    int lru_vram_slots = 0;
    int hot_pages_per_layer = 0;
    int allocated_pages = 0;          // 64-tok pages covered [0, allocated_pages)
    int cold_slabs_allocated = 0;
    size_t cold_ram_used_bytes = 0;
    bool has_ram_pages = false;
    uint64_t pages_back = 0;          // 64-token layer pages a hot budget that grew brought back from cold KV into VRAM, since init
};

class KvTierManager : public PoolRelocatable {
public:
    KvTierManager();
    ~KvTierManager();
    KvTierManager(const KvTierManager&) = delete;
    KvTierManager& operator=(const KvTierManager&) = delete;

    // Lazily acquires VRAM slots from VramPool (which wraps ExpertCache).
    bool init(VramPool& pool, const KvTierConfig& cfg, std::string& err);

    // Frees all device tables, staging buffers, and pinned-RAM cold slabs (stops prealloc thread).
    void release();

    // Host, between windows only (no hot-path sync): ensure positions [0, need_tokens) have IndexerPool + KV pages. False with `err` when the pool or
    // a cold slab refused ("VramPool: ..." / "ColdSlabPool: ..."): nothing the sequence reads changed (pages a tiered step took go back), so the same
    // growth can be asked again later.
    bool ensure_kv(int need_tokens, cudaStream_t s, std::string& err);

    // Resets sequence state (returns VRAM slots to VramPool, keeps pinned-RAM cold slabs for reuse!).
    void reset_sequence(cudaStream_t s);

    // Frees the pinned cold-KV slabs this manager holds beyond `keep_slabs` (only slabs no sequence uses; call after reset_sequence).
    // Callable per manager: every sequence of a batch has its own.
    void trim_cold(int keep_slabs);

    // Locks the pinned RAM of `bytes` of cold KV now (whole slabs), so a sequence that is about to spill finds its slabs ready: the engine, at a quiescent
    // point, calls `service` between the waits so that a full page-lock room is answered at once (RAM chunks go back for the slabs). False with `err`
    // when the slabs could not be locked. Nothing is taken when the configuration never spills.
    bool reserve_cold(uint64_t bytes, const std::function<void()>& service, std::string& err);
    // The same for the sequence of a request that is about to prefill, with `opt`: how long to keep trying when the machine has no page-lockable RAM now
    // (the engine gives RAM back meanwhile, other programs may free theirs), and whether the slabs are held against trim_cold() while the request lives
    // (the next call replaces the hold; bytes == 0 with `hold` releases it). The refusal says "ColdSlabPool: ..." (a capacity refusal).
    bool reserve_cold(uint64_t bytes, const std::function<void()>& service, const ColdReserveOptions& opt, std::string& err);

    // The pool slots this manager holds are moved (a resize): rewrites every table entry that points into a moved slot and
    // uploads the tables again.
    void on_slots_moved(const SlotMove* moves, int n, cudaStream_t s) override;

    // Invalidates Policy-2 LRU entries for blocks >= (start_pos >> 2) (e.g. after prefix-cache rollback).
    void invalidate_lru_from(int start_pos, cudaStream_t s);

    const KvView& view() const;

    // ---- Page images: the KV of 64-token pages in one layout that does not depend on where a page lives (VRAM hot page, pinned-RAM cold page) ----
    // An image holds, for each of the kQsaLayers target layers in order, the layer's 64-token K/V page and the pooled indexer keys of its 16 blocks.
    // Host side, between windows (the stream is synchronised first). Pages [page0, page1) must be allocated (ensure_kv).
    size_t page_image_bytes() const;
    bool export_pages(int page0, int page1, uint8_t* dst, cudaStream_t s, std::string& err) const;
    // Writes the images into the pages named by the page tables (ensure_kv(page1 * 64) first) and drops the selection-LRU entries of those blocks.
    bool import_pages(int page0, int page1, const uint8_t* src, cudaStream_t s, std::string& err);
    // The same for every layer of the manager (the MTP drafter's layer too when it has one): the image of a request swapped out of the batch, which
    // must bring back everything its next tokens and drafts read. Never stored beyond the life of the process (the prompt cache keeps its layout).
    size_t swap_image_bytes() const;
    bool export_swap_pages(int page0, int page1, uint8_t* dst, cudaStream_t s, std::string& err) const;
    bool import_swap_pages(int page0, int page1, const uint8_t* src, cudaStream_t s, std::string& err);
    OwnerId owner() const;   // this manager's owner of pool slots
    KvTierStats stats() const;
    bool has_ram_pages() const;

    // ---- A hot budget that changes while the sequence lives (the request slots share one hot budget, divided by need) ----
    // Sets the Hot-KV / Selection-LRU geometry to the one of `hot` (the configuration of init except hot_kv_slots, hot_kv_tokens_cap and
    // all_vram_fits) and places the live pages by it: hot pages outside the new sinks + recency ring go to cold slabs, the Selection-LRU starts
    // empty with its new size, and the pool slots nothing needs any more go back to the pool (pages move between slots so that whole slots
    // become free). A larger budget brings the cold pages inside its hot set back into VRAM (every page when the sequence fits it, else the
    // sinks + the recency ring; the newest first, as far as the Hot-KV slots it holds go): the same bytes, read from VRAM again (pages_back in
    // stats()); the next pages stay in VRAM. The pool slots positions [0, keep_tokens) will need under the new
    // geometry stay taken (reserve_slots). Where a page lives changes no result (tiered KV == all-VRAM KV, bitwise). The manager must have a
    // staging set and Selection-LRU tables at least as large as the new budget's (created with a configuration that spills). Host, between
    // windows (the device is synchronised first). False with `err` when a cold slab or a pool slot could not be had: nothing has changed then,
    // except when only the reservation of a larger budget could not be completed (the new geometry stays; the sequence asks the pool as it grows).
    bool set_hot_budget(const KvTierConfig& hot, int keep_tokens, cudaStream_t s, std::string& err);
    // Takes now every pool slot positions [0, tokens) will need under the current geometry (indexer, Hot-KV pages, the Selection-LRU when they
    // spill), without placing pages: the sequence then grows window by window (its recency ring follows the decode position) and never asks the
    // pool for a slot in the middle of a stream. Host, between windows.
    bool reserve_slots(int tokens, cudaStream_t s, std::string& err);
    int hot_budget_slots() const;   // pool slots of the current Hot-KV + Selection-LRU geometry
    // ---- The pool cannot give a running sequence its next Hot-KV slot (the fallback of a refused take; only where pages live changes) ----
    // The hot budget becomes the pool slots the manager holds now: the Hot-KV pages those slots hold are its sinks + recency ring, and a
    // Selection-LRU it has not taken is dropped (its cold blocks are read through the staging set), so the sequence goes on beyond them the
    // tiered way (cold KV) without another pool slot for its pages. Nothing moves now. False with `err`, nothing changed, when that cannot help:
    // the manager cannot spill, its indexer needs a pool slot for `need_tokens`, or nothing of its budget is still to take. Host, between windows.
    bool hold_hot_budget(int need_tokens, std::string& err);
    int held_hot_pages() const;     // the 64-token pages per layer the Hot-KV slots held now can hold (what hold_hot_budget's cap would be)
    // The pinned RAM of the cold KV of positions [0, tokens) with `hot_pages` hot pages per layer (-1: the current geometry's), in whole slabs
    // and the one the pool preallocates ahead (as kv_tier_demand).
    uint64_t cold_bytes_for(int tokens, int hot_pages = -1) const;
    // A hot budget that covers the whole sequence again: every cold page comes back into a free Hot-KV page (a lone request that moves to a
    // primary slot planned without cold KV, which has no staging set). The tables then name VRAM pages only; the cold slabs stay with the
    // manager until the sequence ends. The bytes are the same, so no result changes. Host, between windows (the device is synchronised first).
    // False with `err`, nothing changed, when the budget does not cover the sequence or the free Hot-KV pages are too few.
    bool rehot_cold_pages(cudaStream_t s, std::string& err);

    // ---- One manager takes over the sequence of another (a lone request moves to the primary slot, whose graphs read this manager's tables) ----
    // The pages stay where they are: `src`'s pool slots become this manager's (VramPool::merge_owner), its page tables, indexer slots and
    // Selection-LRU state are copied into this manager's own tables (their addresses do not change), and its cold slabs move with their pages
    // (ColdSlabPool::adopt). This manager must hold no sequence (reset_sequence), both must share one pool and have the same geometry (dtype, page
    // and block counts, the current Hot-KV / Selection-LRU split), and a sequence with cold pages needs this manager to have a staging set. `src` is
    // left empty. Host, between windows (the device is synchronised first). False with `err`: nothing has changed.
    bool can_adopt(const KvTierManager& src, std::string& err) const;
    bool adopt(KvTierManager& src, cudaStream_t s, std::string& err);

private:
    bool copy_images(bool to_host, int page0, int page1, uint8_t* host, int layers, cudaStream_t s, std::string& err) const;
    int rehot_hot_set(cudaStream_t s);   // set_hot_budget: the cold pages of the current geometry's hot set back into free Hot-KV pages (how many)
    struct Impl;
    Impl* impl_ = nullptr;
};

// ---- Device kernels (kv_tier_kernels.cu) ----
void launch_kv_evict_copy(uint8_t** d_page_ptr, uint8_t* d_page_is_ram, uint32_t* d_has_ram,
                          const KvEvictOp* d_ops, int n_ops, int max_pg64, int page64_bytes, cudaStream_t s);
void launch_kv_reset_lru(uint16_t* d_hot_slot, int32_t* d_lru_tag, uint8_t* d_lru_ref, uint32_t* d_lru_hand,
                         int n_layers, int max_blocks, int lru_cap_per_layer, cudaStream_t s);
void launch_kv_invalidate_lru_from(uint16_t* d_hot_slot, int32_t* d_lru_tag, uint8_t* d_lru_ref,
                                   int n_layers, int lru_cap_per_layer, int max_blocks, int start_block, cudaStream_t s);
void launch_kv_fill_i32(int32_t* dst, int32_t val, int count, cudaStream_t s);

// ---- Decode & Prefill sparse staging launchers (kv_stage.cu) ----
// Decode: resolves sel_blocks[T][512] -> sel_ptr[T][512] (100% VRAM), deduplicating & copying unique RAM blocks ONCE.
// Optional d_dead_from skips rows >= *d_dead_from.
void launch_qsa_resolve_stage(const KvView& kv, int layer, const int32_t* sel_blocks,
                              const uint8_t** sel_ptr, QsaStagePlan* plan,
                              const int32_t* d_pos0, int T, bool dense_mode,
                              cudaStream_t stream,
                              const int32_t* d_dead_from = nullptr);

// Prefill KV-slab planner: collects all unique RAM blocks referenced by groups [gb_beg, gb_beg + n_bg)
// in ascending block order into kv.d_pf_stg_blks and partitions them into <= stage_cap slabs in kv.d_pf_slab_meta.
void launch_pf_plan_slabs(const KvView& kv, int layer, const uint32_t* union_ws, int union_stride,
                          int gb_beg, int n_bg, uint32_t stage_cap, cudaStream_t stream);

// The first pass of the planner alone: marks the RAM blocks that the groups [0, n_groups) reference in kv.d_pf_bitset. The caller clears it.
void launch_pf_mark_ram(const KvView& kv, int layer, const uint32_t* union_ws, int union_stride, int n_groups, cudaStream_t stream);

// Prefill KV-slab stage copy: copies kv.d_pf_stg_blks[off0 .. off1-1] once into kv.d_prefill_stage and sets d_pf_blk2stg. Not for a pair: prefill/pf_attention_pair.cu makes its rows ready itself.
void launch_pf_stage_slab(const KvView& kv, int layer, uint32_t off0, uint32_t off1, cudaStream_t stream);

// Prefill KV-slab clear: resets d_pf_blk2stg[blk] = -1 for kv.d_pf_stg_blks[off0 .. off1-1].
void launch_pf_clear_slab(const KvView& kv, uint32_t off0, uint32_t off1, cudaStream_t stream);

// The page-lock room can be full when a cold-KV slab is wanted (the RAM pool's optional copies and the other pinned buffers share it). The engine
// sets this hook: called with the bytes wanted, it gives RAM chunks back (the copies go first) and returns true when it did. The slab allocator
// then tries again. Null = none (the allocation failure is final). Called from the slab allocator's background thread.
void kv_set_pin_yield_hook(std::function<bool(uint64_t)> hook);

}  // namespace bfuzed
