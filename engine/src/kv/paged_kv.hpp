#pragma once
// Paged and tiered KV addressing (kv/paged_kv.hpp).
// Supports:
//   1. Contiguous layout (KvAddrLegacy).
//   2. Single-page-table paged layout (KvAddrPaged when kv_page_ptr == nullptr).
//   3. Tiered KV + 100% VRAM slot-granular IndexerPool (KvAddrPaged when kv_page_ptr != nullptr):
//      - Indexer pooled keys live 100% in VRAM in slot-granular IndexerPool:
//        idx_slot_base[block / idx_bps] + layer * idx_layer_bytes + (block % idx_bps) * 512.
//      - K/V live in decoupled 64-token pages (kKvPageTokens = 64 = 16 contiguous 4-token QSA blocks per page).
//        Inside each 4-token block (16 * row_bytes bytes): K rows [4][2 heads], then V rows [4][2 heads].
//      - Hot-KV pages live in VRAM slots; Cold-KV pages live in lazily preallocated 64 MiB pinned-RAM slabs.
//      - Decode and prefill attention read 100% from VRAM via resolved block pointers / staging buffers.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "kv/kv_dtype.hpp"
#ifdef __CUDACC__
#include "kv/kv_dtype.cuh"
#endif

namespace bfuzed {
inline constexpr int kQsaLayers = 10;
inline constexpr int kMtpKvLayer = kQsaLayers;
inline constexpr int kKvLayersWithMtp = kQsaLayers + 1;

inline constexpr int kKvBlockTokens = 4;
inline constexpr int kKvPageTokens = 64;
inline constexpr int kKvBlocksPerPage = kKvPageTokens / kKvBlockTokens;   // 16
inline constexpr size_t kKvColdSlabBytes = 64ull << 20;                   // 64 MiB pinned-RAM cold slabs
inline constexpr size_t kKvPrefillStageBytes = 48ull << 20;               // 48 MiB VRAM prefill staging buffer
inline constexpr int kMaxPfSlabs = 1024;                                  // max KV slabs per prefill attention batch

struct KvView {
    int dtype = 0;                  // the tag of the forms of keys and values (kv/kv_dtype.hpp)
    int tpp = 0;                    // tokens per page (one page a slot: tokens/slot; tiered: kKvPageTokens = 64)
    uint64_t page_bytes = 0;        // one page a slot: slot_bytes; tiered: n_layers * layer_bytes
    uint64_t layer_bytes = 0;       // one page a slot: layer block bytes in slot; tiered: 64 * 4 * row_bytes
    uint8_t* const* page_base = nullptr;   // non-null selects KvAddrPaged (one page a slot: slot table; tiered: aliases kv_page_ptr)
    int max_pages = 0;

    // ---- Tiered KV + 100% VRAM IndexerPool ----
    uint8_t* const* kv_page_ptr = nullptr;   // device: [n_layers * max_pg64] 64-tok page base (VRAM or mapped pinned RAM)
    const uint8_t* kv_page_is_ram = nullptr; // device: [n_layers * max_pg64] 0=VRAM, 1=pinned RAM
    const uint32_t* d_has_ram = nullptr;     // device: [n_layers] 0 if all pages of layer live in VRAM, >0 if any in RAM
    uint8_t* const* idx_slot_base = nullptr; // device: [max_idx_slots] VRAM base ptr of indexer slot
    int n_layers = kQsaLayers;               // 10 (plain/DF2) or 11 (MTP)
    int max_pg64 = 0;                        // ceil(max_seq / 64)
    int idx_bps = 0;                         // 4-token indexer blocks per VRAM slot = floor(slot_bytes / (n_layers * 512))
    uint64_t idx_layer_bytes = 0;            // idx_bps * 512
    int max_idx_slots = 0;
    int max_blocks = 0;                      // ceil(max_seq / 4)

    // Policy 2 (4-token block Selection-LRU) device tables (nullptr / 0 when Policy 1 Ring)
    uint8_t* const* lru_slot_base = nullptr; // device: [lru_vram_slots] VRAM slot base pointers
    int lru_blocks_per_slot = 0;             // floor(slot_bytes / (16 * row_bytes))
    int lru_cap_per_layer = 0;               // 4-tok blocks per layer in LRU pool (<= 65534)
    uint16_t* d_hot_slot = nullptr;          // device: [n_layers * max_blocks] 0xFFFF = not in LRU
    int32_t* d_lru_tag = nullptr;            // device: [n_layers * lru_cap_per_layer] block id (-1 = empty)
    uint8_t* d_lru_ref = nullptr;            // device: [n_layers * lru_cap_per_layer] CLOCK ref (0/1/2)
    uint32_t* d_lru_hand = nullptr;          // device: [n_layers] CLOCK hand

    // Decode & prefill VRAM staging buffers (allocated when tiered spill is possible)
    uint8_t* d_decode_stage = nullptr;       // [8 * 512 * 16 * row_bytes]
    uint8_t* d_prefill_stage = nullptr;      // [prefill_stage_bytes] (48 MiB)
    size_t prefill_stage_bytes = 0;
    int32_t* d_pf_blk2stg = nullptr;         // device: [max_blocks] initialized to -1
    int32_t* d_pf_stg_blks = nullptr;        // device: [max_blocks] sorted RAM block IDs for current batch
    uint32_t* d_pf_n_staged = nullptr;       // device: [1] initialized to 0
    uint32_t* d_pf_bitset = nullptr;         // device: [ceil(max_blocks / 32)] zeroed bitset
    uint32_t* d_pf_slab_meta = nullptr;      // device: [2 + 2 * kMaxPfSlabs] {n_slabs, off[0..N], hi[0..N-1]}
    uint32_t* h_pf_slab_meta = nullptr;      // pinned host mirror of d_pf_slab_meta
    float* d_pf_acc = nullptr;               // device: [pf_acc_groups * 2 * 32 * 128 * 4] FP32 O accumulator
    float* d_pf_ml = nullptr;                // device: [pf_acc_groups * 2 * 128 * 4] FP32 (mx0,ls0,mx1,ls1)
    int pf_acc_groups = 0;                   // macro-batch size in 8-token groups for multi-slab prefill
    const bool* host_has_ram = nullptr;      // host pointer: true iff any KV page has spilled to RAM
    unsigned long long* d_tier_stats = nullptr; // device [4]: [0] resolve calls, [1] RAM blocks copied, [2] unused, [3] bfuzed16 values without room in their row's list (kv/kv_form.hpp)

    // contiguous layout
    uint16_t* legacy_k = nullptr;
    uint16_t* legacy_v = nullptr;
    float* legacy_idx_pool = nullptr;
    uint64_t legacy_layer_stride = 0;      // in uint16_t units, as kv_layer_bytes(dtype, max_seq)/2
    uint64_t legacy_idx_stride = 0;        // in floats

    bool is_tiered() const { return kv_page_ptr != nullptr; }
};

#ifdef __CUDACC__
// Block-interleaved 4-token KV block layout helpers (16 * row_bytes bytes per block):
//   K rows [4 tokens][2 heads] at offsets [0 .. 8*row_bytes)
//   V rows [4 tokens][2 heads] at offsets [8*row_bytes .. 16*row_bytes)
__device__ __forceinline__ int kv_block_bytes_of(int dtype) {
    return 16 * kv_row_bytes_of(dtype);
}
__device__ __forceinline__ const uint8_t* kv_block_k_row(const uint8_t* blk_ptr, int dtype, int tok_in_blk, int head) {
    return blk_ptr + static_cast<uint64_t>(tok_in_blk * 2 + head) * kv_row_bytes_of(dtype);
}
__device__ __forceinline__ const uint8_t* kv_block_v_row(const uint8_t* blk_ptr, int dtype, int tok_in_blk, int head) {
    return blk_ptr + static_cast<uint64_t>(8 + tok_in_blk * 2 + head) * kv_row_bytes_of(dtype);
}

struct KvAddrLegacy {
    KvView v;
    __device__ __forceinline__ uint8_t* k_row(int layer, int pos, int head) const {
        return reinterpret_cast<uint8_t*>(v.legacy_k + layer * v.legacy_layer_stride) + (static_cast<uint64_t>(pos) * 2 + head) * kv_row_bytes_of(v.dtype);
    }
    __device__ __forceinline__ uint8_t* v_row(int layer, int pos, int head) const {
        return reinterpret_cast<uint8_t*>(v.legacy_v + layer * v.legacy_layer_stride) + (static_cast<uint64_t>(pos) * 2 + head) * kv_row_bytes_of(v.dtype);
    }
    __device__ __forceinline__ float* idx_block(int layer, int block) const {
        return v.legacy_idx_pool + layer * v.legacy_idx_stride + static_cast<uint64_t>(block) * 128;
    }
};

struct KvAddrPaged {
    KvView v;
    __device__ __forceinline__ uint8_t* layer_base(int layer, int pos) const {
        return v.page_base[pos / v.tpp] + static_cast<uint64_t>(layer) * v.layer_bytes;
    }
    __device__ __forceinline__ uint8_t* block_ptr(int layer, int block) const {
        const int pg = block >> 4;
        const int bi = block & 15;
        return v.kv_page_ptr[static_cast<size_t>(layer) * v.max_pg64 + pg]
             + static_cast<uint64_t>(bi) * kv_block_bytes_of(v.dtype);
    }
    __device__ __forceinline__ uint8_t* k_row(int layer, int pos, int head) const {
        if (v.kv_page_ptr) {
            return block_ptr(layer, pos >> 2) + static_cast<uint64_t>(((pos & 3) * 2) + head) * kv_row_bytes_of(v.dtype);
        }
        return layer_base(layer, pos) + (static_cast<uint64_t>(pos % v.tpp) * 2 + head) * kv_row_bytes_of(v.dtype);
    }
    __device__ __forceinline__ uint8_t* v_row(int layer, int pos, int head) const {
        if (v.kv_page_ptr) {
            return block_ptr(layer, pos >> 2) + static_cast<uint64_t>(8 + ((pos & 3) * 2) + head) * kv_row_bytes_of(v.dtype);
        }
        return layer_base(layer, pos) + static_cast<uint64_t>(v.tpp) * 2 * kv_row_bytes_of(v.dtype)
             + (static_cast<uint64_t>(pos % v.tpp) * 2 + head) * kv_row_bytes_of(v.dtype);
    }
    __device__ __forceinline__ float* idx_block(int layer, int block) const {   // block = 4 tokens
        if (v.idx_slot_base) {
            const int slot = block / v.idx_bps;
            const int bi = block % v.idx_bps;
            return reinterpret_cast<float*>(v.idx_slot_base[slot] + static_cast<uint64_t>(layer) * v.idx_layer_bytes)
                 + static_cast<uint64_t>(bi) * 128;
        }
        const int pos = block * 4;
        return reinterpret_cast<float*>(layer_base(layer, pos) + static_cast<uint64_t>(v.tpp) * 4 * kv_row_bytes_of(v.dtype))
             + static_cast<uint64_t>((pos % v.tpp) / 4) * 128;
    }
};

// The rows of a pair (kv_is_pair(v.dtype)) in the tiered cache, the only one the engine has: each side with rows of its own size. The functors above stay as they are, they are part of the kernels
// of one form. The pooled indexer keys do not depend on the forms: KvAddrPaged finds them.
struct KvAddrPair {
    KvView v;
    __device__ __forceinline__ uint8_t* block_ptr(int layer, int block) const {
        return v.kv_page_ptr[static_cast<size_t>(layer) * v.max_pg64 + (block >> 4)] + static_cast<uint64_t>(block & 15) * kv_block_bytes(v.dtype);
    }
    // The halves of a row, and its side (KvPart)
    __device__ __forceinline__ uint8_t* k_row(int layer, int pos, int head) const { return block_ptr(layer, pos >> 2) + k().row_at((pos & 3) * 2 + head); }
    __device__ __forceinline__ uint8_t* k_side(int layer, int pos, int head) const { return block_ptr(layer, pos >> 2) + k().side_at((pos & 3) * 2 + head); }
    __device__ __forceinline__ uint8_t* v_row(int layer, int pos, int head) const { return block_ptr(layer, pos >> 2) + k().bytes + kv_part_of(kv_pair_of(v.dtype).v).row_at((pos & 3) * 2 + head); }
    __device__ __forceinline__ uint8_t* v_side(int layer, int pos, int head) const { return block_ptr(layer, pos >> 2) + k().bytes + kv_part_of(kv_pair_of(v.dtype).v).side_at((pos & 3) * 2 + head); }
    __device__ __forceinline__ KvPart k() const { return kv_part_of(kv_pair_of(v.dtype).k); }
};

#endif  // __CUDACC__

// Host helpers: page geometry for a dtype and page size.
int kv_tokens_per_page(int dtype, uint64_t page_bytes, int n_layers = kQsaLayers);

}  // namespace bfuzed
