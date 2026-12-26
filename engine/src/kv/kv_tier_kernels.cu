// Stream-ordered device kernels for Tiered KV page eviction, table updates, and LRU reset/invalidation.
#include "kv/kv_tiers.hpp"

namespace bfuzed {
namespace {
// One CTA (256 threads) per KvEvictOp:
//   1. Copies `page64_bytes` (multiple of 16 B) from VRAM `op.vram_ptr` to mapped pinned-RAM `op.ram_ptr`.
//   2. Updates d_page_ptr / d_page_is_ram / d_has_ram for the evicted page AND assigns `op.vram_ptr` to `op.new_pg`.
__global__ void __launch_bounds__(256) kv_evict_copy_kernel(uint8_t** __restrict__ d_page_ptr,
                                                            uint8_t* __restrict__ d_page_is_ram,
                                                            uint32_t* __restrict__ d_has_ram,
                                                            const KvEvictOp* __restrict__ ops,
                                                            int n_ops, int max_pg64, int page64_bytes) {
    const int idx = blockIdx.x;
    if (idx >= n_ops) return;
    const KvEvictOp op = ops[idx];
    const int n_vec4 = page64_bytes >> 4;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(op.vram_ptr);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(op.ram_ptr);
    for (int i = threadIdx.x; i < n_vec4; i += 256) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();   // ensure mapped pinned-RAM bytes are globally visible before publishing pointer
        const size_t base = static_cast<size_t>(op.layer) * max_pg64;
        if (op.evict_pg >= 0) {
            d_page_ptr[base + op.evict_pg] = op.ram_ptr;
            d_page_is_ram[base + op.evict_pg] = 1;
            d_has_ram[op.layer] = 1u;
        }
        if (op.new_pg >= 0) {
            d_page_ptr[base + op.new_pg] = op.vram_ptr;
            d_page_is_ram[base + op.new_pg] = 0;
        }
    }
}

__global__ void __launch_bounds__(256) kv_fill_u16_kernel(uint16_t* __restrict__ dst, uint16_t val, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void __launch_bounds__(256) kv_fill_i32_kernel(int32_t* __restrict__ dst, int32_t val, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void __launch_bounds__(256) kv_invalidate_lru_from_kernel(uint16_t* __restrict__ d_hot_slot,
                                                                     int32_t* __restrict__ d_lru_tag,
                                                                     uint8_t* __restrict__ d_lru_ref,
                                                                     int n_layers, int lru_cap_per_layer,
                                                                     int max_blocks, int start_block) {
    const int total = n_layers * lru_cap_per_layer;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const int blk = d_lru_tag[i];
    if (blk >= start_block) {
        const int layer = i / lru_cap_per_layer;
        d_lru_tag[i] = -1;
        d_lru_ref[i] = 0;
        if (blk < max_blocks) {
            d_hot_slot[static_cast<size_t>(layer) * max_blocks + blk] = 0xFFFFu;
        }
    }
}

}  // namespace

void launch_kv_evict_copy(uint8_t** d_page_ptr, uint8_t* d_page_is_ram, uint32_t* d_has_ram,
                          const KvEvictOp* d_ops, int n_ops, int max_pg64, int page64_bytes, cudaStream_t s) {
    if (n_ops <= 0) return;
    kv_evict_copy_kernel<<<n_ops, 256, 0, s>>>(d_page_ptr, d_page_is_ram, d_has_ram, d_ops, n_ops, max_pg64, page64_bytes);
}

void launch_kv_reset_lru(uint16_t* d_hot_slot, int32_t* d_lru_tag, uint8_t* d_lru_ref, uint32_t* d_lru_hand,
                         int n_layers, int max_blocks, int lru_cap_per_layer, cudaStream_t s) {
    if (!d_hot_slot || lru_cap_per_layer <= 0) return;
    const size_t nh = static_cast<size_t>(n_layers) * max_blocks;
    kv_fill_u16_kernel<<<static_cast<unsigned>((nh + 255) / 256), 256, 0, s>>>(d_hot_slot, 0xFFFFu, nh);
    const int nt = n_layers * lru_cap_per_layer;
    kv_fill_i32_kernel<<<(nt + 255) / 256, 256, 0, s>>>(d_lru_tag, -1, nt);
    cudaMemsetAsync(d_lru_ref, 0, static_cast<size_t>(nt), s);
    cudaMemsetAsync(d_lru_hand, 0, static_cast<size_t>(n_layers) * sizeof(uint32_t), s);
}

void launch_kv_invalidate_lru_from(uint16_t* d_hot_slot, int32_t* d_lru_tag, uint8_t* d_lru_ref,
                                   int n_layers, int lru_cap_per_layer, int max_blocks, int start_block, cudaStream_t s) {
    if (!d_hot_slot || lru_cap_per_layer <= 0) return;
    const int total = n_layers * lru_cap_per_layer;
    kv_invalidate_lru_from_kernel<<<(total + 255) / 256, 256, 0, s>>>(
        d_hot_slot, d_lru_tag, d_lru_ref, n_layers, lru_cap_per_layer, max_blocks, start_block);
}

void launch_kv_fill_i32(int32_t* dst, int32_t val, int count, cudaStream_t s) {
    if (!dst || count <= 0) return;
    kv_fill_i32_kernel<<<(count + 255) / 256, 256, 0, s>>>(dst, val, count);
}

}  // namespace bfuzed
