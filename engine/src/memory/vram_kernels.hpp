#pragma once
// Device side of memory/vram_pool (all stream ordered, no host sync).
#include <cuda_runtime.h>
#include <cstdint>

#include "cache/device_cache_view.hpp"

namespace bfuzed {
// Slot `slot` leaves the expert side as the active prefix shrinks to `limit` (<= slot). If its expert is more valuable than
// the least valuable eligible slot in [0, limit), it moves into that slot and the other goes to RAM; else it goes to RAM itself.
// A dirty expert (no stale-valid RAM copy) is written to a reclaimed RAM slot by this kernel before the slot is handed out.
void launch_kv_take_slot(const DeviceCacheView& v, int slot, int limit, cudaStream_t s);
// table[i] = base - i * stride for i in [lo, hi); base == nullptr clears the entries.
void launch_kv_page_table(uint8_t** table, int lo, int hi, uint8_t* base, uint64_t stride, cudaStream_t s);
// Slots returned by the KV side are empty again (the planner state follows).
void launch_pool_set_active(const DeviceCacheView& v, int n_active, cudaStream_t s);

}  // namespace bfuzed
