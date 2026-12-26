#pragma once
// The rotary position of a cache cell. The model rotates the QSA layers' queries and keys with an interleaved multimodal RoPE:
// each of the 32 rotated pairs takes its position from one of three streams, pair % 3 = 0 time (t), 1 height (h), 2 width (w).
// Text has t = h = w, and a cell's rotary position is then its own index plus the shift the pictures before it left behind.
// A picture's merged tokens share t and differ in h and w, and the text after it continues at the picture's first position plus
// max(columns, rows). A RopeMap tells a kernel that position without changing anything else of the cache geometry (the KV
// cells, the attention bounds and the indexer blocks stay in cell space).
//
//   cell < tab_len   the rotary position of pair p is tab[cell * 3 + p % 3]   (the prompt of a request that holds pictures)
//   otherwise        cell + off                                               (generated text; off <= 0)
//
// A null map is the identity (rotary position = cell). The map of a text-only request is {nullptr, 0, 0}: the same value as no map.
// The struct lives in device memory and is updated between requests, with no kernel of the sequence in flight.
#include <cstddef>
#include <cstdint>

namespace bfuzed {
struct RopeMap {
    const int32_t* tab = nullptr;   // device [tab_len][3] (t, h, w)
    int32_t tab_len = 0;
    int32_t off = 0;
};

#ifdef __CUDACC__
__device__ __forceinline__ int rope_pos(const RopeMap* m, int cell, int pair) {
    if (m == nullptr) return cell;
    return cell < m->tab_len ? m->tab[static_cast<size_t>(cell) * 3 + (pair % 3)] : cell + m->off;
}

// cos / sin of pair `pair` (0..31) of the rotary position of `cell`, from the engine's [max_seq][32] tables.
__device__ __forceinline__ void rope_cs(const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, const RopeMap* m,
                                        int cell, int pair, float& c, float& s) {
    const size_t at = static_cast<size_t>(rope_pos(m, cell, pair)) * 32 + pair;
    c = cos_tab[at];
    s = sin_tab[at];
}
#endif

}  // namespace bfuzed
