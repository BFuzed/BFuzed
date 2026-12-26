// Behind a window that held a tree of drafts: the cells of the kept way move into place (models/muse/attention.hpp).
#include "models/muse/kernels/attn_device.cuh"

#include <algorithm>

namespace bfuzed::muse {
namespace {
constexpr int kKeepThreads = 256, kHeld = 4;                  // a thread carries four pieces of at most 16 bytes: all cells of a layer that can move, words
static_assert(kKeepThreads * kHeld * 16 >= (kTreeWay - 1) * 2 * 512);

struct KeepArgs {
    LayerKv layer[kLayers];
    const int32_t* pos;
    const KeptWay* kept;
};

// A block a layer. It reads all pieces before it writes one: a cell may be left by one row and taken by another. The halves move in pieces of 16 bytes, the sides in pieces of 2: the 16 bytes around
// one also hold those of other layers, which another block moves at the same time.
__global__ void __launch_bounds__(kKeepThreads) keep_kernel(const __grid_constant__ KeepArgs a) {
    wait_ahead();
    const LayerKv& kv = a.layer[blockIdx.x];
    // pieces of a position: the halves of its keys, of its values, then their sides
    const int of_k = kv_half_bytes(kv.form.k) / 8, halves = of_k + kv_half_bytes(kv.form.v) / 8, with_k = halves + kv_side_bytes(kv.form.k) / 2, pieces = with_k + kv_side_bytes(kv.form.v) / 2;
    const int rows = a.kept->rows, pos0 = a.pos[0];
    uint4 held[kHeld];
#pragma unroll
    for (int write = 0; write < 2; ++write) {
#pragma unroll
        for (int i = 0; i < kHeld; ++i) {
            const int n = threadIdx.x + i * kKeepThreads, d = 1 + n / pieces, piece = n % pieces;                    // of depth d
            if (d >= rows || a.kept->row[d] == d) continue;
            const uint32_t cell = static_cast<uint32_t>(pos0 + (write ? d : a.kept->row[d])) % static_cast<uint32_t>(kv.cells);
            const bool side = piece >= halves, value = piece >= (side ? with_k : of_k);
            const int in = piece - (side ? (value ? with_k : halves) : value ? of_k : 0);
            uint8_t* const at = (value ? static_cast<uint8_t*>(kv.v) + cell * kv.v_stride : static_cast<uint8_t*>(kv.k) + cell * kv.k_stride) + (side ? kv.side(value) + 2 * in : 16 * in);
            if (side && write) *reinterpret_cast<uint16_t*>(at) = static_cast<uint16_t>(held[i].x);
            else if (side) held[i].x = *reinterpret_cast<const uint16_t*>(at);
            else if (write) *reinterpret_cast<uint4*>(at) = held[i];
            else held[i] = *reinterpret_cast<const uint4*>(at);
        }
        __syncthreads();
    }
}

}  // namespace

void kv_keep(const LayerKv* layer, int layers, const int32_t* pos, const KeptWay* kept, cudaStream_t s) {
    if (layers <= 0) return;
    KeepArgs a{};
    std::copy_n(layer, layers, a.layer);
    a.pos = pos;
    a.kept = kept;
    launch(keep_kernel, dim3(static_cast<unsigned>(layers)), kKeepThreads, 0, s, a);
}

}  // namespace bfuzed::muse
