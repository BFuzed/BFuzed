#pragma once
// Decode of a trellis tile of an EXL3 matrix (ExLlamaV3's format, MIT: THIRD_PARTY_LICENSES.md), K = 2..8 bits a weight, codebook MUL1.
//
// A tile is 16 inputs x 16 outputs, a ring of 256 K bits in 8 K words of 32, most significant bit first. Weight i is the 16 bits that end at bit (i + 1) K, as an index into
// the codebook. Lane l of a warp owns weights 8 l .. 8 l + 7, which are its registers of operand A of mma.m16n8k16 (rows = outputs, k = inputs):
//   0, 1 = output g, inputs 2 m + {0, 1} | 2, 3 = output g, inputs 2 m + {8, 9} | 4, 5 and 6, 7 = the same of output g + 8; g = l / 4, m = l % 4.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed::dense::exl3 {
template <int K>
struct Tile {
    static_assert(K >= 2 && K <= 8);
    static constexpr int kWords = 8 * K;
    static constexpr int kLane = (16 + 7 * K + 31) / 32;      // words that hold a lane's eight windows once they are aligned
};

// 16 bits from bit Q of the aligned stream n (word 0 first, most significant bit first)
template <int Q, int N>
__device__ __forceinline__ uint32_t window(const uint32_t (&n)[N]) {
    constexpr int J = Q >> 5, W = Q & 31;
    if constexpr (W <= 16) return (n[J] >> (16 - W)) & 0xFFFFu;
    else return __funnelshift_l(n[J + 1], n[J], W) >> 16;
}

// Two codebook entries as fp16 values in one register: an index times the multiplier, the sum of its four bytes as the low bits of an fp16 number, one fused multiply-add. DOWN: times 2^-DOWN.
template <int DOWN = 0>
__device__ __forceinline__ uint32_t codebook(uint32_t lo, uint32_t hi) {
    constexpr uint32_t kMul = 0x83DCD12Du;
    const uint32_t s = __dp4a(hi * kMul, 0x01010101u, 0x6400u) * 65536u + __dp4a(lo * kMul, 0x01010101u, 0x6400u);
    const __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&s), __half2half2(__ushort_as_half(static_cast<unsigned short>(0x1EEE - (DOWN << 10)))),
                              __half2half2(__ushort_as_half(static_cast<unsigned short>(0xC931 - (DOWN << 10)))));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Where a lane's windows lie in every tile: its words and the shift that aligns them.
template <int K>
struct LaneAt {
    int word[Tile<K>::kLane + 1];
    uint32_t shift;
    __device__ __forceinline__ explicit LaneAt(int lane) {
        int b = (257 + 8 * lane) * K - 16;                    // where the lane's first window starts
        if (b >= 256 * K) b -= 256 * K;
        shift = b & 31;
#pragma unroll
        for (int i = 0; i <= Tile<K>::kLane; ++i) word[i] = (b >> 5) + i >= Tile<K>::kWords ? (b >> 5) + i - Tile<K>::kWords : (b >> 5) + i;
    }
};

// Registers a0..a3 of the lane from a tile in shared memory
template <int K>
__device__ __forceinline__ void decode(const uint32_t* tile, const LaneAt<K>& at, uint32_t (&a)[4]) {
    constexpr int N = Tile<K>::kLane;
    uint32_t u[N + 1], n[N];
#pragma unroll
    for (int i = 0; i <= N; ++i) u[i] = tile[at.word[i]];
#pragma unroll
    for (int i = 0; i < N; ++i) n[i] = __funnelshift_l(u[i + 1], u[i], at.shift);
    a[0] = codebook(window<0>(n), window<K>(n));
    a[2] = codebook(window<2 * K>(n), window<3 * K>(n));
    a[1] = codebook(window<4 * K>(n), window<5 * K>(n));
    a[3] = codebook(window<6 * K>(n), window<7 * K>(n));
}

// The sum of an index's four bytes, two bits less, as a byte: registers a0..a3 of operand A of mma.m16n8k32 from two tiles that follow each other in the inputs
template <int K>
__device__ __forceinline__ void decode_bytes(const uint32_t* tile, const uint32_t* second, const LaneAt<K>& at, uint32_t (&a)[4]) {
    constexpr int N = Tile<K>::kLane;
#pragma unroll
    for (int two = 0; two < 2; ++two) {
        const uint32_t* const from = two ? second : tile;
        uint32_t u[N + 1], n[N];
#pragma unroll
        for (int i = 0; i <= N; ++i) u[i] = from[at.word[i]];
#pragma unroll
        for (int i = 0; i < N; ++i) n[i] = __funnelshift_l(u[i + 1], u[i], at.shift);
        const auto weight = [](uint32_t index) { return __dp4a(index * 0x83DCD12Du, 0x40404040u, 0u); };       // times 64: the byte lies in the second place
        const uint32_t p0 = __byte_perm(weight(window<0>(n)), weight(window<K>(n)), 0x0051u), p1 = __byte_perm(weight(window<2 * K>(n)), weight(window<3 * K>(n)), 0x0051u);
        const uint32_t p2 = __byte_perm(weight(window<4 * K>(n)), weight(window<5 * K>(n)), 0x0051u), p3 = __byte_perm(weight(window<6 * K>(n)), weight(window<7 * K>(n)), 0x0051u);
        a[2 * two] = __byte_perm(p0, p1, 0x5410u);
        a[2 * two + 1] = __byte_perm(p2, p3, 0x5410u);
    }
}

}  // namespace bfuzed::dense::exl3
