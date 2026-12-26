// gemm_cpu.cpp - see gemm_cpu.hpp. The arithmetic per output element is fixed: eight float partial
// sums, partial l taking k = l (mod 8) in ascending k by one fused multiply-add each, then ((p0+p4)+(p2+p6))+((p1+p5)+(p3+p7)).
#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

#include "gemm_cpu.hpp"

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif

#include <algorithm>
#include <cstring>
#include <vector>

#include "cpu_parallel.hpp"
#include "cpu_simd.hpp"

namespace bfuzed::vision {
#ifndef _MSC_VER
bool cpu_gemm_supported() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(0, &a, &b, &c, &d) || a < 7) return false;
    __get_cpuid(1, &a, &b, &c, &d);
    const bool fma = (c >> 12) & 1, osxsave = (c >> 27) & 1, avx = (c >> 28) & 1;
    if (!fma || !osxsave || !avx) return false;
    unsigned xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 6) != 6) return false;   // the OS saves XMM and YMM state
    __cpuid_count(7, 0, a, b, c, d);
    return (b >> 5) & 1;
}
#else
bool cpu_gemm_supported() {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!fma || !osxsave || !avx) return false;
    if ((_xgetbv(0) & 6) != 6) return false;   // the OS saves XMM and YMM state
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
}
#endif

namespace {
constexpr int kStripRows = 24;   // rows of X that share one pass over the weights (a multiple of the tile height)
constexpr int kTileRows = 3;
constexpr int kTileCols = 4;

struct F32Weights {
    using T = float;
    static __m256 load(const float* p) { return _mm256_loadu_ps(p); }
};
struct Bf16Weights {
    using T = uint16_t;
    static __m256 load(const uint16_t* p) {
        const __m128i h = _mm_loadu_si128((const __m128i*) p);
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
    }
};

// MR rows of X against NR rows of W.
template <class WS, int MR, int NR>
void tile(const float* X, const typename WS::T* W, float* Y, int K, int ldy) {
    __m256 acc[MR][NR];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) acc[i][j] = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 8) {
        __m256 xv[MR];
        for (int i = 0; i < MR; ++i) xv[i] = _mm256_loadu_ps(X + (size_t) i * K + k);
        for (int j = 0; j < NR; ++j) {
            const __m256 wv = WS::load(W + (size_t) j * K + k);
            for (int i = 0; i < MR; ++i) acc[i][j] = _mm256_fmadd_ps(xv[i], wv, acc[i][j]);
        }
    }
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) Y[(size_t) i * ldy + j] = lane_tree8(acc[i][j]);
}

template <class WS, int MR>
void tile_cols(int nr, const float* X, const typename WS::T* W, float* Y, int K, int ldy) {
    switch (nr) {
        case 1: tile<WS, MR, 1>(X, W, Y, K, ldy); break;
        case 2: tile<WS, MR, 2>(X, W, Y, K, ldy); break;
        case 3: tile<WS, MR, 3>(X, W, Y, K, ldy); break;
        default: tile<WS, MR, 4>(X, W, Y, K, ldy); break;
    }
}

template <class WS>
void tile_any(int mr, int nr, const float* X, const typename WS::T* W, float* Y, int K, int ldy) {
    switch (mr) {
        case 1: tile_cols<WS, 1>(nr, X, W, Y, K, ldy); break;
        case 2: tile_cols<WS, 2>(nr, X, W, Y, K, ldy); break;
        default: tile_cols<WS, 3>(nr, X, W, Y, K, ldy); break;
    }
}

template <class WS>
void product(const float* X, const typename WS::T* W, float* Y, int M, int N, int K, int threads, bool round_x) {
    if (M <= 0 || N <= 0 || K < 0 || (K & 7) != 0) return;
    if (K == 0) {
        std::fill(Y, Y + (size_t) M * N, 0.0f);
        return;
    }
    if (threads <= 0) threads = 1;
    const int strips = (M + kStripRows - 1) / kStripRows;
    const int col_tiles = (N + kTileCols - 1) / kTileCols;
    // few strips: split the columns as well, so that every thread has work
    int splits = 1;
    if (strips < threads) splits = std::min(col_tiles, (threads + strips - 1) / strips);
    const int tiles_per_split = (col_tiles + splits - 1) / splits;
    parallel_items(threads, (long long) strips * splits, [&](long long item) {
        const int s = (int) (item / splits), sp = (int) (item % splits);
        const int r0 = s * kStripRows, rows = std::min(kStripRows, M - r0);
        const int c0 = sp * tiles_per_split * kTileCols, c1 = std::min(N, (sp + 1) * tiles_per_split * kTileCols);
        if (c0 >= c1) return;
        const float* xs = X + (size_t) r0 * K;
        std::vector<float> rounded;
        if (round_x) {
            rounded.resize((size_t) rows * K);
            for (size_t i = 0; i < (size_t) rows * K; i += 8) _mm256_storeu_ps(&rounded[i], round_bf16_ps(_mm256_loadu_ps(xs + i)));
            xs = rounded.data();
        }
        for (int n = c0; n < c1; n += kTileCols) {
            const int nr = std::min(kTileCols, c1 - n);
            for (int m = 0; m < rows; m += kTileRows) {
                const int mr = std::min(kTileRows, rows - m);
                tile_any<WS>(mr, nr, xs + (size_t) m * K, W + (size_t) n * K, Y + (size_t) (r0 + m) * N + n, K, N);
            }
        }
    });
}

}  // namespace

void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, int threads, bool round_x) {
    product<Bf16Weights>(X, W, Y, M, N, K, threads, round_x);
}

void gemm_f32w(const float* X, const float* W, float* Y, int M, int N, int K, int threads) {
    product<F32Weights>(X, W, Y, M, N, K, threads, false);
}

}  // namespace bfuzed::vision
