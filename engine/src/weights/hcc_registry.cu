// HCC registry: lossless 13-bit compressed copies of the hyper-connection matrices, built once at load from the raw
// matrices (verified round trip), registered by the raw device pointer, and handed to the typed WeightMatrix by the loader (weights/hcc_access.hpp).
// The codec decode used by the kernels is CodecTileLoader<Hcc13> (weights/codec_tiles.cuh); the decoder here is the build-time verification.
#include "weights/hcc_access.hpp"
#include "weights/codec_tiles.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace bfuzed {
namespace {
// HCC codec: one group = 256 elements = 32 units of 8 elements, 416 bytes ([32 x 8 B low bytes][32 x 4 B exponent nibbles][32 x 1 B sign bits]).
constexpr int kHccGroupBytes = 416;
__device__ __forceinline__ uint4 hcc_decode(uint2 lo, uint32_t A, uint32_t B, uint32_t hb4, bool zero_sent) {
    return codec_tile::hcc_decode_unit(lo, A, B, hb4, zero_sent);
}
__global__ void hcc_minmax_kernel(const uint16_t* __restrict__ raw, size_t n, int* mm) {
    int lo = 127, hi = 0, lo_nz = 127, hi_nz = 0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int h = (raw[i] >> 8) & 0x7F;
        lo = min(lo, h);
        hi = max(hi, h);
        if (h != 0) {
            lo_nz = min(lo_nz, h);
            hi_nz = max(hi_nz, h);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, o));
        lo_nz = min(lo_nz, __shfl_xor_sync(0xFFFFFFFFu, lo_nz, o));
        hi_nz = max(hi_nz, __shfl_xor_sync(0xFFFFFFFFu, hi_nz, o));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMin(&mm[0], lo);
        atomicMax(&mm[1], hi);
        atomicMin(&mm[2], lo_nz);
        atomicMax(&mm[3], hi_nz);
    }
}
inline bool hcc_plan_from_mm(const int h[4], int& base_out, bool& zero_sent_out) {
    if (h[1] - h[0] <= 15) {
        base_out = h[0];
        zero_sent_out = false;
        return true;
    }
    if (h[2] <= h[3] && h[2] >= 1 && h[3] - h[2] <= 14) {
        base_out = h[2] - 1;
        zero_sent_out = true;
        return true;
    }
    return false;
}
__global__ void hcc_encode_kernel(const uint16_t* __restrict__ raw, uint8_t* __restrict__ dst, size_t n_units, int hb, bool zero_sent, int* bad) {
    const size_t u = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (u >= n_units) return;
    const uint4 w = reinterpret_cast<const uint4*>(raw)[u];
    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
    uint32_t e[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) { e[2 * i] = ws[i] & 0xFFFFu; e[2 * i + 1] = ws[i] >> 16; }
    uint2 lo = make_uint2(0, 0);
    uint32_t A = 0, B = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t lb = e[i] & 0xFFu;
        if (i < 4) lo.x |= lb << (8 * i); else lo.y |= lb << (8 * (i - 4));
        const int h = static_cast<int>((e[i] >> 8) & 0x7Fu);
        int hc;
        if (zero_sent) {
            if (h == 0) {
                hc = 0;
            } else {
                hc = h - hb;
                if (hc < 1 || hc > 15) { atomicAdd(bad, 1); hc &= 15; }
            }
        } else {
            hc = h - hb;
            if (hc < 0 || hc > 15) { atomicAdd(bad, 1); hc &= 15; }
        }
        if (i < 4) A |= static_cast<uint32_t>(hc) << (8 * i); else A |= static_cast<uint32_t>(hc) << (8 * (i - 4) + 4);
        B |= (e[i] >> 15) << i;
    }
    uint8_t* g = dst + (u >> 5) * kHccGroupBytes;
    const uint32_t l = static_cast<uint32_t>(u & 31);
    reinterpret_cast<uint2*>(g)[l] = lo;
    *reinterpret_cast<uint32_t*>(g + 256 + 4 * l) = A;
    g[384 + l] = static_cast<uint8_t>(B);
}
// Round-trip check: decode every unit with the kernel's decoder and compare with the raw words.
__global__ void hcc_verify_kernel(const uint16_t* __restrict__ raw, const uint8_t* __restrict__ src, size_t n_units, uint32_t hb4, bool zero_sent, int* bad) {
    const size_t u = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (u >= n_units) return;
    const uint8_t* g = src + (u >> 5) * kHccGroupBytes;
    const uint32_t l = static_cast<uint32_t>(u & 31);
    const uint4 d = hcc_decode(reinterpret_cast<const uint2*>(g)[l], *reinterpret_cast<const uint32_t*>(g + 256 + 4 * l), g[384 + l], hb4, zero_sent);
    const uint4 r = reinterpret_cast<const uint4*>(raw)[u];
    if (d.x != r.x || d.y != r.y || d.z != r.z || d.w != r.w) atomicAdd(bad, 1);
}
}
// ---- HCC compressed HC matrices: built once at load from the raw matrices, verified, registered by raw pointer.
struct HccInfo { uint8_t* dev; uint32_t hb; uint32_t rows, cols; };
static std::unordered_map<const void*, HccInfo>& hcc_map() { static std::unordered_map<const void*, HccInfo> m; return m; }
static std::vector<uint8_t*>& hcc_allocs() { static std::vector<uint8_t*> v; return v; }
static size_t g_hcc_bytes = 0;
// Bump allocator over 16 MiB blocks: one cudaMalloc per matrix would round every small (inject: 53 KB) and odd-sized matrix up to the 2 MiB allocation granularity.
static uint8_t* g_hcc_blk = nullptr;
static size_t g_hcc_blk_left = 0;
static uint8_t* hcc_pool_alloc(size_t bytes) {
    bytes = (bytes + 255) & ~size_t(255);
    if (bytes > g_hcc_blk_left) {
        const size_t blk = std::max<size_t>(bytes, 16ull << 20);
        uint8_t* p = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&p), blk) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        hcc_allocs().push_back(p);
        g_hcc_blk = p; g_hcc_blk_left = blk;
    }
    uint8_t* r = g_hcc_blk;
    g_hcc_blk += bytes; g_hcc_blk_left -= bytes;
    return r;
}
static bool g_hcc_raw_dropped = false;
// (true: the raw HC matrices are freed, HCC is the only copy; decode never falls back to raw, prefill decodes into a scratch)
static size_t g_hcc_max_raw = 0;
void hc_comp_clear() {
    for (uint8_t* p : hcc_allocs()) cudaFree(p);
    hcc_allocs().clear();
    hcc_map().clear();
    g_hcc_bytes = 0;
    g_hcc_blk = nullptr; g_hcc_blk_left = 0;
    g_hcc_raw_dropped = false;
    g_hcc_max_raw = 0;
}
// The bump allocator above takes 16 MiB blocks and starts a new one when the next matrix does not fit: with 3.25 MiB matrices that wastes ~19% of every block
// (137 MiB of the 654 MiB the raw HC arena frees: the whole HCC gain). The engine knows every size before it builds:
// hc_comp_slot_bytes() = what hc_comp_build takes from the allocator for one matrix, hc_comp_reserve(total) = ONE exact block for all of them.
size_t hc_comp_slot_bytes(int rows, int cols) {
    const size_t by = static_cast<size_t>(rows) * (cols / 256) * kHccGroupBytes;
    return (by + 256 + 255) & ~size_t(255);
}
bool hc_comp_reserve(size_t total) {
    if (total == 0) return false;
    uint8_t* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), total) != cudaSuccess) { cudaGetLastError(); return false; }
    hcc_allocs().push_back(p);
    g_hcc_blk = p; g_hcc_blk_left = total;
    return true;
}
// Would hc_comp_build succeed? (standard Hcc13 span <= 16 values, or zero-sentinel Hcc13z non-zero span <= 15 values).
// Lets the engine decide a whole triple before it spends VRAM on a compressed copy of one member that could not be used anyway.
bool hc_comp_fits(const uint16_t* raw, int rows, int cols, cudaStream_t stream) {
    if (!raw || cols % 256 != 0 || rows <= 0) return false;
    static int* d_ctr = nullptr;
    if (!d_ctr && cudaMalloc(reinterpret_cast<void**>(&d_ctr), 4 * sizeof(int)) != cudaSuccess) return false;
    int h[4] = {127, 0, 127, 0};
    cudaMemcpy(d_ctr, h, sizeof(h), cudaMemcpyHostToDevice);
    hcc_minmax_kernel<<<256, 256, 0, stream>>>(raw, static_cast<size_t>(rows) * cols, d_ctr);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h, d_ctr, sizeof(h), cudaMemcpyDeviceToHost);
    int base = 0;
    bool zero_sent = false;
    return hcc_plan_from_mm(h, base, zero_sent);
}
bool hc_comp_build(const uint16_t* raw, int rows, int cols, cudaStream_t stream) {
    if (!raw || cols % 256 != 0 || rows <= 0) return false;
    const size_t n = static_cast<size_t>(rows) * cols, n_units = n / 8;
    const size_t bytes = static_cast<size_t>(rows) * (cols / 256) * kHccGroupBytes;
    static int* d_ctr = nullptr;   // allocated once (a cudaMalloc/cudaFree pair per matrix fragments the pool)
    uint8_t* dst = nullptr;
    if (!d_ctr && cudaMalloc(reinterpret_cast<void**>(&d_ctr), 6 * sizeof(int)) != cudaSuccess) return false;
    int h[6] = {127, 0, 127, 0, 0, 0};
    cudaMemcpy(d_ctr, h, sizeof(h), cudaMemcpyHostToDevice);
    hcc_minmax_kernel<<<256, 256, 0, stream>>>(raw, n, d_ctr);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h, d_ctr, sizeof(h), cudaMemcpyDeviceToHost);
    int hb = 0;
    bool zero_sent = false;
    bool ok = hcc_plan_from_mm(h, hb, zero_sent);
    if (ok) { dst = hcc_pool_alloc(bytes + 256); ok = dst != nullptr; }
    if (ok) {
        const unsigned blocks = static_cast<unsigned>((n_units + 255) / 256);
        hcc_encode_kernel<<<blocks, 256, 0, stream>>>(raw, dst, n_units, hb, zero_sent, d_ctr + 4);
        hcc_verify_kernel<<<blocks, 256, 0, stream>>>(raw, dst, n_units, static_cast<uint32_t>(hb) * 0x01010101u, zero_sent, d_ctr + 5);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h, d_ctr, sizeof(h), cudaMemcpyDeviceToHost);
        ok = (h[4] == 0 && h[5] == 0 && cudaGetLastError() == cudaSuccess);
        if (ok) {
            const uint32_t meta = static_cast<uint32_t>(hb) | (zero_sent ? codec_tile::kHccZeroFlag : 0u);
            hcc_map()[raw] = HccInfo{dst, meta, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)};
            g_hcc_max_raw = std::max(g_hcc_max_raw, n * 2);
            g_hcc_bytes += bytes;
        }
    }
    return ok;
}
size_t hc_comp_bytes() { return g_hcc_bytes; }
void hc_comp_set_raw_dropped(bool v) { g_hcc_raw_dropped = v; }
bool hc_comp_raw_dropped() { return g_hcc_raw_dropped; }
size_t hc_comp_max_raw_bytes() { return g_hcc_max_raw; }
// Declared in weights/hcc_access.hpp: the HCC blob and exponent base registered for a raw HC matrix.
bool hc_comp_lookup(const uint16_t* raw, const void** blob, int* hb) {
    const auto it = hcc_map().find(raw);
    if (it == hcc_map().end()) return false;
    *blob = it->second.dev;
    *hb = static_cast<int>(it->second.hb);
    return true;
}
// In-place repair of a damaged HCC copy. `blob` = the registered HCC blob (its address stays valid: the twins, the HC kernels' arguments and the scrub's
// reference all point at it), `raw` = the verified raw BF16 words of the same matrix, DEVICE memory, rows x cols. The matrix keeps its registered exponent base hb, so a
// correct `raw` re-creates the original blob bit for bit (the encoder is deterministic and writes all 416 bytes of every group). Returns true only when the re-encoded
// blob decodes back to `raw` exactly (the same verification as hc_comp_build). Call at a quiescent point (no HC kernel in flight); synchronises the stream.
bool hc_comp_rebuild(const void* blob, const uint16_t* raw, cudaStream_t stream) {
    if (!blob || !raw) return false;
    const HccInfo* hi = nullptr;
    for (const auto& kv : hcc_map()) if (kv.second.dev == blob) { hi = &kv.second; break; }
    if (!hi) return false;
    const size_t n = static_cast<size_t>(hi->rows) * hi->cols, n_units = n / 8;
    int* d_ctr = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_ctr), 4 * sizeof(int)) != cudaSuccess) { cudaGetLastError(); return false; }
    const int z[4] = {0, 0, 0, 0};
    cudaMemcpy(d_ctr, z, sizeof(z), cudaMemcpyHostToDevice);
    const int base = static_cast<int>(hi->hb & 0x7Fu);
    const bool zero_sent = (hi->hb & codec_tile::kHccZeroFlag) != 0u;
    const unsigned blocks = static_cast<unsigned>((n_units + 255) / 256);
    hcc_encode_kernel<<<blocks, 256, 0, stream>>>(raw, hi->dev, n_units, base, zero_sent, d_ctr + 2);
    hcc_verify_kernel<<<blocks, 256, 0, stream>>>(raw, hi->dev, n_units, static_cast<uint32_t>(base) * 0x01010101u, zero_sent, d_ctr + 3);
    cudaStreamSynchronize(stream);
    int h[4] = {0, 0, 0, 0};
    cudaMemcpy(h, d_ctr, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(d_ctr);
    return h[2] == 0 && h[3] == 0 && cudaGetLastError() == cudaSuccess;
}
// HCC -> the exact raw BF16 words (same decoder the kernels and the build-time verification use).
__global__ void hcc_decompress_kernel(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, size_t n_units, uint32_t hb4, bool zero_sent) {
    const size_t u = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (u >= n_units) return;
    const uint8_t* g = src + (u >> 5) * kHccGroupBytes;
    const uint32_t l = static_cast<uint32_t>(u & 31);
    reinterpret_cast<uint4*>(dst)[u] = hcc_decode(reinterpret_cast<const uint2*>(g)[l], *reinterpret_cast<const uint32_t*>(g + 256 + 4 * l), g[384 + l], hb4, zero_sent);
}
// Prefill GEMM operand: with the raw copy dropped, decode the matrix into the scratch (stream-ordered before the GEMM); otherwise the raw matrix.
const uint16_t* hc_comp_gemm_operand(const uint16_t* W, uint16_t* scratch, size_t scratch_bytes, cudaStream_t s) {
    if (!g_hcc_raw_dropped) return W;
    auto it = hcc_map().find(W);
    if (it == hcc_map().end()) return W;
    const size_t n = static_cast<size_t>(it->second.rows) * it->second.cols;
    if (!scratch || n * 2 > scratch_bytes) { std::fprintf(stderr, "[hc-comp] decode scratch too small (%zu > %zu)\n", n * 2, scratch_bytes); std::abort(); }
    const size_t n_units = n / 8;
    const uint32_t hb4 = (it->second.hb & 0x7Fu) * 0x01010101u;
    const bool zero_sent = (it->second.hb & codec_tile::kHccZeroFlag) != 0u;
    hcc_decompress_kernel<<<static_cast<unsigned>((n_units + 255) / 256), 256, 0, s>>>(it->second.dev, scratch, n_units, hb4, zero_sent);
    return scratch;
}
}
