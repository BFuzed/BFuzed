// GPU CRC32C of a byte range / an expert slot (see integrity_scrub.hpp).
//
// Theory: the scrub reads each byte once. One expert slot = about 4.6 MB = 2.6 us of GDDR7 bandwidth. CRC32C is linear over GF(2), so the
// range is cut in 256-byte chunks, each chunk is reduced by one thread (slice-by-8 tables in shared memory, register init 0) and
// shifted to its place with a multiply by x^(8 * bytes_after) mod P, then XOR-combined. No cross-thread dependency chain.
// The kernel uses few blocks (default 4) on a lowest-priority stream: the cost to the decode graph is SM-slot interference, not bandwidth.
#include "memory/integrity_scrub.hpp"
#include "per_device.hpp"

#include <cstdio>
#include <vector>

namespace bfuzed {
namespace {
constexpr uint32_t kPoly = 0x82F63B78u;          // CRC32C, reflected
constexpr uint32_t kChunk = 256;                 // bytes per thread-chunk
constexpr uint32_t kMaxChunks = 1u << 15;        // 8 MiB per call

__device__ uint32_t d_tab[8][256];
__device__ uint32_t d_xpow[kMaxChunks];          // x^(8 * kChunk * k)
__device__ uint32_t d_x2n[64];                   // x^(2^k)

__device__ __forceinline__ uint32_t dmul(uint32_t a, uint32_t b) {
    if (a == 0) return 0;
    uint32_t m = 1u << 31, p = 0;
    for (;;) {
        if (a & m) {
            p ^= b;
            if ((a & (m - 1)) == 0) break;
        }
        m >>= 1;
        b = (b & 1) ? (b >> 1) ^ kPoly : b >> 1;
    }
    return p;
}

// x^(8 n) mod P
__device__ __forceinline__ uint32_t dx_pow8(uint64_t n) {
    uint32_t p = 1u << 31;
    uint32_t k = 3;
    while (n) {
        if (n & 1) p = dmul(d_x2n[k & 63], p);
        n >>= 1;
        ++k;
    }
    return p;
}

// Register (init 0, no inversion) of `len` bytes at `q`; `q` is 8-byte aligned.
__device__ __forceinline__ uint32_t chunk_crc(const uint8_t* q, uint32_t len, const uint32_t (*T)[256]) {
    uint32_t crc = 0;
    while (len >= 8) {
        const unsigned long long w = __ldcs(reinterpret_cast<const unsigned long long*>(q)) ^ crc;
        crc = T[7][w & 255] ^ T[6][(w >> 8) & 255] ^ T[5][(w >> 16) & 255] ^ T[4][(w >> 24) & 255] ^
              T[3][(w >> 32) & 255] ^ T[2][(w >> 40) & 255] ^ T[1][(w >> 48) & 255] ^ T[0][(w >> 56) & 255];
        q += 8;
        len -= 8;
    }
    while (len--) crc = T[0][(crc ^ *q++) & 255] ^ (crc >> 8);
    return crc;
}

// Whole-range register (init 0): every thread owns chunks gtid, gtid + stride, ...; blocks XOR their partial into res->reg.
__device__ __forceinline__ void range_body(const uint8_t* p, uint64_t n, uint32_t* res_reg) {
    __shared__ uint32_t s_tab[8][256];
    __shared__ uint32_t s_red[32];
    __shared__ uint32_t s_clast;
    for (int i = threadIdx.x; i < 8 * 256; i += blockDim.x) s_tab[i >> 8][i & 255] = d_tab[i >> 8][i & 255];
    const uint64_t nch = (n + kChunk - 1) / kChunk;
    const uint32_t last = static_cast<uint32_t>(n - (nch - 1) * kChunk);   // bytes of the final chunk (1..kChunk)
    if (threadIdx.x == 0) s_clast = dx_pow8(last);
    __syncthreads();
    const uint32_t c_last = s_clast;
    uint32_t acc = 0;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < nch; j += stride) {
        const uint32_t len = (j + 1 == nch) ? last : kChunk;
        uint32_t r = chunk_crc(p + j * kChunk, len, s_tab);
        if (j + 1 != nch) r = dmul(dmul(r, c_last), d_xpow[nch - 2 - j]);   // shift by (nch-2-j) * kChunk + last bytes
        acc ^= r;
    }
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        uint32_t v = threadIdx.x < (blockDim.x >> 5) ? s_red[threadIdx.x] : 0u;
        for (int o = 16; o > 0; o >>= 1) v ^= __shfl_xor_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0 && v != 0) atomicXor(res_reg, v);
    }
}

__global__ void crc_range_kernel(const uint8_t* p, uint64_t n, GpuCrcResult* res) {
    if (blockIdx.x == 0 && threadIdx.x == 0) { res->gid = -1; res->n = static_cast<uint32_t>(n); }
    if (n == 0) return;
    range_body(p, n, &res->reg);
}

__global__ void crc_slot_kernel(const uint8_t* slot_base, const int32_t* slot_gid, int slot, const uint32_t* cbytes,
                                int n_gids, GpuCrcResult* res, const int32_t* act) {
    __shared__ uint32_t s_n;
    __shared__ int s_a0;
    if (threadIdx.x == 0) {
        s_a0 = act ? *reinterpret_cast<const volatile int32_t*>(act) : 0;   // the cache activity word, before any slot byte is read
        const int g = slot_gid[slot];
        s_n = (g >= 0 && g < n_gids) ? cbytes[g] : 0u;
        if (blockIdx.x == 0) { res->gid = g; res->n = s_n; }
    }
    __syncthreads();
    if (s_n != 0) range_body(slot_base, s_n, &res->reg);
    if (act != nullptr && threadIdx.x == 0) {   // ... and after the last one (every thread of the block has finished its loads: range_body ends in a barrier)
        __threadfence();
        const int a1 = *reinterpret_cast<const volatile int32_t*>(act);
        atomicMax(&res->act_min_inv, 0x7fffffff - s_a0);
        atomicMax(&res->act_max, a1 > s_a0 ? a1 : s_a0);
    }
}

bool g_tables_ready[kMaxCudaDevices] = {};   // every card has tables of its own

}  // namespace

bool gpu_crc_init(std::string& err) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxCudaDevices) device = 0;
    if (g_tables_ready[device]) return true;
    uint32_t tab[8][256];
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ kPoly : c >> 1;
        tab[0][i] = c;
    }
    for (int t = 1; t < 8; ++t)
        for (uint32_t i = 0; i < 256; ++i) tab[t][i] = (tab[t - 1][i] >> 8) ^ tab[0][tab[t - 1][i] & 255];
    std::vector<uint32_t> xpow(kMaxChunks);
    const uint32_t xl = crcmath::x_pow8(kChunk);
    xpow[0] = 1u << 31;                                   // x^0
    for (uint32_t k = 1; k < kMaxChunks; ++k) xpow[k] = crcmath::mul(xpow[k - 1], xl);
    uint32_t x2n[64];
    x2n[0] = 1u << 30;                                    // x^1
    for (int k = 1; k < 64; ++k) x2n[k] = crcmath::mul(x2n[k - 1], x2n[k - 1]);
    cudaError_t e = cudaMemcpyToSymbol(d_tab, tab, sizeof(tab));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(d_xpow, xpow.data(), xpow.size() * 4);
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(d_x2n, x2n, sizeof(x2n));
    if (e != cudaSuccess) {
        err = std::string("gpu_crc_init: ") + cudaGetErrorString(e);
        return false;
    }
    g_tables_ready[device] = true;
    return true;
}

void gpu_crc_range(const void* d_ptr, uint64_t bytes, int blocks, GpuCrcResult* d_res, cudaStream_t s) {
    cudaMemsetAsync(d_res, 0, sizeof(GpuCrcResult), s);
    crc_range_kernel<<<blocks, 256, 0, s>>>(static_cast<const uint8_t*>(d_ptr), bytes, d_res);
}

void gpu_crc_slot(const uint8_t* d_slot_base, const int32_t* d_slot_gid, int slot, const uint32_t* d_cbytes, int n_gids,
                  int blocks, GpuCrcResult* d_res, cudaStream_t s, const int32_t* d_act) {
    cudaMemsetAsync(d_res, 0, sizeof(GpuCrcResult), s);
    crc_slot_kernel<<<blocks, 256, 0, s>>>(d_slot_base, d_slot_gid, slot, d_cbytes, n_gids, d_res, d_act);
}

}  // namespace bfuzed
