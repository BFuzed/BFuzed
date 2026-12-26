// GPU form-0 (Huffman) -> form-4 (dense-envelope) load-time transcoder + dense4 runtime singletons.
#include "weights/bq_transcode.hpp"
#include "weights/bq_dense4.cuh"
#include "weights/bq_legacy.cuh"
#include "weights/codec_tiles.cuh"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace bfuzed {
namespace {
// ---- Host Meta registry (zero-sync O(1) lookup for graph-safe dense4 dispatch) ----
std::mutex& meta_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<const void*, bq_dense4::Meta>& meta_map() {
    static std::unordered_map<const void*, bq_dense4::Meta> r;
    return r;
}

struct PagePlan {
    uint16_t bytes;
    int16_t base;
    uint8_t k;
    uint8_t flags;   // bit 0: is_raw_bf16, bit 1: exact
    uint16_t n_exc;
};
static_assert(sizeof(PagePlan) == 8, "PagePlan size");

// Decode a form-0 page into 32 signed int32 q values per lane (exact mirror of bql::bq_legacy_page).
__device__ __forceinline__ void decode_f0_q(const uint8_t* __restrict__ blob, uint32_t page, uint32_t lane, int32_t (&q)[32]) {
    const uint32_t* const h = reinterpret_cast<const uint32_t*>(blob);
    const uint32_t* const pageoff = reinterpret_cast<const uint32_t*>(blob + __ldg(h + bql::kOffPageoff));
    const uint32_t po = __ldg(pageoff + page);
    const uint32_t page_bytes = __ldg(pageoff + page + 1u) - po;
    const uint8_t* const pg = blob + __ldg(h + bql::kOffPages) + po;
    const uint32_t mode = static_cast<uint32_t>(__ldg(pg)) & 0x7Fu;
    if (mode == 0u) {
        const int32_t* const raw = reinterpret_cast<const int32_t*>(pg + 4);
#pragma unroll
        for (int j = 0; j < 32; ++j) q[j] = __ldg(raw + 32u * lane + j);
        return;
    }
    const uint32_t k = static_cast<uint32_t>(__ldg(pg + 1));
    const uint32_t base = static_cast<uint32_t>(__ldg(pg + 2)) | (static_cast<uint32_t>(__ldg(pg + 3)) << 8);
    const uint32_t p = lane >> 1;
    uint32_t o = 0u;
    for (uint32_t i = 0; i < p; ++i) o += base + static_cast<uint32_t>(__ldg(pg + 4 + i));
    const uint32_t len = base + static_cast<uint32_t>(__ldg(pg + 4 + p));
    const uint32_t* const raw = reinterpret_cast<const uint32_t*>(pg + 20 + 4u * k * lane);
    const uint32_t* const area = reinterpret_cast<const uint32_t*>(pg + 20 + 128u * k);
    const int nwords = static_cast<int>((page_bytes - 20u - 128u * k) >> 2);
    const int max_len = static_cast<int>(__ldg(h + bql::kMaxCodeLen));
    int pos = (lane & 1u) ? static_cast<int>(o + len) - 1 : static_cast<int>(o);
    int hv[32];
    if (lane & 1u) {
#pragma unroll 1
        for (int j = 0; j < 32; ++j) hv[j] = bql::bq_symbol<false>(blob, area, nwords, pos, max_len);
    } else {
#pragma unroll 1
        for (int j = 0; j < 32; ++j) hv[j] = bql::bq_symbol<true>(blob, area, nwords, pos, max_len);
    }
    const uint32_t kmask = (1u << k) - 1u;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const uint32_t b0 = static_cast<uint32_t>(j) * k;
        const uint32_t wi = b0 >> 5, sh = b0 & 31u;
        const uint64_t two = (static_cast<uint64_t>(wi + 1u < k ? __ldg(raw + wi + 1u) : 0u) << 32) |
                             static_cast<uint64_t>(wi < k ? __ldg(raw + wi) : 0u);
        const uint32_t low = k ? (static_cast<uint32_t>(two >> sh) & kmask) : 0u;
        q[j] = static_cast<int32_t>((static_cast<uint32_t>(hv[j]) << k) + low);
    }
}

__global__ void bq_make_fast_scale_kernel(const float* __restrict__ rowstep, const float* __restrict__ colscale,
                                          uint32_t cols, float* __restrict__ fast_scale) {
    const float rs = __ldg(rowstep);
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += gridDim.x * blockDim.x) {
        fast_scale[c] = codec_tile::bq::div_rn(rs, __ldg(colscale + c));
    }
}

// Pass 1: 1 warp per page. Decodes form-0 q[32], checks fast vs canon exactness, finds optimal dense-envelope (k, base)
// in k in {3..6} (narrow i8 exceptions, n_exc <= 128, max_lane_cnt <= 8) or raw BF16 fallback (2056 B).
__launch_bounds__(256, 2)
__global__ void bq_f0_plan_kernel(const uint8_t* __restrict__ src, const float* __restrict__ fast_scale,
                                  uint32_t cols, uint32_t n_pages, PagePlan* __restrict__ plans,
                                  uint32_t* __restrict__ page_sizes, uint32_t* __restrict__ counters) {
    __shared__ uint32_t s_hist[8][256];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = blockIdx.x * 8u + warp;
    if (page >= n_pages) return;

    int32_t q[32];
    decode_f0_q(src, page, lane, q);

    const uint32_t* const hdr = reinterpret_cast<const uint32_t*>(src);
    const float rs = __ldg(reinterpret_cast<const float*>(src + __ldg(hdr + bql::kOffRowstep)));
    const float* const cs = reinterpret_cast<const float*>(src + __ldg(hdr + bql::kOffColscale));

    uint32_t row_unused, col_base;
    codec_tile::bq::page_coords(cols, page, lane, row_unused, col_base);
    (void)row_unused;

    // 1. Exactness check (|q| <= 2^22 and w_fast == w_canon bit-for-bit across all 1024 elements)
    bool lane_exact = true;
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int32_t q0 = q[2 * p], q1 = q[2 * p + 1];
        const float cs0 = __ldg(cs + col_base + 2 * p);
        const float cs1 = __ldg(cs + col_base + 2 * p + 1);
        const float fs0 = __ldg(fast_scale + col_base + 2 * p);
        const float fs1 = __ldg(fast_scale + col_base + 2 * p + 1);
        const uint32_t wc = codec_tile::bq::dq_canon(q0, q1, rs, cs0, cs1);
        const uint32_t wf = codec_tile::bq::dq_fast(q0, q1, 1.0f, fs0, fs1, false);
        const bool in_rng = (q0 >= -4194304 && q0 <= 4194304 && q1 >= -4194304 && q1 <= 4194304);
        if (!in_rng || wc != wf) lane_exact = false;
    }
    const bool page_exact = __all_sync(0xFFFFFFFFu, lane_exact);

    // 2. Choose optimal (k, base) in dense envelope: k in {3, 4, 5, 6}, i8 exceptions, n_exc <= 128, lane_cnt <= 8
    uint32_t best_bytes = 2056u;
    int32_t best_base = 0;
    uint32_t best_k = 0u;
    uint32_t best_nexc = 0u;
    bool found_coded = false;

    uint32_t* const hist = s_hist[warp];
    for (uint32_t k = 3u; k <= 6u; ++k) {
        const uint32_t min_possible = 520u + 128u * k;
        if (found_coded && min_possible >= best_bytes) break;

        const uint32_t kmask = (1u << k) - 1u;
        int32_t hv[32];
        int32_t lmin = 0x7FFFFFFF, lmax = -0x7FFFFFFF - 1;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const uint32_t low = static_cast<uint32_t>(q[j]) & kmask;
            const int32_t h = (q[j] - static_cast<int32_t>(low)) >> k;
            hv[j] = h;
            if (h < lmin) lmin = h;
            if (h > lmax) lmax = h;
        }
        int32_t hmin = lmin, hmax = lmax;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            hmin = min(hmin, __shfl_xor_sync(0xFFFFFFFFu, hmin, o));
            hmax = max(hmax, __shfl_xor_sync(0xFFFFFFFFu, hmax, o));
        }
        const int64_t span64 = static_cast<int64_t>(hmax) - static_cast<int64_t>(hmin);
        if (span64 > 255) continue;
        const int32_t span = static_cast<int32_t>(span64);
        const int32_t b_lo = max(hmax - 127, -32768);
        const int32_t b_hi = min(hmin + 128, 32767);
        if (b_lo > b_hi) continue;

        auto eval_base = [&](int32_t cand_base, uint32_t& out_nexc) -> bool {
            if (cand_base < b_lo || cand_base > b_hi) return false;
            uint32_t cnt = 0u;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                cnt += (static_cast<uint32_t>(hv[j] - cand_base) > 14u);
            }
            if (__any_sync(0xFFFFFFFFu, cnt > 8u)) return false;
            uint32_t tot = cnt;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
            out_nexc = tot;
            return tot <= 128u;
        };

        // Fast case: all 1024 values fit in 15-wide window -> 0 exceptions
        if (span <= 14 && hmin >= b_lo && hmin <= b_hi) {
            if (!found_coded || min_possible < best_bytes) {
                found_coded = true;
                best_bytes = min_possible;
                best_base = hmin;
                best_k = k;
                best_nexc = 0u;
            }
            continue;
        }

        // Histogram over [0..255] in SMEM + warp-parallel inclusive prefix sum
#pragma unroll
        for (int i = 0; i < 8; ++i) hist[i * 32 + lane] = 0u;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 32; ++j) atomicAdd(hist + (hv[j] - hmin), 1u);
        __syncwarp();

        uint32_t run = 0u;
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            uint32_t x = hist[blk * 32 + lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, x, o);
                if (lane >= static_cast<uint32_t>(o)) x += t;
            }
            hist[blk * 32 + lane] = run + x;
            run += __shfl_sync(0xFFFFFFFFu, x, 31);
        }
        __syncwarp();

        const int32_t d_lo = max(0, b_lo - hmin);
        const int32_t d_hi = min(span, b_hi - hmin);
        uint32_t best_ne = 1025u;
        int32_t best_d = d_lo;
        for (int32_t d = d_lo + static_cast<int32_t>(lane); d <= d_hi; d += 32) {
            const uint32_t hi_v = hist[min(d + 14, 255)];
            const uint32_t lo_v = (d > 0) ? hist[d - 1] : 0u;
            const uint32_t ne = 1024u - (hi_v - lo_v);
            if (ne < best_ne || (ne == best_ne && d < best_d)) {
                best_ne = ne;
                best_d = d;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint32_t one = __shfl_xor_sync(0xFFFFFFFFu, best_ne, o);
            const int32_t od = __shfl_xor_sync(0xFFFFFFFFu, best_d, o);
            if (one < best_ne || (one == best_ne && od < best_d)) {
                best_ne = one;
                best_d = od;
            }
        }
        if (best_ne > 128u) continue;

        uint32_t cand_nexc = 0u;
        int32_t cand_base = hmin + best_d;
        bool ok = eval_base(cand_base, cand_nexc);
        if (!ok) {
            uint32_t best_f_ne = 1025u;
            int32_t best_f_base = cand_base;
            for (int delta = -7; delta <= 7; ++delta) {
                if (delta == 0) continue;
                uint32_t ne = 0u;
                if (eval_base(cand_base + delta, ne) && ne < best_f_ne) {
                    best_f_ne = ne;
                    best_f_base = cand_base + delta;
                    ok = true;
                }
            }
            if (ok) {
                cand_nexc = best_f_ne;
                cand_base = best_f_base;
            }
        }
        if (ok) {
            const uint32_t cand_bytes = 520u + ((cand_nexc + 3u) & ~3u) + 128u * k;
            if (!found_coded || cand_bytes < best_bytes) {
                found_coded = true;
                best_bytes = cand_bytes;
                best_base = cand_base;
                best_k = k;
                best_nexc = cand_nexc;
            }
        }
    }

    if (lane == 0u) {
        PagePlan pp;
        pp.bytes = static_cast<uint16_t>(best_bytes);
        pp.base = static_cast<int16_t>(best_base);
        pp.k = static_cast<uint8_t>(best_k);
        pp.flags = static_cast<uint8_t>((found_coded ? 0u : 1u) | (page_exact ? 2u : 0u));
        pp.n_exc = static_cast<uint16_t>(best_nexc);
        plans[page] = pp;
        page_sizes[page] = best_bytes;
        if (!found_coded) atomicAdd(counters + 2, 1u);
        else if (page_exact) atomicAdd(counters + 0, 1u);
        else atomicAdd(counters + 1, 1u);
    }
}

// Pass 2: 1 warp per page. Re-decodes form-0 q[32] and packs the exact form-4 dense-envelope page at dst_pages + pageoff[page].
__launch_bounds__(256, 2)
__global__ void bq_f0_pack_kernel(const uint8_t* __restrict__ src, uint32_t cols, uint32_t n_pages,
                                  const PagePlan* __restrict__ plans, const uint32_t* __restrict__ pageoff,
                                  uint8_t* __restrict__ dst_pages) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (page >= n_pages) return;

    int32_t q[32];
    decode_f0_q(src, page, lane, q);

    const PagePlan pp = plans[page];
    uint8_t* const pg = dst_pages + pageoff[page];
    uint32_t* const pg32 = reinterpret_cast<uint32_t*>(pg);

    if ((pp.flags & 1u) != 0u) {   // raw BF16 page (mode=0, byte1=2, 2056 B, word-interleaved)
        if (lane == 0u) {
            pg32[0] = (2u << 8);
            pg32[1] = 0u;
        }
        const uint32_t* const hdr = reinterpret_cast<const uint32_t*>(src);
        const float rs = __ldg(reinterpret_cast<const float*>(src + __ldg(hdr + bql::kOffRowstep)));
        const float* const cs = reinterpret_cast<const float*>(src + __ldg(hdr + bql::kOffColscale));
        uint32_t row_unused, col_base;
        codec_tile::bq::page_coords(cols, page, lane, row_unused, col_base);
        (void)row_unused;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const float cs0 = __ldg(cs + col_base + 2 * p);
            const float cs1 = __ldg(cs + col_base + 2 * p + 1);
            pg32[2u + 32u * p + lane] = codec_tile::bq::dq_canon(q[2 * p], q[2 * p + 1], rs, cs0, cs1);
        }
        return;
    }

    const uint32_t k = static_cast<uint32_t>(pp.k);
    const int32_t base = static_cast<int32_t>(pp.base);
    const bool exact = (pp.flags & 2u) != 0u;
    const uint32_t n_exc = static_cast<uint32_t>(pp.n_exc);
    const uint32_t al4_exc = (n_exc + 3u) & ~3u;
    const uint32_t kmask = (1u << k) - 1u;

    if (lane == 0u) {
        const uint32_t mode_byte = 1u | (exact ? 0x80u : 0u);
        pg32[0] = mode_byte | (k << 8) | ((static_cast<uint32_t>(base) & 0xFFFFu) << 16);
        pg32[1] = n_exc;
    }

    int8_t exc_vals[8];
    uint32_t cnt = 0u;
    uint32_t rw[6] = {0u, 0u, 0u, 0u, 0u, 0u};

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t idw = 0u;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = 8 * m + u;
            const uint32_t low = static_cast<uint32_t>(q[j]) & kmask;
            const int32_t h = (q[j] - static_cast<int32_t>(low)) >> k;
            const int32_t rel = h - base;
            uint32_t nib;
            if (static_cast<uint32_t>(rel) <= 14u) {
                nib = static_cast<uint32_t>(rel);
            } else {
                nib = 15u;
                exc_vals[cnt++] = static_cast<int8_t>(rel);
            }
            idw |= (nib << (4 * u));

            const uint32_t bit = static_cast<uint32_t>(j) * k;
            const uint32_t wi = bit >> 5;
            const uint32_t sh = bit & 31u;
            rw[wi] |= (low << sh);
            if (sh + k > 32u) rw[wi + 1] |= (low >> (32u - sh));
        }
        pg32[2u + 32u * m + lane] = idw;
    }

    // Exception list (zero-padded to 4 B; <= 128 B -> 32 words cover entire area)
    if (4u * lane < al4_exc) pg32[130u + lane] = 0u;
    __syncwarp();
    const uint32_t rank0 = codec_tile::bq::warp_excl_scan(cnt, lane);
    for (uint32_t i = 0; i < cnt; ++i) {
        pg[520u + rank0 + i] = static_cast<uint8_t>(exc_vals[i]);
    }

    // Raw low plane (k words per lane, word-interleaved)
    uint32_t* const raw_dst = reinterpret_cast<uint32_t*>(pg + 520u + al4_exc);
    for (uint32_t i = 0; i < k; ++i) {
        raw_dst[32u * i + lane] = rw[i];
    }
}

__global__ void __launch_bounds__(256, 2)
bq_f4_decompress_kernel(const void* __restrict__ blob, uint32_t cols, uint32_t n_pages, uint16_t* __restrict__ dst) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (page >= n_pages) return;
    bq_dense4::decompress_page_to_bf16(static_cast<const uint8_t*>(blob), cols, page, lane, dst);
}

__global__ void __launch_bounds__(256, 2)
bq_f4_gather_kernel(const void* __restrict__ blob, uint32_t cols, const int32_t* __restrict__ ids, int n,
                    uint16_t* __restrict__ dst) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ppr = cols >= 1024u ? (cols >> 10) : 1u;
    const uint32_t task = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (task >= static_cast<uint32_t>(n) * ppr) return;
    const uint32_t i = task / ppr;
    const uint32_t part = task - i * ppr;
    const uint32_t row = static_cast<uint32_t>(ids[i]);
    const uint64_t first = static_cast<uint64_t>(row) * cols;
    const uint32_t page = static_cast<uint32_t>(first >> 10) + part;
    const uint32_t lo = cols >= 1024u ? 0u : static_cast<uint32_t>(first & 1023u);
    const uint32_t len = cols >= 1024u ? 1024u : cols;

    const uint8_t* const base = static_cast<const uint8_t*>(blob);
    const uint32_t* const hdr = reinterpret_cast<const uint32_t*>(base);
    bq_dense4::Meta meta;
    meta.off_rs  = __ldg(hdr + 6);
    meta.off_fs  = __ldg(hdr + 7);
    meta.off_po  = __ldg(hdr + 8);
    meta.off_pg  = __ldg(hdr + 9);
    meta.off_fsx = __ldg(hdr + 13);
    const uint32_t po = __ldg(reinterpret_cast<const uint32_t*>(base + meta.off_po) + page);
    const float rs = __ldg(reinterpret_cast<const float*>(base + meta.off_rs));
    bq_dense4::Regs r;
    bq_dense4::load_page_po(base, meta, page, po, lane, r);
    uint32_t row_u, col_base;
    codec_tile::bq::page_coords(cols, page, lane, row_u, col_base);
    (void)row_u;

    const uint32_t e0 = lane * 32u;
    const bool mine = (e0 >= lo && e0 < lo + len);
    uint4* const o = reinterpret_cast<uint4*>(dst + static_cast<size_t>(i) * cols + static_cast<size_t>(part) * 1024u + (e0 - lo));
    auto st = [mine, o](int m, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
        if (mine) o[m] = make_uint4(w0, w1, w2, w3);
    };
    bq_dense4::decode_page_ldg(base, meta, r, lane, col_base, rs, st);
}

}  // namespace

namespace bq_dense4 {
Meta lookup_meta(const void* d_blob) {
    std::lock_guard<std::mutex> lk(meta_mutex());
    const auto it = meta_map().find(d_blob);
    return (it != meta_map().end()) ? it->second : Meta{};
}

bool is_dense4(const void* d_blob) {
    std::lock_guard<std::mutex> lk(meta_mutex());
    return meta_map().count(d_blob) != 0u;
}

int device_sm_count() {
    static PerDevice<int> n;
    return n.get([](int dev) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 170;
    });
}

}  // namespace bq_dense4

void bq_dense4_register_meta(const void* d_blob, const bq_dense4::Meta& meta) {
    std::lock_guard<std::mutex> lk(meta_mutex());
    meta_map()[d_blob] = meta;
}

void bq_dense4_unregister_meta(const void* d_blob) {
    std::lock_guard<std::mutex> lk(meta_mutex());
    meta_map().erase(d_blob);
}

void bq_transcode_free(void* d_f4_blob) {
    if (!d_f4_blob) return;
    bq_dense4_unregister_meta(d_f4_blob);
    cudaFree(d_f4_blob);
}

BqScratch::~BqScratch() {
    for (uint8_t* p : at_)
        if (p) cudaFree(p);
}

uint8_t* BqScratch::room(int which, size_t bytes) {
    uint8_t*& at = at_[which];
    if (bytes_[which] >= bytes) return at;
    if (at) cudaFree(at);
    constexpr size_t kGrain = 2u << 20;                       // the card gives no less
    bytes_[which] = (bytes + kGrain - 1) / kGrain * kGrain;
    if (cudaMalloc(&at, bytes_[which]) != cudaSuccess) at = nullptr, bytes_[which] = 0;
    return at;
}

bool bq_transcode_f0_to_f4_dev(const void* d_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                               cudaStream_t stream, std::string& err, BqTranscodeStats* stats) {
    BqScratch scratch(stream);
    return bq_transcode_f0_to_f4_dev(d_f0_blob, f0_bytes, out_d_f4, out_f4_bytes, scratch, err, stats);
}

bool bq_transcode_f0_to_f4_dev(const void* d_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                               BqScratch& scratch, std::string& err, BqTranscodeStats* stats) {
    const cudaStream_t stream = scratch.stream;
    if (!d_f0_blob || f0_bytes < 272u || !out_d_f4 || !out_f4_bytes) {
        err = "bq_transcode: invalid arguments";
        return false;
    }
    uint32_t h0[16] = {};
    cudaError_t ce = cudaMemcpyAsync(h0, d_f0_blob, sizeof(h0), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        err = std::string("bq_transcode: header read failed: ") + cudaGetErrorString(ce);
        return false;
    }
    if (h0[0] != 0x4D384642u || h0[1] != 1u || h0[12] != 0u || h0[5] != 1u) {
        err = "bq_transcode: unsupported source blob header (expected BF8M mode=1 form=0 n_rowstep=1)";
        return false;
    }
    const uint32_t rows = h0[2], cols = h0[3], n_pages = h0[4];
    const uint32_t off_rs0 = h0[6], off_cs0 = h0[7];
    if (static_cast<uint64_t>(rows) * cols != static_cast<uint64_t>(n_pages) * 1024ull || (cols & 31u) != 0u) {
        err = "bq_transcode: invalid matrix geometry";
        return false;
    }

    const auto part = [](size_t n) { return (n + 255u) / 256u * 256u; };
    const size_t fs_bytes = part(static_cast<size_t>(cols) * sizeof(float)), plans_bytes = part(static_cast<size_t>(n_pages) * sizeof(PagePlan)),
                 sizes_bytes = part(static_cast<size_t>(n_pages) * sizeof(uint32_t));
    uint8_t* const work = scratch.work(fs_bytes + plans_bytes + sizes_bytes + 4u * sizeof(uint32_t));
    if (!work) {
        err = "bq_transcode: the card has no memory to work in";
        return false;
    }
    float* const d_fs = reinterpret_cast<float*>(work);
    PagePlan* const d_plans = reinterpret_cast<PagePlan*>(work + fs_bytes);
    uint32_t* const d_sizes = reinterpret_cast<uint32_t*>(work + fs_bytes + plans_bytes);
    uint32_t* const d_cnt = reinterpret_cast<uint32_t*>(work + fs_bytes + plans_bytes + sizes_bytes);
    ce = cudaMemsetAsync(d_cnt, 0, 4u * sizeof(uint32_t), stream);
    if (ce != cudaSuccess) {
        err = std::string("bq_transcode: clearing the counters failed: ") + cudaGetErrorString(ce);
        return false;
    }

    const uint8_t* const src = static_cast<const uint8_t*>(d_f0_blob);
    bq_make_fast_scale_kernel<<<(cols + 255u) / 256u, 256, 0, stream>>>(
        reinterpret_cast<const float*>(src + off_rs0), reinterpret_cast<const float*>(src + off_cs0), cols, d_fs);
    bq_f0_plan_kernel<<<(n_pages + 7u) / 8u, 256, 0, stream>>>(src, d_fs, cols, n_pages, d_plans, d_sizes, d_cnt);
    ce = cudaPeekAtLastError();
    if (ce != cudaSuccess) {
        err = std::string("bq_transcode: plan kernel failed: ") + cudaGetErrorString(ce);
        return false;
    }

    std::vector<uint32_t> h_sizes(n_pages);
    uint32_t h_cnt[4] = {};
    ce = cudaMemcpyAsync(h_sizes.data(), d_sizes, static_cast<size_t>(n_pages) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        err = std::string("bq_transcode: plan copy failed: ") + cudaGetErrorString(ce);
        return false;
    }

    std::vector<uint32_t> h_po(static_cast<size_t>(n_pages) + 1u, 0u);
    uint64_t total_page_bytes = 0;
    for (uint32_t p = 0; p < n_pages; ++p) {
        h_po[p] = static_cast<uint32_t>(total_page_bytes);
        total_page_bytes += h_sizes[p];
    }
    if (total_page_bytes > 0xFFFFFF00ull) {
        err = "bq_transcode: transcoded pages exceed 4 GiB u32 offset limit";
        return false;
    }
    h_po[n_pages] = static_cast<uint32_t>(total_page_bytes);

    const bool has_inexact = (h_cnt[1] > 0u);
    const size_t off_rs = 272u;
    const size_t off_fs = align16(off_rs + 4u);
    size_t after_scales = align16(off_fs + static_cast<size_t>(cols) * 4u);
    size_t off_fsx = 0u;
    if (has_inexact) {
        off_fsx = after_scales;
        after_scales = align16(off_fsx + static_cast<size_t>(cols) * 4u);
    }
    const size_t off_po = after_scales;
    const size_t off_pg = align16(off_po + (static_cast<size_t>(n_pages) + 1u) * 4u);
    const size_t blob_bytes = align16(off_pg + static_cast<size_t>(total_page_bytes) + 4u);

    uint8_t* d_out = nullptr;
    ce = cudaMalloc(&d_out, blob_bytes + 128u);
    if (ce != cudaSuccess) {
        err = std::string("bq_transcode: output cudaMalloc failed: ") + cudaGetErrorString(ce);
        return false;
    }

    // Zero header + trailing safety slack (only tiny spans, not the whole body)
    uint8_t h_hdr[272] = {};
    uint32_t hw[16] = {
        0x4D384642u,                     // "BF8M"
        1u,                              // mode = 1
        rows, cols, n_pages, 1u,         // n_rowstep = 1
        static_cast<uint32_t>(off_rs),
        static_cast<uint32_t>(off_fs),
        static_cast<uint32_t>(off_po),
        static_cast<uint32_t>(off_pg),
        static_cast<uint32_t>(blob_bytes),
        0u,                              // max_code_len = 0
        4u,                              // form = 4 (dense envelope)
        static_cast<uint32_t>(off_fsx),
        0u,                              // off_table = 0
        0u,                              // reserved
    };
    std::memcpy(h_hdr, hw, sizeof(hw));

    ce = cudaMemsetAsync(d_out, 0, off_pg, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_out, h_hdr, sizeof(h_hdr), cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_out + off_rs, src + off_rs0, 4u, cudaMemcpyDeviceToDevice, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_out + off_fs, d_fs, static_cast<size_t>(cols) * 4u, cudaMemcpyDeviceToDevice, stream);
    if (ce == cudaSuccess && has_inexact) {
        ce = cudaMemcpyAsync(d_out + off_fsx, src + off_cs0, static_cast<size_t>(cols) * 4u, cudaMemcpyDeviceToDevice, stream);
    }
    if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(d_out + off_po, h_po.data(), h_po.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    }
    if (ce == cudaSuccess) {
        const size_t tail_off = off_pg + static_cast<size_t>(total_page_bytes);
        ce = cudaMemsetAsync(d_out + tail_off, 0, (blob_bytes + 128u) - tail_off, stream);
    }
    if (ce == cudaSuccess) {
        bq_f0_pack_kernel<<<(n_pages + 7u) / 8u, 256, 0, stream>>>(
            src, cols, n_pages, d_plans, reinterpret_cast<const uint32_t*>(d_out + off_po), d_out + off_pg);
        ce = cudaPeekAtLastError();
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        cudaFree(d_out);
        err = std::string("bq_transcode: pack failed: ") + cudaGetErrorString(ce);
        return false;
    }

    const bq_dense4::Meta meta{static_cast<uint32_t>(off_po), static_cast<uint32_t>(off_pg),
                               static_cast<uint32_t>(off_fs), static_cast<uint32_t>(off_fsx),
                               static_cast<uint32_t>(off_rs)};
    bq_dense4_register_meta(d_out, meta);
    *out_d_f4 = d_out;
    *out_f4_bytes = blob_bytes;
    if (stats) {
        stats->n_pages = n_pages;
        stats->n_exact = h_cnt[0];
        stats->n_inexact = h_cnt[1];
        stats->n_raw_bf16 = h_cnt[2];
        stats->in_bytes = f0_bytes;
        stats->out_bytes = blob_bytes;
    }
    return true;
}

bool bq_transcode_f0_to_f4_alloc(const void* host_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                                 cudaStream_t stream, std::string& err, BqTranscodeStats* stats) {
    BqScratch scratch(stream);
    return bq_transcode_f0_to_f4_alloc(host_f0_blob, f0_bytes, out_d_f4, out_f4_bytes, scratch, err, stats);
}

bool bq_transcode_f0_to_f4_alloc(const void* host_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                                 BqScratch& scratch, std::string& err, BqTranscodeStats* stats) {
    if (!host_f0_blob || f0_bytes < 272u) {
        err = "bq_transcode: null or truncated host blob";
        return false;
    }
    uint8_t* const d_tmp = scratch.blob(f0_bytes + 64u);
    if (!d_tmp) {
        err = "bq_transcode: the card has no memory for the blob";
        return false;
    }
    const cudaError_t ce = cudaMemcpyAsync(d_tmp, host_f0_blob, f0_bytes, cudaMemcpyHostToDevice, scratch.stream);
    if (ce != cudaSuccess) {
        err = std::string("bq_transcode: host upload failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return bq_transcode_f0_to_f4_dev(d_tmp, f0_bytes, out_d_f4, out_f4_bytes, scratch, err, stats);
}

void bq_f4_decompress_dense(const void* d_f4_blob, uint32_t rows, uint32_t cols, uint16_t* dst_bf16, cudaStream_t stream) {
    const uint32_t n_pages = static_cast<uint32_t>((static_cast<uint64_t>(rows) * cols) / 1024ull);
    if (n_pages == 0u) return;
    bq_f4_decompress_kernel<<<(n_pages + 7u) / 8u, 256, 0, stream>>>(d_f4_blob, cols, n_pages, dst_bf16);
}

void bq_f4_gather_dense(const void* d_f4_blob, uint32_t rows, uint32_t cols, const int32_t* d_ids, int n, uint16_t* dst_bf16,
                        cudaStream_t stream) {
    (void)rows;
    if (n <= 0) return;
    const uint32_t ppr = cols >= 1024u ? (cols >> 10) : 1u;
    const uint32_t tasks = static_cast<uint32_t>(n) * ppr;
    bq_f4_gather_kernel<<<(tasks + 7u) / 8u, 256, 0, stream>>>(d_f4_blob, cols, d_ids, n, dst_bf16);
}

}  // namespace bfuzed
