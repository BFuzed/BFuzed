#pragma once
// Lossless storage of a BF16 matrix for the dense models: file codec kCodecPlanes16x64. Host side (packer, verifier, loader); the decode on the card is
// dense/planes_tile.cuh.
//
// A dense model reads every weight for every token, so each stored bit costs time. Two choices follow:
//   * Units of 16 rows x 64 columns, the weights already in the order of the Tensor Core operand A (see lane_pos): a warp decodes a unit straight into registers.
//     The exponent takes 2 bits for the matrix's 3 most frequent values, 3 more for the next 7, and a raw byte for the rest (about 10.9 bits a weight in all).
//   * The mantissa is split. The high part (sign, exponent, 4 mantissa bits; about 7.9 bits) stays on the card; the low part (3 mantissa bits) may stay in RAM and
//     stream in. The high part alone is a complete, slightly rounded model that can draft for the exact one.
//
// Blob = PlanesHeader | index | fixed | codes | low. Little endian; "bit i" counts from the least significant bit.
//   index  u32[units + 1]    where a unit's codes start, in u32 words from off_codes
//   fixed  896 bytes a unit  u32 M[32 lanes][4] | u32 I[32][2] | u32 S[32]
//   codes  variable          the unit's 3-bit codes back to back (lane 0's first), then from the next byte its raw exponents, zeros up to a u32
//   low    384 bytes a unit  u32 L[32][2] | u32 L2[32]
// Unit u covers row block u / (cols / 64) and column block u % (cols / 64). Lane l holds 16 pairs p of neighbouring weights (w0, w1):
//   S      sign of w0 = bit 15 - p, of w1 = bit 31 - p
//   M[s]   s = p / 4, r = p % 4: mantissa bits 6..3 of w0 at bit 4 r, of w1 at bit 16 + 4 r
//   I[i]   i = p / 8, j = p % 8: exponent id of w0 at bit 16 (j / 4) + 2 (j % 4), of w1 8 bits above; id 0..2 = exp1[id], 3 = the next 3-bit code of the lane
//          (pairs in order, w0 first): code 0..6 = exp2[code], 7 = the next raw byte
//   L[i]   i = p / 5, j = p % 5 (p < 15): mantissa bits 2..0 of w0 at bit 3 j, of w1 at bit 16 + 3 j. Pair 15: bit b of w0 = bit 15 of L[b], of w1 = bit 31 of L[b]
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bfuzed::planes {
inline constexpr uint32_t kRows = 16u, kCols = 64u, kLanes = 32u, kPairs = 16u;   // of a unit; 16 pairs a lane
inline constexpr uint32_t kFixedBytes = 896u, kLowBytes = 384u;
inline constexpr uint32_t kOffIds = 512u, kOffSign = 768u;                        // inside a unit's fixed bytes
inline constexpr uint32_t kOffLow2 = 256u;                                        // L2 inside a unit's low bytes
inline constexpr uint32_t kReadPast = 256u;                                       // zero bytes after the codes: a kernel reads them ahead in 128-byte pieces

struct PlanesHeader {
    char magic[4];         // "PL16"
    uint32_t rows, cols;   // multiples of 16 and 64
    uint32_t units;        // rows / 16 * (cols / 64)
    uint8_t exp1[4];       // the 3 most frequent exponents; [3] = 0
    uint8_t exp2[8];       // the next 7; [7] = 0
    uint32_t off_index;    // byte offsets from the start of the blob
    uint32_t off_fixed;    // 128-aligned
    uint32_t off_codes;    // 128-aligned
    uint32_t off_low;      // 4096-aligned; everything before it is the high part
    uint32_t blob_bytes;
    uint32_t crc_high;     // CRC32C of bytes [sizeof(PlanesHeader), off_low)
    uint32_t crc_low;      // CRC32C of bytes [off_low, blob_bytes)
    uint8_t pad[72];
};
static_assert(sizeof(PlanesHeader) == 128, "PlanesHeader must be 128 bytes");

inline constexpr bool eligible(uint64_t rows, uint64_t cols) { return rows > 0 && cols > 0 && rows % kRows == 0 && cols % kCols == 0; }

// Row and column inside a unit of w0 of a lane's pair (w1 is the next column): registers a0..a3 of step p / 4 of mma.m16n8k16.
inline void lane_pos(uint32_t lane, uint32_t p, uint32_t& r, uint32_t& c) {
    r = (lane >> 2) + 8u * (p & 1u);
    c = 16u * (p >> 2) + 2u * (lane & 3u) + 8u * ((p >> 1) & 1u);
}

struct Order {   // the weights of a unit in stored order: lane, pair, w0 / w1
    std::array<uint8_t, 1024> row{}, col{};
    Order() {
        for (uint32_t l = 0, i = 0; l < kLanes; ++l)
            for (uint32_t p = 0; p < kPairs; ++p)
                for (uint32_t h = 0; h < 2; ++h, ++i) {
                    uint32_t r, c;
                    lane_pos(l, p, r, c);
                    row[i] = static_cast<uint8_t>(r);
                    col[i] = static_cast<uint8_t>(c + h);
                }
    }
};
inline const Order& order() {
    static const Order o;
    return o;
}

inline uint64_t align(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// Encodes a row-major matrix. `parallel(n, fn)` runs fn(0..n-1), in any order and on any threads. The two CRC fields stay 0 (the caller has the CRC).
template <class Parallel>
void encode(const uint16_t* w, uint32_t rows, uint32_t cols, std::vector<uint8_t>& blob, Parallel&& parallel) {
    const uint32_t nr = rows / kRows, nc = cols / kCols, units = nr * nc;
    const Order& o = order();
    // the matrix's exponents by frequency
    std::vector<std::array<uint64_t, 256>> part(nr);
    parallel(nr, [&](uint32_t b) {
        std::array<uint64_t, 256> h{};
        const uint16_t* p = w + static_cast<size_t>(b) * kRows * cols;
        for (size_t i = 0, n = static_cast<size_t>(kRows) * cols; i < n; ++i) ++h[(p[i] >> 7) & 0xFFu];
        part[b] = h;
    });
    std::array<uint64_t, 256> hist{};
    for (const auto& h : part) for (int e = 0; e < 256; ++e) hist[e] += h[e];
    std::array<int, 256> by{};
    for (int e = 0; e < 256; ++e) by[e] = e;
    std::sort(by.begin(), by.end(), [&](int a, int b) { return hist[a] != hist[b] ? hist[a] > hist[b] : a < b; });
    PlanesHeader hd{};
    std::memcpy(hd.magic, "PL16", 4);
    hd.rows = rows;
    hd.cols = cols;
    hd.units = units;
    uint8_t rank[256];                                       // 0..9 = place in the tables, 10 = raw
    std::fill(rank, rank + 256, static_cast<uint8_t>(10));
    for (int i = 0; i < 10; ++i) {
        rank[by[i]] = static_cast<uint8_t>(i);
        (i < 3 ? hd.exp1[i] : hd.exp2[i - 3]) = static_cast<uint8_t>(by[i]);
    }
    // where each unit's codes start
    std::vector<uint32_t> index(units + 1u, 0u);
    parallel(nr, [&](uint32_t b) {
        for (uint32_t c = 0; c < nc; ++c) {
            uint32_t codes = 0, raws = 0;
            for (uint32_t r = 0; r < kRows; ++r) {
                const uint16_t* p = w + (static_cast<size_t>(b) * kRows + r) * cols + static_cast<size_t>(c) * kCols;
                for (uint32_t k = 0; k < kCols; ++k) {
                    const uint8_t q = rank[(p[k] >> 7) & 0xFFu];
                    codes += q >= 3;
                    raws += q == 10;
                }
            }
            index[b * nc + c + 1u] = ((3u * codes + 7u) / 8u + raws + 3u) / 4u;
        }
    });
    uint64_t words = 0;
    for (uint32_t u = 0; u < units; ++u) index[u + 1u] = static_cast<uint32_t>(words += index[u + 1u]);
    const uint64_t off_fixed = align(sizeof(PlanesHeader) + 4ull * (units + 1ull), 128), off_codes = off_fixed + static_cast<uint64_t>(kFixedBytes) * units;
    const uint64_t off_low = align(off_codes + 4ull * words + kReadPast, 4096), bytes = off_low + static_cast<uint64_t>(kLowBytes) * units;
    hd.off_index = sizeof(PlanesHeader);
    hd.off_fixed = static_cast<uint32_t>(off_fixed);
    hd.off_codes = static_cast<uint32_t>(off_codes);
    hd.off_low = static_cast<uint32_t>(off_low);
    hd.blob_bytes = static_cast<uint32_t>(bytes);
    blob.assign(static_cast<size_t>(bytes), 0u);
    std::memcpy(blob.data(), &hd, sizeof(hd));
    std::memcpy(blob.data() + hd.off_index, index.data(), 4ull * index.size());
    parallel(nr, [&](uint32_t b) {
        for (uint32_t c = 0; c < nc; ++c) {
            const uint32_t u = b * nc + c;
            const uint16_t* base = w + static_cast<size_t>(b) * kRows * cols + static_cast<size_t>(c) * kCols;
            uint32_t M[kLanes][4]{}, I[kLanes][2]{}, S[kLanes]{}, L[kLanes][2]{}, L2[kLanes]{};
            uint8_t* codes = blob.data() + off_codes + 4ull * index[u];
            uint8_t raw[1024];
            uint32_t bit = 0, nraw = 0, i = 0;
            for (uint32_t l = 0; l < kLanes; ++l)
                for (uint32_t p = 0; p < kPairs; ++p)
                    for (uint32_t h = 0; h < 2; ++h, ++i) {
                        const uint32_t x = base[static_cast<size_t>(o.row[i]) * cols + o.col[i]];
                        const uint32_t q = rank[(x >> 7) & 0xFFu], j = p % 8u;
                        S[l] |= (x >> 15) << (15u + 16u * h - p);
                        M[l][p / 4u] |= ((x >> 3) & 15u) << (4u * (p % 4u) + 16u * h);
                        I[l][p / 8u] |= std::min(q, 3u) << (16u * (j / 4u) + 2u * (j % 4u) + 8u * h);
                        const uint32_t lo = x & 7u;
                        if (p < 15u) (p / 5u < 2u ? L[l][p / 5u] : L2[l]) |= lo << (3u * (p % 5u) + 16u * h);
                        else {
                            L[l][0] |= (lo & 1u) << (15u + 16u * h);
                            L[l][1] |= ((lo >> 1) & 1u) << (15u + 16u * h);
                            L2[l] |= (lo >> 2) << (15u + 16u * h);
                        }
                        if (q >= 3u) {
                            const uint32_t v = std::min(q - 3u, 7u) << (bit & 7u);
                            codes[bit >> 3] |= static_cast<uint8_t>(v);
                            if ((bit & 7u) > 5u) codes[(bit >> 3) + 1u] |= static_cast<uint8_t>(v >> 8);
                            bit += 3u;
                            if (q == 10u) raw[nraw++] = static_cast<uint8_t>((x >> 7) & 0xFFu);
                        }
                    }
            std::memcpy(codes + (bit + 7u) / 8u, raw, nraw);
            uint8_t* f = blob.data() + off_fixed + static_cast<size_t>(u) * kFixedBytes;
            std::memcpy(f, M, sizeof(M));
            std::memcpy(f + kOffIds, I, sizeof(I));
            std::memcpy(f + kOffSign, S, sizeof(S));
            uint8_t* lw = blob.data() + off_low + static_cast<size_t>(u) * kLowBytes;
            std::memcpy(lw, L, sizeof(L));
            std::memcpy(lw + kOffLow2, L2, sizeof(L2));
        }
    });
}

// The header of a blob, or null when it does not describe `len` bytes.
inline const PlanesHeader* header_of(const uint8_t* blob, size_t len) {
    if (len < sizeof(PlanesHeader)) return nullptr;
    const PlanesHeader* h = reinterpret_cast<const PlanesHeader*>(blob);
    if (std::memcmp(h->magic, "PL16", 4) != 0 || h->blob_bytes != len || !eligible(h->rows, h->cols)) return nullptr;
    const uint64_t units = static_cast<uint64_t>(h->rows / kRows) * (h->cols / kCols);
    const bool ok = h->units == units && h->off_index >= sizeof(PlanesHeader) && h->off_index + 4ull * (units + 1) <= h->off_fixed &&
                    h->off_fixed + kFixedBytes * units <= h->off_codes && h->off_codes <= h->off_low && h->off_low + kLowBytes * units <= len;
    return ok ? h : nullptr;
}

// Decodes a blob to row-major BF16 (rows * cols values). Bounds-checked: a damaged blob gives false, never a read outside it.
template <class Parallel>
bool decode(const uint8_t* blob, size_t len, uint32_t rows, uint32_t cols, uint16_t* out, Parallel&& parallel) {
    const PlanesHeader* h = header_of(blob, len);
    if (!h || h->rows != rows || h->cols != cols) return false;
    const uint32_t nr = rows / kRows, nc = cols / kCols;
    const Order& o = order();
    std::vector<uint8_t> good(nr, 0u);
    parallel(nr, [&](uint32_t b) {
        for (uint32_t c = 0; c < nc; ++c) {
            const uint32_t u = b * nc + c;
            uint32_t at[2];
            std::memcpy(at, blob + h->off_index + 4ull * u, 8);
            const uint64_t room = h->off_low - h->off_codes;
            if (at[0] > at[1] || 4ull * at[1] > room) return;
            const uint8_t* codes = blob + h->off_codes + 4ull * at[0];
            const uint32_t have = 4u * (at[1] - at[0]);
            uint32_t M[kLanes][4], I[kLanes][2], S[kLanes], L[kLanes][2], L2[kLanes];
            const uint8_t* f = blob + h->off_fixed + static_cast<size_t>(u) * kFixedBytes;
            std::memcpy(M, f, sizeof(M));
            std::memcpy(I, f + kOffIds, sizeof(I));
            std::memcpy(S, f + kOffSign, sizeof(S));
            const uint8_t* lw = blob + h->off_low + static_cast<size_t>(u) * kLowBytes;
            std::memcpy(L, lw, sizeof(L));
            std::memcpy(L2, lw + kOffLow2, sizeof(L2));
            uint32_t n = 0;
            for (uint32_t l = 0; l < kLanes; ++l)
                for (uint32_t i = 0; i < 2; ++i)
                    for (uint32_t x = I[l][i] & (I[l][i] >> 1) & 0x55555555u; x; x &= x - 1u) ++n;
            uint32_t bit = 0, raw = (3u * n + 7u) / 8u, i = 0;
            if (raw > have) return;
            uint16_t* base = out + static_cast<size_t>(b) * kRows * cols + static_cast<size_t>(c) * kCols;
            for (uint32_t l = 0; l < kLanes; ++l)
                for (uint32_t p = 0; p < kPairs; ++p)
                    for (uint32_t k = 0; k < 2; ++k, ++i) {
                        const uint32_t j = p % 8u, id = (I[l][p / 8u] >> (16u * (j / 4u) + 2u * (j % 4u) + 8u * k)) & 3u;
                        uint32_t e = h->exp1[id];
                        if (id == 3u) {
                            const uint32_t at8 = bit >> 3, two = codes[at8] | (at8 + 1u < have ? codes[at8 + 1u] << 8 : 0u), code = (two >> (bit & 7u)) & 7u;
                            bit += 3u;
                            if (code < 7u) e = h->exp2[code];
                            else if (raw < have) e = codes[raw++];
                            else return;
                        }
                        uint32_t lo;
                        if (p < 15u) lo = ((p / 5u < 2u ? L[l][p / 5u] : L2[l]) >> (3u * (p % 5u) + 16u * k)) & 7u;
                        else {
                            const uint32_t at15 = 15u + 16u * k;
                            lo = ((L[l][0] >> at15) & 1u) | (((L[l][1] >> at15) & 1u) << 1) | (((L2[l] >> at15) & 1u) << 2);
                        }
                        const uint32_t hi = (M[l][p / 4u] >> (4u * (p % 4u) + 16u * k)) & 15u, sg = (S[l] >> (15u + 16u * k - p)) & 1u;
                        base[static_cast<size_t>(o.row[i]) * cols + o.col[i]] = static_cast<uint16_t>(sg << 15 | e << 7 | hi << 3 | lo);
                    }
            if ((raw + 3u) / 4u * 4u != have) return;
        }
        good[b] = 1u;
    });
    return std::all_of(good.begin(), good.end(), [](uint8_t g) { return g != 0; });
}

// A stored matrix as the kernels see it. `low` may point anywhere the card can read (its own memory, or a slot the RAM copy streams into).
struct Planes {
    const uint8_t* fixed = nullptr;
    const uint32_t* index = nullptr;
    const uint32_t* codes = nullptr;
    const uint8_t* low = nullptr;
    uint32_t exp1 = 0, exp2_lo = 0, exp2_hi = 0;
    uint32_t middle = 0x00040004u;                                                // the low mantissa bits that stand for the missing ones; as an argument it keeps to one register of a kernel
};

// `high` = where bytes [0, off_low) of the blob lie, `low` = where the rest lies.
inline Planes view(const PlanesHeader& h, const uint8_t* high, const uint8_t* low) {
    Planes p;
    p.fixed = high + h.off_fixed;
    p.index = reinterpret_cast<const uint32_t*>(high + h.off_index);
    p.codes = reinterpret_cast<const uint32_t*>(high + h.off_codes);
    p.low = low;
    std::memcpy(&p.exp1, h.exp1, 4);
    std::memcpy(&p.exp2_lo, h.exp2, 4);
    std::memcpy(&p.exp2_hi, h.exp2 + 4, 4);
    return p;
}

struct Serial {   // the `parallel` of a caller that is itself one of many threads
    template <class F>
    void operator()(uint32_t n, F&& fn) const { for (uint32_t i = 0; i < n; ++i) fn(i); }
};

}  // namespace bfuzed::planes
