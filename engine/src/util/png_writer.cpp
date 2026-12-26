#include "util/png_writer.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "util/checksums.hpp"

namespace bz::png {
namespace {
// ---------------------------------------------------------------------------------------------------------------------
// Row filters (PNG specification section 9)
// ---------------------------------------------------------------------------------------------------------------------
uint8_t paeth(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

// Filters one row with filter `type` (0 none, 1 sub, 2 up, 3 average, 4 Paeth) into `dst`; `prev` is null for the first row.
void filterRow(int type, const uint8_t* cur, const uint8_t* prev, size_t n, size_t bpp, uint8_t* dst) {
    for (size_t x = 0; x < n; ++x) {
        const int a = x >= bpp ? cur[x - bpp] : 0;
        const int b = prev != nullptr ? prev[x] : 0;
        const int c = (prev != nullptr && x >= bpp) ? prev[x - bpp] : 0;
        int predicted = 0;
        switch (type) {
            case 1: predicted = a; break;
            case 2: predicted = b; break;
            case 3: predicted = (a + b) >> 1; break;
            case 4: predicted = paeth(a, b, c); break;
            default: predicted = 0; break;
        }
        dst[x] = static_cast<uint8_t>(cur[x] - predicted);
    }
}

// The usual heuristic: the filter whose output, read as signed bytes, has the smallest sum of magnitudes compresses best.
uint64_t magnitude(const uint8_t* p, size_t n) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += static_cast<uint64_t>(p[i] < 128 ? p[i] : 256 - p[i]);
    return sum;
}

// ---------------------------------------------------------------------------------------------------------------------
// DEFLATE with the fixed Huffman code (RFC 1951 section 3.2.6)
// ---------------------------------------------------------------------------------------------------------------------
const uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                               31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};

uint32_t reverseBits(uint32_t v, unsigned n) {
    uint32_t r = 0;
    for (unsigned i = 0; i < n; ++i) r |= ((v >> i) & 1u) << (n - 1 - i);
    return r;
}

struct FixedCodes {
    uint16_t code[288];       // bit-reversed, ready to be written least significant bit first
    uint8_t bits[288];
    uint8_t lengthSymbol[259];  // match length 3..258 -> symbol offset 0..28
    FixedCodes() {
        for (int s = 0; s < 288; ++s) {
            uint32_t c;
            unsigned n;
            if (s < 144) {
                c = 0x30u + s;
                n = 8;
            } else if (s < 256) {
                c = 0x190u + (s - 144);
                n = 9;
            } else if (s < 280) {
                c = static_cast<uint32_t>(s - 256);
                n = 7;
            } else {
                c = 0xC0u + (s - 280);
                n = 8;
            }
            code[s] = static_cast<uint16_t>(reverseBits(c, n));
            bits[s] = static_cast<uint8_t>(n);
        }
        for (int li = 0; li < 29; ++li) {
            const int top = kLenBase[li] + (1 << kLenExtra[li]) - 1;  // symbol 28 (length 258) is written last and takes 258 from symbol 27
            for (int len = kLenBase[li]; len <= top; ++len) lengthSymbol[len] = static_cast<uint8_t>(li);
        }
    }
};

const FixedCodes& fixedCodes() {
    static const FixedCodes codes;
    return codes;
}

class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t>& out) : out_(out) {}
    void put(uint32_t value, unsigned n) {  // n <= 25 bits, least significant first
        acc_ |= static_cast<uint64_t>(value) << count_;
        count_ += n;
        while (count_ >= 8) {
            out_.push_back(static_cast<uint8_t>(acc_));
            acc_ >>= 8;
            count_ -= 8;
        }
    }
    void flush() {
        if (count_ > 0) out_.push_back(static_cast<uint8_t>(acc_));
        acc_ = 0;
        count_ = 0;
    }

private:
    std::vector<uint8_t>& out_;
    uint64_t acc_ = 0;
    unsigned count_ = 0;
};

constexpr int kWindow = 32768;
constexpr int kMinMatch = 3;
constexpr int kMaxMatch = 258;
constexpr int kMaxChain = 24;  // hash chain candidates tried per position
constexpr int kNiceMatch = 128;  // a match this long is taken at once
constexpr unsigned kHashBits = 15;

uint32_t hash3(const uint8_t* p) {
    const uint32_t v = static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16;
    return (v * 2654435761u) >> (32 - kHashBits);
}

// One final block of the fixed code covering all of data[0, n): greedy LZ77 over a 32 KiB window, matches found by hash chains.
void deflateFixed(const uint8_t* data, size_t n, std::vector<uint8_t>& out) {
    const FixedCodes& fc = fixedCodes();
    BitWriter bw(out);
    bw.put(1, 1);  // final block
    bw.put(1, 2);  // fixed Huffman codes
    std::vector<int32_t> head(size_t{1} << kHashBits, -1);
    std::vector<int32_t> prev(kWindow, -1);
    const auto insert = [&](size_t pos) {
        if (pos + kMinMatch > n) return;
        const uint32_t h = hash3(data + pos);
        prev[pos & (kWindow - 1)] = head[h];
        head[h] = static_cast<int32_t>(pos);
    };
    size_t i = 0;
    while (i < n) {
        size_t bestLen = 0, bestDist = 0;
        if (i + kMinMatch <= n) {
            const size_t maxLen = std::min<size_t>(kMaxMatch, n - i);
            int32_t cand = head[hash3(data + i)];
            for (int chain = 0; chain < kMaxChain && cand >= 0; ++chain) {
                const size_t dist = i - static_cast<size_t>(cand);
                if (dist > static_cast<size_t>(kWindow)) break;
                const uint8_t* a = data + cand;
                const uint8_t* b = data + i;
                if (a[bestLen < maxLen ? bestLen : maxLen - 1] == b[bestLen < maxLen ? bestLen : maxLen - 1]) {
                    size_t len = 0;
                    while (len < maxLen && a[len] == b[len]) ++len;
                    if (len > bestLen) {
                        bestLen = len;
                        bestDist = dist;
                        if (len >= static_cast<size_t>(kNiceMatch) || len == maxLen) break;
                    }
                }
                const int32_t next = prev[static_cast<size_t>(cand) & (kWindow - 1)];
                if (next >= cand) break;  // a slot of the ring that was reused: the chain is over
                cand = next;
            }
        }
        if (bestLen >= static_cast<size_t>(kMinMatch) && !(bestLen == 3 && bestDist > 4096)) {
            const int li = fc.lengthSymbol[bestLen];
            const int sym = 257 + li;
            bw.put(fc.code[sym], fc.bits[sym]);
            if (kLenExtra[li] > 0) bw.put(static_cast<uint32_t>(bestLen - kLenBase[li]), kLenExtra[li]);
            const uint32_t x = static_cast<uint32_t>(bestDist - 1);
            uint32_t dsym, extraBits = 0, extraVal = 0;
            if (x < 4) {
                dsym = x;
            } else {
                unsigned nb = 0;
                while ((x >> (nb + 1)) != 0) ++nb;  // floor(log2(x))
                dsym = 2 * nb + ((x >> (nb - 1)) & 1u);
                extraBits = nb - 1;
                extraVal = x & ((1u << extraBits) - 1);
            }
            bw.put(reverseBits(dsym, 5), 5);
            if (extraBits > 0) bw.put(extraVal, extraBits);
            for (size_t k = 0; k < bestLen; ++k) insert(i + k);
            i += bestLen;
        } else {
            bw.put(fc.code[data[i]], fc.bits[data[i]]);
            insert(i);
            ++i;
        }
    }
    bw.put(fc.code[256], fc.bits[256]);
    bw.flush();
}

void deflateStored(const uint8_t* data, size_t n, std::vector<uint8_t>& out) {
    size_t pos = 0;
    do {
        const size_t take = std::min<size_t>(65535, n - pos);
        const bool last = pos + take == n;
        out.push_back(last ? 1 : 0);
        out.push_back(static_cast<uint8_t>(take & 0xFF));
        out.push_back(static_cast<uint8_t>(take >> 8));
        out.push_back(static_cast<uint8_t>(~take & 0xFF));
        out.push_back(static_cast<uint8_t>((~take >> 8) & 0xFF));
        out.insert(out.end(), data + pos, data + pos + take);
        pos += take;
    } while (pos < n);
}

// ---------------------------------------------------------------------------------------------------------------------
// Chunks
// ---------------------------------------------------------------------------------------------------------------------
void putBe32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x >> 24));
    v.push_back(static_cast<uint8_t>(x >> 16));
    v.push_back(static_cast<uint8_t>(x >> 8));
    v.push_back(static_cast<uint8_t>(x));
}

void putChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t n) {
    putBe32(out, static_cast<uint32_t>(n));
    const size_t typeAt = out.size();
    out.insert(out.end(), type, type + 4);
    if (n > 0) out.insert(out.end(), data, data + n);
    putBe32(out, checksum::crc32(out.data() + typeAt, 4 + n));
}

}  // namespace

bool encode(const uint8_t* pixels, int w, int h, int channels, std::vector<uint8_t>& out) {
    out.clear();
    if (pixels == nullptr || w <= 0 || h <= 0 || (channels != 3 && channels != 4)) return false;
    const size_t rowBytes = static_cast<size_t>(w) * static_cast<size_t>(channels);
    const uint64_t filteredSize = (static_cast<uint64_t>(rowBytes) + 1) * static_cast<uint64_t>(h);
    if (filteredSize >= (1ull << 31) - 1024) return false;

    // Filtered rows, each with its filter type in front.
    std::vector<uint8_t> raw(static_cast<size_t>(filteredSize));
    std::vector<uint8_t> scratch(5 * rowBytes);
    for (int y = 0; y < h; ++y) {
        const uint8_t* cur = pixels + static_cast<size_t>(y) * rowBytes;
        const uint8_t* prev = y > 0 ? cur - rowBytes : nullptr;
        int best = 0;
        uint64_t bestScore = ~0ull;
        for (int t = 0; t < 5; ++t) {
            uint8_t* dst = scratch.data() + static_cast<size_t>(t) * rowBytes;
            filterRow(t, cur, prev, rowBytes, static_cast<size_t>(channels), dst);
            const uint64_t score = magnitude(dst, rowBytes);
            if (score < bestScore) {
                bestScore = score;
                best = t;
            }
        }
        uint8_t* line = raw.data() + static_cast<size_t>(y) * (rowBytes + 1);
        line[0] = static_cast<uint8_t>(best);
        std::memcpy(line + 1, scratch.data() + static_cast<size_t>(best) * rowBytes, rowBytes);
    }

    // zlib stream (RFC 1950): header 0x78 0x01, deflate data, Adler-32 of the filtered rows.
    std::vector<uint8_t> z;
    z.reserve(raw.size() / 2 + 64);
    z.push_back(0x78);
    z.push_back(0x01);
    deflateFixed(raw.data(), raw.size(), z);
    const size_t storedSize = raw.size() + 5 * ((raw.size() + 65534) / 65535) + 2;
    if (z.size() >= storedSize) {
        z.resize(2);
        deflateStored(raw.data(), raw.size(), z);
    }
    putBe32(z, checksum::adler32(raw.data(), raw.size()));
    if (z.size() >= (1ull << 31) - 1) return false;

    static const uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    out.reserve(z.size() + 64);
    out.insert(out.end(), kSignature, kSignature + 8);
    std::vector<uint8_t> ihdr;
    putBe32(ihdr, static_cast<uint32_t>(w));
    putBe32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8);                                 // bit depth
    ihdr.push_back(channels == 4 ? 6 : 2);             // colour type: RGBA / RGB
    ihdr.push_back(0);                                 // compression method
    ihdr.push_back(0);                                 // filter method
    ihdr.push_back(0);                                 // no interlace
    putChunk(out, "IHDR", ihdr.data(), ihdr.size());
    putChunk(out, "IDAT", z.data(), z.size());
    putChunk(out, "IEND", nullptr, 0);
    return true;
}

}  // namespace bz::png
