#include "server/download_sum.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

#ifdef _MSC_VER
#include <intrin.h>
#define BFUZED_SHA_CODE
#else
#include <cpuid.h>
#include <immintrin.h>
#define BFUZED_SHA_CODE __attribute__((target("sha,sse4.1,ssse3")))
#endif

namespace bfuzed {
namespace {
alignas(16) constexpr uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

uint32_t big32(const uint8_t* p) { return static_cast<uint32_t>(p[0]) << 24 | static_cast<uint32_t>(p[1]) << 16 | static_cast<uint32_t>(p[2]) << 8 | p[3]; }

}  // namespace

void sha256_blocks::plain(uint32_t h[8], const uint8_t* p, size_t n) {
    for (; n; --n, p += 64) {
        uint32_t w[16];
        for (int i = 0; i < 16; ++i) w[i] = big32(p + 4 * i);
        uint32_t s[8];
        std::copy(h, h + 8, s);
        for (int i = 0; i < 64; ++i) {
            if (i >= 16) {
                const uint32_t a = w[(i + 1) & 15], b = w[(i + 14) & 15];
                w[i & 15] += (std::rotr(a, 7) ^ std::rotr(a, 18) ^ (a >> 3)) + w[(i + 9) & 15] + (std::rotr(b, 17) ^ std::rotr(b, 19) ^ (b >> 10));
            }
            // the eight values turn their places instead of being moved
            uint32_t &a = s[(64 - i) & 7], &b = s[(65 - i) & 7], &c = s[(66 - i) & 7], &d = s[(67 - i) & 7], &e = s[(68 - i) & 7], &f = s[(69 - i) & 7], &g = s[(70 - i) & 7], &x = s[(71 - i) & 7];
            const uint32_t t = x + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) + (g ^ (e & (f ^ g))) + K[i] + w[i & 15];
            d += t;
            x = t + (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) + ((a & b) | (c & (a | b)));
        }
        for (int i = 0; i < 8; ++i) h[i] += s[i];
    }
}

BFUZED_SHA_CODE static void with_instructions(uint32_t h[8], const uint8_t* p, size_t n) {
    const __m128i turn = _mm_set_epi64x(0x0c0d0e0f08090a0bll, 0x0405060700010203ll);
    // the processor wants the eight values as ABEF and CDGH
    const __m128i dcba = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h)), 0xB1), hgfe = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + 4)), 0x1B);
    __m128i abef = _mm_alignr_epi8(dcba, hgfe, 8), cdgh = _mm_blend_epi16(hgfe, dcba, 0xF0);
    for (; n; --n, p += 64) {
        const __m128i abef0 = abef, cdgh0 = cdgh;
        __m128i w[4];
        for (int i = 0; i < 16; ++i) {
            __m128i m;
            if (i < 4) {
                m = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), turn);
            } else {
                const __m128i a = w[i & 3], b = w[(i + 1) & 3], c = w[(i + 2) & 3], d = w[(i + 3) & 3];
                m = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(a, b), _mm_alignr_epi8(d, c, 4)), d);
            }
            w[i & 3] = m;
            const __m128i k = _mm_add_epi32(m, _mm_load_si128(reinterpret_cast<const __m128i*>(K + 4 * i)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, k);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(k, 0x0E));
        }
        abef = _mm_add_epi32(abef, abef0);
        cdgh = _mm_add_epi32(cdgh, cdgh0);
    }
    const __m128i feba = _mm_shuffle_epi32(abef, 0x1B), dchg = _mm_shuffle_epi32(cdgh, 0xB1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(h), _mm_blend_epi16(feba, dchg, 0xF0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(h + 4), _mm_alignr_epi8(dchg, feba, 8));
}

void sha256_blocks::fast(uint32_t h[8], const uint8_t* p, size_t n) { with_instructions(h, p, n); }

bool sha256_blocks::has_instructions() {
#ifdef _MSC_VER
    int a[4] = {}, b[4] = {};
    __cpuid(a, 0);
    if (a[0] < 7) return false;
    __cpuid(a, 1);
    __cpuidex(b, 7, 0);
    const unsigned c1 = static_cast<unsigned>(a[2]), b7 = static_cast<unsigned>(b[1]);
#else
    unsigned eax = 0, ebx = 0, c1 = 0, edx = 0, b7 = 0, ecx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &c1, &edx) || !__get_cpuid_count(7, 0, &eax, &b7, &ecx, &edx)) return false;
#endif
    return (c1 >> 9 & 1) && (c1 >> 19 & 1) && (b7 >> 29 & 1);
}

namespace {
void blocks(uint32_t h[8], const uint8_t* p, size_t n) {
    static const bool fast = sha256_blocks::has_instructions();
    (fast ? sha256_blocks::fast : sha256_blocks::plain)(h, p, n);
}

// The end of SHA-1 and SHA-256: a one, zeros, the length in bits; one block or two.
size_t last_blocks(const uint8_t* rest, uint64_t bytes, uint8_t out[128]) {
    const size_t n = static_cast<size_t>(bytes % 64), all = n < 56 ? 64 : 128;
    std::memset(out, 0, 128);
    std::memcpy(out, rest, n);
    out[n] = 0x80;
    for (int i = 0; i < 8; ++i) out[all - 1 - i] = static_cast<uint8_t>(bytes * 8 >> (8 * i));
    return all / 64;
}

std::string big_hex(const uint32_t* h, int n) {
    uint8_t b[32];
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 4; ++k) b[4 * i + k] = static_cast<uint8_t>(h[i] >> (24 - 8 * k));
    return to_hex(b, static_cast<size_t>(4 * n));
}

}  // namespace

std::string to_hex(const uint8_t* p, size_t n) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    s.reserve(2 * n);
    for (size_t i = 0; i < n; ++i) s += digits[p[i] >> 4], s += digits[p[i] & 15];
    return s;
}

bool from_hex(std::string_view hex, uint8_t* p, size_t n) {
    if (hex.size() != 2 * n) return false;
    const auto value = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
    for (size_t i = 0; i < n; ++i) {
        const int a = value(hex[2 * i]), b = value(hex[2 * i + 1]);
        if (a < 0 || b < 0) return false;
        p[i] = static_cast<uint8_t>(a << 4 | b);
    }
    return true;
}

Sha256::Sha256() : h_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19} {}

void Sha256::add(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const size_t have = static_cast<size_t>(bytes_ % 64);
    bytes_ += n;
    if (have) {
        const size_t k = std::min(n, 64 - have);
        std::memcpy(rest_ + have, p, k);
        p += k, n -= k;
        if (have + k < 64) return;
        blocks(h_, rest_, 1);
    }
    blocks(h_, p, n / 64);
    std::memcpy(rest_, p + n / 64 * 64, n % 64);
}

std::string Sha256::hex() const {
    uint32_t h[8];
    std::copy(h_, h_ + 8, h);
    uint8_t end[128];
    const size_t n = last_blocks(rest_, bytes_, end);
    blocks(h, end, n);
    return big_hex(h, 8);
}

std::string Sha256::state() const { return big_hex(h_, 8); }

bool Sha256::go_on(std::string_view state, uint64_t bytes) {
    uint8_t b[32];
    if (bytes % 64 || !from_hex(state, b, 32)) return false;
    for (int i = 0; i < 8; ++i) h_[i] = big32(b + 4 * i);
    bytes_ = bytes;
    return true;
}

GitId::GitId(uint64_t bytes) : h_{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0} {
    const std::string head = "blob " + std::to_string(bytes);
    add(head.c_str(), head.size() + 1);
}

void GitId::block(const uint8_t* p) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) w[i] = big32(p + 4 * i);
    for (int i = 16; i < 80; ++i) w[i] = std::rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4];
    for (int i = 0; i < 80; ++i) {
        const uint32_t f = i < 20 ? (b & c) | (~b & d) : i < 40 ? b ^ c ^ d : i < 60 ? (b & c) | (b & d) | (c & d) : b ^ c ^ d;
        const uint32_t k = i < 20 ? 0x5a827999 : i < 40 ? 0x6ed9eba1 : i < 60 ? 0x8f1bbcdc : 0xca62c1d6;
        const uint32_t t = std::rotl(a, 5) + f + e + k + w[i];
        e = d, d = c, c = std::rotl(b, 30), b = a, a = t;
    }
    h_[0] += a, h_[1] += b, h_[2] += c, h_[3] += d, h_[4] += e;
}

void GitId::add(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (n) {
        const size_t have = static_cast<size_t>(bytes_ % 64), k = std::min(n, 64 - have);
        std::memcpy(rest_ + have, p, k);
        p += k, n -= k, bytes_ += k;
        if (have + k == 64) block(rest_);
    }
}

std::string GitId::hex() const {
    GitId end = *this;
    uint8_t last[128];
    const size_t n = last_blocks(rest_, bytes_, last);
    for (size_t i = 0; i < n; ++i) end.block(last + 64 * i);
    return big_hex(end.h_, 5);
}

}  // namespace bfuzed
