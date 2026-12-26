#include "util/checksums.hpp"

#include <array>

namespace bz::checksum {
namespace {
// Eight tables for "slicing by 8": table[0] is the plain byte table, table[k][b] is the CRC of byte b followed by k zero bytes.
struct CrcTables {
    uint32_t t[8][256];
    CrcTables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            for (int k = 1; k < 8; ++k) t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFFu];
        }
    }
};

const CrcTables& tables() {
    static const CrcTables instance;
    return instance;
}

}  // namespace

uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc) {
    const CrcTables& tb = tables();
    uint32_t c = ~crc;
    while (n >= 8) {
        const uint32_t lo = c ^ (static_cast<uint32_t>(data[0]) | static_cast<uint32_t>(data[1]) << 8 |
                                 static_cast<uint32_t>(data[2]) << 16 | static_cast<uint32_t>(data[3]) << 24);
        c = tb.t[7][lo & 0xFFu] ^ tb.t[6][(lo >> 8) & 0xFFu] ^ tb.t[5][(lo >> 16) & 0xFFu] ^ tb.t[4][lo >> 24] ^
            tb.t[3][data[4]] ^ tb.t[2][data[5]] ^ tb.t[1][data[6]] ^ tb.t[0][data[7]];
        data += 8;
        n -= 8;
    }
    while (n-- > 0) c = tb.t[0][(c ^ *data++) & 0xFFu] ^ (c >> 8);
    return ~c;
}

uint32_t adler32(const uint8_t* data, size_t n, uint32_t adler) {
    constexpr uint32_t kMod = 65521;
    constexpr size_t kBlock = 5552;  // the most bytes that can be summed before 32-bit overflow of b
    uint32_t a = adler & 0xFFFFu;
    uint32_t b = adler >> 16;
    while (n > 0) {
        const size_t take = n < kBlock ? n : kBlock;
        for (size_t i = 0; i < take; ++i) {
            a += data[i];
            b += a;
        }
        a %= kMod;
        b %= kMod;
        data += take;
        n -= take;
    }
    return (b << 16) | a;
}

}  // namespace bz::checksum
