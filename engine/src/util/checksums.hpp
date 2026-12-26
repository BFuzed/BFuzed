// CRC-32 (zip, PNG: reflected polynomial 0xEDB88320) and Adler-32 (zlib, RFC 1950) over byte ranges.
#pragma once
#include <cstddef>
#include <cstdint>

namespace bz::checksum {
// CRC-32 of [data, data + n). `crc` is the value of the previous call to continue a running checksum (0 to start).
uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc = 0);

// Adler-32 of [data, data + n). `adler` is the previous value to continue (1 to start).
uint32_t adler32(const uint8_t* data, size_t n, uint32_t adler = 1);

}  // namespace bz::checksum
