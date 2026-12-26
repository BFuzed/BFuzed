// PNG writer (PNG specification, zlib RFC 1950, DEFLATE RFC 1951): 8-bit RGB or RGBA pictures, no interlacing.
// The picture data is filtered per row (the filter with the smallest sum of absolute values is chosen), then packed into a zlib
// stream of fixed-Huffman deflate blocks with LZ77 matching (or into stored blocks when that is smaller). Written from the public
// standards; no other PNG / zlib code is used.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bz::png {
// Encodes a w x h picture of `channels` (3 = RGB, 4 = RGBA) bytes per pixel, rows top to bottom without padding, into a complete
// PNG file in `out` (its previous content is replaced). Returns false (and leaves `out` empty) for a null pointer, a size
// of zero or beyond what the encoder handles (the filtered picture must stay below 2 GiB), or channels other than 3 or 4.
bool encode(const uint8_t* pixels, int w, int h, int channels, std::vector<uint8_t>& out);

}  // namespace bz::png
