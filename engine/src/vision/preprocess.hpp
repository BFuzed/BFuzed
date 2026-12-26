#pragma once
// Picture preparation for the vision encoder: decoding, the size rule, the bicubic resample, normalisation and patch cutting.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::vision {
/// An 8-bit RGB picture, interleaved, w * h * 3 bytes.
struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
};

/// How a canvas is built: pixels per patch side, patches per merged-token side, the allowed range of merged tokens.
struct Geometry {
    int patch = 16;
    int merge = 2;
    int min_tokens = 64;
    int max_tokens = 16384;
};

struct Size {
    int w = 0, h = 0;
    bool operator==(const Size& o) const { return w == o.w && h == o.h; }
};

/// JPEG, PNG, BMP or GIF (first frame) bytes to 8-bit RGB. A picture whose header claims more than `max_pixels` pixels is refused
/// before any pixel memory is allocated. False with `err` on failure.
bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err, int64_t max_pixels);

/// Separable bicubic (a = -0.5) resample of an RGB picture to w x h; 22-bit fixed-point weights, 8-bit intermediate.
Image resize_bicubic_to(const Image& src, int w, int h);

/// The processor's smart-resize: a canvas size, multiples of patch * merge, with the merged-token count in the geometry's range.
/// {0, 0} for unusable input.
Size fit_size(int w, int h, const Geometry& g);

/// The picture stretched onto a canvas of the given size.
Image to_canvas(const Image& src, Size target);

/// Planar float32 [3][h][w], (v - 127.5) / 127.5.
void normalize_planar(const Image& canvas, std::vector<float>& out);

/// Cuts a planar canvas into patch rows [gx * gy][3 * patch * patch] in merge order (2x2 groups of patches, groups in raster order).
void patchify(const std::vector<float>& planar, Size canvas, const Geometry& g, std::vector<float>& out);

}  // namespace bfuzed::vision
