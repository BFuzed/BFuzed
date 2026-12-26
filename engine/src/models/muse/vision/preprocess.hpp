#pragma once
// The steps between a file's bytes and what the tower reads (vision.hpp), one by one.
#include "models/muse/vision/vision.hpp"
#include "vision/preprocess.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::muse {
using vision::Image;                                          // 8-bit RGB, interleaved

// How a stored picture is turned upright: EXIF's orientation 1..8 (1: as stored) of a JPEG, PNG, WebP or TIFF file; 1 when there is none.
int exif_orientation(const uint8_t* data, size_t len);
Image turned(Image src, int orientation);

// RGBA over opaque white, as Pillow's alpha_composite computes it.
Image over_white(const uint8_t* rgba, int w, int h);

// A picture file as the release's loader reads it: decoded, laid over white where it is transparent, upright.
bool decode_upright(const uint8_t* data, size_t len, Image& out, std::string& err);
// The same for WebP, AVIF, HEIC and TIFF, which stb_image does not read, through the process's FFmpeg.
bool decode_by_ffmpeg(const uint8_t* data, size_t len, Image& out, std::string& err);

// The two LANCZOS resizes of the release's runtimes (antialiased, 8-bit, the width first): torchvision's (16-bit weights) for pictures, Pillow's (22-bit) for video frames.
enum class Lanczos { Torchvision, Pillow };
Image resize_lanczos(const Image& src, int w, int h, Lanczos kind, int threads);

// The whole-cell grid for w x h pixels, at most `max_cells` cells of `cell` pixels.
Cells plan_cells(int w, int h, int max_cells, int cell);

// The frames read of a video of `total` frames at `source_fps` (0 or less: 24): indices, evenly spaced, an even number of them where the video has two frames or more.
std::vector<int64_t> sample_frames(int64_t total, double source_fps, double fps, int max_frames);

// The processor's patch rows of a prepared picture or group, [patches][1176] in raster order: frame, channel, row, column, (v - 127.5) / 127.5. The encoder cuts the same rows
// on the card; this is the form the reference processor returns.
void patch_rows(const MediaFrames& p, std::vector<float>& out);

// The order of the tower's rows: windows of 32 x 32 patches one after another, raster order inside each. order[i] = the raster index of row i; `windows` = each window's rows.
void window_order(int gh, int gw, std::vector<int32_t>& order, std::vector<int>& windows);

uint64_t media_hash(const MediaFrames& p);
int host_threads();                                           // for the resize of one picture

}  // namespace bfuzed::muse
