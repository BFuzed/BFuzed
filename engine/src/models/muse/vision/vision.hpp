#pragma once
// Pictures and video of Muse Glimmer 1.5: the bytes of a file -> the rows [cells][6656], FP32, that stand in for its <|patch|> or <|video|> tokens. They enter the residual
// as they are (the embedding's norm is already in them), at plain sequential positions, under the causal mask.
//
// Two halves:
//   * Host, any thread, several at a time: prepare_image / prepare_video decode, turn upright, lay over white, sample, resize. What the prompt needs before anything is
//     encoded follows from them alone: the number of tokens, the text around a video's groups, a content hash for the prompt cache.
//   * MuseVision, the engine's thread: the tower (50 layers of width 1,536 over patches of 14 x 14 pixels, a 2 x 2 merge, an adapter, the projection). Its 2.68 GB of
//     lossless weights stay in pinned RAM, or in the model file when RAM is short; the card holds nothing of it between requests. At a request's first picture a region is
//     borrowed (`RegionLender`), the layers stream through it, and `release` gives it back after the last one.
//
// A picture's rows depend on the picture alone: not on what is encoded beside it, on the region, or on where the weights lie.
//
// Rules of the release (its processor_config.json, config.json): a picture becomes whole cells of 28 x 28 pixels, at most 4,096, the aspect ratio kept as near as whole cells
// allow, small pictures scaled up; torchvision's antialiased LANCZOS on 8-bit values. A video is sampled at 2 frames a second, at most 600 and an even number; every frame
// becomes cells of 56 x 56 pixels, at most 256, by Pillow's LANCZOS; two frames are one group, and every 2 x 2 patches of a group are averaged after the last norm, so a cell
// is one token again.
#include "models/muse/geometry.hpp"
#include <vision/vision.hpp>                                  // src/vision: in quotes MSVC would find this file again for every includer in models/muse

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
inline constexpr int kMaxImageCells = 4096, kMaxGroupCells = 256;                     // rows of a picture; of a group of two frames
inline constexpr int kImageCell = 28, kVideoCell = 56;                                // pixels
inline constexpr int kMaxVideoFrames = 600;
inline constexpr double kVideoFps = 2.0;

// One picture, or one group of two video frames, at the size the tower reads.
struct MediaFrames {
    int rows = 0, cols = 0;                                   // cells; tokens() of them in the prompt, in raster order
    bool video = false;
    std::vector<uint8_t> a, b;                                // RGB, height() x width(); b: the second frame of a group (empty for a picture, which fills both)
    uint64_t hash = 0;                                        // of everything the tower reads
    int tokens() const { return rows * cols; }
    int cell() const { return video ? kVideoCell : kImageCell; }
    int width() const { return cols * cell(); }
    int height() const { return rows * cell(); }
    int patches() const { return width() / 14 * (height() / 14); }
};

struct Cells { int rows = 0, cols = 0; };
Cells plan_image(int w, int h);                               // the cells of an upright picture of w x h pixels
Cells plan_video(int w, int h);                               // the cells of a video's groups

// Picture files: JPEG, PNG, BMP and GIF by the engine itself, WebP, AVIF, HEIC and TIFF where the process has FFmpeg.
bool prepare_image(const uint8_t* data, size_t len, MediaFrames& out, std::string& err);

struct VideoRequest {
    double fps = kVideoFps;                                   // frames read a second of the source, 0 < fps <= 60
    int max_frames = kMaxVideoFrames;                         // 2..600
};
struct MuseVideo {
    std::vector<MediaFrames> groups;                          // all of one size
    std::vector<double> times;                                // seconds: the first frame of each group
    int source_w = 0, source_h = 0;                           // upright
    int64_t source_frames = 0;
    double source_fps = 0;
    int tokens() const { return groups.empty() ? 0 : static_cast<int>(groups.size()) * groups[0].tokens(); }
};
// Needs FFmpeg (vision::video_available); the file's rotation is applied. `path` UTF-8.
bool prepare_video(const std::string& path, const VideoRequest& ask, MuseVideo& out, std::string& err);
bool prepare_video(const uint8_t* data, size_t len, const VideoRequest& ask, MuseVideo& out, std::string& err);

// The tower. One thread at a time, the card current at open().
class MuseVision {
public:
    // Finds the tower's tensors in a model file and checks names, shapes and codecs. `in_ram`: they are read into pinned RAM now and checked against the file's checksums;
    // otherwise only the tables are read and the layers come from the file each time (about 0.4 s a pass).
    static std::unique_ptr<MuseVision> open(const std::string& model_file, bool in_ram, std::string& err);
    ~MuseVision();
    MuseVision(const MuseVision&) = delete;
    MuseVision& operator=(const MuseVision&) = delete;

    size_t host_bytes() const;                                // pinned RAM
    // Device bytes of the region for pictures of together `patches` patches (MediaFrames::patches(): 4 a token of a picture, 16 a token of a group).
    static size_t region_bytes(int patches);
    static constexpr int kPassPatches = 4 * kMaxImageCells;   // the largest picture; also how many are encoded in one pass over the weights when the lender has the room
    void set_lender(vision::RegionLender lender);             // without one the region is allocated and freed

    // The rows of pictures and groups: pics[i] to out[i], [tokens][6656] FP32 in the host's memory or the card's; complete when the call returns. Several are encoded in one
    // pass over the weights, as many as fit, which changes the time and never the rows.
    bool encode(const std::vector<const MediaFrames*>& pics, const std::vector<float*>& out, std::string& err);
    bool encode(const MediaFrames& pic, float* out, std::string& err) { return encode({&pic}, {out}, err); }
    void release();                                           // after a request's last picture: the region goes back to its lender

    // One small picture through everything, so that the first request does not pay for the product library's start (its kernels take device memory of their own: call it
    // before the free memory is counted).
    bool warm_up(std::string& err);
    std::string describe() const;

private:
    MuseVision();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bfuzed::muse
