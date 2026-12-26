#pragma once
// The video reader's rules and its raw product.
#include <cstdint>
#include <string>
#include <vector>

#include "preprocess.hpp"

namespace bfuzed::vision {
struct VideoOptions {
    double fps = 2.0;                    ///< frames sampled per second of the source
    int min_frames = 4;
    int max_frames = 768;
    int max_tokens = 12288;              ///< merged tokens over all groups
    int min_volume = 4096;               ///< the processor's minimum of frames x width x height (pixels)
    int group_tokens = 16384;            ///< merged tokens of one group of two frames
    double max_seconds = 600;
    int64_t max_source_frames = 100000;
    int64_t max_frame_pixels = 64 << 20;
    int64_t max_held_pixels = 256 << 20; ///< pixels of all sampled frames together, after the resize
};

/// The source frame indices to sample: evenly spaced, the first and the last included.
std::vector<int64_t> sample_indices(int64_t total, double src_fps, const VideoOptions& o);

/// The canvas (multiples of 32) every frame of a clip of `frames` frames of w x h is resized to; {0, 0} when the clip is unusable.
Size fit_video(int frames, int w, int h, const VideoOptions& o);

/// The time of each group of two frames: the mean of the frames' index / fps; an odd last frame pairs with itself.
std::vector<double> group_times(const std::vector<int64_t>& indices, double src_fps);

/// `n` consecutive RGB frames of the canvas to patch rows [groups][gx * gy][1536] in merge order, groups = (n + 1) / 2; inside a row:
/// channel, frame of the pair, pixel row, pixel column.
void patchify_video(const std::vector<uint8_t>& frames, int n, Size canvas, const Geometry& g, std::vector<float>& out);

struct Video {
    Size canvas;
    int src_w = 0, src_h = 0;
    int64_t total = 0;
    double fps = 0;
    std::vector<int64_t> indices;
    std::vector<uint8_t> frames;   ///< indices.size() RGB frames of the canvas, one after the other
    int groups() const { return (int) ((indices.size() + 1) / 2); }
};

/// Decodes and samples the video file at `path` (UTF-8) with the process's FFmpeg. False with `err` on any failure.
bool read_video(const std::string& path, const VideoOptions& o, Video& out, std::string& err);

/// A decoded frame stretched onto the canvas.
Image video_frame_to_canvas(const Image& frame, Size canvas);

}  // namespace bfuzed::vision
