#pragma once
// What the engine knows of FFmpeg's binary interface: the library majors of the releases 6 to 9, the byte offsets of the few structure
// fields read, and the constants used. FFmpeg is never linked or included; the libraries are loaded at run time (ffmpeg_api.hpp) and
// the structures are read at fixed offsets, by copying bytes.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ff {
struct AVRational {
    int num, den;
};
inline double q2d(AVRational q) { return q.den != 0 ? (double) q.num / (double) q.den : 0.0; }

/// Reads a T at a byte offset of a structure.
template <class T>
inline T field(const void* base, size_t offset) {
    T v;
    std::memcpy(&v, static_cast<const uint8_t*>(base) + offset, sizeof v);
    return v;
}

inline constexpr int kMediaTypeVideo = 0;
inline constexpr int kPixFmtRgb24 = 2;
inline constexpr int kSwsBilinear = 2;
inline constexpr int kLogQuiet = -8;
inline constexpr int kRangeMpeg = 1;      // limited
inline constexpr int kRangeJpeg = 2;      // full
inline constexpr int kErrEagain = -11;    // AVERROR(EAGAIN)
inline constexpr int kErrEof = -541478725;   // AVERROR_EOF, the tag 'E' 'O' 'F' ' ' negated
inline constexpr int64_t kNoPts = INT64_MIN;
inline constexpr int64_t kTimeBase = 1000000;   // AV_TIME_BASE

// Offsets shared by all supported releases.
inline constexpr size_t kFmtNbStreams = 44;      // AVFormatContext.nb_streams (unsigned)
inline constexpr size_t kFmtStreams = 48;        // AVFormatContext.streams (AVStream**)
inline constexpr size_t kFrameData = 0;          // AVFrame.data[8]
inline constexpr size_t kFrameLinesize = 64;     // AVFrame.linesize[8]
inline constexpr size_t kFrameWidth = 104;
inline constexpr size_t kFrameHeight = 108;
inline constexpr size_t kFrameFormat = 116;
inline constexpr size_t kPacketStream = 36;      // AVPacket.stream_index
inline constexpr size_t kStreamCodecpar = 16;    // AVStream.codecpar
inline constexpr size_t kStreamTimeBase = 32;    // AVStream.time_base (AVRational)
inline constexpr size_t kStreamDuration = 48;    // AVStream.duration (int64)
inline constexpr size_t kStreamNbFrames = 56;    // AVStream.nb_frames (int64)
inline constexpr size_t kStreamAvgRate = 88;     // AVStream.avg_frame_rate (AVRational)
inline constexpr int kDataPointers = 8;

/// One FFmpeg release: the major version of each library, and the offsets that differ between releases.
struct AbiRow {
    int release;
    int avformat, avcodec, avutil, swscale;   // library majors
    size_t fmt_duration;       // AVFormatContext.duration (int64)
    size_t stream_rframe;      // AVStream.r_frame_rate (AVRational)
    size_t par_width, par_height;   // AVCodecParameters.width / height
    size_t frame_range, frame_colorspace;   // AVFrame.color_range / colorspace (int)
};

/// Newest first.
inline constexpr AbiRow kAbiRows[] = {
    {9, 63, 63, 61, 10, 104, 204, 72, 76, 280, 292},
    {8, 62, 62, 60, 9, 104, 204, 72, 76, 280, 292},
    {7, 61, 61, 59, 8, 104, 216, 72, 76, 296, 308},
    {6, 60, 60, 58, 7, 72, 216, 56, 60, 320, 332},
};
inline constexpr size_t kAbiRowCount = sizeof kAbiRows / sizeof kAbiRows[0];

}  // namespace ff
