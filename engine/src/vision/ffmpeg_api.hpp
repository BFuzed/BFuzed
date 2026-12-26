#pragma once
// FFmpeg's shared libraries bound at run time: the functions the video reader calls, looked up by name in avutil, avformat, avcodec
// and swscale of one release (6 to 9). Nothing of FFmpeg is linked or shipped with the engine.
#include <string>
#include <vector>

#include "ffmpeg_abi.hpp"

namespace ff {
// opaque FFmpeg types: only pointers to them are handled here
struct AVFrame;
struct AVFormatContext;
struct AVCodecContext;
struct AVCodec;
struct AVCodecParameters;
struct AVPacket;
struct AVDictionary;
struct AVInputFormat;
struct SwsContext;
struct SwsFilter;
}  // namespace ff

namespace bfuzed::vision {
struct Ffmpeg {
    ff::AbiRow abi{};
    std::string version;   // "FFmpeg 8 (libavformat 62.3.100)"
    std::string path;      // the avformat library's file

    // libavutil
    unsigned (*avutil_version)() = nullptr;
    ff::AVFrame* (*av_frame_alloc)() = nullptr;
    void (*av_frame_free)(ff::AVFrame**) = nullptr;
    void (*av_frame_unref)(ff::AVFrame*) = nullptr;
    int (*av_frame_apply_cropping)(ff::AVFrame*, int flags) = nullptr;
    int (*av_strerror)(int errnum, char* buf, size_t size) = nullptr;
    int (*av_dict_set)(ff::AVDictionary**, const char* key, const char* value, int flags) = nullptr;
    void (*av_dict_free)(ff::AVDictionary**) = nullptr;
    void (*av_log_set_level)(int) = nullptr;
    ff::AVFrame* (*av_frame_clone)(const ff::AVFrame*) = nullptr;
    // libavformat
    unsigned (*avformat_version)() = nullptr;
    int (*avformat_open_input)(ff::AVFormatContext**, const char* url, const ff::AVInputFormat*, ff::AVDictionary**) = nullptr;
    int (*avformat_find_stream_info)(ff::AVFormatContext*, ff::AVDictionary**) = nullptr;
    int (*av_find_best_stream)(ff::AVFormatContext*, int type, int wanted, int related, const ff::AVCodec** decoder, int flags) = nullptr;
    int (*av_read_frame)(ff::AVFormatContext*, ff::AVPacket*) = nullptr;
    void (*avformat_close_input)(ff::AVFormatContext**) = nullptr;
    // libavcodec
    unsigned (*avcodec_version)() = nullptr;
    ff::AVCodecContext* (*avcodec_alloc_context3)(const ff::AVCodec*) = nullptr;
    int (*avcodec_parameters_to_context)(ff::AVCodecContext*, const ff::AVCodecParameters*) = nullptr;
    int (*avcodec_open2)(ff::AVCodecContext*, const ff::AVCodec*, ff::AVDictionary**) = nullptr;
    int (*avcodec_send_packet)(ff::AVCodecContext*, const ff::AVPacket*) = nullptr;
    int (*avcodec_receive_frame)(ff::AVCodecContext*, ff::AVFrame*) = nullptr;
    void (*avcodec_free_context)(ff::AVCodecContext**) = nullptr;
    ff::AVPacket* (*av_packet_alloc)() = nullptr;
    void (*av_packet_free)(ff::AVPacket**) = nullptr;
    void (*av_packet_unref)(ff::AVPacket*) = nullptr;
    // libswscale
    unsigned (*swscale_version)() = nullptr;
    ff::SwsContext* (*sws_getContext)(int srcW, int srcH, int srcFormat, int dstW, int dstH, int dstFormat, int flags, ff::SwsFilter*, ff::SwsFilter*,
                                      const double* param) = nullptr;
    int (*sws_scale)(ff::SwsContext*, const uint8_t* const srcSlice[], const int srcStride[], int srcSliceY, int srcSliceH, uint8_t* const dst[],
                     const int dstStride[]) = nullptr;
    void (*sws_freeContext)(ff::SwsContext*) = nullptr;
    const int* (*sws_getCoefficients)(int colorspace) = nullptr;
    int (*sws_getColorspaceDetails)(ff::SwsContext*, int** inv_table, int* srcRange, int** table, int* dstRange, int* brightness, int* contrast,
                                    int* saturation) = nullptr;
    int (*sws_setColorspaceDetails)(ff::SwsContext*, const int inv_table[4], int srcRange, const int table[4], int dstRange, int brightness,
                                    int contrast, int saturation) = nullptr;

    /// Opens a file that came from outside: a container of video or a picture, read through the file system alone. Never a playlist or a script: FFmpeg would open the files and addresses it names.
    /// Returns FFmpeg's code; below 0 *format is null.
    int open_media(ff::AVFormatContext** format, const std::string& path) const;
    /// FFmpeg's text for an error code ("error <code>" when it has none).
    std::string error_text(int code) const;
};

/// Tries the releases of `rows` in order, searching `dirs` (UTF-8) for their libraries. False with the reason in `why`.
bool load_ffmpeg(const std::vector<ff::AbiRow>& rows, const std::vector<std::string>& dirs, Ffmpeg& out, std::string& why);

/// The process's FFmpeg, loaded on the first call (directories: set_ffmpeg_dir's, the executable's folder, PATH). Null with `why` when
/// there is none.
const Ffmpeg* ffmpeg(std::string& why);

}  // namespace bfuzed::vision
