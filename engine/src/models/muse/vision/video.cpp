// Host side of vision.hpp for video: the file through the process's FFmpeg (vision/ffmpeg_api.hpp, bound at run time), the frames the release samples, each upright and at the
// size the tower reads. The reader follows vision/video.cpp; what differs is the model's: which frames, their size, the LANCZOS resize, the file's rotation. Also picture files of
// the formats the engine does not decode itself.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/os.hpp"
#ifndef _WIN32
#include <dlfcn.h>
#endif

#include "models/muse/vision/preprocess.hpp"
#include "vision/ffmpeg_api.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

namespace bfuzed::muse {
namespace {
using ff::field;
using vision::Ffmpeg;

constexpr double kMaxSeconds = 3600;                          // guards: every frame up to the last sampled one is decoded
constexpr int64_t kMaxSourceFrames = 250000, kMaxFramePixels = 64ll << 20;

int frame_w(const ff::AVFrame* f) { return field<int>(f, ff::kFrameWidth); }
int frame_h(const ff::AVFrame* f) { return field<int>(f, ff::kFrameHeight); }

// The EXIF orientation a frame's display matrix stands for: phones store portrait video turned, AVIF pictures may lie in any of the eight ways. FFmpeg 6.1 and later hand the
// file's matrix on with every frame.
int frame_orientation(const Ffmpeg& f, const ff::AVFrame* frame) {
    struct SideData { int type; const uint8_t* data; size_t size; };              // the head of AVFrameSideData
    using Get = const SideData* (*)(const ff::AVFrame*, int);
    static const Get get = [&]() -> Get {
#ifdef _WIN32
        const HMODULE m = GetModuleHandleA(("avutil-" + std::to_string(f.abi.avutil) + ".dll").c_str());
        return m ? reinterpret_cast<Get>(GetProcAddress(m, "av_frame_get_side_data")) : nullptr;
#else
        void* const m = dlopen(("libavutil.so." + std::to_string(f.abi.avutil)).c_str(), RTLD_NOW | RTLD_NOLOAD);
        return m ? reinterpret_cast<Get>(dlsym(m, "av_frame_get_side_data")) : nullptr;
#endif
    }();
    constexpr int kDisplayMatrix = 6;
    const SideData* s = get ? get(frame, kDisplayMatrix) : nullptr;
    if (!s || s->size < 36) return 1;
    int32_t m[9];                                                                 // shown at x' = m0 x + m3 y, y' = m1 x + m4 y
    std::memcpy(m, s->data, sizeof m);
    const auto size = [&](int i) { return std::fabs(static_cast<double>(m[i])); };
    if (size(0) + size(4) >= size(1) + size(3)) return m[0] < 0 ? (m[4] < 0 ? 3 : 2) : m[4] < 0 ? 4 : 1;
    return m[1] > 0 ? (m[3] < 0 ? 6 : 5) : m[3] < 0 ? 7 : 8;
}

class Source {                                                // an open file and its video decoder
public:
    explicit Source(const Ffmpeg& f) : f_(f) {}
    ~Source() {
        if (opts_) f_.av_dict_free(&opts_);
        if (frame) f_.av_frame_free(&frame);
        if (pkt_) f_.av_packet_free(&pkt_);
        if (ctx_) f_.avcodec_free_context(&ctx_);
        if (format) f_.avformat_close_input(&format);
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    bool open(const std::string& path, std::string& err) {
        const auto fail = [&](const std::string& what, int code) { err = "FFmpeg cannot " + what + ": " + f_.error_text(code); return false; };
        int r = f_.open_media(&format, path);
        if (r < 0) return fail("open the video", r);
        if ((r = f_.avformat_find_stream_info(format, nullptr)) < 0) return fail("read the video", r);
        const ff::AVCodec* decoder = nullptr;
        index_ = f_.av_find_best_stream(format, ff::kMediaTypeVideo, -1, -1, &decoder, 0);
        if (index_ < 0 || !decoder) { err = "the file has no video stream FFmpeg can decode"; return false; }
        void* const* streams = field<void* const*>(format, ff::kFmtStreams);
        if (static_cast<unsigned>(index_) >= field<unsigned>(format, ff::kFmtNbStreams) || !streams || !streams[index_] ||
            field<ff::AVRational>(streams[index_], ff::kStreamTimeBase).den <= 0) { err = f_.version + ": layout check failed"; return false; }
        stream = streams[index_];
        params = field<const ff::AVCodecParameters*>(stream, ff::kStreamCodecpar);
        ctx_ = f_.avcodec_alloc_context3(decoder);
        pkt_ = f_.av_packet_alloc();
        frame = f_.av_frame_alloc();
        if (!ctx_ || !pkt_ || !frame) { err = "FFmpeg is out of memory"; return false; }
        if ((r = f_.avcodec_parameters_to_context(ctx_, params)) < 0) return fail("set up the decoder", r);
        f_.av_dict_set(&opts_, "threads", std::to_string(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)).c_str(), 0);
        if ((r = f_.avcodec_open2(ctx_, decoder, &opts_)) < 0) return fail("open the decoder", r);
        return true;
    }

    // The next decoded frame in `frame`: 1, the end of the stream: 0, an error: -1.
    int next(std::string& err) {
        f_.av_frame_unref(frame);
        for (;;) {
            const int r = f_.avcodec_receive_frame(ctx_, frame);
            if (r >= 0) return 1;
            if (r == ff::kErrEof) return 0;
            if (r != ff::kErrEagain) { err = "FFmpeg cannot decode the video: " + f_.error_text(r); return -1; }
            if (eof_) return 0;
            if (f_.av_read_frame(format, pkt_) < 0) {
                eof_ = true;
                f_.avcodec_send_packet(ctx_, nullptr);        // flush the decoder
                continue;
            }
            if (field<int>(pkt_, ff::kPacketStream) == index_) f_.avcodec_send_packet(ctx_, pkt_);   // a damaged packet is skipped
            f_.av_packet_unref(pkt_);
        }
    }

    ff::AVFormatContext* format = nullptr;
    const void* stream = nullptr;
    const ff::AVCodecParameters* params = nullptr;
    ff::AVFrame* frame = nullptr;

private:
    const Ffmpeg& f_;
    ff::AVCodecContext* ctx_ = nullptr;
    ff::AVPacket* pkt_ = nullptr;
    ff::AVDictionary* opts_ = nullptr;
    int index_ = -1;
    bool eof_ = false;
};

// The conversion of decoded frames to 8-bit RGB (video, as FFmpeg does it by default) or RGBA (pictures: color planes of half the size are interpolated, as picture libraries do)
// at their own size; it keeps swscale's context from frame to frame.
class Colors {
public:
    explicit Colors(const Ffmpeg& f) : f_(f) {}
    ~Colors() { if (sws_) f_.sws_freeContext(sws_); }
    Colors(const Colors&) = delete;
    Colors& operator=(const Colors&) = delete;

    bool convert(const ff::AVFrame* frame, bool alpha, std::vector<uint8_t>& px) {                  // [h][w][3 or 4]
        constexpr int kRgba = 26, kFullColor = 0x2000 | 0x4000 | 0x40000;                           // AV_PIX_FMT_RGBA; SWS_FULL_CHR_H_INT, _INP, SWS_ACCURATE_RND
        const int w = frame_w(frame), h = frame_h(frame), fmt = field<int>(frame, ff::kFrameFormat), values = alpha ? 4 : 3;
        const int space = field<int>(frame, f_.abi.frame_colorspace), range = field<int>(frame, f_.abi.frame_range);
        if (!sws_ || w_ != w || h_ != h || fmt_ != fmt) {
            if (sws_) f_.sws_freeContext(sws_);
            sws_ = f_.sws_getContext(w, h, fmt, w, h, alpha ? kRgba : ff::kPixFmtRgb24, ff::kSwsBilinear | (alpha ? kFullColor : 0), nullptr, nullptr, nullptr);
            w_ = w;
            h_ = h;
            fmt_ = fmt;
            space_ = range_ = -1;
            if (!sws_) return false;
        }
        if (space_ != space || range_ != range) {
            int *inv = nullptr, *table = nullptr, from = 0, to = 0, bright = 0, contrast = 0, saturation = 0;
            if (f_.sws_getColorspaceDetails(sws_, &inv, &from, &table, &to, &bright, &contrast, &saturation) >= 0) {
                if (range == ff::kRangeMpeg) from = 0;
                else if (range == ff::kRangeJpeg) from = 1;
                f_.sws_setColorspaceDetails(sws_, f_.sws_getCoefficients(space), from, table, to, bright, contrast, saturation);
            }
            space_ = space;
            range_ = range;
        }
        // swscale writes whole blocks of 16 pixels: rows padded to that, then packed
        const size_t stride = static_cast<size_t>((w + 15) & ~15) * values, line = static_cast<size_t>(w) * values;
        px.resize(stride * h + 64);
        const uint8_t* src[ff::kDataPointers];
        int src_stride[ff::kDataPointers];
        const uint8_t* const f = static_cast<const uint8_t*>(static_cast<const void*>(frame));
        std::memcpy(src, f + ff::kFrameData, sizeof src);
        std::memcpy(src_stride, f + ff::kFrameLinesize, sizeof src_stride);
        uint8_t* dst[4] = {px.data(), nullptr, nullptr, nullptr};
        const int dst_stride[4] = {static_cast<int>(stride), 0, 0, 0};
        f_.sws_scale(sws_, src, src_stride, 0, h, dst, dst_stride);
        if (stride != line)
            for (int y = 1; y < h; ++y) std::memmove(&px[y * line], &px[y * stride], line);
        px.resize(line * h);
        return true;
    }

private:
    const Ffmpeg& f_;
    ff::SwsContext* sws_ = nullptr;
    int w_ = 0, h_ = 0, fmt_ = -1, space_ = -1, range_ = -1;
};

// Decoded frames -> RGB, upright, at the groups' size, on worker threads; every frame goes to a place of its own.
class Converter {
public:
    Converter(const Ffmpeg& f, int workers, int width, int height) : f_(f), w_(width), h_(height), room_for_(static_cast<size_t>(workers) * 2) {
        for (int i = 0; i < workers; ++i) pool_.emplace_back([this] { run(); });
    }
    ~Converter() { finish(); }

    void push(ff::AVFrame* frame, std::vector<uint8_t>* to) { // takes the frame over; waits while the queue is full
        std::unique_lock<std::mutex> l(m_);
        room_.wait(l, [&] { return queue_.size() < room_for_ || !error_.empty(); });
        if (!error_.empty()) { l.unlock(); f_.av_frame_free(&frame); return; }
        queue_.push_back({frame, to});
        l.unlock();
        work_.notify_one();
    }
    std::string finish() {                                    // the queued work done, the workers gone; the first error
        { std::lock_guard<std::mutex> l(m_); closed_ = true; }
        work_.notify_all();
        for (std::thread& t : pool_) t.join();
        pool_.clear();
        return error_;
    }

private:
    struct Job { ff::AVFrame* frame; std::vector<uint8_t>* to; };

    void run() {
        Colors colors(f_);
        for (;;) {
            Job job;
            bool skip;
            {
                std::unique_lock<std::mutex> l(m_);
                work_.wait(l, [&] { return !queue_.empty() || closed_; });
                if (queue_.empty()) break;
                job = queue_.front();
                queue_.pop_front();
                skip = !error_.empty();
            }
            room_.notify_one();
            Image img;
            img.w = frame_w(job.frame);
            img.h = frame_h(job.frame);
            const bool ok = skip || colors.convert(job.frame, false, img.rgb);
            if (ok && !skip) *job.to = resize_lanczos(turned(std::move(img), frame_orientation(f_, job.frame)), w_, h_, Lanczos::Pillow, 1).rgb;
            f_.av_frame_free(&job.frame);
            if (!ok) {
                { std::lock_guard<std::mutex> l(m_); if (error_.empty()) error_ = "FFmpeg cannot convert the video's pixel format"; }
                room_.notify_all();
            }
        }
    }

    const Ffmpeg& f_;
    int w_, h_;
    size_t room_for_;
    std::mutex m_;
    std::condition_variable work_, room_;
    std::deque<Job> queue_;
    bool closed_ = false;
    std::string error_;
    std::vector<std::thread> pool_;
};

struct Spool {                                                // bytes as a file for FFmpeg, gone with the object; `name` empty: it could not be written
    std::filesystem::path path;
    std::string name;
    Spool(const uint8_t* data, size_t len) {
        static std::atomic<unsigned> counter{0};
        std::error_code ec;
        path = std::filesystem::temp_directory_path(ec) / ("bfuzed_muse_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(counter++) + ".bin");
        if (ec) return;
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
        f.flush();
        if (!f) return;
        const std::u8string u = path.u8string();
        name.assign(u.begin(), u.end());
    }
    ~Spool() { std::error_code ec; std::filesystem::remove(path, ec); }
    Spool(const Spool&) = delete;
    Spool& operator=(const Spool&) = delete;
};

std::string too_large(int64_t w, int64_t h) {
    return "the video's frames are " + std::to_string(w) + "x" + std::to_string(h) + "; the limit is " + std::to_string(kMaxFramePixels >> 20) + " megapixels a frame";
}

}  // namespace

bool prepare_video(const std::string& path, const VideoRequest& ask, MuseVideo& out, std::string& err) {
    out = MuseVideo{};
    err.clear();
    if (!(ask.fps > 0 && ask.fps <= 60)) { err = "a video's fps must be above 0 and at most 60"; return false; }
    if (ask.max_frames < 2 || ask.max_frames > kMaxVideoFrames) { err = "a video's max_frames must be from 2 to " + std::to_string(kMaxVideoFrames); return false; }
    std::string why;
    const Ffmpeg* const ffm = vision::ffmpeg(why);
    if (!ffm) { err = "this process cannot read video: " + why; return false; }
    const Ffmpeg& F = *ffm;
    Source src(F);
    if (!src.open(path, err)) return false;

    const int pw = field<int>(src.params, F.abi.par_width), ph = field<int>(src.params, F.abi.par_height);
    if (static_cast<int64_t>(pw) * ph > kMaxFramePixels) { err = too_large(pw, ph); return false; }
    const int64_t listed = field<int64_t>(src.stream, ff::kStreamNbFrames), length = field<int64_t>(src.stream, ff::kStreamDuration),
                  whole = field<int64_t>(src.format, F.abi.fmt_duration);
    const double avg = ff::q2d(field<ff::AVRational>(src.stream, ff::kStreamAvgRate)), real = ff::q2d(field<ff::AVRational>(src.stream, F.abi.stream_rframe));
    const double fps = avg > 0 ? avg : real > 0 ? real : 24.0;
    const double seconds = length > 0 ? static_cast<double>(length) * ff::q2d(field<ff::AVRational>(src.stream, ff::kStreamTimeBase))
                           : whole > 0 ? static_cast<double>(whole) / static_cast<double>(ff::kTimeBase) : listed > 0 ? static_cast<double>(listed) / fps : 0.0;
    if (seconds > kMaxSeconds) {
        err = "the video is " + std::to_string(static_cast<int64_t>(std::ceil(seconds))) + " s long; the limit is " + std::to_string(static_cast<int>(kMaxSeconds)) + " s";
        return false;
    }
    int64_t total = listed > 0 ? listed : static_cast<int64_t>(std::floor(seconds * fps + 0.5));
    if (total <= 0) {                                         // the container does not say: count by decoding once
        Source counter(F);
        if (!counter.open(path, err)) return false;
        for (int r; total <= kMaxSourceFrames && (r = counter.next(err)) != 0; ++total) if (r < 0) return false;
    }
    if (total <= 0 || total > kMaxSourceFrames) {
        err = total <= 0 ? "the video has no frames" : "the video has more than " + std::to_string(kMaxSourceFrames) + " frames";
        return false;
    }
    const std::vector<int64_t> want = sample_frames(total, fps, ask.fps, ask.max_frames);
    out.source_frames = total;
    out.source_fps = fps;
    out.groups.resize((want.size() + 1) / 2);

    std::unique_ptr<Converter> conv;
    size_t kept = 0;
    for (int64_t at = 0; kept < want.size(); ++at) {
        const int r = src.next(err);
        if (r < 0) return false;
        if (r == 0) break;
        if (at != want[kept]) continue;
        F.av_frame_apply_cropping(src.frame, 0);
        const int w = frame_w(src.frame), h = frame_h(src.frame);
        if (w <= 0 || h <= 0 || field<int>(src.frame, ff::kFrameFormat) < 0) { err = "FFmpeg returned an empty frame"; return false; }
        if (static_cast<int64_t>(w) * h > kMaxFramePixels) { err = too_large(w, h); return false; }
        if (!conv) {
            const bool across = frame_orientation(F, src.frame) >= 5;
            out.source_w = across ? h : w;
            out.source_h = across ? w : h;
            const Cells c = plan_video(out.source_w, out.source_h);
            for (MediaFrames& g : out.groups) { g.rows = c.rows; g.cols = c.cols; g.video = true; }
            conv = std::make_unique<Converter>(F, std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 3, 1, 10), out.groups[0].width(), out.groups[0].height());
        }
        ff::AVFrame* const copy = F.av_frame_clone(src.frame);
        if (!copy) { err = "FFmpeg is out of memory"; return false; }
        MediaFrames& g = out.groups[kept / 2];
        conv->push(copy, kept % 2 ? &g.b : &g.a);
        ++kept;
    }
    if (conv) err = conv->finish();
    if (!err.empty()) return false;
    if (!kept) { err = "no frame of the video could be decoded"; return false; }
    out.groups.resize((kept + 1) / 2);                        // a container that claims more frames than it holds loses the tail
    if (out.groups.back().b.empty()) out.groups.back().b = out.groups.back().a;   // an odd last frame fills its group
    for (size_t g = 0; g < out.groups.size(); ++g) {
        out.groups[g].hash = media_hash(out.groups[g]);
        out.times.push_back(static_cast<double>(want[2 * g]) / fps);
    }
    return true;
}

bool prepare_video(const uint8_t* data, size_t len, const VideoRequest& ask, MuseVideo& out, std::string& err) {
    const Spool file(data, len);
    if (file.name.empty()) { err = "the video cannot be written to the temporary directory"; return false; }
    return prepare_video(file.name, ask, out, err);
}

bool decode_by_ffmpeg(const uint8_t* data, size_t len, Image& out, std::string& err) {
    const auto starts = [&](size_t at, const char* with, size_t n) { return data && len >= at + n && std::memcmp(data + at, with, n) == 0; };
    const bool picture = (starts(0, "RIFF", 4) && starts(8, "WEBP", 4)) || starts(4, "ftypavif", 8) || starts(4, "ftypavis", 8) || starts(4, "ftyphei", 7) || starts(4, "ftypmif1", 8) ||
                         starts(0, "II*\0", 4) || starts(0, "MM\0*", 4);
    std::string why;
    const Ffmpeg* const f = picture ? vision::ffmpeg(why) : nullptr;
    if (!f) {
        err = picture ? "the image cannot be read: WebP, AVIF, HEIC and TIFF files need FFmpeg (" + why + ")" : "the image cannot be read: not an image file this server knows, or a damaged one";
        return false;
    }
    const Spool file(data, len);
    if (file.name.empty()) { err = "the image cannot be written to the temporary directory"; return false; }
    Source src(*f);
    if (!src.open(file.name, why)) { err = "the image cannot be read: its format is unknown, or the file is damaged"; return false; }
    if (field<unsigned>(src.format, ff::kFmtNbStreams) > 1) {                     // one of them alone would be a tile, or a picture without its transparency
        err = "the image is stored in several parts (tiles, or its transparency apart), which this server does not put together: send it as JPEG, PNG or WebP";
        return false;
    }
    if (static_cast<int64_t>(field<int>(src.params, f->abi.par_width)) * field<int>(src.params, f->abi.par_height) > vision::kMaxImagePixels) {
        err = "the image is larger than " + std::to_string(vision::kMaxImagePixels >> 20) + " megapixels";
        return false;
    }
    std::vector<uint8_t> px;
    if (src.next(why) != 1 || frame_w(src.frame) <= 0 || !Colors(*f).convert(src.frame, true, px)) { err = "the image cannot be decoded"; return false; }
    // AVIF and HEIC say in a matrix how they are turned, the others in EXIF
    out = turned(over_white(px.data(), frame_w(src.frame), frame_h(src.frame)), starts(4, "ftyp", 4) ? frame_orientation(*f, src.frame) : exif_orientation(data, len));
    return true;
}

}  // namespace bfuzed::muse
