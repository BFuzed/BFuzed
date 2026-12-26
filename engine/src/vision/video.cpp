#pragma fp_contract(off)
// video.cpp - video sampling rules, the FFmpeg-backed reader and the module's video entry points.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/os.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "ffmpeg_api.hpp"
#include "video_internal.hpp"
#include "vision.hpp"

namespace bfuzed::vision {
// ---------------------------------------------------------------------------------------------------------------------
// Sampling rules

std::vector<int64_t> sample_indices(int64_t total, double src_fps, const VideoOptions& o) {
    if (total <= 0) return {};
    if (!(src_fps > 0)) src_fps = 24.0;
    int64_t n = (int64_t) ((double) total / src_fps * o.fps);
    n = std::min<int64_t>({std::max<int64_t>(n, o.min_frames), (int64_t) o.max_frames, total});
    if (n <= 0) return {};
    if (n == 1) return {0};
    const double step = (double) (total - 1) / (double) (n - 1);
    std::vector<int64_t> idx((size_t) n);
    for (int64_t i = 0; i < n; ++i) idx[(size_t) i] = (int64_t) std::nearbyint((double) i * step);
    idx.back() = total - 1;
    return idx;
}

std::vector<double> group_times(const std::vector<int64_t>& indices, double src_fps) {
    if (!(src_fps > 0)) src_fps = 24.0;
    std::vector<int64_t> v = indices;
    if (v.size() % 2) v.push_back(v.back());
    std::vector<double> t;
    t.reserve(v.size() / 2);
    for (size_t i = 0; i + 1 < v.size(); i += 2) t.push_back(((double) v[i] / src_fps + (double) v[i + 1] / src_fps) / 2.0);
    return t;
}

Size fit_video(int frames, int w, int h, const VideoOptions& o) {
    if (frames <= 0 || w <= 0 || h <= 0 || o.max_tokens <= 0 || o.group_tokens <= 0) return {0, 0};
    constexpr double F = 32.0;
    constexpr int64_t Fi = 32;
    double hh = h, ww = w;
    if (h < 32 || w < 32) {
        const double scale = std::max(F / h, F / w);
        hh = (double) (int) (h * scale);
        ww = (double) (int) (w * scale);
    }
    if (std::max(hh, ww) / std::min(hh, ww) > 200.0) return {0, 0};
    const int64_t max_px = (int64_t) o.max_tokens * 2048;
    const int64_t min_px = o.min_volume;
    const int64_t t_bar = (int64_t) ((frames + 1) / 2) * 2;
    int64_t hb = (int64_t) std::nearbyint(hh / F) * Fi;
    int64_t wb = (int64_t) std::nearbyint(ww / F) * Fi;
    const double vol = (double) t_bar * hh * ww;
    if (t_bar * hb * wb > max_px) {
        const double beta = std::sqrt(vol / (double) max_px);
        hb = std::max(Fi, (int64_t) std::floor(hh / beta / F) * Fi);
        wb = std::max(Fi, (int64_t) std::floor(ww / beta / F) * Fi);
    } else if (t_bar * hb * wb < min_px) {
        const double beta = std::sqrt((double) min_px / vol);
        hb = (int64_t) std::ceil(hh * beta / F) * Fi;
        wb = (int64_t) std::ceil(ww * beta / F) * Fi;
    }
    hb = std::max(Fi, hb);
    wb = std::max(Fi, wb);
    while ((hb / Fi) * (wb / Fi) > o.group_tokens) {
        if (hb == Fi && wb == Fi) break;
        const double beta = std::sqrt((double) hb * (double) wb / (((double) o.group_tokens * 32.0) * 32.0));
        const int64_t h2 = std::max(Fi, (int64_t) std::floor((double) hb / beta / F) * Fi);
        const int64_t w2 = std::max(Fi, (int64_t) std::floor((double) wb / beta / F) * Fi);
        if (h2 == hb && w2 == wb) {
            if (hb > wb) hb -= Fi;
            else wb -= Fi;
        } else {
            hb = h2;
            wb = w2;
        }
    }
    return {(int) wb, (int) hb};
}

void patchify_video(const std::vector<uint8_t>& frames, int n, Size canvas, const Geometry& g, std::vector<float>& out) {
    out.clear();
    if (n <= 0) return;
    const int P = g.patch, m = g.merge;
    const int gx = canvas.w / P, gy = canvas.h / P;
    const int groups = (n + 1) / 2;
    const size_t frame_bytes = (size_t) canvas.w * canvas.h * 3;
    const size_t row_len = (size_t) 3 * 2 * P * P;
    float lut[256];
    for (int v = 0; v < 256; ++v) lut[v] = ((float) v - 127.5f) / 127.5f;
    out.resize((size_t) groups * gx * gy * row_len);
    float* dst = out.data();
    for (int t = 0; t < groups; ++t) {
        const uint8_t* fr[2] = {frames.data() + (size_t) (2 * t) * frame_bytes, frames.data() + (size_t) std::min(2 * t + 1, n - 1) * frame_bytes};
        for (int yb = 0; yb < gy; yb += m)
            for (int xb = 0; xb < gx; xb += m)
                for (int dy = 0; dy < m; ++dy)
                    for (int dx = 0; dx < m; ++dx) {
                        const int pr = yb + dy, pc = xb + dx;
                        if (pr >= gy || pc >= gx) continue;
                        for (int c = 0; c < 3; ++c)
                            for (int k = 0; k < 2; ++k)
                                for (int ky = 0; ky < P; ++ky) {
                                    const uint8_t* s = fr[k] + ((size_t) (pr * P + ky) * canvas.w + (size_t) pc * P) * 3 + c;
                                    for (int kx = 0; kx < P; ++kx) *dst++ = lut[s[(size_t) kx * 3]];
                                }
                    }
    }
    out.resize((size_t) (dst - out.data()));
}

Image video_frame_to_canvas(const Image& frame, Size canvas) { return resize_bicubic_to(frame, canvas.w, canvas.h); }

// ---------------------------------------------------------------------------------------------------------------------
// FFmpeg objects

namespace {
using ff::field;

std::string too_big_text(int64_t w, int64_t h, int64_t limit_pixels) {
    return "the video's frames are " + std::to_string(w) + "x" + std::to_string(h) + "; the limit is " + std::to_string(limit_pixels >> 20) + " megapixels a frame";
}

int frame_w(const ff::AVFrame* f) { return field<int>(f, ff::kFrameWidth); }
int frame_h(const ff::AVFrame* f) { return field<int>(f, ff::kFrameHeight); }
int frame_fmt(const ff::AVFrame* f) { return field<int>(f, ff::kFrameFormat); }

// An opened file with its video decoder; `next` yields the decoded frames in order.
class Source {
public:
    explicit Source(const Ffmpeg& f) : f_(f) {}
    ~Source() {
        if (opts_) f_.av_dict_free(&opts_);
        if (frame_) f_.av_frame_free(&frame_);
        if (pkt_) f_.av_packet_free(&pkt_);
        if (ctx_) f_.avcodec_free_context(&ctx_);
        if (fmt_) f_.avformat_close_input(&fmt_);
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    bool open(const std::string& path, std::string& err) {
        int r = f_.open_media(&fmt_, path);
        if (r < 0) {
            err = "FFmpeg cannot open the video: " + f_.error_text(r);
            return false;
        }
        r = f_.avformat_find_stream_info(fmt_, nullptr);
        if (r < 0) {
            err = "FFmpeg cannot read the video: " + f_.error_text(r);
            return false;
        }
        const ff::AVCodec* decoder = nullptr;
        vidx_ = f_.av_find_best_stream(fmt_, ff::kMediaTypeVideo, -1, -1, &decoder, 0);
        if (vidx_ < 0 || !decoder) {
            err = "the file has no video stream FFmpeg can decode";
            return false;
        }
        const unsigned nb = field<unsigned>(fmt_, ff::kFmtNbStreams);
        void* const* streams = field<void* const*>(fmt_, ff::kFmtStreams);
        if ((unsigned) vidx_ >= nb || !streams || !streams[vidx_] || field<ff::AVRational>(streams[vidx_], ff::kStreamTimeBase).den <= 0) {
            err = f_.version + ": layout check failed";
            return false;
        }
        stream_ = streams[vidx_];
        par_ = field<const ff::AVCodecParameters*>(stream_, ff::kStreamCodecpar);
        ctx_ = f_.avcodec_alloc_context3(decoder);
        pkt_ = f_.av_packet_alloc();
        frame_ = f_.av_frame_alloc();
        if (!ctx_ || !pkt_ || !frame_) {
            err = "FFmpeg is out of memory";
            return false;
        }
        r = f_.avcodec_parameters_to_context(ctx_, par_);
        if (r < 0) {
            err = "FFmpeg cannot set up the decoder: " + f_.error_text(r);
            return false;
        }
        const unsigned hc = std::thread::hardware_concurrency();
        f_.av_dict_set(&opts_, "threads", std::to_string(std::min(8u, std::max(1u, hc))).c_str(), 0);
        r = f_.avcodec_open2(ctx_, decoder, &opts_);
        if (r < 0) {
            err = "FFmpeg cannot open the decoder: " + f_.error_text(r);
            return false;
        }
        return true;
    }

    enum class Step { Frame, End, Error };

    // The next decoded frame (in frame()), the end of the stream, or a decode error (in err).
    Step next(std::string& err) {
        f_.av_frame_unref(frame_);
        for (;;) {
            const int r = f_.avcodec_receive_frame(ctx_, frame_);
            if (r >= 0) return Step::Frame;
            if (r == ff::kErrEof) return Step::End;
            if (r != ff::kErrEagain) {
                err = "FFmpeg cannot decode the video: " + f_.error_text(r);
                return Step::Error;
            }
            if (eof_) return Step::End;
            if (f_.av_read_frame(fmt_, pkt_) < 0) {
                eof_ = true;
                f_.avcodec_send_packet(ctx_, nullptr);   // flush the decoder
                continue;
            }
            if (field<int>(pkt_, ff::kPacketStream) == vidx_) f_.avcodec_send_packet(ctx_, pkt_);   // a damaged packet is skipped
            f_.av_packet_unref(pkt_);
        }
    }

    ff::AVFrame* frame() const { return frame_; }
    const void* stream() const { return stream_; }
    const void* params() const { return par_; }
    const void* format() const { return fmt_; }

private:
    const Ffmpeg& f_;
    ff::AVFormatContext* fmt_ = nullptr;
    ff::AVCodecContext* ctx_ = nullptr;
    ff::AVPacket* pkt_ = nullptr;
    ff::AVFrame* frame_ = nullptr;
    ff::AVDictionary* opts_ = nullptr;
    const void* stream_ = nullptr;
    const ff::AVCodecParameters* par_ = nullptr;
    int vidx_ = -1;
    bool eof_ = false;
};

// Converts decoded frames to RGB on worker threads, each frame stretched to the canvas and written to its slot of `dest`.
class Converter {
public:
    Converter(const Ffmpeg& f, int hardware_threads, int frames, Size canvas, uint8_t* dest) : f_(f), canvas_(canvas), dest_(dest) {
        const int workers = std::clamp(hardware_threads / 4, 1, 8);
        capacity_ = (size_t) workers * 2;
        const int started = std::min(workers, frames);
        for (int i = 0; i < started; ++i) pool_.emplace_back([this] { run(); });
    }
    ~Converter() { finish(); }

    // Queues a frame (taking it over); waits while the queue is full. After an error the frame is dropped.
    void push(ff::AVFrame* frame, int slot, int colorspace, int range) {
        std::unique_lock<std::mutex> lock(m_);
        room_.wait(lock, [&] { return queue_.size() < capacity_ || failed_; });
        if (failed_) {
            lock.unlock();
            f_.av_frame_free(&frame);
            return;
        }
        queue_.push_back({frame, slot, colorspace, range});
        lock.unlock();
        work_.notify_one();
    }

    // Waits for the queued work and stops the workers.
    void finish() {
        {
            std::lock_guard<std::mutex> lock(m_);
            closed_ = true;
        }
        work_.notify_all();
        for (std::thread& t : pool_)
            if (t.joinable()) t.join();
        pool_.clear();
    }

    std::string error() {
        std::lock_guard<std::mutex> lock(m_);
        return error_;
    }

private:
    struct Job {
        ff::AVFrame* frame;
        int slot, colorspace, range;
    };

    struct Worker {
        ff::SwsContext* sws = nullptr;
        int w = 0, h = 0, fmt = -1;
        int cs = -1, range = -1;
    };

    void fail(const std::string& text) {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (error_.empty()) error_ = text;
            failed_ = true;
        }
        room_.notify_all();
    }

    void run() {
        Worker w;
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(m_);
                work_.wait(lock, [&] { return !queue_.empty() || closed_; });
                if (queue_.empty()) break;
                job = queue_.front();
                queue_.pop_front();
            }
            room_.notify_one();
            bool skip;
            {
                std::lock_guard<std::mutex> lock(m_);
                skip = failed_;
            }
            if (!skip) {
                const std::string e = convert(w, job);
                if (!e.empty()) fail(e);
            }
            f_.av_frame_free(&job.frame);
        }
        if (w.sws) f_.sws_freeContext(w.sws);
    }

    std::string convert(Worker& w, const Job& job) {
        const int fw = frame_w(job.frame), fh = frame_h(job.frame), fmt = frame_fmt(job.frame);
        if (fw <= 0 || fh <= 0) return "FFmpeg returned an empty frame";
        if (!w.sws || w.w != fw || w.h != fh || w.fmt != fmt) {
            if (w.sws) f_.sws_freeContext(w.sws);
            w.sws = f_.sws_getContext(fw, fh, fmt, fw, fh, ff::kPixFmtRgb24, ff::kSwsBilinear, nullptr, nullptr, nullptr);
            w.w = fw;
            w.h = fh;
            w.fmt = fmt;
            w.cs = w.range = -1;
            if (!w.sws) return "FFmpeg cannot convert the video's pixel format";
        }
        if (w.cs != job.colorspace || w.range != job.range) {
            int *inv = nullptr, *table = nullptr;
            int src_range = 0, dst_range = 0, brightness = 0, contrast = 0, saturation = 0;
            if (f_.sws_getColorspaceDetails(w.sws, &inv, &src_range, &table, &dst_range, &brightness, &contrast, &saturation) >= 0) {
                if (job.range == ff::kRangeMpeg) src_range = 0;
                else if (job.range == ff::kRangeJpeg) src_range = 1;
                f_.sws_setColorspaceDetails(w.sws, f_.sws_getCoefficients(job.colorspace), src_range, table, dst_range, brightness, contrast, saturation);
            }
            w.cs = job.colorspace;
            w.range = job.range;
        }
        // swscale writes whole blocks of 16 pixels: the destination rows are padded to that, then packed
        const size_t stride = (size_t) ((fw + 15) & ~15) * 3;
        std::vector<uint8_t> rgb(stride * (size_t) fh + 64);
        const uint8_t* src[ff::kDataPointers];
        int src_stride[ff::kDataPointers];
        std::memcpy(src, static_cast<const uint8_t*>(static_cast<const void*>(job.frame)) + ff::kFrameData, sizeof src);
        std::memcpy(src_stride, static_cast<const uint8_t*>(static_cast<const void*>(job.frame)) + ff::kFrameLinesize, sizeof src_stride);
        uint8_t* dst[4] = {rgb.data(), nullptr, nullptr, nullptr};
        const int dst_stride[4] = {(int) stride, 0, 0, 0};
        f_.sws_scale(w.sws, src, src_stride, 0, fh, dst, dst_stride);
        const size_t tight = (size_t) fw * 3;
        if (stride != tight)
            for (int y = 1; y < fh; ++y) std::memmove(rgb.data() + (size_t) y * tight, rgb.data() + (size_t) y * stride, tight);
        Image img;
        img.w = fw;
        img.h = fh;
        img.rgb.assign(rgb.begin(), rgb.begin() + (ptrdiff_t) (tight * (size_t) fh));
        const Image on_canvas = video_frame_to_canvas(img, canvas_);
        std::memcpy(dest_ + (size_t) job.slot * canvas_.w * canvas_.h * 3, on_canvas.rgb.data(), on_canvas.rgb.size());
        return {};
    }

    const Ffmpeg& f_;
    Size canvas_;
    uint8_t* dest_;
    std::mutex m_;
    std::condition_variable work_, room_;
    std::deque<Job> queue_;
    size_t capacity_ = 2;
    bool closed_ = false, failed_ = false;
    std::string error_;
    std::vector<std::thread> pool_;
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// The reader

bool read_video(const std::string& path, const VideoOptions& o, Video& out, std::string& err) {
    err.clear();
    out = Video{};
    std::string why;
    const Ffmpeg* ffm = ffmpeg(why);
    if (!ffm) {
        err = "this process cannot read video: " + why;
        return false;
    }
    const Ffmpeg& F = *ffm;
    Source src(F);
    if (!src.open(path, err)) return false;

    const void* stream = src.stream();
    const void* par = src.params();
    const int pw = field<int>(par, F.abi.par_width), ph = field<int>(par, F.abi.par_height);
    if (pw > 0 && ph > 0 && (int64_t) pw * ph > o.max_frame_pixels) {
        err = too_big_text(pw, ph, o.max_frame_pixels);
        return false;
    }
    const int64_t nb_frames = field<int64_t>(stream, ff::kStreamNbFrames);
    const int64_t stream_duration = field<int64_t>(stream, ff::kStreamDuration);
    const int64_t container_duration = field<int64_t>(src.format(), F.abi.fmt_duration);
    const double avg = ff::q2d(field<ff::AVRational>(stream, ff::kStreamAvgRate));
    const double real = ff::q2d(field<ff::AVRational>(stream, F.abi.stream_rframe));
    const double fps = avg > 0 ? avg : (real > 0 ? real : 24.0);
    double seconds = 0;
    if (stream_duration > 0 && stream_duration != ff::kNoPts) seconds = (double) stream_duration * ff::q2d(field<ff::AVRational>(stream, ff::kStreamTimeBase));
    else if (container_duration > 0 && container_duration != ff::kNoPts) seconds = (double) container_duration / (double) ff::kTimeBase;
    else if (nb_frames > 0) seconds = (double) nb_frames / fps;
    if (seconds > o.max_seconds) {
        err = "the video is " + std::to_string((int64_t) std::ceil(seconds)) + " s long; the limit is " + std::to_string((int64_t) o.max_seconds) + " s";
        return false;
    }
    int64_t total = nb_frames > 0 ? nb_frames : (seconds > 0 ? (int64_t) std::llround(seconds * fps) : 0);
    if (total <= 0) {
        // the container does not say: count the frames by decoding the file once
        Source counter(F);
        if (!counter.open(path, err)) return false;
        int64_t counted = 0;
        for (;;) {
            const Source::Step s = counter.next(err);
            if (s == Source::Step::Error) return false;
            if (s == Source::Step::End) break;
            ++counted;
            if ((int64_t) frame_w(counter.frame()) * frame_h(counter.frame()) > o.max_frame_pixels) {
                err = too_big_text(frame_w(counter.frame()), frame_h(counter.frame()), o.max_frame_pixels);
                return false;
            }
            if (counted > o.max_source_frames) break;
        }
        total = counted;
    }
    if (total <= 0) {
        err = "the video has no frames";
        return false;
    }
    if (total > o.max_source_frames) {
        err = "the video has more than " + std::to_string(o.max_source_frames) + " frames";
        return false;
    }
    out.total = total;
    out.fps = fps;
    out.indices = sample_indices(total, fps, o);
    const int n = (int) out.indices.size();

    std::unique_ptr<Converter> conv;
    size_t kept = 0;
    int64_t decoded = 0;
    const int hw = (int) std::thread::hardware_concurrency();
    while ((int) kept < n && err.empty()) {
        const Source::Step s = src.next(err);
        if (s != Source::Step::Frame) break;
        const int64_t index = decoded++;
        if (index != out.indices[kept]) continue;
        ff::AVFrame* fr = src.frame();
        int w = frame_w(fr), h = frame_h(fr);
        if (kept == 0 && pw > 0 && (w != pw || h != ph)) {
            err = F.version + ": layout check failed";
            break;
        }
        if ((int64_t) w * h > o.max_frame_pixels) {
            err = too_big_text(w, h, o.max_frame_pixels);
            break;
        }
        F.av_frame_apply_cropping(fr, 0);
        w = frame_w(fr);
        h = frame_h(fr);
        if (w <= 0 || h <= 0 || frame_fmt(fr) < 0) {
            err = "FFmpeg returned an empty frame";
            break;
        }
        if ((int64_t) w * h > o.max_frame_pixels) {
            err = too_big_text(w, h, o.max_frame_pixels);
            break;
        }
        if (kept == 0) {
            out.src_w = w;
            out.src_h = h;
            out.canvas = fit_video(n, w, h, o);
            if (out.canvas.w == 0) {
                err = "the video's frames are " + std::to_string(w) + "x" + std::to_string(h) + ", too narrow";
                break;
            }
            const int64_t held = (int64_t) n * out.canvas.w * out.canvas.h;
            if (held > o.max_held_pixels) {
                err = "the video's sampled frames would hold " + std::to_string(held >> 20) + " megapixels; the limit is " + std::to_string(o.max_held_pixels >> 20);
                break;
            }
            out.frames.assign((size_t) held * 3, 0);
            conv.reset(new Converter(F, hw, n, out.canvas, out.frames.data()));
        }
        ff::AVFrame* copy = F.av_frame_clone(fr);
        if (!copy) {
            err = "FFmpeg is out of memory";
            break;
        }
        conv->push(copy, (int) kept, field<int>(copy, F.abi.frame_colorspace), field<int>(copy, F.abi.frame_range));
        ++kept;
    }
    if (conv) {
        conv->finish();
        if (err.empty()) err = conv->error();
    }
    if (!err.empty()) return false;
    if (kept == 0) {
        err = "no frame of the video could be decoded";
        return false;
    }
    // a container that claims more frames than it holds loses the tail
    out.indices.resize(kept);
    out.frames.resize(kept * (size_t) out.canvas.w * out.canvas.h * 3);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// The module's video entry points

int VideoClip::tokens() const {
    int t = 0;
    for (const PreparedPicture& g : groups) t += g.grid.tokens();
    return t;
}

bool decode_video(const std::string& path, const VideoParams& params, VideoClip& out, std::string& err) {
    out = VideoClip{};
    if (!(params.fps > 0 && params.fps <= 60)) {
        err = "a video's fps must be above 0 and at most 60";
        return false;
    }
    if (params.max_frames < params.min_frames || params.max_frames > 768) {
        err = "a video's max_frames must be from 4 to 768";
        return false;
    }
    VideoOptions o;
    o.fps = params.fps;
    o.min_frames = params.min_frames;
    o.max_frames = params.max_frames;
    o.max_tokens = params.max_tokens;
    Video v;
    if (!read_video(path, o, v, err)) return false;
    const Size canvas = v.canvas;
    out.canvas_w = canvas.w;
    out.canvas_h = canvas.h;
    out.src_w = v.src_w;
    out.src_h = v.src_h;
    out.source_frames = v.total;
    out.source_fps = v.fps;
    out.indices = v.indices;
    out.times = group_times(v.indices, v.fps);
    std::vector<float> patches;
    patchify_video(v.frames, (int) v.indices.size(), canvas, Geometry{}, patches);
    std::vector<uint8_t>().swap(v.frames);   // the frames are cut: release them
    const int gx = canvas.w / 32, gy = canvas.h / 32;
    const size_t per_group = (size_t) gx * gy * 4 * 1536;
    const int groups = (int) ((v.indices.size() + 1) / 2);
    out.groups.resize((size_t) groups);
    for (int g = 0; g < groups; ++g) {
        PreparedPicture& p = out.groups[(size_t) g];
        p.grid = {1, gy, gx};
        p.canvas_w = canvas.w;
        p.canvas_h = canvas.h;
        p.src_w = v.src_w;
        p.src_h = v.src_h;
        p.video_group = true;
        p.patches.assign(patches.begin() + (ptrdiff_t) ((size_t) g * per_group), patches.begin() + (ptrdiff_t) ((size_t) (g + 1) * per_group));
    }
    return true;
}

bool decode_video_bytes(const uint8_t* bytes, size_t len, const VideoParams& params, VideoClip& out, std::string& err) {
    static std::atomic<unsigned> counter{0};
#ifndef _WIN32
    char dir[MAX_PATH + 2];
    const DWORD n = GetTempPathA(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH) {
        err = "no temporary directory for the video";
        return false;
    }
    const std::string path = std::string(dir, n) + "bfuzed_video_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(counter++) + ".bin";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes), (std::streamsize) len);
        f.flush();
        if (!f) {
            f.close();
            DeleteFileA(path.c_str());
            err = "cannot write the video to '" + path + "'";
            return false;
        }
    }
    const bool ok = decode_video(path, params, out, err);
    DeleteFileA(path.c_str());
    return ok;
#else
    wchar_t dir[MAX_PATH + 2];
    const DWORD n = GetTempPathW(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH) {
        err = "no temporary directory for the video";
        return false;
    }
    const std::wstring wpath = std::wstring(dir, n) + L"bfuzed_video_" + std::to_wstring(GetCurrentProcessId()) + L"_" + std::to_wstring(counter++) + L".bin";
    auto utf8 = [](const std::wstring& w) {
        const int k = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
        std::string s((size_t) std::max(k, 0), '\0');
        if (k > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), k, nullptr, nullptr);
        return s;
    };
    const std::string path = utf8(wpath);
    {
        std::ofstream f(wpath, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes), (std::streamsize) len);
        f.flush();
        if (!f) {
            f.close();
            DeleteFileW(wpath.c_str());
            err = "cannot write the video to '" + path + "'";
            return false;
        }
    }
    const bool ok = decode_video(path, params, out, err);
    DeleteFileW(wpath.c_str());
    return ok;
#endif
}

}  // namespace bfuzed::vision
