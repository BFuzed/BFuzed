// Host side of vision.hpp for pictures. smart_resize, both LANCZOS resizes, the composite, the sampling and the window order are
// checked against transformers, torchvision and Pillow; the resize runs on several threads.
//
// The weights of the resize and the size rule are double arithmetic whose last bit decides: no contraction to fused multiply-adds in this file.
#pragma fp_contract(off)

#include "models/muse/vision/preprocess.hpp"

#include "vision/cpu_parallel.hpp"
#include "vision/stb_image.h"                                 // declarations; vision/preprocess.cpp holds the decoder

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace bfuzed::muse {
int host_threads() { return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 16); }

// ---------------------------------------------------------------- the size rule

// CPython's hash of a tuple of two small ints and the order its set gives four candidates: the release's rule takes the first of equally good grids in that order.
static uint64_t tuple_hash(int64_t a, int64_t b) {
    const uint64_t p1 = 11400714785074694791ull, p2 = 14029467366897019727ull, p5 = 2870177450012600261ull;
    uint64_t acc = p5;
    for (const uint64_t v : {static_cast<uint64_t>(a), static_cast<uint64_t>(b)}) {
        acc += v * p2;
        acc = (acc << 31) | (acc >> 33);
        acc *= p1;
    }
    acc += 2ull ^ (p5 ^ 3527539ull);
    return acc == ~0ull ? 1546275796ull : acc;
}

static std::vector<Cells> python_set(const std::vector<Cells>& items) {
    Cells slot[8];
    bool used[8] = {};
    for (const Cells& c : items) {
        const uint64_t hash = tuple_hash(c.rows, c.cols);
        uint64_t perturb = hash, i = hash & 7;
        while (used[i] && !(slot[i].rows == c.rows && slot[i].cols == c.cols)) {
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & 7;
        }
        used[i] = true;
        slot[i] = c;
    }
    std::vector<Cells> out;
    for (int i = 0; i < 8; ++i) if (used[i]) out.push_back(slot[i]);
    return out;
}

Cells plan_cells(int w, int h, int max_cells, int cell_px) {
    const double cell = cell_px;
    double ih = h / cell, iw = w / cell;
    const double ratio = ih > 0 ? iw / ih : 1.0;
    if (ih * iw > max_cells) {
        ih = std::pow(max_cells / ratio, 0.5);
        iw = ih * ratio;
    }
    const int fh = static_cast<int>(std::floor(ih)), ch = static_cast<int>(std::ceil(ih)), fw = static_cast<int>(std::floor(iw)), cw = static_cast<int>(std::ceil(iw));
    std::vector<Cells> ok;
    for (const Cells& c : python_set({{fh, fw}, {fh, cw}, {ch, fw}, {ch, cw}}))
        if (c.rows >= 1 && c.cols >= 1 && static_cast<int64_t>(c.rows) * c.cols <= max_cells) ok.push_back(c);
    if (ok.empty()) ok.push_back({std::max(1, static_cast<int>(std::nearbyint(ih))), std::max(1, static_cast<int>(std::nearbyint(iw)))});
    const double want = static_cast<double>(h) / static_cast<double>(w);
    const auto off = [&](const Cells& c) { return std::fabs(static_cast<double>(c.rows) / c.cols - want); };
    return *std::min_element(ok.begin(), ok.end(), [&](const Cells& a, const Cells& b) { return off(a) < off(b); });
}

Cells plan_image(int w, int h) { return plan_cells(w, h, kMaxImageCells, kImageCell); }
Cells plan_video(int w, int h) { return plan_cells(w, h, kMaxGroupCells, kVideoCell); }

// ---------------------------------------------------------------- decoding

// The orientation in a TIFF block (what EXIF is): entry 0x0112 of its first directory.
static int tiff_orientation(const uint8_t* p, size_t n) {
    if (n < 8 || !((p[0] == 'I' && p[1] == 'I') || (p[0] == 'M' && p[1] == 'M'))) return 1;
    const bool le = p[0] == 'I';
    const auto u16 = [&](size_t at) { return static_cast<uint32_t>(le ? p[at] | p[at + 1] << 8 : p[at] << 8 | p[at + 1]); };
    const auto u32 = [&](size_t at) { return le ? u16(at) | u16(at + 2) << 16 : u16(at) << 16 | u16(at + 2); };
    const size_t dir = u32(4);
    if (u16(2) != 42 || dir > n - 2) return 1;
    for (size_t i = 0, count = u16(dir); i < count; ++i) {
        const size_t e = dir + 2 + 12 * i;
        if (e + 12 > n) break;
        if (u16(e) == 0x0112) {
            const uint32_t v = u16(e + 8);
            return v >= 1 && v <= 8 ? static_cast<int>(v) : 1;
        }
    }
    return 1;
}

int exif_orientation(const uint8_t* d, size_t n) {
    static constexpr uint8_t png[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (n > 12 && d[0] == 0xFF && d[1] == 0xD8) {             // JPEG: the segments before the picture data
        for (size_t at = 2; at + 4 <= n && d[at] == 0xFF;) {
            const uint8_t m = d[at + 1];
            if (m == 0xFF) { ++at; continue; }                // fill bytes
            if (m == 0xDA || m == 0xD9) break;
            if (m == 0x01 || (m >= 0xD0 && m <= 0xD7)) { at += 2; continue; }
            const size_t len = static_cast<size_t>(d[at + 2]) << 8 | d[at + 3];
            if (len < 2 || at + 2 + len > n) break;
            if (m == 0xE1 && len >= 8 && std::memcmp(d + at + 4, "Exif\0\0", 6) == 0) return tiff_orientation(d + at + 10, len - 8);
            at += 2 + len;
        }
    } else if (n > 33 && std::memcmp(d, png, 8) == 0) {
        for (size_t at = 8; at + 12 <= n;) {
            const size_t len = static_cast<size_t>(d[at]) << 24 | static_cast<size_t>(d[at + 1]) << 16 | static_cast<size_t>(d[at + 2]) << 8 | d[at + 3];
            if (len > n - at - 12) break;
            if (std::memcmp(d + at + 4, "eXIf", 4) == 0) return tiff_orientation(d + at + 8, len);
            at += 12 + len;
        }
    } else if (n > 12 && std::memcmp(d, "RIFF", 4) == 0 && std::memcmp(d + 8, "WEBP", 4) == 0) {
        for (size_t at = 12; at + 8 <= n;) {
            const size_t len = static_cast<size_t>(d[at + 4]) | static_cast<size_t>(d[at + 5]) << 8 | static_cast<size_t>(d[at + 6]) << 16 | static_cast<size_t>(d[at + 7]) << 24;
            if (len > n - at - 8) break;
            if (std::memcmp(d + at, "EXIF", 4) == 0) {
                const size_t skip = len > 6 && std::memcmp(d + at + 8, "Exif\0\0", 6) == 0 ? 6 : 0;
                return tiff_orientation(d + at + 8 + skip, len - skip);
            }
            at += 8 + len + (len & 1);
        }
    }
    return tiff_orientation(d, n);                            // a TIFF file is itself such a block
}

Image turned(Image src, int o) {
    if (o < 2 || o > 8) return src;
    const int w = src.w, h = src.h;
    Image out;
    out.w = o >= 5 ? h : w;
    out.h = o >= 5 ? w : h;
    out.rgb.resize(src.rgb.size());
    for (int y = 0; y < out.h; ++y)
        for (int x = 0; x < out.w; ++x) {
            int sx = 0, sy = 0;
            switch (o) {
                case 2: sx = w - 1 - x; sy = y; break;
                case 3: sx = w - 1 - x; sy = h - 1 - y; break;
                case 4: sx = x; sy = h - 1 - y; break;
                case 5: sx = y; sy = x; break;
                case 6: sx = y; sy = h - 1 - x; break;
                case 7: sx = w - 1 - y; sy = h - 1 - x; break;
                case 8: sx = w - 1 - y; sy = x; break;
            }
            std::memcpy(&out.rgb[(static_cast<size_t>(y) * out.w + x) * 3], &src.rgb[(static_cast<size_t>(sy) * w + sx) * 3], 3);
        }
    return out;
}

Image over_white(const uint8_t* rgba, int w, int h) {
    Image out;
    out.w = w;
    out.h = h;
    out.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0, n = static_cast<size_t>(w) * h; i < n; ++i) {
        const uint32_t a = rgba[i * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            uint32_t t = rgba[i * 4 + c];
            if (a == 0) t = 255;
            else if (a < 255) {
                t = t * a * 128u + 255u * (255u - a) * 128u + (0x80u << 7);
                t = (((t >> 8) + t) >> 8) >> 7;
            }
            out.rgb[i * 3 + c] = static_cast<uint8_t>(t);
        }
    }
    return out;
}

bool decode_upright(const uint8_t* data, size_t len, Image& out, std::string& err) {
    const int bytes = static_cast<int>(std::min<size_t>(len, 0x7FFFFFFFu));
    int w = 0, h = 0, comp = 0;
    if (!data || !len || !stbi_info_from_memory(data, bytes, &w, &h, &comp)) return decode_by_ffmpeg(data, len, out, err);
    if (static_cast<int64_t>(w) * h > vision::kMaxImagePixels) {
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + " pixels; the limit is " + std::to_string(vision::kMaxImagePixels >> 20) + " megapixels";
        return false;
    }
    const bool jpeg = data[0] == 0xFF && data[1] == 0xD8;     // no transparency
    stbi_uc* px = stbi_load_from_memory(data, bytes, &w, &h, &comp, jpeg ? 3 : 4);
    if (!px) {
        const char* why = stbi_failure_reason();
        err = std::string("the image cannot be decoded") + (why ? std::string(": ") + why : "");
        return false;
    }
    Image img;
    if (jpeg) {
        img.w = w;
        img.h = h;
        img.rgb.assign(px, px + static_cast<size_t>(w) * h * 3);
    } else {
        img = over_white(px, w, h);
    }
    stbi_image_free(px);
    out = turned(std::move(img), exif_orientation(data, len));
    return true;
}

// ---------------------------------------------------------------- the resize

struct Axis {                                                 // the source samples and integer weights of every output sample of one axis
    std::vector<int> start, count;
    std::vector<int32_t> w;                                   // [out][taps]
    int taps = 0, bits = 0;
};

static double lanczos3(double x) {
    if (!(-3.0 <= x && x < 3.0)) return 0.0;
    const auto sinc = [](double v) {
        if (v == 0.0) return 1.0;
        v *= 3.14159265358979323846;
        return std::sin(v) / v;
    };
    return sinc(x) * sinc(x / 3.0);
}

static Axis make_axis(int in, int out, Lanczos kind) {
    Axis a;
    const double scale = static_cast<double>(in) / static_cast<double>(out), support = scale >= 1.0 ? 3.0 * scale : 3.0, inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    a.taps = static_cast<int>(std::ceil(support)) * 2 + 1;
    std::vector<double> wd(static_cast<size_t>(out) * a.taps, 0.0);
    a.start.resize(out);
    a.count.resize(out);
    double top = 0.0;
    for (int i = 0; i < out; ++i) {
        const double c = scale * (i + 0.5);
        const int lo = std::max(static_cast<int>(c - support + 0.5), 0), hi = std::min(static_cast<int>(c + support + 0.5), in), n = std::min(hi - lo, a.taps);
        double* w = &wd[static_cast<size_t>(i) * a.taps];
        double total = 0.0;
        for (int j = 0; j < n; ++j) total += w[j] = lanczos3((j + lo - c + 0.5) * inv);
        for (int j = 0; j < n; ++j) {
            if (total != 0.0) w[j] /= total;
            top = std::max(top, w[j]);
        }
        a.start[i] = lo;
        a.count[i] = n;
    }
    a.bits = 22;                                              // Pillow's
    if (kind == Lanczos::Torchvision)                         // the most bits with which the largest weight, doubled, still fits 16
        for (a.bits = 0; a.bits < 22; ++a.bits)
            if (static_cast<int>(0.5 + top * static_cast<double>(1 << (a.bits + 1))) >= (1 << 15)) break;
    a.w.resize(wd.size());
    const double one = static_cast<double>(1u << a.bits);
    for (size_t i = 0; i < wd.size(); ++i) a.w[i] = static_cast<int32_t>(wd[i] < 0 ? -0.5 + wd[i] * one : 0.5 + wd[i] * one);
    return a;
}

static uint8_t clip8(int32_t v, int bits) {
    v >>= bits;
    return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
}

Image resize_lanczos(const Image& src, int ow, int oh, Lanczos kind, int threads) {
    if (ow == src.w && oh == src.h) return src;
    if (static_cast<int64_t>(ow) * oh < (1 << 16)) threads = 1;
    Image mid;
    const Image* cur = &src;
    if (ow != src.w) {
        const Axis ax = make_axis(src.w, ow, kind);
        mid.w = ow;
        mid.h = src.h;
        mid.rgb.resize(static_cast<size_t>(ow) * src.h * 3);
        vision::parallel_items(threads, (src.h + 15) / 16, [&](long long b) {
            for (int y = static_cast<int>(b) * 16; y < std::min(src.h, static_cast<int>(b) * 16 + 16); ++y) {
                const uint8_t* row = &src.rgb[static_cast<size_t>(y) * src.w * 3];
                uint8_t* d = &mid.rgb[static_cast<size_t>(y) * ow * 3];
                for (int x = 0; x < ow; ++x, d += 3) {
                    const int32_t* w = &ax.w[static_cast<size_t>(x) * ax.taps];
                    const uint8_t* s = row + static_cast<size_t>(ax.start[x]) * 3;
                    int32_t r = 1 << (ax.bits - 1), g = r, bl = r;
                    for (int k = 0; k < ax.count[x]; ++k, s += 3) {
                        r += s[0] * w[k];
                        g += s[1] * w[k];
                        bl += s[2] * w[k];
                    }
                    d[0] = clip8(r, ax.bits);
                    d[1] = clip8(g, ax.bits);
                    d[2] = clip8(bl, ax.bits);
                }
            }
        });
        cur = &mid;
    }
    if (oh == cur->h) return mid;
    const Axis ay = make_axis(cur->h, oh, kind);
    Image out;
    out.w = cur->w;
    out.h = oh;
    const size_t line = static_cast<size_t>(cur->w) * 3;
    out.rgb.resize(line * oh);
    vision::parallel_items(threads, (oh + 15) / 16, [&](long long b) {
        std::vector<int32_t> acc(line);
        for (int y = static_cast<int>(b) * 16; y < std::min(oh, static_cast<int>(b) * 16 + 16); ++y) {
            const int32_t* w = &ay.w[static_cast<size_t>(y) * ay.taps];
            std::fill(acc.begin(), acc.end(), 1 << (ay.bits - 1));
            for (int k = 0; k < ay.count[y]; ++k) {
                const uint8_t* s = &cur->rgb[(static_cast<size_t>(ay.start[y]) + k) * line];
                const int32_t wk = w[k];
                for (size_t i = 0; i < line; ++i) acc[i] += s[i] * wk;
            }
            uint8_t* d = &out.rgb[static_cast<size_t>(y) * line];
            for (size_t i = 0; i < line; ++i) d[i] = clip8(acc[i], ay.bits);
        }
    });
    return out;
}

// ---------------------------------------------------------------- pictures

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint64_t media_hash(const MediaFrames& p) {
    uint64_t h = mix64((static_cast<uint64_t>(p.rows) << 32 | static_cast<uint32_t>(p.cols)) * 2 + (p.video ? 1 : 0) + 0x9E3779B97F4A7C15ull);
    for (const std::vector<uint8_t>* f : {&p.a, &p.b}) {
        size_t i = 0;
        for (; i + 8 <= f->size(); i += 8) {
            uint64_t v;
            std::memcpy(&v, f->data() + i, 8);
            h = (h ^ v) * 0x9FB21C651E98DF25ull;
            h ^= h >> 29;
        }
        uint64_t tail = 0;
        std::memcpy(&tail, f->data() + i, f->size() - i);
        h = mix64((h ^ tail) * 0x9FB21C651E98DF25ull + f->size());
    }
    return h;
}

bool prepare_image(const uint8_t* data, size_t len, MediaFrames& out, std::string& err) {
    out = MediaFrames{};
    Image img;
    if (!decode_upright(data, len, img, err)) return false;
    const Cells c = plan_image(img.w, img.h);
    out.rows = c.rows;
    out.cols = c.cols;
    out.a = resize_lanczos(img, out.width(), out.height(), Lanczos::Torchvision, host_threads()).rgb;
    out.hash = media_hash(out);
    return true;
}

void patch_rows(const MediaFrames& p, std::vector<float>& out) {
    constexpr int P = 14;
    const int w = p.width(), gh = p.height() / P, gw = w / P;
    out.resize(static_cast<size_t>(gh) * gw * 2 * 3 * P * P);
    float* o = out.data();
    for (int py = 0; py < gh; ++py)
        for (int px = 0; px < gw; ++px)
            for (int t = 0; t < 2; ++t) {
                const std::vector<uint8_t>& f = t && !p.b.empty() ? p.b : p.a;
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < P; ++y)
                        for (int x = 0; x < P; ++x) *o++ = (static_cast<float>(f[(static_cast<size_t>(py * P + y) * w + px * P + x) * 3 + c]) - 127.5f) / 127.5f;
            }
}

void window_order(int gh, int gw, std::vector<int32_t>& order, std::vector<int>& windows) {
    constexpr int side = 32;
    order.clear();
    windows.clear();
    for (int wy = 0; wy < gh; wy += side)
        for (int wx = 0; wx < gw; wx += side) {
            const size_t before = order.size();
            for (int y = wy; y < std::min(gh, wy + side); ++y)
                for (int x = wx; x < std::min(gw, wx + side); ++x) order.push_back(y * gw + x);
            windows.push_back(static_cast<int>(order.size() - before));
        }
}

// ---------------------------------------------------------------- video: which frames, and the text around them

std::vector<int64_t> sample_frames(int64_t total, double source_fps, double fps, int max_frames) {
    if (source_fps <= 0) source_fps = 24;
    int64_t n = std::min<int64_t>({static_cast<int64_t>(total * fps / source_fps), static_cast<int64_t>(max_frames), total});
    n = std::min(std::max<int64_t>(2, n / 2 * 2), total);
    std::vector<int64_t> idx;
    if (n <= 0) return idx;
    // torch.linspace(0, total - 1, n) in double, truncated: the first half counted from the start, the second from the end
    const double end = static_cast<double>(total - 1), step = n > 1 ? end / static_cast<double>(n - 1) : 0.0;
    for (int64_t i = 0; i < n; ++i) idx.push_back(static_cast<int64_t>(i < n / 2 ? step * static_cast<double>(i) : end - step * static_cast<double>(n - 1 - i)));
    return idx;
}

}  // namespace bfuzed::muse
