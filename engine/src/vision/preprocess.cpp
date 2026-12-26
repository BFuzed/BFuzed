// preprocess.cpp - see preprocess.hpp.
//
// The resample and the size rule use double arithmetic whose results must not change with the compiler's code generation:
// floating-point contraction is switched off for this file.
#pragma fp_contract(off)

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#include "stb_image.h"

#include "preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace bfuzed::vision {
// ---------------------------------------------------------------------------------------------------------------------
// Decoding

bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err, int64_t max_pixels) {
    out = Image{};
    if (data == nullptr || len == 0) {
        err = "empty image";
        return false;
    }
    const int nbytes = (int) std::min<size_t>(len, 0x7fffffffu);
    auto why = [] {
        const char* r = stbi_failure_reason();
        return std::string(r ? r : "");   // the previous engine reports an empty text when the decoder gives no reason (black-box check)
    };
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data, nbytes, &w, &h, &comp) || w <= 0 || h <= 0) {
        err = why();
        return false;
    }
    // the header's claim is checked before the decoder allocates anything
    if (max_pixels <= 0 || (int64_t) w * (int64_t) h > max_pixels) {
        const std::string limit = max_pixels >= (int64_t(1) << 20) ? std::to_string(max_pixels >> 20) + " megapixels" : std::to_string(max_pixels) + " pixels";
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + " pixels; the limit is " + limit;
        return false;
    }
    int w2 = 0, h2 = 0, c2 = 0;
    stbi_uc* px = stbi_load_from_memory(data, nbytes, &w2, &h2, &c2, 3);
    if (!px) {
        err = why();
        return false;
    }
    out.w = w2;
    out.h = h2;
    out.rgb.assign(px, px + (size_t) w2 * (size_t) h2 * 3);
    stbi_image_free(px);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Bicubic resample

namespace {
constexpr double kA = -0.5;
constexpr int kFixedBits = 22;

double cubic_kernel(double x) {
    x = std::fabs(x);
    if (x < 1.0) return ((kA + 2.0) * x - (kA + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * kA;
    return 0.0;
}

// The source samples and 22-bit weights that make each output sample of one axis.
struct AxisTaps {
    int ksize = 0;
    std::vector<int> start, count;
    std::vector<int32_t> weight;   // out * ksize
};

AxisTaps make_taps(int in, int out) {
    AxisTaps t;
    const double scale = (double) in / (double) out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    t.ksize = (int) std::ceil(support) * 2 + 1;
    t.start.resize(out);
    t.count.resize(out);
    t.weight.assign((size_t) out * t.ksize, 0);
    const double ss = 1.0 / fscale;
    std::vector<double> v((size_t) t.ksize);
    for (int o = 0; o < out; ++o) {
        const double center = ((double) o + 0.5) * scale;
        int lo = (int) (center - support + 0.5);
        const int hi = (int) (center + support + 0.5);
        lo = std::max(lo, 0);
        const int cnt = std::max(0, std::min(hi, in) - lo);
        double sum = 0.0;
        for (int i = 0; i < cnt; ++i) {
            v[i] = cubic_kernel(((double) (i + lo) - center + 0.5) * ss);
            sum += v[i];
        }
        int32_t* wrow = &t.weight[(size_t) o * t.ksize];
        for (int i = 0; i < cnt; ++i) {
            const double n = sum != 0.0 ? v[i] / sum : v[i];
            wrow[i] = (int32_t) (n * (double) (1 << kFixedBits) + (n < 0.0 ? -0.5 : 0.5));
        }
        t.start[o] = lo;
        t.count[o] = cnt;
    }
    return t;
}

inline uint8_t clip8(int32_t acc) {
    const int32_t v = acc >> kFixedBits;
    return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v);
}

// Each row from iw to ow columns.
void pass_horizontal(const uint8_t* src, int iw, int ih, uint8_t* dst, int ow, const AxisTaps& t) {
    for (int y = 0; y < ih; ++y) {
        const uint8_t* srow = src + (size_t) y * iw * 3;
        uint8_t* drow = dst + (size_t) y * ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* w = &t.weight[(size_t) x * t.ksize];
            const uint8_t* s = srow + (size_t) t.start[x] * 3;
            int32_t a0 = 1 << (kFixedBits - 1), a1 = a0, a2 = a0;
            for (int i = 0; i < t.count[x]; ++i) {
                a0 += (int32_t) s[i * 3 + 0] * w[i];
                a1 += (int32_t) s[i * 3 + 1] * w[i];
                a2 += (int32_t) s[i * 3 + 2] * w[i];
            }
            drow[x * 3 + 0] = clip8(a0);
            drow[x * 3 + 1] = clip8(a1);
            drow[x * 3 + 2] = clip8(a2);
        }
    }
}

// Each column from ih to oh rows.
void pass_vertical(const uint8_t* src, int iw, uint8_t* dst, int oh, const AxisTaps& t) {
    const size_t rowlen = (size_t) iw * 3;
    std::vector<int32_t> acc(rowlen);
    for (int y = 0; y < oh; ++y) {
        const int32_t* w = &t.weight[(size_t) y * t.ksize];
        std::fill(acc.begin(), acc.end(), 1 << (kFixedBits - 1));
        for (int i = 0; i < t.count[y]; ++i) {
            const uint8_t* s = src + (size_t) (t.start[y] + i) * rowlen;
            const int32_t wi = w[i];
            for (size_t k = 0; k < rowlen; ++k) acc[k] += (int32_t) s[k] * wi;
        }
        uint8_t* d = dst + (size_t) y * rowlen;
        for (size_t k = 0; k < rowlen; ++k) d[k] = clip8(acc[k]);
    }
}

}  // namespace

Image resize_bicubic_to(const Image& src, int w, int h) {
    Image out;
    out.w = w;
    out.h = h;
    if (w <= 0 || h <= 0 || src.w <= 0 || src.h <= 0) {
        out.w = out.h = 0;
        return out;
    }
    const bool dx = w != src.w, dy = h != src.h;
    if (!dx && !dy) {
        out.rgb = src.rgb;
        return out;
    }
    if (dx && dy) {
        const AxisTaps tx = make_taps(src.w, w), ty = make_taps(src.h, h);
        std::vector<uint8_t> mid((size_t) w * src.h * 3);
        pass_horizontal(src.rgb.data(), src.w, src.h, mid.data(), w, tx);
        out.rgb.resize((size_t) w * h * 3);
        pass_vertical(mid.data(), w, out.rgb.data(), h, ty);
    } else if (dx) {
        const AxisTaps tx = make_taps(src.w, w);
        out.rgb.resize((size_t) w * h * 3);
        pass_horizontal(src.rgb.data(), src.w, src.h, out.rgb.data(), w, tx);
    } else {
        const AxisTaps ty = make_taps(src.h, h);
        out.rgb.resize((size_t) w * h * 3);
        pass_vertical(src.rgb.data(), src.w, out.rgb.data(), h, ty);
    }
    return out;
}

Image to_canvas(const Image& src, Size target) { return resize_bicubic_to(src, target.w, target.h); }

// ---------------------------------------------------------------------------------------------------------------------
// The size rule

Size fit_size(int w, int h, const Geometry& g) {
    if (w <= 0 || h <= 0 || g.patch <= 0 || g.merge <= 0 || g.max_tokens <= 0) return {0, 0};
    const int64_t f = (int64_t) g.patch * g.merge;
    const int64_t min_px = (int64_t) std::max(0, g.min_tokens) * f * f;
    const int64_t max_px = (int64_t) g.max_tokens * f * f;
    const double fd = (double) f;
    int64_t wb = (int64_t) std::nearbyint((double) w / fd) * f;
    int64_t hb = (int64_t) std::nearbyint((double) h / fd) * f;
    if (hb * wb > max_px) {
        const double beta = std::sqrt((double) h * (double) w / (double) max_px);
        hb = std::max(f, (int64_t) std::floor((double) h / beta / fd) * f);
        wb = std::max(f, (int64_t) std::floor((double) w / beta / fd) * f);
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt((double) min_px / ((double) h * (double) w));
        hb = (int64_t) std::ceil((double) h * beta / fd) * f;
        wb = (int64_t) std::ceil((double) w * beta / fd) * f;
    }
    hb = std::max(f, hb);
    wb = std::max(f, wb);
    while ((hb / f) * (wb / f) > g.max_tokens) {
        if (hb == f && wb == f) break;
        if (hb == f) {
            wb = std::max(f, (int64_t) g.max_tokens * f);
        } else if (wb == f) {
            hb = std::max(f, (int64_t) g.max_tokens * f);
        } else {
            const double beta = std::sqrt((double) hb * (double) wb / (double) max_px);
            const int64_t h2 = std::max(f, (int64_t) std::floor((double) hb / beta / fd) * f);
            const int64_t w2 = std::max(f, (int64_t) std::floor((double) wb / beta / fd) * f);
            if (h2 == hb && w2 == wb) {
                if (hb > wb) hb -= f;
                else wb -= f;
            } else {
                hb = h2;
                wb = w2;
            }
        }
    }
    return {(int) wb, (int) hb};
}

// ---------------------------------------------------------------------------------------------------------------------
// Normalisation and patches

void normalize_planar(const Image& canvas, std::vector<float>& out) {
    const size_t plane = (size_t) canvas.w * canvas.h;
    out.resize(plane * 3);
    const uint8_t* s = canvas.rgb.data();
    for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c) out[(size_t) c * plane + i] = ((float) s[i * 3 + c] - 127.5f) / 127.5f;
}

void patchify(const std::vector<float>& planar, Size canvas, const Geometry& g, std::vector<float>& out) {
    const int P = g.patch, m = g.merge;
    const int gx = canvas.w / P, gy = canvas.h / P;
    const size_t plane = (size_t) canvas.w * canvas.h;
    const size_t row_len = (size_t) 3 * P * P;
    out.resize((size_t) gx * gy * row_len);
    float* dst = out.data();
    for (int yb = 0; yb < gy; yb += m)
        for (int xb = 0; xb < gx; xb += m)
            for (int dy = 0; dy < m; ++dy)
                for (int dx = 0; dx < m; ++dx) {
                    const int pr = yb + dy, pc = xb + dx;
                    if (pr >= gy || pc >= gx) continue;   // not reachable for the canvases the module makes (multiples of 32)
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky) {
                            const float* s = planar.data() + (size_t) c * plane + (size_t) (pr * P + ky) * canvas.w + (size_t) pc * P;
                            std::memcpy(dst, s, (size_t) P * sizeof(float));
                            dst += P;
                        }
                }
    out.resize((size_t) (dst - out.data()));
}

}  // namespace bfuzed::vision
