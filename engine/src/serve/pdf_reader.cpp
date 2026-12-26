#include "pdf_reader.hpp"

#include <algorithm>
#include <climits>
#include <cstring>

#include "doc_text.hpp"
#include "serve/base64.hpp"
#include "util/png_writer.hpp"
#include "vision/stb_image.h"

namespace bfuzed {
namespace {
constexpr int kObjImage = 3;
constexpr int kObjForm = 5;
constexpr int kMaxFormDepth = 8;
constexpr long kSearchBudget = 200000;

const char* last_error_text(unsigned long code, std::string& scratch) {
    switch (code) {
        case 0: return "no error";
        case 1: return "unknown error";
        case 2: return "file not found or could not be opened";
        case 3: return "not a PDF or it is damaged";
        case 4: return "password required";
        case 5: return "unsupported security scheme";
        case 6: return "page not found or content error";
        default: scratch = "error " + std::to_string(code); return scratch.c_str();
    }
}

// The search for the largest picture of a page: one budget of visited objects shared by the page and all its forms.
struct PictureSearch {
    const PdfiumApi& api;
    long budget = kSearchBudget;
    PdfiumApi::PageObject best = nullptr;
    uint64_t best_pixels = 0;

    void look_at(PdfiumApi::PageObject obj, int depth) {
        if (!obj) return;
        const int type = api.ObjGetType(obj);
        if (type == kObjImage) {
            unsigned int w = 0, h = 0;
            if (!api.ImageGetPixelSize(obj, &w, &h) || w == 0 || h == 0) return;
            const uint64_t pixels = static_cast<uint64_t>(w) * h;
            if (pixels > best_pixels) {
                best_pixels = pixels;
                best = obj;
            }
        } else if (type == kObjForm && depth < kMaxFormDepth) {
            const int count = api.FormCountObjects(obj);
            for (int k = 0; k < count && budget > 0; ++k) {
                --budget;
                look_at(api.FormGetObject(obj, static_cast<unsigned long>(k)), depth + 1);
            }
        }
    }
};

// The JPEG as stored, when it can go on unchanged: 8-bit baseline / progressive with one or three components.
bool stored_jpeg_ok(const std::vector<uint8_t>& bytes) {
    if (bytes.size() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 || bytes.size() > static_cast<size_t>(INT_MAX)) return false;
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp)) return false;
    if (comp != 1 && comp != 3) return false;
    if (kRejectFourComponentJpeg && jpeg_component_count(bytes.data(), bytes.size()) == 4) return false;
    return true;
}

}  // namespace

PdfReader::~PdfReader() {
    if (doc_) api_.CloseDocument(doc_);
}

PdfReader::Status PdfReader::open(const uint8_t* data, size_t n, std::string& detail) {
    if (n > static_cast<size_t>(INT_MAX)) {
        detail = "the file is too large";
        return Status::Damaged;
    }
    doc_ = api_.LoadMemDocument(data, static_cast<int>(n), "");
    if (!doc_) {
        const unsigned long code = api_.GetLastError();
        if (code == 4) return Status::Password;
        std::string scratch;
        detail = last_error_text(code, scratch);
        return Status::Damaged;
    }
    pages_ = api_.GetPageCount(doc_);
    if (pages_ < 0) {
        api_.CloseDocument(doc_);
        doc_ = nullptr;
        pages_ = 0;
        detail = "the page tree cannot be read";
        return Status::Damaged;
    }
    return Status::Ok;
}

bool PdfReader::page_text(int index, std::string& text, std::string& err) {
    text.clear();
    PdfiumApi::Page page = api_.LoadPage(doc_, index);
    if (!page) {
        err = "the page cannot be loaded";
        return false;
    }
    PdfiumApi::TextPage tp = api_.TextLoadPage(page);
    if (!tp) {
        api_.ClosePage(page);
        err = "the page's text cannot be loaded";
        return false;
    }
    const int n = api_.TextCountChars(tp);
    if (n > 0) {
        std::vector<unsigned short> units(static_cast<size_t>(n) + 1, 0);
        const int got = api_.TextGetText(tp, 0, n, units.data());
        const int limit = std::min(got - 1, n);
        for (int j = 0; j < limit; ++j) {
            const uint32_t u = units[static_cast<size_t>(j)];
            if (u >= 0xD800 && u <= 0xDBFF && j + 1 < limit && units[static_cast<size_t>(j) + 1] >= 0xDC00 && units[static_cast<size_t>(j) + 1] <= 0xDFFF) {
                const uint32_t low = units[static_cast<size_t>(j) + 1];
                doctext::append_utf8(text, 0x10000 + ((u - 0xD800) << 10) + (low - 0xDC00));
                ++j;
            } else if (u >= 0xD800 && u <= 0xDFFF) {
                doctext::append_utf8(text, 0xFFFD);
            } else if (u != 0) {
                doctext::append_utf8(text, u);
            }
        }
    }
    api_.TextClosePage(tp);
    api_.ClosePage(page);
    return true;
}

bool PdfReader::page_image(int index, uint64_t min_pixels, uint64_t max_bytes, std::string& url, std::string& err) {
    url.clear();
    PdfiumApi::Page page = api_.LoadPage(doc_, index);
    if (!page) {
        err = "its image cannot be loaded";
        return false;
    }
    PictureSearch search{api_};
    const int count = api_.PageCountObjects(page);
    for (int i = 0; i < count && search.budget > 0; ++i) {
        --search.budget;
        search.look_at(api_.PageGetObject(page, i), 0);
    }
    if (search.best && search.best_pixels >= min_pixels) {
        PdfiumApi::PageObject obj = search.best;
        bool done = false;
        // a JPEG kept as stored goes on byte for byte
        if (api_.ImageGetFilterCount(obj) == 1) {
            char filter[32] = {};
            api_.ImageGetFilter(obj, 0, filter, 31);
            if (std::strcmp(filter, "DCTDecode") == 0) {
                const unsigned long len = api_.ImageGetDataRaw(obj, nullptr, 0);
                if (len >= 4 && len <= max_bytes) {
                    std::vector<uint8_t> bytes(len);
                    if (api_.ImageGetDataRaw(obj, bytes.data(), len) == len && stored_jpeg_ok(bytes)) {
                        url = "data:image/jpeg;base64," + base64_encode(bytes.data(), bytes.size());
                        done = true;
                    }
                }
            }
        }
        if (!done) {
            PdfiumApi::Bitmap bmp = api_.ImageGetBitmap(obj);
            if (bmp) {
                const int w = api_.BitmapGetWidth(bmp), h = api_.BitmapGetHeight(bmp);
                std::vector<uint8_t> rgb;
                const bool ok = bitmap_to_rgb(api_.BitmapGetBuffer(bmp), w, h, api_.BitmapGetStride(bmp), api_.BitmapGetFormat(bmp), rgb);
                api_.BitmapDestroy(bmp);
                if (ok) url = rgb_to_png_url(std::move(rgb), w, h, max_bytes);
            }
        }
    }
    api_.ClosePage(page);
    return true;
}

int jpeg_component_count(const uint8_t* d, size_t n) {
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return 0;
    size_t i = 2;
    while (i + 3 < n) {
        if (d[i] != 0xFF) {
            ++i;
            continue;
        }
        const uint8_t marker = d[i + 1];
        if (marker == 0xFF) {   // fill byte
            ++i;
            continue;
        }
        if (marker == 0x00 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) {   // markers without a length
            i += 2;
            continue;
        }
        if (marker == 0xD9 || marker == 0xDA) return 0;   // end of image / start of scan before any frame header
        const size_t seg = (static_cast<size_t>(d[i + 2]) << 8) | d[i + 3];
        const bool sof = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (sof) return i + 9 < n ? d[i + 9] : 0;   // marker(2) length(2) precision(1) height(2) width(2) components(1)
        i += 2 + seg;
    }
    return 0;
}

bool bitmap_to_rgb(const void* buffer, int width, int height, int stride, int format, std::vector<uint8_t>& rgb) {
    if (!buffer || width <= 0 || height <= 0 || stride <= 0) return false;
    int bpp = 0;
    switch (format) {
        case 1: bpp = 1; break;
        case 2: bpp = 3; break;
        case 3:
        case 4: bpp = 4; break;
        default: return false;
    }
    if (static_cast<int64_t>(stride) < static_cast<int64_t>(width) * bpp) return false;
    const uint8_t* src = static_cast<const uint8_t*>(buffer);
    rgb.assign(static_cast<size_t>(width) * static_cast<size_t>(height) * 3, 0);
    uint8_t* dst = rgb.data();
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * static_cast<size_t>(stride);
        for (int x = 0; x < width; ++x, dst += 3) {
            const uint8_t* px = row + static_cast<size_t>(x) * static_cast<size_t>(bpp);
            if (format == 1) {
                dst[0] = dst[1] = dst[2] = px[0];
            } else {
                dst[0] = px[2];
                dst[1] = px[1];
                dst[2] = px[0];
                if (format == 4) {
                    const unsigned a = px[3];
                    for (int c = 0; c < 3; ++c) dst[c] = static_cast<uint8_t>((dst[c] * a + 255u * (255u - a) + 127u) / 255u);
                }
            }
        }
    }
    return true;
}

void halve_rgb(const std::vector<uint8_t>& in, int width, int height, std::vector<uint8_t>& out, int& out_width, int& out_height) {
    out_width = std::max(1, width / 2);
    out_height = std::max(1, height / 2);
    out.assign(static_cast<size_t>(out_width) * static_cast<size_t>(out_height) * 3, 0);
    for (int y = 0; y < out_height; ++y) {
        const int y0 = std::min(2 * y, height - 1), y1 = std::min(2 * y + 1, height - 1);
        for (int x = 0; x < out_width; ++x) {
            const int x0 = std::min(2 * x, width - 1), x1 = std::min(2 * x + 1, width - 1);
            for (int c = 0; c < 3; ++c) {
                const auto at = [&](int xx, int yy) { return static_cast<unsigned>(in[(static_cast<size_t>(yy) * static_cast<size_t>(width) + static_cast<size_t>(xx)) * 3 + static_cast<size_t>(c)]); };
                out[(static_cast<size_t>(y) * static_cast<size_t>(out_width) + static_cast<size_t>(x)) * 3 + static_cast<size_t>(c)] =
                    static_cast<uint8_t>((at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1) + 2) / 4);
            }
        }
    }
}

std::string rgb_to_png_url(std::vector<uint8_t> rgb, int width, int height, uint64_t max_bytes) {
    std::vector<uint8_t> png, half;
    for (;;) {
        if (!bz::png::encode(rgb.data(), width, height, 3, png)) return std::string();
        if (png.size() <= max_bytes || (width <= 1 && height <= 1)) return "data:image/png;base64," + base64_encode(png.data(), png.size());
        int nw = 0, nh = 0;
        halve_rgb(rgb, width, height, half, nw, nh);
        rgb.swap(half);
        width = nw;
        height = nh;
    }
}

}  // namespace bfuzed
