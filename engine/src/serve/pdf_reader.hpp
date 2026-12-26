#pragma once
// One PDF opened through PDFium: the text of a page and the main picture of a page. The caller holds pdfium_lock() for as long as a
// reader exists, and keeps the bytes it was opened on alive until the reader is gone.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pdfium_loader.hpp"

namespace bfuzed {
// true: a JPEG that stores four components (CMYK / YCCK) goes through PDFium's own decoding and becomes a PNG. The previous engine handed
// such a picture on as the JPEG (black-box comparison), so this stays false.
constexpr bool kRejectFourComponentJpeg = false;

class PdfReader {
public:
    enum class Status { Ok, Password, Damaged };

    explicit PdfReader(const PdfiumApi& api) : api_(api) {}
    ~PdfReader();
    PdfReader(const PdfReader&) = delete;
    PdfReader& operator=(const PdfReader&) = delete;

    // Opens the PDF (an empty password is given, so a file only its owner password protects opens). On Damaged, `detail` says why.
    Status open(const uint8_t* data, size_t n, std::string& detail);
    int page_count() const { return pages_; }

    // The text of a page (0-based) as PDFium reports it, UTF-8. False with the reason in `err`.
    bool page_text(int index, std::string& text, std::string& err);

    // The main picture of a page (its largest image object, forms searched to a depth of 8) as a data: URL in `url`, which stays empty
    // when the page has none that qualifies. A picture is considered when it has at least `min_pixels` pixels; a stored JPEG goes
    // as it is when it fits `max_bytes`, anything else is turned into a PNG (halved until it fits). False only when the page cannot be loaded.
    bool page_image(int index, uint64_t min_pixels, uint64_t max_bytes, std::string& url, std::string& err);

private:
    const PdfiumApi& api_;
    PdfiumApi::Doc doc_ = nullptr;
    int pages_ = 0;
};

// ---- pieces of the picture path ----

// Number of components a JPEG's frame header declares, or 0 when no frame header is found.
int jpeg_component_count(const uint8_t* data, size_t n);

// An 8-bit bitmap of PDFium (format 1 gray, 2 BGR, 3 BGRx, 4 BGRA with its alpha composed over white) as packed RGB.
// False for a null buffer, a size or stride that is not positive, an unknown format or a stride shorter than a row.
bool bitmap_to_rgb(const void* buffer, int width, int height, int stride, int format, std::vector<uint8_t>& rgb);

// Half the size in each direction (at least 1): every output value is (sum of the 4 source values + 2) / 4, coordinates clamped.
void halve_rgb(const std::vector<uint8_t>& in, int width, int height, std::vector<uint8_t>& out, int& out_width, int& out_height);

// "data:image/png;base64,..." of the RGB picture, halved until the PNG is no longer than `max_bytes` (or the picture is 1 x 1).
// Empty when the PNG cannot be made.
std::string rgb_to_png_url(std::vector<uint8_t> rgb, int width, int height, uint64_t max_bytes);

}  // namespace bfuzed
