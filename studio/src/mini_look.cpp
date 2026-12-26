#include "mini_look.hpp"

#include <algorithm>
#include <cmath>
#include <cwctype>

#include "../res/resource.h"

namespace bfuzed::studio {
namespace {
using draw::Font;
using draw::Stop;
using draw::Track;

constexpr float kWide = 352;                                  // of all forms
constexpr float kNear = .44f, kTip = 31;                      // medium and large: how close one looks at the engine, and how much of each cap is seen
constexpr float kCut = 270 * kNear - kTip, kFar = kWide + kCut - 800 * kNear;                         // where the left and the right half of the symbol begin
constexpr float kHigh = 139 * kNear;                          // the axis of the glass
constexpr float kGlassHigh = 110, kCaps = 124;                // of the engine in them, and of the pictures of it that are kept
constexpr float kRow = 25, kRowsHigh = 84;                    // a request, all of them
constexpr float kLeft = 16, kRight = kWide - 16;
constexpr unsigned kGlassQuiet = 0xb09a82, kGlassDim = 0xcdbca7;
constexpr draw::Words kCapName = {.font = Font::Strong, .size = 12.5f}, kCapSum = {.font = Font::FigureStrong, .size = 13}, kCapUnit = {.font = Font::Strong, .size = 11};               // on the steel ends
constexpr float kSmall = 40.f / 28, kSmallFar = kWide - 80 * kSmall, kSmallGlass = 40.f / 278;
constexpr int kSeconds = 150;                                 // of work in the glass

constexpr Stop kTube[] = {{0, 0xefe9e6}, {.012f, 0xa9a19d}, {.05f, 0x6b6461}, {.112f, 0x332e2c}, {.118f, 0x7d7672}, {.13f, 0x2b2522}, {.3f, 0x150f0c}, {.55f, 0x0a0604}, {.76f, 0x1a1411}, {.9f, 0x4b4441}, {.935f, 0xb9b2ae}, {.95f, 0x4e4645}, {.985f, 0x5a5354}, {1, 0x8b8385}};

// The two caps of the symbol, 800 x 278 units.
constexpr const char* kPlateL = "M110 7C92 9 76 25 66 37.6C57 52 50.6 70 49.7 91.4C56 86.5 66 83.9 79.8 83.9H195.5C205 64 219 40 230.4 26.8C237 18 243 11.5 249.3 7Z";
constexpr const char* kMouthL = "M249.3 7C252 6 254 6 255.6 6.2C263 8 268.5 17 269.9 29.5L257.3 30.1C240 36 226 55 208 91.5L195.5 83.2C205 64 219 40 230.4 26.8C237 18 243 11.5 249.3 7Z";
constexpr const char* kArmL = "M103.2 125.6H254.6L231.3 164H76.2L87 139.8C90.5 131 95 125.6 103.2 125.6Z";
constexpr const char* kPlateR = "M563 9.5H700.3C722 10 738 28 747 46.6C752 60 755 74 757 86.9H616.9C604 58 590 34 576.6 20.6C572 15.5 568 12 563 9.5Z";
constexpr const char* kMouthR = "M563 9.2C560 8 558 8 556.8 8C549 11 544 19 543.4 29.5L556.8 30.8C576 38 592 60 608.9 92L616.9 86C604 58 590 34 576.6 20.6C572 15.5 568 12 563 9.2Z";
constexpr const char* kArmR = "M587.3 125.5H747.8L732.6 153.3C729 160 724 162.4 716.4 162.4L564.9 164Z";
constexpr const char* kLowR = "M615.5 202.6H740C745 202.4 750 202.2 754.1 201.2C752 222 743 244 724 262C716 268 708 270.4 700 270.4H560C580 258 600 232 615.5 202.6Z";
constexpr const char* kMouthLowR = "M607.9 198.1L615.5 202.6C600 232 580 258 560 270.4C552 268 547.5 261 546.7 251.7L555 253.7C576 247 592 226 607.9 198.1Z";
// where light catches their edges: always, and when they are lit
constexpr const char *kRimsL = "M79.8 84H195.5M103.2 125.6H254M110 7.6H246", *kRimsR = "M617 86.5H757M587.3 125.5H747.8M563 9.8H700";
constexpr const char *kLitL1 = "M208 91.5C226 55 240 36 257.3 30.1", *kLitL2 = "M150 164H231.3L254.6 125.6", *kLitR1 = "M577 21C590 34 604 58 616.9 86", *kLitR2 = "M660 125.5H587.3L564.9 164H660", *kLitR3 = "M680 202.6H615.5C600 232 580 258 560 270.4";

// The same for the small form, 80 x 28 units, and the holes behind them.
constexpr const char* kCapL = "M11 .6C8.6 .8 6.6 2.6 4.4 5C2.2 7.4 .7 10.8 .7 14.4C.8 18 3 21 4.7 23.3V11.7C4.7 9.4 6 8.4 8 8.4H19.5C20.5 6.4 22 4 23 2.7C23.7 1.8 24.3 1.1 25 .6ZM10.3 12.5H25.5L23.2 16.4H16C15.2 16.4 14.9 16.8 14.6 17.5L10.4 27.1C8.8 26.8 7 25.6 5.5 24C6.1 21.8 6.8 19 7.6 16.5L8.7 14C9 13 9.5 12.5 10.3 12.5Z";
constexpr const char* kCapR = "M56.3 .9H70C75 1 79.3 7 79.3 14C79.3 21 75 27.1 70 27.1H56C58 25.8 60 23.2 61.5 20.2H71.3C74.4 20.2 76.2 17.6 76.2 14.4C76.2 11.2 74.4 8.7 71.3 8.7H61.7C60.4 5.8 59 3.4 57.6 2ZM58.7 12.5H74.7L73.2 15.2C72.9 15.9 72.4 16.2 71.7 16.2L56.5 16.4Z";
constexpr const char *kHoleL = "M11 .6C4 1.4 .7 9 .7 14.4C.8 20 6 26.6 10.4 27.1H13L20.8 9.2L25.5 2.9V.6Z", *kHoleR = "M57 .9H70C75 1 79.3 7 79.3 14C79.3 21 75 27.1 70 27.1H56L54.6 25.1L60.8 19.8V9.2L54.3 3Z";
constexpr const char* kLitSmall = "M27.8 3.6C24 5 22 8 20.5 9.4M23.2 16.4L25.5 12.5";

// The signs of the quiet keys, 20 x 20 units.
constexpr const char *kPinHead = "M12.3 2.6L17.4 7.7L14.6 8.6L11.6 11.6L11 15L5 9L8.4 8.4L11.4 5.4Z", *kPinTip = "M8 12L3 17";
constexpr const char* kOpen = "M11.6 2.9H17.1V8.4M17.1 2.9L9.6 10.4M8.5 4.5H4.9A2 2 0 0 0 2.9 6.5V15.1A2 2 0 0 0 4.9 17.1H13.5A2 2 0 0 0 15.5 15.1V11.5";
constexpr const char* kClose = "M4.8 4.8L15.2 15.2M15.2 4.8L4.8 15.2";
constexpr const char *kRays = "M10 1.9V3.7M10 16.3V18.1M1.9 10H3.7M16.3 10H18.1M4.3 4.3L5.5 5.5M14.5 14.5L15.7 15.7M15.7 4.3L14.5 5.5M5.5 14.5L4.3 15.7", *kMoon = "M16.7 12A7.1 7.1 0 0 1 8 3.3A7.1 7.1 0 1 0 16.7 12Z";

bool comes(const MiniSays& s) { return s.state == State::Loading || s.state == State::Updating || s.downloading; }
bool has_figure(const std::wstring& s) { return std::any_of(s.begin(), s.end(), [](wchar_t c) { return std::iswdigit(c); }); }

// Where a picture that is kept begins, so that it lies on whole dots at every scale of Windows.
float whole(float y) { return std::floor(y / 4) * 4; }

constexpr int kSide = 224;
constexpr float kUnits = 75;                                  // as wide as that in the picture
int grain_side(float scale) { return std::clamp(static_cast<int>(std::lround(kUnits * scale)), 16, kSide); }

// White dots of six strengths, 224 x 224, that make steel of a grey face. Brought to the size they have on this screen, each one the mean of those it stands for.
std::vector<unsigned> grain(float scale) {
    const HBITMAP b = static_cast<HBITMAP>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDB_SATIN), IMAGE_BITMAP, 0, 0, LR_CREATEDIBSECTION));
    if (!b) return {};
    std::vector<unsigned> from(kSide * kSide);
    BITMAPINFO i{};
    i.bmiHeader = {sizeof(BITMAPINFOHEADER), kSide, -kSide, 1, 32, BI_RGB, 0, 0, 0, 0, 0};
    const HDC dc = GetDC(nullptr);
    const int read = GetDIBits(dc, b, 0, kSide, from.data(), &i, DIB_RGB_COLORS);
    ReleaseDC(nullptr, dc);
    DeleteObject(b);
    if (read != kSide) return {};
    const int side = grain_side(scale);
    std::vector<unsigned> to(static_cast<size_t>(side) * static_cast<size_t>(side));
    const auto edge = [side](int n) { return static_cast<float>(n) * kSide / static_cast<float>(side); };
    const auto mean = [&](int x, int y) {
        const float x0 = edge(x), x1 = edge(x + 1), y0 = edge(y), y1 = edge(y + 1);
        float sum = 0;
        for (int v = static_cast<int>(y0); v < std::min(kSide, static_cast<int>(std::ceil(y1))); ++v)
            for (int u = static_cast<int>(x0); u < std::min(kSide, static_cast<int>(std::ceil(x1))); ++u)
                sum += static_cast<float>(from[static_cast<size_t>(v) * kSide + static_cast<size_t>(u)] & 255) * (std::min(x1, static_cast<float>(u + 1)) - std::max(x0, static_cast<float>(u))) * (std::min(y1, static_cast<float>(v + 1)) - std::max(y0, static_cast<float>(v)));
        return static_cast<unsigned>(std::lround(sum / ((x1 - x0) * (y1 - y0))));
    };
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) to[static_cast<size_t>(y) * static_cast<size_t>(side) + static_cast<size_t>(x)] = mean(x, y) * 0x01010101u;
    return to;
}

ComPtr<ID2D1BitmapBrush> satin(ID2D1RenderTarget* rt, float scale, const std::vector<unsigned>& of) {
    ComPtr<ID2D1BitmapBrush> brush;
    ComPtr<ID2D1Bitmap> bitmap;
    const UINT32 n = static_cast<UINT32>(grain_side(scale));
    if (of.empty() || FAILED(rt->CreateBitmap({n, n}, of.data(), n * 4, D2D1::BitmapProperties({DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED}, 96 * scale, 96 * scale), &bitmap))) return brush;
    rt->CreateBitmapBrush(bitmap.Get(), D2D1::BitmapBrushProperties(D2D1_EXTEND_MODE_WRAP, D2D1_EXTEND_MODE_WRAP, D2D1_BITMAP_INTERPOLATION_MODE_LINEAR), &brush);
    return brush;
}

}  // namespace

D2D1_SIZE_F MiniPicture::size(MiniForm f, size_t cards) {
    const float more = static_cast<float>(std::max<size_t>(1, cards) - 1);
    return {kWide, f == MiniForm::Small ? 40 : f == MiniForm::Medium ? 267 + 30 * more : 468 + 56 * more};
}
SIZE MiniPicture::dots(MiniForm f, size_t cards, float scale) {
    const D2D1_SIZE_F s = size(f, cards);
    return {static_cast<LONG>(std::lround(s.width * scale)), static_cast<LONG>(std::lround(s.height * scale))};
}

float MiniPicture::shine(const MiniSays& s) {
    if (comes(s)) return .22f + .6f * s.done;
    return s.state == State::Working ? 1 : s.state == State::Ready ? .42f : s.state == State::Unloading ? .3f : 0.f;
}

void MiniPicture::let_go() {
    ground_.Reset();
    caps_.Reset();
    lit_.Reset();
    wires_.Reset();
    bars_.clear();
    channels_.Reset();
    satin_.Reset();
    grain_ = {};
    broken_ = false;
    of_ = nullptr;
    pen_.let_go();
}

MiniPicture::Spot MiniPicture::at(float x, float y, bool inside) const {
    for (const Spot s : {Sun, Pin, Open, Close, Key}) {
        if (s != Key && !inside && (s != Sun || form_ == MiniForm::Small)) continue;
        const D2D1_RECT_F r = place(s);
        if (x >= r.left && x < r.right && y >= r.top && y < r.bottom) return s;
    }
    return None;
}

D2D1_RECT_F MiniPicture::place(Spot s) const {
    if (s == Key) return key_;
    if (s == None) return {};
    const float x = s == Sun ? quiet_x_ : quiet_x_ - 82 + 25 * static_cast<float>(s - Pin);
    return {x, quiet_y_, x + 22, quiet_y_ + 21};
}

// ---------------------------------------------------------------------------------------------------------------- what stays

void MiniPicture::steel(const char* shape, float x, float k, float y0, float y1, Fade light, float satin) {
    const Pen::Moved here(pen_, x, 0, k);
    ID2D1PathGeometry* const g = pen_.path(shape);
    pen_.rt->FillGeometry(g, pen_.down(y0, y1, light).Get());
    if (!satin_ || satin <= 0) return;
    satin_->SetTransform(D2D1::Matrix3x2F::Scale(1 / k, 1 / k));                                      // its dots do not grow with the shape
    satin_->SetOpacity(satin);
    pen_.rt->FillGeometry(g, satin_.Get());
}

// Amber light along an edge: a wide faint stroke, a narrower one, a thin bright one.
void MiniPicture::glow(const char* shape, float x, float k, float width) {
    const Pen::Moved here(pen_, x, 0, k);
    ID2D1PathGeometry* const g = pen_.path(shape, false);
    pen_.stroke(g, pen_.ink(0xff9a1f, .16f), 5 * width / k);
    pen_.stroke(g, pen_.ink(0xffa62b, .55f), 2.4f * width / k);
    pen_.stroke(g, pen_.ink(0xffe9b0), width / k);
}

void MiniPicture::ground(MiniForm f) {
    if (f == MiniForm::Small) {
        const float y = 29.5f * kSmallGlass, h = 220.5f * kSmallGlass;
        pen_.rt->FillRectangle({14, y, w_ - 14, y + h}, pen_.down(y, y + h, kTube).Get());
        for (const auto& [hole, x] : {std::pair{kHoleL, 0.f}, {kHoleR, kSmallFar}}) {
            const Pen::Moved here(pen_, x, 0, kSmall);
            pen_.rt->FillGeometry(pen_.path(hole), pen_.ink(kGlass));
        }
        return;
    }
    pen_.rt->FillRectangle({0, 0, w_, h_}, pen_.down(0, h_, theme_->plate).Get());
    if (const auto steel = theme_->plate_satin > 0 ? satin(pen_.rt, scale_, grain_) : nullptr) {
        steel->SetOpacity(theme_->plate_satin);
        pen_.rt->FillRectangle({0, 108, w_, h_}, steel.Get());
    }
    pen_.rt->FillRectangle({0, 29.5f * kNear, w_, 250 * kNear}, pen_.down(29.5f * kNear, 250 * kNear, kTube).Get());
}

void MiniPicture::caps(MiniForm f) {
    const Theme& t = *theme_;
    if (f == MiniForm::Small) {
        steel(kCapL, 0, kSmall, 0, 28, t.steel, 0);
        steel(kCapR, kSmallFar, kSmall, 0, 28, t.steel, 0);
        return;
    }
    steel(kPlateL, -kCut, kNear, 7, 84, t.top, .07f * t.grain);
    steel(kPlateR, kFar, kNear, 7, 84, t.top, .07f * t.grain);
    steel(kLowR, kFar, kNear, 202, 270, t.low, .05f * t.grain);
    steel(kArmL, -kCut, kNear, 125, 164, t.arm, .06f * t.grain);
    steel(kArmR, kFar, kNear, 125, 164, t.arm, .06f * t.grain);
    for (const auto& [shape, x] : {std::pair{kMouthL, -kCut}, {kMouthR, kFar}, {kMouthLowR, kFar}}) {
        const Pen::Moved here(pen_, x, 0, kNear);
        pen_.rt->FillGeometry(pen_.path(shape), pen_.ink(t.face));
    }
    for (const auto& [shape, x] : {std::pair{kRimsL, -kCut}, {kRimsR, kFar}}) {
        const Pen::Moved here(pen_, x, 0, kNear);
        pen_.stroke(pen_.path(shape, false), pen_.ink(t.rim, .85f), 1 / kNear);
    }
}

void MiniPicture::caps_lit(MiniForm f) {
    if (f == MiniForm::Small) return glow(kLitSmall, 0, kSmall, .55f);
    for (const auto& [shape, x] : {std::pair{kMouthL, -kCut}, {kMouthR, kFar}}) {
        const Pen::Moved here(pen_, x, 0, kNear);
        pen_.rt->FillGeometry(pen_.path(shape), pen_.down(6, 92, {{0, 0x6b3212}, {.25f, 0xa65510}, {.6f, 0xdb8a17}, {1, 0xffc53d}}).Get());
    }
    {
        const Pen::Moved here(pen_, kFar, 0, kNear);
        pen_.rt->FillGeometry(pen_.path(kMouthLowR), pen_.down(198, 270, {{0, 0xf0a848}, {.3f, 0xa86d3c}, {1, 0x4a352c}}).Get());
    }
    glow(kLitL1, -kCut, kNear, .8f);
    glow(kLitL2, -kCut, kNear, 1);
    glow(kLitR1, kFar, kNear, .8f);
    glow(kLitR2, kFar, kNear, 1);
    glow(kLitR3, kFar, kNear, .8f);
}

void MiniPicture::prepare(ID2D1RenderTarget* rt, MiniForm f, float scale, const Theme& t, int w, int h) {
    if (rt == of_ && f == form_ && scale == scale_ && &t == theme_ && ground_ && h_ == static_cast<float>(h) / scale) return;
    ground_.Reset();
    caps_.Reset();
    lit_.Reset();
    of_ = rt;
    form_ = f;
    scale_ = scale;
    theme_ = &t;
    w_ = static_cast<float>(w) / scale;
    h_ = static_cast<float>(h) / scale;
    wires_.Reset();
    bars_.clear();
    channels_.Reset();
    if (grain_.empty() || scale != grain_scale_) grain_ = grain(scale), grain_scale_ = scale;
    keep(ground_, 0, h_, [&] { ground(f); });
    keep(caps_, 0, std::min(h_, kCaps), [&] {
        satin_ = satin(pen_.rt, scale, grain_);
        caps(f);
        satin_.Reset();
    });
    keep(lit_, 0, std::min(h_, kCaps), [&] { caps_lit(f); });
}

void MiniPicture::keep(std::span<const Piece> all, float top, float bottom) {
    draw::Sheet s;
    const auto dots = [this](float units) { return static_cast<UINT32>(std::lround(units * scale_)); };
    const UINT32 w = dots(w_);
    ID2D1RenderTarget* const own = s.begin(static_cast<int>(w), static_cast<int>(dots(bottom - top)), 96 * scale_);
    broken_ = broken_ || !own;
    if (!own) return;
    own->SetTransform(D2D1::Matrix3x2F::Translation(0, -top));
    pen_.on(own);
    for (const Piece& p : all) p.paint();
    pen_.off();
    if (!s.end()) broken_ = true;
    if (broken_) return;
    for (const Piece& p : all) {
        if (!p.to) continue;
        const UINT32 above = dots(p.from - top), high = std::min(dots(p.end - p.from), static_cast<UINT32>(s.h) - above);
        of_->CreateBitmap({w, high}, s.dots + static_cast<size_t>(above) * w, w * 4, D2D1::BitmapProperties({DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED}, 96 * scale_, 96 * scale_), p.to->ReleaseAndGetAddressOf());
    }
}
void MiniPicture::keep(ComPtr<ID2D1Bitmap>& to, float from, float end, const std::function<void()>& paint) {
    const Piece one = {&to, from, end, paint};
    keep({&one, 1}, from, end);
}

void MiniPicture::put(ID2D1Bitmap* b, float opacity, float from) {
    if (b && opacity > 0) pen_.rt->DrawBitmap(b, {0, from, b->GetSize().width, from + b->GetSize().height}, opacity, D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR);
}

// ---------------------------------------------------------------------------------------------------------------- the wires

namespace {
// They leave a cap this far from the axis, come together between x0 and a on the left, between b and x1 on the right.
constexpr float kX0 = kTip - 24, kA = kTip + 26, kB = kWide - kTip - 26, kX1 = kWide - kTip + 24, kEnds = 34 * kNear, kFrom = kTip + 30, kNow = kWide - kTip - 40, kUp = 9.5f;

void enter(Track& w, float side, float end) {
    constexpr float d = kA - kX0 - 7;
    w.M(kX0, kHigh - kEnds * side).H(kX0 + 7).C(kX0 + 7 + d * .4f, kHigh - kEnds * side, kX0 + 7 + d * .55f, kHigh - end * side, kA, kHigh - end * side);
}
void leave(Track& w, float side, float end) {
    constexpr float d = kX1 - 7 - kB;
    w.M(kX1, kHigh - kEnds * side).H(kX1 - 7).C(kX1 - 7 - d * .4f, kHigh - kEnds * side, kX1 - 7 - d * .55f, kHigh - end * side, kB, kHigh - end * side);
}

// The last seconds of `all`, empty ones in front when there are not enough.
std::vector<float> newest(const std::vector<float>& all, int n) {
    std::vector<float> r(static_cast<size_t>(n));
    const size_t some = std::min(all.size(), r.size());
    std::copy(all.end() - static_cast<ptrdiff_t>(some), all.end(), r.end() - static_cast<ptrdiff_t>(some));
    return r;
}

}  // namespace

// Work as light: each second pulls the two wires apart as far as it was fast; where nothing was said they cross and change sides.
void MiniPicture::wires(const MiniSays& s, const MiniHand& hand) {
    Pen& p = pen_;
    const bool work = s.state == State::Working;
    const std::vector<float> list = newest(s.light, kSeconds), read = newest(s.flash, kSeconds);
    constexpr float step = (kNow - kFrom) / (kSeconds - 1), kPull[] = {.02f, .085f, .235f, .47f, .74f, .925f, 1, .925f, .74f, .47f, .235f, .085f, .02f}, kSum = 7.95f, y = kHigh;
    const float top = std::max(1.f, *std::max_element(list.begin(), list.end())) * 1.06f;
    float soft[kSeconds], side[kSeconds];
    float now_side = 1;
    bool low = false;
    for (int i = 0; i < kSeconds; ++i) {
        float sum = 0;
        for (int j = 0; j < 13; ++j)
            if (const int at = i + j - 6; at >= 0 && at < kSeconds) sum += kPull[j] * list[static_cast<size_t>(at)];
        soft[i] = sum / kSum / top;
        if (soft[i] < .03f && !low) now_side = -now_side, low = true;
        if (soft[i] > .06f) low = false;
        side[i] = now_side;
    }
    const auto x = [](int i) { return kFrom + static_cast<float>(i) * step; };
    Track both, area(true);
    for (const float sign : {1.f, -1.f}) {
        enter(both, sign, 0);
        both.L(kFrom, y);
        for (int i = 1; i < kSeconds - 1; ++i) {
            const float a = y - soft[i] * kUp * side[i] * sign, b = y - soft[i + 1] * kUp * side[i + 1] * sign;
            both.Q(x(i), a, (x(i) + x(i + 1)) / 2, (a + b) / 2);
        }
        both.Q(kNow + 1, y, kNow + 7, y).L(kB, y);
        leave(both, sign, 0);
        area.M(kFrom, y);
        for (int i = 1; i < kSeconds - 1; ++i) area.Q(x(i), y + sign * soft[i] * kUp, (x(i) + x(i + 1)) / 2, y + sign * (soft[i] + soft[i + 1]) / 2 * kUp);
        area.Q(kNow + 1, y, kNow + 6, y).Z();
    }
    if (work) {
        p.pool(kNow, y, 104, 46, {{0, 0xffaa30, .565f}, {.22f, 0xf68e1a, .333f}, {.55f, 0xc86210, .141f}, {1, 0x96460a, 0}});
        p.rt->FillGeometry(area.done(), p.across(kFrom, kNow, {{0, 0xd66c14, .16f}, {.6f, 0xf0861c, .26f}, {1, 0xffb03e, .5f}}).Get());
        ID2D1PathGeometry* const g = both.done();
        p.stroke(g, p.ink(0xff961e, .06f), 9);
        p.stroke(g, p.ink(0xff961e, .12f), 5.5f);
        p.stroke(g, p.across(kX0, kX1, {{0, 0xff9a1f, 0}, {.12f, 0xf08e22}, {.45f, 0xffa62e}, {.8f, 0xffc24a}, {.9f, 0xffab2b}, {1, 0xff9a1f, 0}}).Get(), 2);
        p.stroke(g, p.across(kX0, kX1, {{0, 0xffc86e, 0}, {.12f, 0xffd080}, {.45f, 0xffe3a6}, {.8f, 0xfffbe8}, {.9f, 0xffe0a0}, {1, 0xffc86e, 0}}).Get(), .9f);
    } else {
        p.rt->FillGeometry(area.done(), p.across(kFrom, kNow, {{0, 0xd66c14, .047f}, {1, 0xffb03e, .157f}}).Get());
        p.stroke(both.done(), p.across(kX0, kX1, {{0, kCalm, 0}, {.12f, kCalm}, {.88f, kCalm}, {1, kCalm, 0}}).Get(), 1.3f);
    }
    // what was read, as flashes on the axis
    for (int i = 0; i < kSeconds; ++i) {
        if (read[static_cast<size_t>(i)] <= 0 || (i && read[static_cast<size_t>(i - 1)] > 0)) continue;
        int j = i;
        float all = 0;
        while (j < kSeconds && read[static_cast<size_t>(j)] > 0) all += read[static_cast<size_t>(j++)];
        const float r = std::min(9.f, 2 + std::sqrt(all) / 20), o = (work ? 1 : .3f) * (.4f + .6f * static_cast<float>(i) / kSeconds);
        p.pool(kFrom + static_cast<float>(i + j - 1) / 2 * step, y, r * 1.9f, r * .8f, {{0, 0xfffcec, o}, {.35f, 0xffde8c, .8f * o}, {1, 0xffaa32, 0}});
    }
    // the core is this moment
    const float more = 1 + 1.2f * hand.flare;
    if (work) {
        p.pool(kNow + 2, y, 32 * more, 12 * more, {{0, 0xffe296, .627f}, {.35f, 0xffc45c, .345f}, {1, 0xffa02e, 0}});
        p.pool(kNow + 2, y, 15 * more, 4 * more, {{0, 0xfffae8}, {.4f, 0xfff3ce, .91f}, {.7f, 0xffd878, .706f}, {1, 0xffb02e, 0}});
    } else {
        if (hand.flare > 0) p.pool(kNow + 2, y, 32 * more * hand.flare, 12 * more * hand.flare, {{0, 0xffe296, .627f}, {.35f, 0xffc45c, .345f}, {1, 0xffa02e, 0}});
        p.pool(kNow + 2, y, 10 * more, 3.2f * more, {{0, 0xffe2b0, .94f}, {.5f, 0xffb454, .5f}, {1, 0xffa032, 0}});
    }
}

// Not loaded: each cap has its own wires, which come together and stop short of each other.
void MiniPicture::wires_apart(const MiniSays& s) {
    Pen& p = pen_;
    constexpr float y = kHigh, mid = (kA + kB) / 2, l = mid - 17, r = mid + 17;
    const bool torn = s.state == State::Failed && !s.downloading;
    Track w;
    for (const float e : {1.f, -1.f}) {
        const float at = y - 2.2f * e;
        enter(w, e, 2.2f);
        if (torn) w.L(l - 16, at).Q(l - 5, at, l + 3 * e, y + (e > 0 ? 6 : -2.5f));
        else w.L(l - 8, at).Q(l - 3, at, l, y - 4.6f * e);
        leave(w, e, 2.2f);
        if (torn) w.L(r + 16, at).Q(r + 5, at, r - 3 * e, y + (e > 0 ? -6 : 2.5f));
        else w.L(r + 8, at).Q(r + 3, at, r, y - 4.6f * e);
    }
    p.stroke(w.done(), torn ? p.across(kX0, kX1, {{0, kCold, 0}, {.08f, kCold}, {.32f, kCold}, {.47f, 0xff6a50}, {.53f, 0xff6a50}, {.68f, kCold}, {.92f, kCold}, {1, kCold, 0}}).Get() : p.across(kX0, kX1, {{0, kCold, 0}, {.08f, kCold}, {.92f, kCold}, {1, kCold, 0}}).Get(), 1.4f);
    if (torn)
        for (const auto& [x, at] : {std::pair{l + 3, y + 6}, {l - 3, y - 2.5f}, {r - 3, y - 6}, {r + 3, y + 2.5f}}) {
            p.pool(x, at, 8, 8, {{0, 0xff785a, .627f}, {1, 0xff5a3c, 0}});
            p.rt->FillEllipse({{x, at}, 1.7f, 1.7f}, p.ink(0xff8a70));
        }
    if (s.state == State::Paused && !s.downloading)
        for (const float x : {mid - 5, mid + 5}) p.rt->DrawLine({x, y - 7}, {x, y + 7}, p.ink(0xf3e2cc), 3.4f, p.round());
    if (!comes(s)) return;
    for (const bool left : {true, false}) {                   // light grows from both caps to the middle; its length is the share that is done
        const float x = left ? kX0 + (mid - kX0) * s.done : kX1 - (kX1 - mid) * s.done;
        Track way;
        for (const float e : {1.f, -1.f}) {
            left ? enter(way, e, 0) : leave(way, e, 0);
            way.L(mid, y);
        }
        const float x0 = left ? kX0 : kX1, x1 = left ? kX0 + 14 : kX1 - 14;
        p.rt->PushAxisAlignedClip(left ? D2D1_RECT_F{0, 0, x, h_} : D2D1_RECT_F{x, 0, w_, h_}, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        p.stroke(way.done(), p.ink(0xff961e, .10f), 8);
        p.stroke(way.done(), p.across(x0, x1, {{0, 0xffa62e, 0}, {1, 0xffa62e}}).Get(), 2);
        p.stroke(way.done(), p.across(x0, x1, {{0, 0xffe6b0, 0}, {1, 0xffe6b0}}).Get(), .9f);
        p.rt->PopAxisAlignedClip();
        if (s.done <= .02f) continue;
        const float q = std::clamp(left ? (x - kX0 - 7) / (kA - kX0 - 7) : (kX1 - 7 - x) / (kX1 - 7 - kB), 0.f, 1.f), e = kEnds * (1 - q * q * (3 - 2 * q));
        for (const float at : {y - e, y + e}) {
            p.pool(x, at, 13, 10, {{0, 0xffd68c, .8f}, {.4f, 0xffaa3c, .35f}, {1, 0xff9628, 0}});
            p.pool(x, at, 4.2f, 3, {{0, 0xffffff}, {.5f, 0xfff6d6, .95f}, {1, 0xffbe50, 0}});
            if (e <= .6f) break;                              // they have come together: one light
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- the forms

// Always on top, open BFuzed, close: they come under the pointer. Sun or moon (what a press brings) stands with them in the small form, and always in the others.
void MiniPicture::quiet(float x, float y, const MiniHand& hand) {
    Pen& p = pen_;
    quiet_x_ = x;
    quiet_y_ = y;
    if (hand.inside) p.rt->FillRoundedRectangle({{x - 86, y - 1, x + 25, y + 22}, 7, 7}, p.ink(kGlass, .94f));
    else if (form_ == MiniForm::Small) return;
    for (const Spot s : {Sun, Pin, Open, Close}) {
        if (s != Sun && !hand.inside) continue;
        const D2D1_RECT_F r = place(s);
        const bool on = hand.over == s, amber = s == Pin && hand.pinned;
        if (on) p.rt->FillRoundedRectangle({r, 6, 6}, p.ink(0xffe2c8, hand.down ? .28f : .19f));
        if (hand.focus == s) p.rt->DrawRoundedRectangle({{r.left - 1, r.top - 1, r.right + 1, r.bottom + 1}, 7, 7}, p.ink(kDark.focus), 2);
        const Pen::Moved here(p, r.left + 3.5f, r.top + 3, .75f);
        ID2D1SolidColorBrush* const ink = p.ink(amber ? 0xffa62e : on ? kGlassText : hand.inside ? kGlassText2 : 0xcbb9a4);
        constexpr float kThick = 1.3f / .75f;
        if (s == Sun) {
            if (theme_->dark) p.rt->DrawEllipse({{10, 10}, 3.5f, 3.5f}, ink, kThick);
            p.stroke(p.path(theme_->dark ? kRays : kMoon, false), ink, kThick);
        } else if (s == Pin) {
            if (amber) p.rt->FillGeometry(p.path(kPinHead), ink);
            p.stroke(p.path(kPinHead), ink, kThick);
            p.stroke(p.path(kPinTip, false), ink, kThick);
        } else {
            p.stroke(p.path(s == Open ? kOpen : kClose, false), ink, kThick);
        }
    }
}

void MiniPicture::fuse(const MiniSays& s, const MiniHand& hand) {
    Pen& p = pen_;
    constexpr float y = 20, core = 60, ends = 4.9f, tube = 29.5f * kSmallGlass, foot = tube + 220.5f * kSmallGlass, edge = 310;
    const float light = hand.light < 0 ? shine(s) : hand.light;
    put(ground_.Get());
    if (light > 0) {
        const auto b = p.across(14, 104, {{0, 0xff8c14, .44f}, {.5f, 0xff8207, .25f}, {1, 0xff9a20, 0}});
        b->SetOpacity(light);
        p.rt->FillRectangle({14, tube, 110, foot}, b.Get());
    }
    // only the left half of the wires has room: it is the sign of life. Loaded, one looks at the core, else at the gap
    Track both, stub;
    for (const float e : {1.f, -1.f}) {
        both.M(27, y - ends * e).H(36).C(44, y - ends * e, 46, y, core, y);
        stub.M(27, y - ends * e).H(36).C(41, y - ends * e, 43, y - 3 * e, 47, y - 2.2f * e);
    }
    const float more = 1 + 1.2f * hand.flare;
    if (comes(s)) {
        p.rt->DrawLine({40, foot - 3}, {w_ - 38, foot - 3}, p.ink(0x3b302a), 2, p.round());
        p.rt->DrawLine({40, foot - 3}, {40 + (w_ - 78) * s.done, foot - 3}, p.ink(0xffa62e), 2, p.round());
        p.stroke(stub.done(), p.ink(kCold), 1.4f);
        p.rt->PushAxisAlignedClip({0, 0, 27 + (core - 27) * s.done, h_}, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        p.stroke(both.done(), p.ink(0xffa62e), 2.1f);
        p.stroke(both.done(), p.ink(0xffe9b0), .9f);
        p.rt->PopAxisAlignedClip();
    } else if (s.state == State::Working) {
        p.pool(core, y, 34, 17, {{0, 0xffb43e, .627f}, {.4f, 0xf08c1c, .314f}, {1, 0xb45c10, 0}});
        p.stroke(both.done(), p.ink(0xffa62e), 2.1f);
        p.stroke(both.done(), p.ink(0xffe9b0), .9f);
        p.pool(core, y, 10 * more, 4.2f * more, {{0, 0xfffae8}, {.42f, 0xfff3ce, .94f}, {.7f, 0xffd878, .753f}, {1, 0xffb02e, 0}});
    } else if (s.state == State::Ready || s.state == State::Unloading) {
        p.stroke(both.done(), p.ink(0xc98434), 1.7f);
        p.pool(core, y, 6 * more, 2.8f * more, {{0, 0xffe2b0}, {.5f, 0xffb454, .565f}, {1, 0xffa032, 0}});
    } else if (s.state == State::Failed) {
        p.stroke(Track().M(27, y - ends).H(36).C(44, y - ends, 46, y, 51, y + 5).M(27, y + ends).H(36).C(41, y + ends, 43, y + 2, 47, y - 1).done(), p.ink(0xff6a50), 1.9f);
    } else {
        p.stroke(stub.done(), p.ink(kCold), 1.6f);
        if (s.state == State::Paused)
            for (const float x : {55.f, 61.5f}) p.rt->DrawLine({x, y - 5.5f}, {x, y + 5.5f}, p.ink(0xf3e2cc), 2.8f, p.round());
    }
    put(caps_.Get());
    put(lit_.Get(), light);
    // the figure first; temperature, then memory give way when there is no room
    const bool work = s.state == State::Working && !comes(s);
    const std::wstring& unit = s.brief.empty() ? s.unit : s.brief;
    const float line = work ? 26.8f : 25.6f;
    float end = 76 + p.write(s.figure, 76, line, {.font = Font::FigureStrong, .size = work ? 20.f : 16.5f, .rgb = s.state == State::Failed ? kGlassBad : work ? kGlassText : kGlassWord, .spacing = -.2f, .on_line = true}).w;
    if (!unit.empty()) end += 5 + p.write(unit, end + 5, line - .3f, {.size = 11.5f, .rgb = kGlassText2, .on_line = true}).w;
    quiet(w_ - 66, 9, hand);
    key_ = {};
    if (hand.inside) return;
    if (s.right.empty()) return tiny(s, end);
    const draw::Words note = {.size = 12.5f, .rgb = kGlassText2, .side = draw::Words::Right, .on_line = true};
    if (end + 12 + p.measure(s.right, note).w <= edge) p.write(s.right, edge, 25, note);
}

void MiniPicture::plate(MiniForm f, const MiniSays& s, const MiniHand& hand) {
    Pen& p = pen_;
    const Theme& t = *theme_;
    const float light = hand.light < 0 ? shine(s) : hand.light;
    put(ground_.Get());
    if (light > 0)
        for (const float x : {0.f, w_}) {
            const auto b = p.across(x, x ? x - 74 : 74, {{0, 0xff8c14, .345f}, {.35f, 0xff8207, .19f}, {1, 0xff9a20, 0}});
            b->SetOpacity(light);
            p.rt->FillRectangle({x ? w_ - 74 : 0, 29.5f * kNear, x ? w_ : 74, 250 * kNear}, b.Get());
        }
    if (comes(s) || (s.state != State::Working && s.state != State::Ready)) {
        wires_apart(s);
    } else if (hand.flare > 0) {
        wires(s, hand);
    } else {
        if (!wires_ || wires_of_ != s.state || light_ != s.light || flash_ != s.flash) {
            wires_of_ = s.state;
            light_ = s.light;
            flash_ = s.flash;
            keep(wires_, 0, std::min(h_, kCaps), [&] { wires(s, {}); });
            p.on(of_);
        }
        put(wires_.Get());
    }
    put(caps_.Get());
    put(lit_.Get(), light);

    areas_ = {{0.f, Glass}, {kGlassHigh, Memory}};
    const bool large = f == MiniForm::Large;
    glass(s, hand, large);
    quiet(kWide - 61, 15, hand);

    // the bars: their ends are as wide as the widest words on them, so that all glasses are equal
    std::vector<const MiniSays::Bar*> bars;
    for (const MiniSays::Bar& c : s.cards) bars.push_back(&c);
    bars.push_back(&s.ram);
    const float high = large ? 26.f : 24.f;
    float names = 0, sums = 0;
    for (const MiniSays::Bar* const b : bars) names = std::max(names, std::min(92.f, p.measure(b->name, kCapName).w)), sums = std::max(sums, b->sum.empty() ? 0 : p.measure(b->sum, kCapSum).w + 4 + p.measure(L"GB", kCapUnit).w);
    const float a = 13 + 11 + names + 7 + high * kLean / 2, b_ = kWide - 13 - 10 - (sums > 0 ? sums : 60) - 7 - high * kLean / 2;
    float y = 120;
    const float next = high + (large ? 30.f : 6.f), top = whole(y - 2);
    ring_y_ = y + static_cast<float>(bars.size()) * next + (large ? 32.f : 37.f);
    std::vector<Piece> anew;
    bars_.resize(bars.size());
    for (size_t i = 0; i < bars.size(); ++i, y += next) {
        Kept& k = bars_[i];
        if (k.picture && k.of == *bars[i] && k.dim == s.dim && k.a == a && k.b == b_) continue;
        k = {*bars[i], s.dim, a, b_, nullptr};
        anew.push_back({&k.picture, whole(y - 2), std::min(whole(y + next - 2), whole(ring_y_ - 38)), [this, &k, y, high, large] {
            bar(k.of, k.dim, y, high, k.a, k.b);
            if (large) named(k.of, k.dim, y + high);
        }});
    }
    if (const std::pair now = {s.rings.size(), !s.rings.empty() && s.rings[0].second >= 0}; !channels_ || channels_of_ != now) {
        channels_of_ = now;
        channels_.Reset();
        anew.push_back({&channels_, whole(ring_y_ - 38), ring_y_ + 38, [this, &s] {
            for (size_t i = 0; i < s.rings.size(); ++i) {
                const auto [x, r, w] = ring_at(i);
                if (channels_of_.second && s.rings[i].second >= 0) channel(x, ring_y_, r + w * .16f, w * .74f), channel(x, ring_y_, r - w * .92f, w * .74f);
                else channel(x, ring_y_, r, w);
            }
        }});
    }
    if (!anew.empty()) {
        anew.insert(anew.begin(), {nullptr, 0, 0, [this] { satin_ = satin(pen_.rt, scale_, grain_); }});
        keep(anew, top, ring_y_ + 38);
        satin_.Reset();
        p.on(of_);
    }
    for (size_t i = 0; i < bars_.size(); ++i) put(bars_[i].picture.Get(), 1, whole(120 + static_cast<float>(i) * next - 2));
    put(channels_.Get(), 1, whole(ring_y_ - 38));
    areas_.emplace_back(ring_y_ - 34, Readings);
    rings(s, hand);
    key_ = {};
    const float wide = key_wide(s);
    float key_y = ring_y_ - 13;
    if (large) {
        y = ring_y_ + 63;
        groove(y);
        requests(s, y);
        groove(y += kRowsHigh);
        areas_.emplace_back(y, Quiet);
        areas_.emplace_back(y + 22, Today);
        quiet_lines(s, y);
        key_y = y + 20;
    }
    if (wide > 0) {
        key_ = {kRight + 1 - wide, key_y, kRight + 1, key_y + (large ? 25 : 26)};
        draw_key(p, t, key_.left, key_.top, wide, key_.bottom - key_.top, s.key, {.main = s.main, .over = hand.over == Key, .down = hand.over == Key && hand.down, .focus = hand.focus == Key, .corner = 6, .size = 12.5f});
    }
}

float MiniPicture::key_wide(const MiniSays& s) { return s.key.empty() ? 0 : std::max(form_ == MiniForm::Large ? 66.f : 72.f, pen_.measure(s.key, {.font = s.main ? Font::Strong : Font::Medium, .size = 12.5f}).w + 24); }

float MiniPicture::say(const std::wstring& s, float x, float y, draw::Words how, bool cut) {
    how.on_line = how.whole = true;
    if (cut) {                                                // the light on the lower edge of each letter, and over it the letter
        how.edge = 1;
        how.edge_rgb = how.rgb;
        how.rgb = theme_->engrave_lit.rgb;
        how.opacity = theme_->engrave_lit.a;
        y += 1;
    }
    const float wide = pen_.write(s, x, y, how).w;
    return how.room > 0 ? std::min(wide, how.room) : wide;
}

// A line cut into the plate: its shadow, and the light on its lower edge.
void MiniPicture::groove(float y) {
    pen_.rt->DrawLine({kLeft - 1, y - .5f}, {kRight + 1, y - .5f}, pen_.ink(theme_->cut_dark.rgb, theme_->cut_dark.a), 1);
    pen_.rt->DrawLine({kLeft - 1, y + .5f}, {kRight + 1, y + .5f}, pen_.ink(theme_->cut_lit.rgb, theme_->cut_lit.a), 1);
}

// The figure of this moment and its unit; below the wires the model and the other speed, then the lamps and the context; or the sentence of the state.
void MiniPicture::glass(const MiniSays& s, const MiniHand&, bool large) {
    Pen& p = pen_;
    constexpr float kIn = 42, kTo = kWide - 42, kRoom = kTo - kIn;
    using draw::Words;
    const bool shines = s.state == State::Working || comes(s);
    const Words figure = {.font = Font::FigureStrong, .size = !has_figure(s.figure) ? 25.f : s.figure.size() > 5 ? 28.f : 33.f, .rgb = s.state == State::Failed ? kGlassBad : shines ? kGlassText : kGlassWord, .spacing = -.5f};
    const float end = kIn + say(s.figure, kIn, 49, figure) + 6;
    if (!s.unit.empty()) say(s.unit, end, 49, {.size = 12.5f, .rgb = kGlassText2, .room = kTo - end});
    else if (!s.last_figure.empty() && end + 8 + p.measure(s.last_figure, {.size = 12}).w <= kTo) say(s.last_figure, kTo, 49, {.size = 12, .rgb = kGlassText2, .side = Words::Right});
    if (!s.say.empty()) {
        if (s.say.size() == 1 && p.measure(s.say[0], {.size = 12.5f}).w > kRoom) p.write(s.say[0], kIn, 82, {.size = 12.5f, .rgb = kGlassText2, .room = kRoom, .wraps = true, .on_line = true, .lines = 2, .step = 15});
        else for (size_t i = 0; i < std::min<size_t>(2, s.say.size()); ++i) say(s.say[i], kIn, (s.say.size() > 1 ? 82.f : 88.f) + static_cast<float>(i) * 15, {.size = 12.5f, .rgb = kGlassText2, .room = kRoom});
        return;
    }
    const std::wstring context = s.lossless.empty() ? s.context : s.context.empty() ? s.lossless : s.lossless + L", " + s.context;
    const Words speed = {.font = Font::FigureStrong, .size = 13.5f, .rgb = s.state == State::Working ? 0xffe2ac : kGlassDim, .side = Words::Right}, note = {.size = 11, .rgb = kGlassText2}, dim = {.size = 11, .rgb = kGlassQuiet, .side = Words::Right};
    Words note_end = note;
    note_end.side = Words::Right;
    const float lamps_ = lamps_wide(s.lamps);
    if (!large) {                                             // the lamps, where they have room beside the name; else the same in words, there or below it
        const Words name = {.font = Font::Medium, .size = 12.5f, .rgb = kGlassText, .room = kRoom};
        const float left = kRoom - p.measure(s.model, name).w - 12;
        const bool lit = lamps_ > 0 && lamps_ - 8 <= left, below = !lit && !s.beside.empty() && p.measure(s.beside, note).w > left;
        say(s.model, kIn, below ? 82.f : 88.f, name);
        if (lit) lamps(s.lamps, kTo, 88, true);
        else if (below) say(s.beside, kIn, 97, note);
        else if (!s.beside.empty()) say(s.beside, kTo, 88, note_end);
        else if (p.measure(context, dim).w <= left) say(context, kTo, 88, dim);
        else if (p.measure(s.context, dim).w <= left) say(s.context, kTo, 88, dim);
        return;
    }
    const float y = 82, u = s.second.empty() ? 0 : p.measure(s.second, speed).w;
    say(s.model, kIn, y, {.font = Font::Medium, .size = 12.5f, .rgb = kGlassText, .room = kRoom - (u > 0 ? u + p.measure(s.second_unit, note).w + 16 : 0)});
    if (u > 0) say(s.second, kTo, y, speed), say(s.second_unit, kTo - u - 5, y, note_end);
    const float at = kIn + (lamps_ > 0 ? lamps(s.lamps, kIn, 97, false) : 0), wide = say(s.beside, at, 97, note);
    if (!context.empty() && at + wide + 12 + p.measure(context, dim).w <= kTo) say(context, kTo, 97, dim);
    else if (at + wide + 12 + p.measure(s.context, dim).w <= kTo) say(s.context, kTo, 97, dim);
}

float MiniPicture::lamps_wide(const MiniSays::Lamps& l) { return l.all < 1 || l.all > 16 ? 0 : static_cast<float>(l.all) * (l.all > 8 ? 5.2f : 10.5f) + 9; }

// One for each request that may run at the same time. Lit: it runs; glowing: it waits; dark: free. More than eight are narrower, more than sixteen stand only as figures.
float MiniPicture::lamps(const MiniSays::Lamps& l, float x, float y, bool right) {
    Pen& p = pen_;
    constexpr float h = 9;
    const float w = l.all > 8 ? 3.f : 7.f, step = l.all > 8 ? 5.2f : 10.5f, all = static_cast<float>(l.all) * step;
    if (right) x -= all + 1;
    for (int i = 0; i < l.all; ++i) {
        const float a = x + 2 + static_cast<float>(i) * step;
        const bool on = i < l.lit;
        if (on) p.pool(a + w / 2, y - h / 2, 9, 9, {{0, 0xffb03e, .44f}, {1, 0xff961e, 0}});
        draw::Track way(true);
        ID2D1PathGeometry* const g = way.M(a + 2, y - h).H(a + 2 + w).L(a - 1.8f + w, y).H(a - 1.8f).Z().done();
        if (on) p.rt->FillGeometry(g, p.down(y - h, y, {{0, 0xffedc0}, {.35f, 0xffc24a}, {1, 0xf0942a}}).Get());
        else p.rt->FillGeometry(g, p.ink(i < l.lit + l.waiting ? 0x8a5a24 : 0x17100d));
        p.stroke(g, on ? p.ink(0xffe9b0, .9f) : p.ink(0x8a7566, .7f), .7f);
    }
    return all + 9;
}

// A fuse. Caps of satin steel, turned in two steps; between them and the glass a slot in which its light stands; in the glass what is taken, cut at the slant of the wordmark.
// a, b_: where the left cap ends and the right one begins, in the middle of their height.
void MiniPicture::bar(const MiniSays::Bar& b, bool dim, float y, float h, float a, float b_) {
    Pen& p = pen_;
    const Theme& t = *theme_;
    constexpr float x0 = 13, x1 = kWide - 13, r = 6.5f, kSlot = 1.8f, kRing = 3.4f;
    const float mid = y + h / 2, foot = y + h, base = std::round(mid + 4.4f);
    const auto at = [mid](float x, float yy) { return x + (mid - yy) * kLean; };
    const auto add_cut = [&](draw::Track& way, float xa, float xb, float ya, float yb) { way.M(at(xa, ya), ya).L(at(xb, ya), ya).L(at(xb, yb), yb).L(at(xa, yb), yb).Z(); };
    const auto fill = [&](float xa, float xb, float ya, float yb, ID2D1Brush* brush) {
        draw::Track way(true);
        add_cut(way, xa, xb, ya, yb);
        p.rt->FillGeometry(way.done(), brush);
    };
    const auto slanted = [&](float x, float ya, float yb, ID2D1Brush* brush, float thick) { p.rt->DrawLine({at(x, ya), ya}, {at(x, yb), yb}, brush, thick, p.round()); };

    // the glass
    const float gy = y + 2.5f, gz_ = foot - 2.5f, ga = a + kSlot + kRing, gz = b_ - kSlot - kRing, top = gy + 2, low = gz_ - 2, room = gz - ga - 2;
    p.rt->FillRoundedRectangle({{x0 - .5f, y + 1.5f, x1 + .5f, foot + 1.5f}, r + .5f, r + .5f}, p.ink(t.under.rgb, t.under.a));
    fill(ga - 2, gz + 2, gy, gz_, p.down(gy, gz_, {{0, 0x8f847d}, {.05f, 0x3f3530}, {.1f, 0x0f0a07}, {.5f, 0x060403}, {.88f, 0x150e0b}, {.95f, 0x443933}, {1, 0x75695f}}).Get());
    std::vector<std::pair<float, float>> bright, calm;        // where our light is; where no cut goes through it
    float ours = 0;
    if (b.all > 0) {
        const double parts[] = {b.parts.weights, b.parts.kv, b.parts.buffers, b.parts.cache, b.parts.others};
        float from = ga + 1;
        for (size_t i = 0; i < 5; ++i) {
            const float share = static_cast<float>(std::max(0., parts[i]) / b.all), e = share * room;
            if (i < 4 && share > .002f) ours = 1;
            if (e > .4f) {
                const float q = std::max(from + 1.4f, from + e - 1.5f);
                const auto light = p.down(top, low, light_of(i));
                light->SetOpacity(dim ? .28f : 1);
                fill(from, q, top, low, light.Get());
                if (i < 4) {
                    calm.emplace_back(from, q);
                    if (!bright.empty() && from - bright.back().second < 2) bright.back().second = q;
                    else bright.emplace_back(from, q);
                }
            }
            from += e;
        }
    }
    // The percent stands in the middle; when a cut would go through it, it moves aside, as little as it can. Dark on what is bright, light on the rest; where it has no such place it is cut with the parts.
    if (!b.percent.empty()) {
        draw::Words ink = {.font = Font::FigureStrong, .size = h > 25 ? 15.f : 14.5f, .rgb = dim ? kGlassQuiet : b.tone == MiniSays::Bad ? kGlassBad : b.tone == MiniSays::Warns ? 0xffd75eu : kGlassText, .side = draw::Words::Middle};
        const float middle = (ga + gz) / 2, half = p.measure(b.percent, ink).w / 2 + 6;
        calm.emplace_back(calm.empty() ? ga : calm.back().second, gz);
        float px = middle, away = 1e9f;
        for (const auto& [from, to] : calm) {
            if (to - from < 2 * half) continue;
            const float x = std::min(to - half, std::max(from + half, middle));
            if (std::abs(x - middle) < away) away = std::abs(x - middle), px = x;
        }
        draw::Words dark = ink;
        dark.rgb = 0x2a1403;
        const auto touches = [&](const auto& q) { return q.first < px + half - 6 && q.second > px - half + 6; };
        const auto covers = [&](const auto& q) { return q.first < px - half + 6 && q.second > px + half - 6; };
        if (dim || std::none_of(bright.begin(), bright.end(), touches)) say(b.percent, px, base + .6f, ink);
        else if (std::any_of(bright.begin(), bright.end(), covers)) say(b.percent, px, base + .6f, dark);
        else {
            draw::Track lit(true), rest(true);
            float edge = ga - 6;
            for (const auto& [from, to] : bright) add_cut(rest, edge, from, gy, gz_), add_cut(lit, from, to, gy, gz_), edge = to;
            add_cut(rest, edge, gz + 6, gy, gz_);
            {
                const Pen::Inside here(p, lit.done());
                say(b.percent, px, base + .6f, dark);
            }
            const Pen::Inside here(p, rest.done());
            say(b.percent, px, base + .6f, ink);
        }
    }
    // light on the glass: one fine line above; and the shadow of the caps
    p.rt->DrawLine({at(ga + 3, gy + 3.4f), gy + 3.4f}, {at(gz - 3, gy + 3.4f), gy + 3.4f}, p.across(ga, gz, {{0, 0xffffff, 0}, {.12f, 0xffffff, .5f}, {.5f, 0xffffff, .22f}, {.88f, 0xffffff, .4f}, {1, 0xffffff, 0}}).Get(), 1.2f);
    const Stop shade[] = {{0, 0x000000, .63f}, {1, 0x000000, 0}};
    fill(ga - 1, ga + 7, gy, gz_, p.line({ga, mid}, {ga + 7, mid + 3}, shade).Get());
    fill(gz - 7, gz + 1, gy, gz_, p.line({gz, mid}, {gz - 7, mid - 3}, shade).Get());

    // the steel: slot, ring, cap, on both sides
    for (const bool first : {true, false}) {
        const float l = (dim ? 0 : ours) * (first ? 1 : b.full ? .6f : .25f), edge = first ? a : b_, side = first ? -1.f : 1.f, s0 = first ? a : b_ - kSlot, r0 = first ? a + kSlot : gz, inner = first ? ga : gz;
        fill(s0, s0 + kSlot, y + 1, foot - 1, p.ink(0x0d0705));
        if (l > 0) {
            const auto light = p.down(y + 1.5f, foot - 1.5f, {{0, 0xff9a20, .19f}, {.3f, 0xffb84a}, {.7f, 0xff9d28}, {1, 0xd9650a, .25f}});
            light->SetOpacity(l);
            fill(s0, s0 + kSlot, y + 1.5f, foot - 1.5f, light.Get());
        }
        fill(r0, r0 + kRing, y + 1, foot - 1, p.down(y + 1, foot - 1, t.collar).Get());
        slanted(inner, y + 1, foot - 1, p.ink(0x120a06, .8f), .8f);
        draw::Track way(true);
        if (first) way.M(x0 + r, y).H(at(a, y)).L(at(a, foot), foot).H(x0 + r).A(r, x0, foot - r, false).V(y + r).A(r, x0 + r, y, false).Z();
        else way.M(at(b_, y), y).H(x1 - r).A(r, x1, y + r, false).V(foot - r).A(r, x1 - r, foot, false).H(at(b_, foot)).Z();
        ID2D1PathGeometry* const cap = way.done();
        p.rt->FillGeometry(cap, p.down(y, foot, t.cap).Get());
        if (satin_) {
            satin_->SetTransform(D2D1::Matrix3x2F::Identity());
            satin_->SetOpacity(t.cap_satin);
            p.rt->FillGeometry(cap, satin_.Get());
        }
        if (l > 0) {                                          // the light of the slot on the steel
            const Stop warm[] = {{0, 0xff8c1a, .55f}, {.3f, 0xff8620, .24f}, {.62f, 0xf87614, .08f}, {1, 0xf87614, 0}};
            const auto light = p.line({edge, mid}, {edge + side * 22, mid + side * 9.3f}, warm);
            light->SetOpacity(l);
            fill(first ? edge - 26 : edge, first ? edge : edge + 26, y, foot, light.Get());
        }
        const float e0 = first ? x0 + r : at(b_, y) + 1, e1 = first ? at(a, y) - 1 : x1 - r, f0 = first ? x0 + r : at(b_, foot) + 1, f1 = first ? at(a, foot) - 1 : x1 - r;
        p.rt->DrawLine({e0, y + .6f}, {e1, y + .6f}, p.ink(t.rim, .95f), 1);
        p.rt->DrawLine({f0, foot - .6f}, {f1, foot - .6f}, p.ink(0xffffff, .8f), 1);
        p.stroke(cap, p.ink(t.cap_edge, .75f), .8f);
        slanted(first ? a - .5f : b_ + .5f, y + 1, foot - 1, l > 0 && first ? p.ink(0xffe2ac, .8f) : p.ink(t.rim, .8f), .9f);
    }
    draw::Words name = kCapName, sum = kCapSum, unit = kCapUnit;
    name.rgb = sum.rgb = unit.rgb = t.engrave;
    sum.side = unit.side = draw::Words::Right;
    name.room = 92;
    say(b.name, x0 + 11, base, name, true);
    if (!b.sum.empty()) say(b.sum, x1 - 10 - say(L"GB", x1 - 10, base, unit, true) - 4, base, sum, true);
}

void MiniPicture::named(const MiniSays::Bar& b, bool dim, float y) {
    if (b.named.empty()) return;
    Pen& p = pen_;
    const Theme& t = *theme_;
    const draw::Words word = {.size = 10.5f, .rgb = t.text3}, figure = {.font = Font::Medium, .size = 11, .rgb = dim ? t.text3 : t.text2};
    std::vector<float> wide;
    float all = 0;
    std::wstring kv = L"KV cache";
    const auto measure = [&] {
        wide.clear();
        all = 0;
        for (const MiniSays::Named& n : b.named) {            // each has its place, whatever its figure is
            std::wstring widest = n.figure;
            std::replace_if(widest.begin(), widest.end(), [](wchar_t c) { return std::iswdigit(c) != 0; }, L'0');
            wide.push_back(10.5f + p.measure(n.part == MiniSays::Kv ? kv : n.word, word).w + 4 + p.measure(widest, figure).w);
            all += wide.back();
        }
    };
    measure();
    if (all + 9 * static_cast<float>(wide.size() - 1) > kRight - kLeft) kv = L"KV", measure();
    const float gap = wide.size() > 1 ? std::min(26.f, (kRight - kLeft - all) / static_cast<float>(wide.size() - 1)) : 0;
    float x = kLeft;
    y += 15;
    for (size_t i = 0; i < b.named.size(); ++i) {
        const MiniSays::Named& n = b.named[i];
        draw::Track way(true);
        ID2D1PathGeometry* const g = way.M(x + 2.6f, y - 7).H(x + 7.2f).L(x + 4.4f, y - .4f).H(x - .2f).Z().done();
        if (n.part == MiniSays::Free) {
            p.stroke(g, p.ink(t.text3, .8f), .8f);
        } else {
            const auto light = p.down(y - 7, y - .4f, light_of(static_cast<size_t>(n.part)));
            light->SetOpacity(dim ? .4f : 1);
            p.rt->FillGeometry(g, light.Get());
            if (!t.dark) p.stroke(g, p.ink(0x3c1e0a, .45f), .7f);
        }
        say(n.figure, x + 10.5f + say(n.part == MiniSays::Kv ? kv : n.word, x + 10.5f, y, word) + 4, y, figure);
        x += wide[i] + gap;
    }
}

namespace {
// A ring opens at the bottom: three hundred degrees, from the left of the gap round with the clock.
constexpr float kFirst = 120, kRound = 300, kTop = 270;
D2D1_POINT_2F on_ring(float x, float y, float r, float degrees) {
    const float a = degrees * 3.14159265f / 180;
    return {x + r * std::cos(a), y + r * std::sin(a)};
}
void arc(draw::Track& way, float x, float y, float r, float from, float to) {
    const D2D1_POINT_2F a = on_ring(x, y, r, from), b = on_ring(x, y, r, to);
    way.M(a.x, a.y).A(r, b.x, b.y, to - from > 180);
}
unsigned mixed(unsigned a, unsigned b, float t) {
    unsigned r = 0;
    for (int i = 16; i >= 0; i -= 8) r |= static_cast<unsigned>(std::lround(static_cast<float>(a >> i & 255) * (1 - t) + static_cast<float>(b >> i & 255) * t)) << i;
    return r;
}
struct Ramp {                                                 // the wire is darker where it begins and bright at its end
    unsigned a, b, c;
    unsigned at(float t) const { return t < .5f ? mixed(a, b, t * 2) : mixed(b, c, t * 2 - 1); }
};
Ramp ramp(MiniSays::Tone t) { return t == MiniSays::Bad ? Ramp{0x9a2f1a, 0xf0523a, 0xff9a80} : t == MiniSays::Warns ? Ramp{0x9a7414, 0xf2c230, 0xffe27a} : Ramp{0xb9620c, 0xf59a22, 0xffc658}; }

}  // namespace

// Three hundred degrees, let into the plate: the edge catches the light below.
void MiniPicture::channel(float x, float y, float r, float w) {
    draw::Track way;
    arc(way, x, y, r, kFirst, kFirst + kRound);
    ID2D1PathGeometry* const g = way.done();
    pen_.stroke(g, pen_.down(y - r - w, y + r + w, theme_->lip).Get(), w + 2);
    pen_.stroke(g, pen_.down(y - r - w, y + r + w, theme_->channel).Get(), w);
}

// Our wire in it, as far as the share of the limit goes.
void MiniPicture::ring(float x, float y, float r, float w, float share, MiniSays::Tone tone) {
    Pen& p = pen_;
    const Theme& t = *theme_;
    const auto stroke = [&](float radius, float from, float to, ID2D1Brush* brush, float thick) {
        draw::Track way;
        arc(way, x, y, radius, from, to);
        p.stroke(way.done(), brush, thick);
    };
    if (share < .004f) return;
    const Ramp c = ramp(tone);
    const float to = kFirst + kRound * std::min(1.f, share), wire = w * .52f, part = std::min(1.f, 150 / (to - kFirst));
    const D2D1_POINT_2F end = on_ring(x, y, r, to), begin = on_ring(x, y, r, kFirst), top = on_ring(x, y, r, std::min(to, kTop));
    stroke(r, kFirst, to, p.ink(c.b, t.dark ? .13f : .16f), w + 3);
    stroke(r, kFirst, std::min(to, kTop), p.down(begin.y, top.y, {{0, c.a}, {.5f, c.at(part / 2)}, {1, c.at(part)}}).Get(), wire);
    if (to > kTop) stroke(r, kTop, to, p.down(top.y, end.y, {{0, c.at(part)}, {.5f, c.at((1 + part) / 2)}, {1, c.c}}).Get(), wire);
    stroke(r + wire * .12f, std::max(kFirst, to - 110), to, p.ink(0xfff0c8, .55f), .8f);
    p.pool(end.x, end.y, w * 1.5f, w * 1.5f, {{0, 0xffe9b0, .78f}, {.3f, c.c, .5f}, {1, c.b, 0}});
    p.rt->FillEllipse({end, wire * .5f, wire * .5f}, p.ink(0xfffaea));
}

// A ring with its figure in it and its words below. Two cards: two rings in each other, and the higher figure.
void MiniPicture::dial(const MiniSays::Ring& q, bool dim, float x, float y, float r, float w, float size, float at, float second) {
    const Theme& t = *theme_;
    const bool below = form_ == MiniForm::Large;
    const unsigned tone = q.tone == MiniSays::Bad ? t.bad : t.dark ? 0xffd75eu : 0x8a5a00u;
    if (q.second >= 0) {
        ring(x, y, r + w * .16f, w * .74f, dim ? 0 : at, q.tone);
        ring(x, y, r - w * .92f, w * .74f, dim ? 0 : second, MiniSays::Plain);
    } else {
        ring(x, y, r, w, dim ? 0 : at, q.tone);
    }
    if (!dim) {
        const draw::Words figure = {.font = Font::FigureStrong, .size = size, .rgb = q.tone == MiniSays::Plain ? t.text : tone}, unit = {.size = 10.5f, .rgb = t.text2};
        const bool shows = !q.unit.empty() && !(below && q.unit == L"W") && q.second < 0;
        const float u = shows ? pen_.measure(q.unit, unit).w + 2 : 0, f = pen_.measure(q.figure, figure).w, from = x - (f + u) / 2;
        say(q.figure, from + (q.figure.back() == L'\u00B0' ? 2 : 0), y + size * .36f, figure);
        if (shows) say(q.unit, from + f + 2, y + size * .36f, unit);
    }
    say(q.word, x, y + r + w / 2 + 7.5f, {.font = Font::Strong, .size = 11.5f, .rgb = dim ? t.text3 : t.text2, .side = draw::Words::Middle});
    if (below && !dim) say(q.below, x, y + r + w / 2 + 20.5f, {.size = 10.5f, .rgb = q.tone == MiniSays::Plain ? t.text3 : tone, .side = draw::Words::Middle});
}

std::tuple<float, float, float> MiniPicture::ring_at(size_t i) const { return form_ == MiniForm::Large ? std::tuple{56 + static_cast<float>(i) * 80, 28.f, 6.f} : std::tuple{48 + static_cast<float>(i) * 74, 28.f, 6.f}; }

void MiniPicture::rings(const MiniSays& s, const MiniHand& hand) {
    const bool large = form_ == MiniForm::Large;
    rings_ = {0, ring_y_ - 40, large ? kWide : 48 + 2 * 74.f + 38, ring_y_ + 33};
    for (size_t i = 0; i < s.rings.size(); ++i) {
        const MiniSays::Ring& q = s.rings[i];
        const auto [at, second] = i < hand.turned.size() ? hand.turned[i] : std::pair{q.at, q.second};
        const auto [x, r, w] = ring_at(i);
        dial(q, s.dim, x, ring_y_, r, w, large ? 17 : 15.5f, at, second);
    }
}

// VRAM and RAM as tiny rings, their words left of them, then the temperature. When the figure is long, first the temperature gives way, then RAM.
void MiniPicture::tiny(const MiniSays& s, float after) {
    Pen& p = pen_;
    constexpr float kEdge = kWide - 42 + 2, r = 11.8f, y = 20;
    const draw::Words word = {.size = 10.5f, .rgb = kGlassQuiet}, figure = {.font = Font::FigureStrong, .size = 11, .rgb = kGlassText, .side = draw::Words::Middle};
    std::vector<float> wide;
    for (const MiniSays::Ring& q : s.rings) wide.push_back(27 + (q.word.empty() ? 0 : p.measure(q.word, word).w + 4));
    const auto total = [&wide] { float all = wide.empty() ? 0 : 9 * static_cast<float>(wide.size() - 1); for (const float w : wide) all += w; return all; };
    while (!wide.empty() && after + 12 + total() > kEdge) wide.pop_back();
    float at = kEdge - total();
    for (size_t i = 0; i < wide.size(); ++i) {
        const MiniSays::Ring& q = s.rings[i];
        const float x = at + wide[i] - 13.5f, to = kFirst + kRound * std::min(1.f, q.at);
        const auto stroke = [&](float end, ID2D1Brush* brush, float thick) {
            draw::Track way;
            arc(way, x, y, r, kFirst, end);
            p.stroke(way.done(), brush, thick);
        };
        if (!q.word.empty()) say(q.word, at, 24, word);
        stroke(kFirst + kRound, p.ink(0x000000), 4);
        stroke(kFirst + kRound, p.down(8, 32, {{0, 0x2e2420}, {1, 0x54463e}}).Get(), 2.4f);
        if (q.at > .004f) {
            const Stop amber[] = {{0, 0xd07a14}, {1, 0xffbe50}};
            const D2D1_POINT_2F end = on_ring(x, y, r, to);
            if (q.tone == MiniSays::Plain) stroke(to, p.line({x - 10, 32}, {x + 10, 8}, amber).Get(), 2.4f);
            else stroke(to, p.ink(q.tone == MiniSays::Bad ? 0xf0523a : 0xf2c230), 2.4f);
            p.pool(end.x, end.y, 5, 5, {{0, 0xffe9b0, .82f}, {.35f, 0xffc658, .44f}, {1, 0xf59a22, 0}});
        }
        say(q.figure, x, 24, figure);
        at += wide[i] + 9;
    }
}

// Three, always: what runs, what waits, what is downloaded. The line under one fills while its prompt is read, is lit from end to end while it writes, because nobody knows how long that will be, and is
// empty while it waits. The room that is left has the last ones, dim, with their time.
void MiniPicture::requests(const MiniSays& s, float y) {
    using Row = MiniSays::Row;
    Pen& p = pen_;
    const Theme& t = *theme_;
    if (s.rows.empty()) say(L"Requests of your clients show here.", kLeft, y + 18, {.size = 12, .rgb = t.text3});
    for (size_t i = 0; i < s.rows.size(); ++i) {
        const Row& r = s.rows[i];
        const bool dim = r.kind == Row::Past || s.dim, load = r.kind == Row::Download, lit = !dim && r.kind != Row::Waits;
        const float b = y + 18 + static_cast<float>(i) * kRow, line = b + 7.5f;
        areas_.emplace_back(b - 15, load ? Download : Requests);
        say(r.who, kLeft, b, {.font = dim ? Font::Medium : Font::Strong, .size = 12, .rgb = s.dim ? t.text3 : dim ? t.text2 : t.text, .room = load ? 170.f : 128.f});
        say(r.what, load ? 196.f : 152.f, b, {.size = 11, .rgb = dim ? t.text3 : t.text2, .room = 110});
        if (lit && !load) say(r.figure, kRight, b, {.font = Font::FigureStrong, .size = 14, .rgb = t.hot, .side = draw::Words::Right});
        else say(r.figure, kRight, b, {.size = 11, .rgb = t.text3, .side = draw::Words::Right});
        if (dim) continue;
        const auto way = [&](float at, float to, ID2D1Brush* brush, float thick) { p.rt->DrawLine({kLeft + 1, at}, {to, at}, brush, thick, p.round()); };
        way(line, kRight - 1, p.ink(t.line_lip.rgb, t.line_lip.a), 3.4f);
        way(line - .4f, kRight - 1, p.ink(t.line_bed), 2.6f);
        if (!lit || r.done <= .01f) continue;
        const float end = kLeft + 1 + (kRight - kLeft - 2) * r.done;
        way(line - .4f, end, p.ink(0xff961e, .12f), 5);
        way(line - .4f, end, p.across(kLeft, end, {{0, 0xb9620c}, {.55f, 0xf59a22}, {1, 0xffc658}}).Get(), 1.8f);
        p.pool(end, line - .4f, 7, 7, {{0, 0xffe9b0, .78f}, {.3f, 0xffc658, .5f}, {1, 0xf59a22, 0}});
    }
    if (!s.more.empty()) {
        const float b = y + 18 + static_cast<float>(kMiniRows - 1) * kRow;
        areas_.emplace_back(b - 15, Requests);
        say(s.more, kLeft, b, {.size = 12, .rgb = t.text3});
    }
}

// What has no limit, in two lines: words dim, figures a little brighter. The key stands beside the lower one, and the last things in it give way.
void MiniPicture::quiet_lines(const MiniSays& s, float y) {
    Pen& p = pen_;
    const Theme& t = *theme_;
    const draw::Words word = {.size = 10.5f, .rgb = t.text3}, figure = {.font = Font::Medium, .size = 10.5f, .rgb = s.dim ? t.text3 : t.text2};
    draw::Words wrong = figure;
    wrong.rgb = t.bad;
    wrong_end_ = 0;
    for (size_t i = 0; i < 2; ++i) {
        const float b = y + 16 + static_cast<float>(i) * 17, to = kRight - (i ? key_wide(s) + 10 : 0);
        float x = kLeft;
        if (i == 0 && !s.wrong.empty()) wrong_end_ = x + say(s.wrong, x, b, wrong) + 5, x = wrong_end_ + 6;                             // it comes first: the only thing here that somebody has to look at
        for (const auto& [name, value] : s.quiet[i]) {
            const float wide = p.measure(name, word).w + (value.empty() ? 0 : 4 + p.measure(value, figure).w);
            if (x + wide > to) break;
            const float after = x + say(name, x, b, word) + 4;
            if (!value.empty()) say(value, after, b, figure);
            x += wide + 11;
        }
    }
}

RECT MiniPicture::turned() const { return {0, static_cast<LONG>(rings_.top * scale_), static_cast<LONG>(std::ceil(rings_.right * scale_)), static_cast<LONG>(std::ceil(rings_.bottom * scale_))}; }

bool MiniPicture::turn(draw::Sheet& on, const MiniSays& says, const MiniHand& hand) {
    if (form_ == MiniForm::Small || !ground_ || on.w != static_cast<int>(std::lround(w_ * scale_)) || rings_.right <= 0) return false;
    ID2D1RenderTarget* const rt = on.begin(on.w, on.h, 96 * scale_, true);
    if (!rt) return false;
    pen_.on(rt);
    rt->PushAxisAlignedClip(rings_, D2D1_ANTIALIAS_MODE_ALIASED);
    put(ground_.Get());
    put(channels_.Get(), 1, whole(ring_y_ - 38));
    rings(says, hand);
    rt->PopAxisAlignedClip();
    pen_.off();
    if (on.end()) return true;
    let_go();
    return false;
}

MiniPicture::Area MiniPicture::area(float x, float y) const {
    Area a = Glass;
    for (const auto& [from, what] : areas_)
        if (y >= from) a = what;
    return a == Quiet && x < wrong_end_ ? Wrong : a;
}

bool MiniPicture::draw(draw::Sheet& on, MiniForm f, float scale, const Theme& t, const MiniSays& says, const MiniHand& hand) {
    const SIZE d = dots(f, says.cards.size(), scale);
    ID2D1RenderTarget* const rt = on.begin(d.cx, d.cy, 96 * scale);
    if (!rt) return false;
    prepare(rt, f, scale, t, d.cx, d.cy);
    pen_.on(rt);
    if (f == MiniForm::Small) {
        fuse(says, hand);
    } else {
        const float dot = std::max(1.f, std::round(scale)) / scale;
        const auto shape = draw::plate(0, 0, w_, h_, 16);
        {
            const Pen::Inside in(pen_, shape.Get());
            plate(f, says, hand);
        }
        rt->DrawRoundedRectangle({{dot / 2, dot / 2, w_ - dot / 2, h_ - dot / 2}, 16 - dot / 2, 16 - dot / 2}, pen_.ink(t.plate_edge), dot);
        rt->DrawLine({16, dot * 1.5f}, {w_ - 16, dot * 1.5f}, pen_.ink(t.plate_lit.rgb, t.plate_lit.a), dot);
    }
    pen_.off();
    if (!on.end() || broken_) {
        let_go();
        return false;
    }
    if (says.state == State::Ended || says.state == State::Starting) {                                // there is no server: no colour but the one of the way out
        const RECT key = {static_cast<LONG>((key_.left - 3) * scale), static_cast<LONG>((key_.top - 3) * scale), static_cast<LONG>((key_.right + 3) * scale), static_cast<LONG>((key_.bottom + 3) * scale)};
        on.grey(key_.right > 0 ? &key : nullptr);
    }
    return true;
}

}  // namespace bfuzed::studio
