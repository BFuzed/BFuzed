#include "draw.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../res/resource.h"

namespace bfuzed::studio::draw {
// ---------------------------------------------------------------------------------------------------------------- factories and fonts

Kit& kit() {
    static Kit k;
    return k;
}

namespace {
// In software, because the memory of the card belongs to the models. Alone, because Windows would wake a helper on every core for each picture, and to wake them costs more than pictures as small as ours do.
ComPtr<ID2D1Device> device_for(ID2D1Factory1* shapes) {
    ComPtr<ID3D11Device> d;
    ComPtr<IDXGIDevice> x;
    ComPtr<ID2D1Device> made;
    for (const UINT alone : {UINT{D3D11_CREATE_DEVICE_SINGLETHREADED | D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS}, UINT{0}})
        if (!d) D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT | alone, nullptr, 0, D3D11_SDK_VERSION, &d, nullptr, nullptr);
    if (d && SUCCEEDED(d.As(&x))) shapes->CreateDevice(x.Get(), &made);
    return made;
}

}  // namespace

bool Kit::open() {
    if (shapes && !device) device = device_for(shapes.Get());
    if (shapes) return device != nullptr;
    if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, shapes.GetAddressOf()))) return false;
    device = device_for(shapes.Get());
    if (!device || FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_ISOLATED, __uuidof(IDWriteFactory5), reinterpret_cast<IUnknown**>(words.GetAddressOf())))) {
        device.Reset();
        shapes.Reset();
        return false;
    }
    if (SUCCEEDED(words->CreateTypography(&even))) even->AddFontFeature({DWRITE_FONT_FEATURE_TAG_TABULAR_FIGURES, 1});
    static_cast<IDWriteFactory3*>(words.Get())->CreateCustomRenderingParams(1.8f, .5f, .5f, 0, DWRITE_PIXEL_GEOMETRY_FLAT, DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC, DWRITE_GRID_FIT_MODE_DISABLED, &letters);
    ComPtr<IDWriteFontSetBuilder1> set;
    if (FAILED(words->CreateInMemoryFontFileLoader(&loader_)) || FAILED(words->RegisterFontFileLoader(loader_.Get())) || FAILED(words->CreateFontSetBuilder(&set))) return true;                 // then with the fonts of Windows
    for (int id = IDR_FONT_FIRST; id <= IDR_FONT_LAST; ++id) {
        const HRSRC r = FindResourceW(nullptr, MAKEINTRESOURCEW(id), RT_RCDATA);
        const HGLOBAL g = r ? LoadResource(nullptr, r) : nullptr;
        ComPtr<IDWriteFontFile> file;
        if (g && SUCCEEDED(loader_->CreateInMemoryFontFileReference(words.Get(), LockResource(g), SizeofResource(nullptr, r), nullptr, &file))) set->AddFontFile(file.Get());
    }
    ComPtr<IDWriteFontSet> all;
    if (SUCCEEDED(set->CreateFontSet(&all))) words->CreateFontCollectionFromFontSet(all.Get(), &fonts);
    return true;
}

void Kit::let_go() {
    fonts.Reset();
    even.Reset();
    letters.Reset();
    if (words && loader_) words->UnregisterFontFileLoader(loader_.Get());
    loader_.Reset();
    words.Reset();
    device.Reset();
    shapes.Reset();
}

// ---------------------------------------------------------------------------------------------------------------- shapes

ComPtr<ID2D1PathGeometry> outline(const char* s, bool filled) {
    ComPtr<ID2D1PathGeometry> g;
    kit().factory()->CreatePathGeometry(&g);
    ComPtr<ID2D1GeometrySink> k;
    g->Open(&k);
    k->SetFillMode(D2D1_FILL_MODE_WINDING);
    D2D1_POINT_2F p{}, last{}, first{};
    bool open = false, known = true;
    char c = 0;
    const auto skip = [&] { while (*s == ' ' || *s == ',' || *s == '\n') ++s; };
    const auto number = [&] {
        skip();
        char* e = nullptr;
        const float v = std::strtof(s, &e);
        s = e;
        return v;
    };
    const auto point = [&](bool rel) {
        D2D1_POINT_2F q;
        q.x = number() + (rel ? p.x : 0);
        q.y = number() + (rel ? p.y : 0);
        return q;
    };
    for (skip(); *s && known; skip()) {
        if (std::isalpha(static_cast<unsigned char>(*s))) c = *s++;
        const bool rel = c >= 'a';
        switch (c & ~32) {
            case 'Z':
                if (open) k->EndFigure(D2D1_FIGURE_END_CLOSED);
                open = false;
                p = first;
                break;
            case 'M':
                if (open) k->EndFigure(D2D1_FIGURE_END_OPEN);
                p = last = first = point(rel);
                k->BeginFigure(p, filled ? D2D1_FIGURE_BEGIN_FILLED : D2D1_FIGURE_BEGIN_HOLLOW);
                open = true;
                c = rel ? 'l' : 'L';                          // more points behind it are lines
                break;
            case 'L': k->AddLine(p = last = point(rel)); break;
            case 'H': p.x = number() + (rel ? p.x : 0); k->AddLine(last = p); break;
            case 'V': p.y = number() + (rel ? p.y : 0); k->AddLine(last = p); break;
            case 'C':
            case 'S': {
                D2D1_BEZIER_SEGMENT b;
                b.point1 = (c & ~32) == 'C' ? point(rel) : D2D1_POINT_2F{2 * p.x - last.x, 2 * p.y - last.y};
                b.point2 = point(rel);
                b.point3 = point(rel);
                k->AddBezier(b);
                last = b.point2;
                p = b.point3;
                break;
            }
            case 'Q': {
                D2D1_QUADRATIC_BEZIER_SEGMENT q;
                q.point1 = point(rel);
                q.point2 = point(rel);
                k->AddQuadraticBezier(q);
                p = last = q.point2;
                break;
            }
            case 'A': {
                D2D1_ARC_SEGMENT a;
                a.size.width = number();
                a.size.height = number();
                a.rotationAngle = number();
                a.arcSize = number() != 0 ? D2D1_ARC_SIZE_LARGE : D2D1_ARC_SIZE_SMALL;
                a.sweepDirection = number() != 0 ? D2D1_SWEEP_DIRECTION_CLOCKWISE : D2D1_SWEEP_DIRECTION_COUNTER_CLOCKWISE;
                a.point = point(rel);
                k->AddArc(a);
                p = last = a.point;
                break;
            }
            default: known = false;
        }
    }
    if (open) k->EndFigure(D2D1_FIGURE_END_OPEN);
    k->Close();
    return g;
}

ComPtr<ID2D1RoundedRectangleGeometry> plate(float x, float y, float w, float h, float corner) {
    ComPtr<ID2D1RoundedRectangleGeometry> g;
    kit().factory()->CreateRoundedRectangleGeometry(D2D1::RoundedRect({x, y, x + w, y + h}, corner, corner), &g);
    return g;
}

Track::Track(bool filled) : filled_(filled) {
    kit().factory()->CreatePathGeometry(&shape_);
    shape_->Open(&sink_);
    sink_->SetFillMode(D2D1_FILL_MODE_WINDING);
}
Track& Track::M(float x, float y) {
    if (open_) sink_->EndFigure(D2D1_FIGURE_END_OPEN);
    sink_->BeginFigure(at_ = {x, y}, filled_ ? D2D1_FIGURE_BEGIN_FILLED : D2D1_FIGURE_BEGIN_HOLLOW);
    open_ = true;
    return *this;
}
Track& Track::Z() {
    if (open_) sink_->EndFigure(D2D1_FIGURE_END_CLOSED);
    open_ = false;
    return *this;
}
ID2D1PathGeometry* Track::done() {
    if (sink_) {
        if (open_) sink_->EndFigure(D2D1_FIGURE_END_OPEN);
        sink_->Close();
        sink_.Reset();
    }
    return shape_.Get();
}

// ---------------------------------------------------------------------------------------------------------------- the bitmap

bool Sheet::blank(int width, int height) {
    if (width == w && height == h && bitmap_) {
        std::memset(dots, 0, static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
        return true;
    }
    let_go();
    if (width < 1 || height < 1) return false;
    w = width;
    h = height;
    dc_ = CreateCompatibleDC(nullptr);
    BITMAPINFO b{};
    b.bmiHeader = {sizeof(BITMAPINFOHEADER), w, -h, 1, 32, BI_RGB, 0, 0, 0, 0, 0};
    void* bits = nullptr;
    bitmap_ = CreateDIBSection(dc_, &b, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (!bitmap_) {
        let_go();
        return false;
    }
    dots = static_cast<unsigned*>(bits);
    before_ = SelectObject(dc_, bitmap_);
    return true;
}

ID2D1RenderTarget* Sheet::begin(int width, int height, float dpi, bool over) {
    if (!kit().open()) return nullptr;
    if (width != w || height != h || !target_) {
        if (!blank(width, height)) return nullptr;
        const D2D1_SIZE_U all = {static_cast<UINT32>(w), static_cast<UINT32>(h)};
        const auto bitmap = [&](D2D1_BITMAP_OPTIONS o, ComPtr<ID2D1Bitmap1>& to) {
            return target_->CreateBitmap(all, nullptr, 0, D2D1::BitmapProperties1(o | D2D1_BITMAP_OPTIONS_CANNOT_DRAW, {DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED}, dpi, dpi), &to);
        };
        if (FAILED(kit().device->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, &target_)) || FAILED(bitmap(D2D1_BITMAP_OPTIONS_TARGET, paper_)) || FAILED(bitmap(D2D1_BITMAP_OPTIONS_CPU_READ, copy_))) {
            let_go();
            kit().device.Reset();                             // Windows may have taken it away: another one draws the next picture
            return nullptr;
        }
        target_->SetTarget(paper_.Get());
    }
    target_->SetDpi(dpi, dpi);
    target_->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);                               // coloured edges need a ground that is known
    if (kit().letters) target_->SetTextRenderingParams(kit().letters.Get());
    target_->BeginDraw();
    target_->SetTransform(D2D1::Matrix3x2F::Identity());
    if (!over) target_->Clear(D2D1_COLOR_F{0, 0, 0, 0});
    return target_.Get();
}

bool Sheet::end() {
    D2D1_MAPPED_RECT m{};
    if (!target_ || FAILED(target_->EndDraw()) || FAILED(copy_->CopyFromBitmap(nullptr, paper_.Get(), nullptr)) || FAILED(copy_->Map(D2D1_MAP_OPTIONS_READ, &m))) {
        let_go();
        kit().device.Reset();
        return false;
    }
    for (int y = 0; y < h; ++y) std::memcpy(dots + static_cast<size_t>(y) * static_cast<size_t>(w), m.bits + static_cast<size_t>(y) * m.pitch, static_cast<size_t>(w) * 4);
    copy_->Unmap();
    return true;
}

void Sheet::show(HWND window, float opacity, const POINT* at, const RECT* only) const {
    if (!bitmap_) return;
    POINT from = {0, 0}, to = at ? *at : POINT{};
    SIZE size = {w, h};
    BLENDFUNCTION f = {AC_SRC_OVER, 0, static_cast<BYTE>(std::lround(std::clamp(opacity, 0.f, 1.f) * 255)), AC_SRC_ALPHA};
    UPDATELAYEREDWINDOWINFO u{};
    u.cbSize = sizeof(u);
    u.pptDst = at ? &to : nullptr;
    u.psize = &size;
    u.hdcSrc = dc_;
    u.pptSrc = &from;
    u.pblend = &f;
    u.dwFlags = ULW_ALPHA;
    u.prcDirty = only;
    UpdateLayeredWindowIndirect(window, &u);
}

void Sheet::grey(const RECT* but) {
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (but && x >= but->left && x < but->right && y >= but->top && y < but->bottom) continue;
            unsigned& p = dots[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            const unsigned v = ((p >> 16 & 255) * 77 + (p >> 8 & 255) * 150 + (p & 255) * 29) >> 8;
            p = (p & 0xff000000) | v << 16 | v << 8 | v;
        }
}

void Sheet::let_go() {
    target_.Reset();
    paper_.Reset();
    copy_.Reset();
    if (dc_ && before_) SelectObject(dc_, before_);
    if (bitmap_) DeleteObject(bitmap_);
    if (dc_) DeleteDC(dc_);
    dc_ = nullptr;
    bitmap_ = nullptr;
    before_ = nullptr;
    dots = nullptr;
    w = h = 0;
}

// Three box blurs, one after the other, come close to a bell curve.
std::vector<unsigned> shadows(const unsigned* dots, int w, int h, std::initializer_list<Fall> falls) {
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<float> a(n), b(n), all(n * 4);
    for (const Fall& f : falls) {
        const int down = static_cast<int>(std::lround(f.down)), r = std::max(1, static_cast<int>(std::lround(f.soft - .5f)));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) a[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = y < down ? 0 : static_cast<float>(dots[static_cast<size_t>(y - down) * static_cast<size_t>(w) + static_cast<size_t>(x)] >> 24) / 255;
        const auto pass = [r](const std::vector<float>& in, std::vector<float>& out, int length, int lines, size_t step, size_t next) {
            for (int l = 0; l < lines; ++l) {
                const float* const from = in.data() + static_cast<size_t>(l) * next;
                float* const to = out.data() + static_cast<size_t>(l) * next;
                const auto at = [&](int i) { return i < 0 || i >= length ? 0.f : from[static_cast<size_t>(i) * step]; };
                float sum = 0;
                for (int i = -r; i <= r; ++i) sum += at(i);
                for (int i = 0; i < length; ++i) {
                    to[static_cast<size_t>(i) * step] = sum / static_cast<float>(2 * r + 1);
                    sum += at(i + r + 1) - at(i - r);
                }
            }
        };
        for (int i = 0; i < 3; ++i) {
            pass(a, b, w, h, 1, static_cast<size_t>(w));
            pass(b, a, h, w, static_cast<size_t>(w), 1);
        }
        const float rgb[] = {static_cast<float>(f.rgb & 255), static_cast<float>(f.rgb >> 8 & 255), static_cast<float>(f.rgb >> 16 & 255)};
        for (size_t i = 0; i < n; ++i) {                      // one over the other
            const float s = std::clamp(a[i], 0.f, 1.f) * f.a;
            for (size_t c = 0; c < 3; ++c) all[i * 4 + c] = rgb[c] * s + all[i * 4 + c] * (1 - s);
            all[i * 4 + 3] = 255 * s + all[i * 4 + 3] * (1 - s);
        }
    }
    std::vector<unsigned> shade(n);
    for (size_t i = 0; i < n; ++i) {
        const float free = 1 - static_cast<float>(dots[i] >> 24) / 255;
        const auto v = [&](size_t c) { return static_cast<unsigned>(std::lround(std::clamp(all[i * 4 + c] * free, 0.f, 255.f))); };
        shade[i] = v(3) << 24 | v(2) << 16 | v(1) << 8 | v(0);
    }
    return shade;
}

void lay_under(Sheet& s, const std::vector<unsigned>& shade) {
    if (!s.dots || shade.size() != static_cast<size_t>(s.w) * static_cast<size_t>(s.h)) return;
    for (size_t i = 0; i < shade.size(); ++i) s.dots[i] += shade[i];                                  // what lies under the drawing is not in it: the sum stays below 256
}

// ---------------------------------------------------------------------------------------------------------------- the pen

void Pen::on(ID2D1RenderTarget* target) {
    if (rt == target && solid_) return;
    rt = target;
    solid_.Reset();
    rt->CreateSolidColorBrush(colour(0), &solid_);
}

void Pen::let_go() {
    off();
    round_.Reset();
    laid_.clear();
    formats_.clear();
    paths_.clear();
}

ID2D1SolidColorBrush* Pen::ink(unsigned rgb, float a) {
    solid_->SetColor(colour(rgb, a));
    return solid_.Get();
}

ComPtr<ID2D1LinearGradientBrush> Pen::line(D2D1_POINT_2F a, D2D1_POINT_2F b, std::span<const Stop> s) {
    D2D1_GRADIENT_STOP all[24];
    const size_t n = std::min(s.size(), std::size(all));
    for (size_t i = 0; i < n; ++i) all[i] = {s[i].at, colour(s[i].rgb, s[i].a)};
    ComPtr<ID2D1GradientStopCollection> c;
    rt->CreateGradientStopCollection(all, static_cast<UINT32>(n), &c);
    ComPtr<ID2D1LinearGradientBrush> g;
    rt->CreateLinearGradientBrush(D2D1::LinearGradientBrushProperties(a, b), c.Get(), &g);
    return g;
}

void Pen::pool(float x, float y, float rx, float ry, std::initializer_list<Stop> s) {
    D2D1_GRADIENT_STOP all[8];
    UINT32 n = 0;
    for (const Stop& i : s) all[n++] = {i.at, colour(i.rgb, i.a)};
    ComPtr<ID2D1GradientStopCollection> c;
    rt->CreateGradientStopCollection(all, n, &c);
    ComPtr<ID2D1RadialGradientBrush> g;
    rt->CreateRadialGradientBrush(D2D1::RadialGradientBrushProperties({x, y}, {0, 0}, rx, ry), c.Get(), &g);
    if (g) rt->FillEllipse({{x, y}, rx, ry}, g.Get());
}

ID2D1PathGeometry* Pen::path(const char* svg, bool filled) {
    for (const auto& p : paths_)
        if (p.first == svg) return p.second.Get();
    paths_.emplace_back(svg, outline(svg, filled));
    return paths_.back().second.Get();
}

ID2D1StrokeStyle* Pen::round() {
    if (!round_) kit().factory()->CreateStrokeStyle({D2D1_CAP_STYLE_ROUND, D2D1_CAP_STYLE_ROUND, D2D1_CAP_STYLE_ROUND, D2D1_LINE_JOIN_ROUND, 10, D2D1_DASH_STYLE_SOLID, 0}, nullptr, 0, &round_);
    return round_.Get();
}

void Pen::stroke_part(ID2D1Geometry* g, ID2D1Brush* b, float thick, float from, float to) {
    float length = 0;
    g->ComputeLength(nullptr, &length);
    if (to <= from || length <= 0) return;
    const float whole = length / thick, dashes[] = {(to - from) * whole, 2 * whole};                 // in thicknesses of the line, as the system wants them
    ComPtr<ID2D1StrokeStyle> part;
    kit().factory()->CreateStrokeStyle({D2D1_CAP_STYLE_ROUND, D2D1_CAP_STYLE_ROUND, D2D1_CAP_STYLE_FLAT, D2D1_LINE_JOIN_ROUND, 10, D2D1_DASH_STYLE_CUSTOM, -from * whole}, dashes, 2, &part);
    rt->DrawGeometry(g, b, thick, part.Get());
}

namespace {
DWRITE_LINE_METRICS first_line(IDWriteTextLayout* l) {
    std::vector<DWRITE_LINE_METRICS> all(8);
    UINT32 n = 0;
    if (l->GetLineMetrics(all.data(), static_cast<UINT32>(all.size()), &n) == E_NOT_SUFFICIENT_BUFFER) {
        all.resize(n);
        l->GetLineMetrics(all.data(), n, &n);
    }
    return all[0];
}
}  // namespace

ComPtr<IDWriteTextLayout> Pen::lay(const std::wstring& s, const Words& how, DWRITE_TEXT_METRICS& m) {
    const int key = static_cast<int>(how.size * 100) * 8 + static_cast<int>(how.font);
    IDWriteTextFormat* format = nullptr;
    for (const auto& f : formats_)
        if (f.first == key) format = f.second.Get();
    if (!format) {
        static constexpr struct { const wchar_t *own, *else_; DWRITE_FONT_WEIGHT weight; } kFonts[] = {
            {L"BFuzed Text", L"Segoe UI", DWRITE_FONT_WEIGHT_NORMAL}, {L"BFuzed Text", L"Segoe UI", DWRITE_FONT_WEIGHT_MEDIUM}, {L"BFuzed Text", L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD},
            {L"BFuzed Figures", L"Segoe UI", DWRITE_FONT_WEIGHT_MEDIUM}, {L"BFuzed Figures", L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD}, {L"BFuzed Mono", L"Consolas", DWRITE_FONT_WEIGHT_NORMAL}};
        const auto& f = kFonts[static_cast<int>(how.font)];
        UINT32 where = 0;
        BOOL there = FALSE;
        if (kit().fonts) kit().fonts->FindFamilyName(f.own, &where, &there);
        ComPtr<IDWriteTextFormat> made;
        kit().words->CreateTextFormat(there ? f.own : f.else_, there ? kit().fonts.Get() : nullptr, f.weight, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, how.size, L"en-us", &made);
        format = made.Get();
        formats_.emplace_back(key, std::move(made));
    }
    const DWRITE_TEXT_RANGE all = {0, static_cast<UINT32>(s.size())};
    const bool limited = how.wraps && how.lines > 0;
    ComPtr<IDWriteTextLayout> l;
    kit().words->CreateTextLayout(s.c_str(), all.length, format, how.room > 0 ? how.room : 8000, 8000, &l);
    l->SetWordWrapping(how.room > 0 && how.wraps ? DWRITE_WORD_WRAPPING_WRAP : DWRITE_WORD_WRAPPING_NO_WRAP);
    if (kit().even) l->SetTypography(kit().even.Get(), all);
    if (how.spacing != 0) {
        ComPtr<IDWriteTextLayout1> one;
        if (SUCCEEDED(l.As(&one))) one->SetCharacterSpacing(0, how.spacing, 0, all);
    }
    if (how.room > 0 && (!how.wraps || limited)) {
        ComPtr<IDWriteInlineObject> dots;
        kit().words->CreateEllipsisTrimmingSign(l.Get(), &dots);
        const DWRITE_TRIMMING t = {limited ? DWRITE_TRIMMING_GRANULARITY_WORD : DWRITE_TRIMMING_GRANULARITY_CHARACTER, 0, 0};
        l->SetTrimming(&t, dots.Get());
    }
    if (how.wraps && how.step > 0) l->SetLineSpacing(DWRITE_LINE_SPACING_METHOD_UNIFORM, how.step, how.step * .75f);
    if (limited) l->SetMaxHeight(first_line(l.Get()).height * static_cast<float>(how.lines) + 1);     // so high that no line more fits
    l->GetMetrics(&m);
    return l;
}

const Pen::Laid& Pen::laid(const std::wstring& s, const Words& how) {
    constexpr size_t kMost = 96;
    const int lines = how.wraps ? how.lines + 1 : 0;
    Laid* oldest = nullptr;
    for (Laid& l : laid_) {
        if (l.size == how.size && l.font == how.font && l.room == how.room && l.spacing == how.spacing && l.step == how.step && l.lines == lines && l.text == s) return l.used = ++uses_, l;
        if (!oldest || l.used < oldest->used) oldest = &l;
    }
    Laid l = {s, how.size, how.spacing, how.room, how.step, how.font, lines, nullptr, {}, ++uses_};
    l.layout = lay(s, how, l.metrics);
    if (laid_.size() < kMost) return laid_.emplace_back(std::move(l));
    return *oldest = std::move(l);
}
Size Pen::measure(const std::wstring& s, const Words& how) {
    const DWRITE_TEXT_METRICS& m = laid(s, how).metrics;
    return {m.widthIncludingTrailingWhitespace, m.height};
}

Size Pen::write(const std::wstring& s, float x, float y, const Words& how) {
    if (s.empty()) return {};
    const Laid& of = laid(s, how);
    const DWRITE_TEXT_METRICS& m = of.metrics;
    IDWriteTextLayout* const l = of.layout.Get();
    const float w = m.widthIncludingTrailingWhitespace;
    x = how.side == Words::Right ? x - w : how.side == Words::Middle ? x - w / 2 : x;
    if (how.whole) x = std::round(x), y = std::round(y);
    if (how.on_line) y -= first_line(l).baseline;
    rt->DrawTextLayout({x, y}, l, ink(how.rgb, how.opacity), D2D1_DRAW_TEXT_OPTIONS_NO_SNAP);
    if (how.edge > 0) rt->DrawTextLayout({x, y - how.edge}, l, ink(how.edge_rgb), D2D1_DRAW_TEXT_OPTIONS_NO_SNAP);
    return {w, m.height};
}

Size Pen::write_in(const std::wstring& s, float x, float y, const Words& how) {
    if (s.empty()) return {};
    DWRITE_TEXT_METRICS m{};
    const ComPtr<IDWriteTextLayout> l = lay(s, how, m);
    l->SetTextAlignment(how.side == Words::Middle ? DWRITE_TEXT_ALIGNMENT_CENTER : how.side == Words::Right ? DWRITE_TEXT_ALIGNMENT_TRAILING : DWRITE_TEXT_ALIGNMENT_LEADING);
    rt->DrawTextLayout({x, y}, l.Get(), ink(how.rgb, how.opacity), D2D1_DRAW_TEXT_OPTIONS_NO_SNAP);
    return {m.widthIncludingTrailingWhitespace, m.height};
}

}  // namespace bfuzed::studio::draw
