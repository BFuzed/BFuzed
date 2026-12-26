#pragma once
// Everything this program draws by itself: mini window, menu, the words before the page is there.
//
// The processor draws into a bitmap of ours, and that bitmap is the window (UpdateLayeredWindow): any outline, any shadow, every dot with its own transparency. It takes no memory of the card, no thread of
// it runs while nothing is drawn, and it is there after a few milliseconds; the same picture drawn by the card keeps 25 MB of it and wakes the driver 70 times a second for ever.
#include "win.hpp"

#include <d2d1_1.h>
#include <d3d11.h>
#include <dwrite_3.h>

#include <initializer_list>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace bfuzed::studio::draw {
enum class Font { Text, Medium, Strong, Figure, FigureStrong, Mono };

// The factories of the system and our fonts, which lie in the program and are not installed. Made when something is drawn for the first time.
struct Kit {
    ComPtr<ID2D1Factory1> shapes;
    ComPtr<ID2D1Device> device;                               // that draws, in software
    ComPtr<IDWriteFactory5> words;
    ComPtr<IDWriteFontCollection1> fonts;
    ComPtr<IDWriteTypography> even;                           // figures of equal width, so that nothing trembles when one changes
    ComPtr<IDWriteRenderingParams3> letters;                  // smoothed in grey and not bent to the grid: they lie on a see-through ground
    ID2D1Factory* factory() const { return shapes.Get(); }
    bool open();
    void let_go();                                            // when nothing of ours is to be seen any more

private:
    ComPtr<IDWriteInMemoryFontFileLoader> loader_;
};
Kit& kit();

inline D2D1_COLOR_F colour(unsigned rgb, float a = 1) { return D2D1::ColorF(rgb, a); }
struct Stop { float at; unsigned rgb; float a = 1; };         // of a gradient

// The outline of a drawing as SVG writes it: M L H V C S Q A Z, large letters (from the corner) and small ones (from the last point).
ComPtr<ID2D1PathGeometry> outline(const char* svg, bool filled);
ComPtr<ID2D1RoundedRectangleGeometry> plate(float x, float y, float w, float h, float corner);

// An outline that is made up while drawing.
class Track {
public:
    explicit Track(bool filled = false);
    Track& M(float x, float y);
    Track& L(float x, float y) { sink_->AddLine(at_ = {x, y}); return *this; }
    Track& H(float x) { return L(x, at_.y); }
    Track& V(float y) { return L(at_.x, y); }
    Track& Q(float x1, float y1, float x, float y) { sink_->AddQuadraticBezier({{x1, y1}, at_ = {x, y}}); return *this; }
    Track& C(float x1, float y1, float x2, float y2, float x, float y) { sink_->AddBezier({{x1, y1}, {x2, y2}, at_ = {x, y}}); return *this; }
    Track& A(float r, float x, float y, bool large) { sink_->AddArc({at_ = {x, y}, {r, r}, 0, D2D1_SWEEP_DIRECTION_CLOCKWISE, large ? D2D1_ARC_SIZE_LARGE : D2D1_ARC_SIZE_SMALL}); return *this; }
    Track& Z();
    ID2D1PathGeometry* done();

private:
    ComPtr<ID2D1PathGeometry> shape_;
    ComPtr<ID2D1GeometrySink> sink_;
    D2D1_POINT_2F at_{};
    bool filled_, open_ = false;
};

// A bitmap that is drawn on and then is the window.
class Sheet {
public:
    Sheet() = default;
    ~Sheet() { let_go(); }
    Sheet(const Sheet&) = delete;
    Sheet& operator=(const Sheet&) = delete;

    int w = 0, h = 0;
    unsigned* dots = nullptr;                                 // blue, green, red, opacity; the colours multiplied with it
    bool blank(int width, int height);                        // without a pen, for what is computed
    ID2D1RenderTarget* begin(int width, int height, float dpi, bool over = false);                    // empty and see-through, or over what is there; null: Windows gives none
    bool end();
    void show(HWND window, float opacity = 1, const POINT* at = nullptr, const RECT* only = nullptr) const;                             // only: nothing else in it has changed
    void grey(const RECT* but);                               // takes the colours out, except there
    HDC dc() const { return dc_; }
    void let_go();

private:
    HDC dc_ = nullptr;
    HBITMAP bitmap_ = nullptr;
    HGDIOBJ before_ = nullptr;
    ComPtr<ID2D1DeviceContext> target_;
    ComPtr<ID2D1Bitmap1> paper_, copy_;                       // on which it is drawn, and out of which `dots` are read
};

// The shadows that a drawing throws, without what lies under the drawing itself. `down` and `soft` (the deviation of the blur) in dots. As many dots as the drawing has: it needs air round it.
struct Fall { float down, soft; unsigned rgb; float a; };
std::vector<unsigned> shadows(const unsigned* dots, int w, int h, std::initializer_list<Fall> falls);
void lay_under(Sheet& s, const std::vector<unsigned>& shade);

struct Size { float w = 0, h = 0; };

// How words stand.
struct Words {
    Font font = Font::Text;
    float size = 14;
    unsigned rgb = 0;
    float opacity = 1;
    enum Side { Left, Right, Middle } side = Left;            // of x
    float room = 0;                                           // widest; what is longer ends in three dots, or goes on in the next line
    bool wraps = false;
    float spacing = 0;                                        // between the signs
    bool on_line = false;                                     // y is the line the letters stand on, not the upper edge
    bool whole = false;                                       // the left edge and the line are brought to whole units
    float edge = 0;                                           // the same words so much higher, in another colour: cut into something, with the light on their lower edge
    unsigned edge_rgb = 0;
    int lines = 0;                                            // with `wraps`: at most so many, then three dots
    float step = 0;                                           // with `wraps`: from line to line; 0: as the font has it
};

class Pen {
public:
    ID2D1RenderTarget* rt = nullptr;

    void on(ID2D1RenderTarget* target);                       // what follows is drawn there
    void off() { rt = nullptr, solid_.Reset(); }              // the target is gone, or will be
    void let_go();

    ID2D1SolidColorBrush* ink(unsigned rgb, float a = 1);
    ComPtr<ID2D1LinearGradientBrush> line(D2D1_POINT_2F a, D2D1_POINT_2F b, std::span<const Stop> s);
    ComPtr<ID2D1LinearGradientBrush> down(float y0, float y1, std::span<const Stop> s) { return line({0, y0}, {0, y1}, s); }
    ComPtr<ID2D1LinearGradientBrush> down(float y0, float y1, std::initializer_list<Stop> s) { return down(y0, y1, std::span(s.begin(), s.size())); }
    ComPtr<ID2D1LinearGradientBrush> across(float x0, float x1, std::initializer_list<Stop> s) { return line({x0, 0}, {x1, 0}, std::span(s.begin(), s.size())); }
    void pool(float x, float y, float rx, float ry, std::initializer_list<Stop> s);                   // light: a gradient from its middle to its edge

    ID2D1PathGeometry* path(const char* svg, bool filled = true);                                     // (its place in memory is its name: only for texts that stay where they are)
    ID2D1StrokeStyle* round();                                // ends and corners of a line
    void stroke(ID2D1Geometry* g, ID2D1Brush* b, float thick) { rt->DrawGeometry(g, b, thick, round()); }
    void stroke_part(ID2D1Geometry* g, ID2D1Brush* b, float thick, float from, float to);             // of its length, 0 to 1

    Size write(const std::wstring& s, float x, float y, const Words& how);
    Size write_in(const std::wstring& s, float x, float y, const Words& how);                         // x: the left edge of `room`; each line stands in it as `side` says
    Size measure(const std::wstring& s, const Words& how);

    // Within: moved and scaled. The old way comes back at the end of the block.
    class Moved {
    public:
        Moved(Pen& p, float x, float y, float scale = 1) : rt_(p.rt) {
            rt_->GetTransform(&was_);
            rt_->SetTransform(D2D1::Matrix3x2F::Scale(scale, scale) * D2D1::Matrix3x2F::Translation(x, y) * *D2D1::Matrix3x2F::ReinterpretBaseType(&was_));
        }
        ~Moved() { rt_->SetTransform(was_); }
        Moved(const Moved&) = delete;
        Moved& operator=(const Moved&) = delete;

    private:
        ID2D1RenderTarget* rt_;
        D2D1_MATRIX_3X2_F was_{};
    };
    // Within: only what lies inside this outline is drawn.
    class Inside {
    public:
        Inside(Pen& p, ID2D1Geometry* g, float opacity = 1) : rt_(p.rt) { rt_->PushLayer(D2D1::LayerParameters(D2D1::InfiniteRect(), g, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1::IdentityMatrix(), opacity), nullptr); }
        ~Inside() { rt_->PopLayer(); }
        Inside(const Inside&) = delete;
        Inside& operator=(const Inside&) = delete;

    private:
        ID2D1RenderTarget* rt_;
    };

private:
    ComPtr<IDWriteTextLayout> lay(const std::wstring& s, const Words& how, DWRITE_TEXT_METRICS& m);
    // Words that were laid out before: most of them stand there in the next picture, too. The figures that are new take the place of those that have not been used for longest.
    struct Laid {
        std::wstring text;
        float size, spacing, room, step;
        Font font;
        int lines;
        ComPtr<IDWriteTextLayout> layout;
        DWRITE_TEXT_METRICS metrics;
        unsigned used;
    };
    const Laid& laid(const std::wstring& s, const Words& how);
    std::vector<Laid> laid_;
    unsigned uses_ = 0;
    ComPtr<ID2D1SolidColorBrush> solid_;
    ComPtr<ID2D1StrokeStyle> round_;
    std::vector<std::pair<int, ComPtr<IDWriteTextFormat>>> formats_;
    std::vector<std::pair<const char*, ComPtr<ID2D1PathGeometry>>> paths_;
};

}  // namespace bfuzed::studio::draw
