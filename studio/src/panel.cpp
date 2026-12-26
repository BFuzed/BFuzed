#include "panel.hpp"

#include <uxtheme.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "../res/resource.h"

namespace bfuzed::studio {
namespace {
constexpr const wchar_t* kClass = L"BFuzed.Panel";
constexpr float kRoom = 520, kReading = 760, kKeyHigh = 36, kKeySize = 15, kBetween = 14, kInset = 12;
constexpr WORD kField = 99, kFirstKey = 100;                 // the controls

draw::Words title_words(const Theme& t) { return {.font = draw::Font::FigureStrong, .size = 24, .rgb = t.text, .side = draw::Words::Middle, .room = kRoom, .wraps = true}; }
draw::Words word_words(const Theme& t) { return {.font = draw::Font::FigureStrong, .size = 20, .rgb = t.text2, .side = draw::Words::Middle}; }
draw::Words text_words(const Theme& t) { return {.size = 15, .rgb = t.text2, .side = draw::Words::Middle, .room = kRoom, .wraps = true}; }
draw::Words below_words(const Theme& t) { return {.size = 14, .rgb = t.bad, .side = draw::Words::Middle, .room = kRoom, .wraps = true}; }
draw::Words log_words(const Theme& t) { return {.font = draw::Font::Mono, .size = 13, .rgb = t.text2, .room = kRoom - 28, .wraps = true, .lines = 4}; }

COLORREF gdi(unsigned rgb) { return RGB(rgb >> 16, rgb >> 8 & 255, rgb & 255); }

// As a field of Windows wants it.
std::wstring lines_of(const std::string& s) {
    std::wstring r;
    for (const wchar_t c : widen(s)) {
        if (c == L'\r') continue;
        if (c == L'\n') r += L'\r';
        r += c;
    }
    while (!r.empty() && (r.back() == L'\n' || r.back() == L'\r')) r.pop_back();
    return r;
}

}  // namespace

bool Panel::Says::operator==(const Says& o) const {
    return state == o.state && symbol == o.symbol && title == o.title && text == o.text && log == o.log && report == o.report && below == o.below &&
           std::equal(keys.begin(), keys.end(), o.keys.begin(), o.keys.end(), [](const Key& a, const Key& b) { return a.text == b.text && a.rests == b.rests; });
}

// Where everything stands, in units of the window.
struct Panel::Places {
    float symbol_x = 0, symbol_y = 0, symbol = 480, room = kRoom, title_y = 0, text_y = 0, log_y = 0, log_h = 0, report_y = 0, report_h = 0, below_y = 0, end = 0;
    std::vector<D2D1_RECT_F> keys;
};

Panel::Places Panel::places(float w, float h) {
    Places p;
    const Theme& t = *theme_;
    const bool reads = !says_.report.empty();                 // then the text gets the room, and the symbol gives way
    p.room = std::min(reads ? kReading : kRoom, w - 40);
    p.symbol = reads ? h < 640 ? 0.f : std::min(260.f, w - 60) : std::min(480.f, w - 60);
    const float high = p.symbol * 278 / 800;
    p.symbol_x = (w - p.symbol) / 2;
    p.symbol_y = reads ? keys_.high + 24 : std::max(keys_.high + 12, h * .42f - high / 2);
    float y = p.symbol_y + high + (p.symbol > 0 ? 28 : 0);
    const auto tall = [&](const std::string& s, draw::Words how, float room) {
        how.room = room;
        return pen_.measure(widen(s), how).h;
    };
    p.title_y = y;
    if (says_.keys.empty()) {
        p.end = y;
        return p;
    }
    y += tall(says_.title, title_words(t), p.room) + kBetween;
    p.text_y = y;
    if (!says_.text.empty()) y += tall(says_.text, text_words(t), p.room) + kBetween;
    if (!says_.log.empty()) {
        p.log_y = y;
        p.log_h = tall(says_.log, log_words(t), p.room - 28) + 20;
        y += p.log_h + kBetween;
    }
    if (reads) {
        p.report_y = y;
        p.report_h = std::max(80.f, h - y - 2 * kBetween - 6 - kKeyHigh - 12);
        y += p.report_h + kBetween;
    }
    // the keys in rows, each row in the middle
    y += 6;
    std::vector<float> wide;
    const auto word = [&](const std::string& s) { return s.empty() ? 0 : pen_.measure(widen(s), {.font = draw::Font::Strong, .size = kKeySize}).w; };
    for (const Key& k : says_.keys) wide.push_back(std::max(word(k.text), word(k.room_for)) + 34);
    for (size_t from = 0; from < wide.size();) {
        size_t to = from;
        float sum = 0;
        while (to < wide.size() && (to == from || sum + 8 + wide[to] <= p.room)) sum += (to == from ? 0 : 8) + wide[to], ++to;
        for (float x = (w - sum) / 2; from < to; ++from) {
            p.keys.push_back({x, y, x + wide[from], y + kKeyHigh});
            x += wide[from] + 8;
        }
        y += kKeyHigh + 8;
    }
    if (!says_.below.empty()) {
        p.below_y = y + 6;
        y = p.below_y + tall(says_.below, below_words(t), p.room);
    }
    p.end = y;
    if (const float over = p.end + 12 - h; over > 0) {        // a low window: everything moves up, under the strip if it must
        const float up = std::min(over, p.symbol_y - 8);
        for (float* const v : {&p.symbol_y, &p.title_y, &p.text_y, &p.log_y, &p.report_y, &p.below_y}) *v -= up;
        for (D2D1_RECT_F& r : p.keys) r.top -= up, r.bottom -= up;
    }
    return p;
}

void Panel::show(Says what, const Theme& t) {
    if (window_ && what == says_ && &t == theme_) return;
    static const ATOM known = [] {
        WNDCLASSEXW c{};
        c.cbSize = sizeof(c);
        c.lpfnWndProc = hear;
        c.hInstance = GetModuleHandleW(nullptr);
        c.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        c.lpszClassName = kClass;
        return RegisterClassExW(&c);
    }();
    if (!known) return;
    hide();
    says_ = std::move(what);
    theme_ = &t;
    // the words are its name: a screen reader says them when it comes to the first key
    const std::wstring words = widen(says_.title + (says_.text.empty() ? "" : " " + says_.text) + (says_.log.empty() ? "" : " " + says_.log));
    window_ = CreateWindowExW(WS_EX_CONTROLPARENT, kClass, words.c_str(), WS_CHILD | WS_CLIPCHILDREN, rect_.left, rect_.top, rect_.right - rect_.left, rect_.bottom - rect_.top, parent_, nullptr, GetModuleHandleW(nullptr), this);
    if (!says_.report.empty()) {
        report_ = CreateWindowExW(0, L"EDIT", lines_of(says_.report).c_str(), WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_VSCROLL | ES_MULTILINE | ES_READONLY, 0, 0, 0, 0, window_, reinterpret_cast<HMENU>(static_cast<UINT_PTR>(kField)), GetModuleHandleW(nullptr), nullptr);
        dress_report();
    }
    for (size_t i = 0; i < says_.keys.size(); ++i)
        buttons_.push_back(CreateWindowExW(0, L"BUTTON", widen(says_.keys[i].text).c_str(), WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_OWNERDRAW, 0, 0, 0, 0, window_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(100 + i)), GetModuleHandleW(nullptr), nullptr));
    for (size_t i = 0; i < buttons_.size(); ++i)
        if (says_.keys[i].rests) EnableWindow(buttons_[i], FALSE);
    arrange();
    ShowWindow(window_, SW_SHOWNA);
    if (!buttons_.empty() && GetForegroundWindow() == parent_) SetFocus(report_ ? report_ : says_.stay ? window_ : buttons_[0]);
}

// A field of Windows, so that it scrolls, can be marked and copied, and is read aloud, in our font and colours.
void Panel::dress_report() {
    if (!report_) return;
    if (!font_file_) {
        const HRSRC r = FindResourceW(nullptr, MAKEINTRESOURCEW(IDR_FONT_MONO_400), RT_RCDATA);
        DWORD n = 0;
        if (const HGLOBAL g = r ? LoadResource(nullptr, r) : nullptr) font_file_ = AddFontMemResourceEx(LockResource(g), SizeofResource(nullptr, r), nullptr, &n);
    }
    if (const float k = scale(); !font_ || font_scale_ != k) {
        const HFONT now = CreateFontW(-static_cast<int>(std::lround(13 * k)), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"BFuzed Mono");
        SendMessageW(report_, WM_SETFONT, reinterpret_cast<WPARAM>(now), FALSE);
        if (font_) DeleteObject(font_);
        font_ = now;
        font_scale_ = k;
    }
    if (well_) DeleteObject(well_);
    well_ = CreateSolidBrush(gdi(theme_->well));
    SetWindowTheme(report_, theme_->dark ? L"DarkMode_Explorer" : nullptr, nullptr);                 // its scroll bar
}

void Panel::hide() {
    if (window_) SetWindowLongPtrW(window_, GWLP_USERDATA, 0), DestroyWindow(window_);
    window_ = report_ = nullptr;
    buttons_.clear();
    if (font_) DeleteObject(font_);
    if (well_) DeleteObject(well_);
    if (font_file_) RemoveFontMemResourceEx(font_file_);
    font_ = nullptr, well_ = nullptr, font_file_ = nullptr;
    pen_.let_go();
    sheet_.let_go();
}

void Panel::lie(const RECT& r) {
    rect_ = r;
    if (!window_) return;
    SetWindowPos(window_, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
    arrange();
}

void Panel::keys(int over, bool down, bool maximised, float wide, float high) {
    keys_ = {over, down, maximised, wide, high};
    if (!window_) return;
    RECT r;
    GetClientRect(window_, &r);
    r.left = r.right - static_cast<LONG>(4 * wide * scale()) - 2;
    r.bottom = static_cast<LONG>(high * scale()) + 2;
    InvalidateRect(window_, &r, FALSE);
}

void Panel::look(const Theme& t) {
    theme_ = &t;
    dress_report();
    if (window_) RedrawWindow(window_, nullptr, nullptr, RDW_INVALIDATE | RDW_ALLCHILDREN);
}

// The controls of Windows go where the picture has their places.
void Panel::arrange() {
    const float k = scale();
    ID2D1RenderTarget* const rt = sheet_.begin(8, 8, 96);
    if (!rt) return;
    pen_.on(rt);
    const Places p = places(static_cast<float>(rect_.right - rect_.left) / k, static_cast<float>(rect_.bottom - rect_.top) / k);
    pen_.off();
    sheet_.end();
    const auto to = [k](float v) { return static_cast<int>(std::lround(v * k)); };
    for (size_t i = 0; i < std::min(buttons_.size(), p.keys.size()); ++i) {
        const D2D1_RECT_F& r = p.keys[i];
        SetWindowPos(buttons_[i], nullptr, to(r.left - 3), to(r.top - 3), to(r.right - r.left + 6), to(r.bottom - r.top + 6), SWP_NOZORDER | SWP_NOACTIVATE);
    }
    if (report_) {
        dress_report();                                       // the window may be on another screen now
        const float x = (static_cast<float>(rect_.right - rect_.left) / k - p.room) / 2;
        int high = to(p.report_h - 2 * kInset);
        TEXTMETRICW m{};
        const HDC dc = GetDC(report_);
        const HGDIOBJ before = SelectObject(dc, font_);
        if (GetTextMetricsW(dc, &m) && m.tmHeight > 0) high -= high % m.tmHeight;                     // whole lines
        SelectObject(dc, before);
        ReleaseDC(report_, dc);
        SetWindowPos(report_, nullptr, to(x + kInset), to(p.report_y + kInset), to(p.room - kInset - 4), high, SWP_NOZORDER | SWP_NOACTIVATE);
    }
    InvalidateRect(window_, nullptr, FALSE);
}

void Panel::paint(HDC dc) {
    RECT r;
    GetClientRect(window_, &r);
    const float k = scale();
    ID2D1RenderTarget* const rt = sheet_.begin(r.right, r.bottom, 96 * k);
    if (!rt) return once_more(window_);
    pen_.on(rt);
    const Theme& t = *theme_;
    const float w = static_cast<float>(r.right) / k, h = static_cast<float>(r.bottom) / k, dot = std::max(1.f, std::round(k)) / k;
    rt->Clear(draw::colour(t.ground));
    // the strip of the page's header, so that nothing jumps when the page comes
    rt->FillRectangle({0, 0, w, keys_.high}, pen_.down(0, keys_.high, t.head).Get());
    rt->FillRectangle({0, keys_.high - dot, w, keys_.high}, pen_.ink(t.head_line));
    if (says_.symbol) {
        const Places p = places(w, h);
        if (p.symbol > 0) draw_symbol_large(pen_, t, says_.state, p.symbol_x, p.symbol_y, p.symbol);
        if (says_.keys.empty()) {
            pen_.write(widen(says_.text.empty() ? says_.title : says_.text), w / 2, p.title_y, word_words(t));
        } else {
            const auto write = [&](const std::string& s, draw::Words how, float y) {
                how.room = p.room;
                pen_.write_in(widen(s), (w - p.room) / 2, y, how);
            };
            write(says_.title, title_words(t), p.title_y);
            if (!says_.text.empty()) write(says_.text, text_words(t), p.text_y);
            const auto field = [&](float y, float high) {
                const float x = (w - p.room) / 2;
                rt->FillRoundedRectangle({{x, y, x + p.room, y + high}, 10, 10}, pen_.ink(t.well));
                rt->DrawRoundedRectangle({{x + .5f, y + .5f, x + p.room - .5f, y + high - .5f}, 9.5f, 9.5f}, pen_.ink(t.well_edge), 1);
            };
            if (!says_.report.empty()) field(p.report_y, p.report_h);
            if (!says_.below.empty()) write(says_.below, below_words(t), p.below_y);
            if (!says_.log.empty()) {
                const float x = (w - p.room) / 2;
                field(p.log_y, p.log_h);
                draw::Words how = log_words(t);
                how.room = p.room - 28;
                pen_.write(widen(says_.log), x + 14, p.log_y + 10, how);
            }
        }
    }
    static constexpr const char *kMini = "M3.8 3.8H16.2A1.6 1.6 0 0 1 17.8 5.4V14.6A1.6 1.6 0 0 1 16.2 16.2H3.8A1.6 1.6 0 0 1 2.2 14.6V5.4A1.6 1.6 0 0 1 3.8 3.8Z", *kSmall = "M9.6 9.9H15.4V13.8H9.6Z", *kMinimise = "M4.5 10H15.5", *kMaximise = "M5.9 4.7H14.1A1.2 1.2 0 0 1 15.3 5.9V14.1A1.2 1.2 0 0 1 14.1 15.3H5.9A1.2 1.2 0 0 1 4.7 14.1V5.9A1.2 1.2 0 0 1 5.9 4.7Z",
                                *kRestore = "M7.2 7V4.7H15.3V12.8H13M5.7 7.2H11.8A1 1 0 0 1 12.8 8.2V14.3A1 1 0 0 1 11.8 15.3H5.7A1 1 0 0 1 4.7 14.3V8.2A1 1 0 0 1 5.7 7.2Z", *kClose = "M4.8 4.8L15.2 15.2M15.2 4.8L4.8 15.2";
    for (int i = keys_.wide > 0 ? 0 : 4; i < 4; ++i) {
        const float left = w - keys_.wide * static_cast<float>(4 - i);
        const bool on = keys_.over == i;
        if (on) rt->FillRectangle({left, 0, left + keys_.wide, keys_.high - dot}, i == 3 ? pen_.ink(0xc42b1c, keys_.down ? .8f : 1) : pen_.ink(t.over.rgb, t.over.a * (keys_.down ? 2.4f : 1.6f)));
        const draw::Pen::Moved here(pen_, left + keys_.wide / 2 - 8, keys_.high / 2 - 8, .8f);
        const unsigned ink = on && i == 3 ? 0xffffff : t.text2;
        pen_.stroke(pen_.path(i == 0 ? kMini : i == 1 ? kMinimise : i == 2 ? (keys_.maximised ? kRestore : kMaximise) : kClose, false), pen_.ink(ink), 1.6f);
        if (i == 0) rt->FillGeometry(pen_.path(kSmall), pen_.ink(ink));
    }
    pen_.off();
    if (sheet_.end()) {
        BitBlt(dc, 0, 0, r.right, r.bottom, sheet_.dc(), 0, 0, SRCCOPY);
        again_ = 0;
    } else {
        once_more(window_);
    }
}

void Panel::paint_key(const DRAWITEMSTRUCT& d) {
    const int w = d.rcItem.right, h = d.rcItem.bottom;
    const float k = scale();
    draw::Sheet s;
    ID2D1RenderTarget* const rt = s.begin(w, h, 96 * k);
    if (!rt) return once_more(d.hwndItem);
    draw::Pen p;
    p.on(rt);
    rt->Clear(draw::colour(theme_->ground));
    draw_key(p, *theme_, 3, 3, static_cast<float>(w) / k - 6, static_cast<float>(h) / k - 6, widen(says_.keys[d.CtlID - kFirstKey].text),
             {.main = d.CtlID == kFirstKey, .rests = (d.itemState & ODS_DISABLED) != 0, .down = (d.itemState & ODS_SELECTED) != 0, .focus = (d.itemState & ODS_FOCUS) && !(d.itemState & ODS_NOFOCUSRECT), .size = kKeySize});
    p.off();
    if (!s.end()) return once_more(d.hwndItem);
    BitBlt(d.hDC, 0, 0, w, h, s.dc(), 0, 0, SRCCOPY);
    again_ = 0;
}

LRESULT CALLBACK Panel::hear(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCCREATE) SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams));
    Panel* const me = reinterpret_cast<Panel*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (!me) return DefWindowProcW(h, m, w, l);
    switch (m) {
        case WM_ERASEBKGND: return 1;
        case WM_CLOSE: PostMessageW(h, WM_COMMAND, IDCANCEL, 0); return 0;                             // so a field of several lines says that Esc was pressed in it
        case WM_PAINT: {
            PAINTSTRUCT ps;
            const HDC dc = BeginPaint(h, &ps);
            me->paint(dc);
            EndPaint(h, &ps);
            return 0;
        }
        case WM_DRAWITEM: {
            const auto& d = *reinterpret_cast<const DRAWITEMSTRUCT*>(l);
            if (d.CtlType == ODT_BUTTON && d.CtlID - kFirstKey < me->says_.keys.size()) me->paint_key(d);
            return TRUE;
        }
        case WM_CTLCOLORSTATIC:                               // the field for the long text
            if (reinterpret_cast<HWND>(l) != me->report_) break;
            SetTextColor(reinterpret_cast<HDC>(w), gdi(me->theme_->text2));
            SetBkColor(reinterpret_cast<HDC>(w), gdi(me->theme_->well));
            return reinterpret_cast<LRESULT>(me->well_);
        case WM_COMMAND: {
            if (LOWORD(w) == kField && HIWORD(w) == EN_SETFOCUS) HideCaret(me->report_);           // nothing can be written there
            const size_t n = LOWORD(w) == IDCANCEL && me->report_ ? me->says_.keys.size() - 1 : LOWORD(w) >= kFirstKey ? LOWORD(w) - size_t{kFirstKey} : me->says_.keys.size();        // Esc: the last one, "Not now"
            if (HIWORD(w) == BN_CLICKED && n < me->says_.keys.size()) {
                const std::function<void()> press = me->says_.keys[n].press;                         // the panel may be gone when it comes back
                if (press) press();
            }
            return 0;
        }
        default: break;
    }
    return DefWindowProcW(h, m, w, l);
}

}  // namespace bfuzed::studio
