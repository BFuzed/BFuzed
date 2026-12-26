#include "window.hpp"

#include <commctrl.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <uxtheme.h>

#include <algorithm>
#include <cmath>

#include "../res/resource.h"
#include "names.hpp"
#include "tray.hpp"

namespace bfuzed::studio {
namespace {
constexpr const wchar_t *kClass = L"BFuzed.Window", *kUnseen = L"BFuzed.Unseen";
constexpr int kKeys = 4, kEdge = 4;
constexpr UINT kCrashed = WM_APP + 30;                        // view.cpp

// In the newest headers only, or with numbers that older ones do not know.
constexpr DWORD kDarkFrame = 20, kFrameColour = 34;

}  // namespace

Window::Window(HINSTANCE inst, Places& places) : inst_(inst), places_(places), zoom_(places.zoom) {
    WNDCLASSEXW c{};
    c.cbSize = sizeof(c);
    c.lpfnWndProc = hear;
    c.hInstance = inst;
    c.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    c.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(IDI_STUDIO));
    c.lpszClassName = kClass;
    RegisterClassExW(&c);
    c.lpfnWndProc = feel;
    c.hIcon = nullptr;
    c.lpszClassName = kUnseen;
    RegisterClassExW(&c);
}

Window::~Window() { destroy(); }

void Window::open(bool in_front) {
    if (!window_) {
        const Place p = places_.window();
        POINT at = {0, 0};
        GetCursorPos(&at);                                    // the first time: on the screen where the user is
        const HMONITOR mon = p.known() ? MonitorFromRect(std::make_unique<RECT>(RECT{p.x, p.y, p.x + p.w, p.y + p.h}).get(), MONITOR_DEFAULTTONEAREST) : MonitorFromPoint(at, MONITOR_DEFAULTTOPRIMARY);
        MONITORINFO m{};
        m.cbSize = sizeof(m);
        GetMonitorInfoW(mon, &m);
        DWORD style = 0;
        window_ = CreateWindowExW(style, kClass, kProgramName, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, m.rcWork.left, m.rcWork.top, 200, 200, nullptr, nullptr, inst_, this);
        if (!window_) return;
        RECT r = {p.x, p.y, p.x + p.w, p.y + p.h};
        if (!p.known()) {
            const int ww = m.rcWork.right - m.rcWork.left, wh = m.rcWork.bottom - m.rcWork.top, w = std::min(px(1240), ww * 9 / 10), h = std::min(px(800), wh * 9 / 10);
            r = {m.rcWork.left + (ww - w) / 2, m.rcWork.top + (wh - h) / 2, m.rcWork.left + (ww + w) / 2, m.rcWork.top + (wh + h) / 2};
        }
        r = visible(r, px(416), px(480));
        SetWindowPos(window_, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
        if (p.maximised) {                                    // shown maximised, and back to this place afterwards
            WINDOWPLACEMENT w{};
            w.length = sizeof(w);
            GetWindowPlacement(window_, &w);
            w.showCmd = SW_HIDE;
            w.flags = WPF_RESTORETOMAXIMIZED;
            SetWindowPlacement(window_, &w);
            shown_once_ = true;
        }
        look(*theme_);
        icon();
    }
    if (!IsWindowVisible(window_)) ShowWindow(window_, !in_front ? SW_SHOWNOACTIVATE : shown_once_ ? SW_SHOWMAXIMIZED : SW_SHOW);
    else if (IsIconic(window_)) ShowWindow(window_, SW_RESTORE);
    shown_once_ = false;
    view_->visible(true);
    if (in_front) SetForegroundWindow(window_);
    if (seen) seen(true);
}

void Window::hide() {
    if (!window_) return;
    remember();
    shown_once_ = IsZoomed(window_) != FALSE;
    ShowWindow(window_, SW_HIDE);
    view_->visible(false);
}

void Window::destroy() {
    if (!window_) return;
    remember();
    view_->close();
    panel_->hide();
    const HWND w = window_;
    window_ = nullptr;
    DestroyWindow(w);
    view_.reset();
    panel_.reset();
    keys_ = edge_ = tip_ = nullptr;
    taskbar_.Reset();
    if (overlay_) DestroyIcon(overlay_);
    if (icon_) DestroyIcon(icon_);
    overlay_ = icon_ = nullptr;
    overlay_of_ = 0;
}

// The button is 24 dots wide at 100 %. Windows makes that out of the usual 32 and loses the edges on the way, so it gets the drawing of that size.
void Window::icon() {
    HICON now = nullptr;
    if (FAILED(LoadIconWithScaleDown(inst_, MAKEINTRESOURCEW(IDI_STUDIO), px(24), px(24), &now))) return;
    SendMessageW(window_, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(now));
    if (icon_) DestroyIcon(icon_);
    icon_ = now;
}

void Window::remember() {
    WINDOWPLACEMENT p{};
    p.length = sizeof(p);
    if (!window_ || !GetWindowPlacement(window_, &p)) return;
    MONITORINFO m{};
    m.cbSize = sizeof(m);
    GetMonitorInfoW(MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST), &m);                       // (the system counts this place from the working area)
    const RECT& r = p.rcNormalPosition;
    const LONG dx = m.rcWork.left - m.rcMonitor.left, dy = m.rcWork.top - m.rcMonitor.top;
    places_.window({r.left + dx, r.top + dy, r.right - r.left, r.bottom - r.top, IsZoomed(window_) != FALSE || (p.flags & WPF_RESTORETOMAXIMIZED) != 0});
}

void Window::look(const Theme& t) {
    theme_ = &t;
    if (!window_) return;
    const BOOL dark = t.dark;
    const COLORREF edge = RGB(t.frame >> 16, t.frame >> 8 & 255, t.frame & 255);
    DwmSetWindowAttribute(window_, kDarkFrame, &dark, sizeof(dark));                                  // the menu of the window, and its frame on Windows 10
    DwmSetWindowAttribute(window_, kFrameColour, &edge, sizeof(edge));                                // Windows 11
    if (tip_) SetWindowTheme(tip_, dark ? L"DarkMode_Explorer" : nullptr, nullptr);
    panel_->look(t);
    InvalidateRect(window_, nullptr, TRUE);
}

void Window::zoom(double z) {
    zoom_ = z;
    lay_out();
}

void Window::lay_out() {
    if (!window_ || !view_) return;
    RECT r;
    GetClientRect(window_, &r);
    header_ = static_cast<double>(r.right) * 96 / GetDpiForWindow(window_) / zoom_ < 620 ? 50 : 56;   // as the page's own styles have it
    view_->lie(r);
    panel_->lie(r);
    const int wide = kKeys * key_wide(), high = px(header_ * zoom_);
    SetWindowPos(keys_, HWND_TOP, r.right - wide, 0, wide, high, SWP_NOACTIVATE);
    SetWindowPos(edge_, HWND_TOP, 0, 0, std::max(0L, r.right - wide), IsZoomed(window_) ? 0 : px(kEdge), SWP_NOACTIVATE);
    tip();
    panel_->keys(over_, pressed_ != 0, IsZoomed(window_) != FALSE, static_cast<float>(46 * zoom_), static_cast<float>(header_ * zoom_));
}

void Window::tip() {
    TOOLINFOW t{};
    t.cbSize = sizeof(t);
    t.uFlags = TTF_SUBCLASS;
    t.hwnd = keys_;
    t.rect = {0, 0, key_wide(), px(header_ * zoom_)};
    t.lpszText = const_cast<wchar_t*>(L"Mini window");
    if (tip_) SendMessageW(tip_, TTM_NEWTOOLRECTW, 0, reinterpret_cast<LPARAM>(&t));
    else if (tip_ = CreateWindowExW(WS_EX_TOPMOST, TOOLTIPS_CLASSW, nullptr, WS_POPUP | TTS_NOPREFIX | TTS_ALWAYSTIP, 0, 0, 0, 0, window_, nullptr, inst_, nullptr); tip_) SendMessageW(tip_, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&t));
}

// What lies there of the frame, the way Windows counts it. HTCLIENT: nothing.
int Window::code_at(POINT p) const {
    ScreenToClient(window_, &p);
    RECT r;
    GetClientRect(window_, &r);
    if (p.x < 0 || p.y < 0 || p.x >= r.right) return HTCLIENT;
    const int corner = px(10), wide = key_wide();
    if (!IsZoomed(window_) && p.y < px(kEdge)) return p.x < corner ? HTTOPLEFT : p.x >= r.right - corner ? HTTOPRIGHT : HTTOP;
    if (p.y >= px(header_ * zoom_) || p.x < r.right - 3 * wide) return HTCLIENT;
    return p.x < r.right - 2 * wide ? HTMINBUTTON : p.x < r.right - wide ? HTMAXBUTTON : HTCLOSE;
}

void Window::over(int key, bool down) {
    over_ = key;
    const std::string max = IsZoomed(window_) ? "true" : "false", active = GetForegroundWindow() == window_ ? "true" : "false";
    view_->tell("{\"keys\":{\"over\":" + std::to_string(key) + ",\"down\":" + (down ? "true" : "false") + "},\"maximised\":" + max + ",\"active\":" + active + "}");
    panel_->keys(key, down, IsZoomed(window_) != FALSE, static_cast<float>(46 * zoom_), static_cast<float>(header_ * zoom_));
}

LRESULT CALLBACK Window::feel(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCCREATE) SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams));
    Window* const me = reinterpret_cast<Window*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (!me || !me->window_) return DefWindowProcW(h, m, w, l);
    const auto key_of = [](WPARAM code) { return code == HTMINBUTTON ? 1 : code == HTMAXBUTTON ? 2 : code == HTCLOSE ? 3 : -1; };
    const auto leaves = [h](DWORD more) {
        TRACKMOUSEEVENT t{sizeof(t), TME_LEAVE | more, h, 0};
        TrackMouseEvent(&t);
    };
    switch (m) {
        // It has to answer itself: a hit that is handed on reaches only windows of the same thread, and the page below belongs to another program.
        case WM_NCHITTEST: return me->code_at({GET_X_LPARAM(l), GET_Y_LPARAM(l)});
        case WM_PAINT: ValidateRect(h, nullptr); return 0;
        case WM_ERASEBKGND: return 1;
        case WM_MOUSEMOVE:                                    // the only one of the four that Windows has no word for
            if (me->over_ != 0) me->over(0, me->pressed_ == 0x1000);
            leaves(0);
            return 0;
        case WM_NCMOUSEMOVE:
            if (const int k = key_of(w); k != me->over_) me->over(k, k >= 0 && me->pressed_ == static_cast<int>(w));
            leaves(TME_NONCLIENT);
            break;
        case WM_MOUSELEAVE:
        case WM_NCMOUSELEAVE:
            me->pressed_ = 0;
            if (me->over_ != -1) me->over(-1, false);
            return 0;
        case WM_LBUTTONDOWN:
            me->pressed_ = 0x1000;
            me->over(0, true);
            return 0;
        case WM_LBUTTONUP:
            if (std::exchange(me->pressed_, 0) == 0x1000) {
                me->over(0, false);
                if (me->to_mini) me->to_mini();
            }
            return 0;
        case WM_NCLBUTTONDOWN:
        case WM_NCLBUTTONDBLCLK:
            if (key_of(w) < 0) return SendMessageW(me->window_, m, w, l);                            // the upper edge: the window itself grows and shrinks
            me->pressed_ = static_cast<int>(w);
            me->over(key_of(w), true);
            return 0;
        case WM_NCLBUTTONUP:
            if (std::exchange(me->pressed_, 0) == static_cast<int>(w) && key_of(w) >= 0) {
                me->over(key_of(w), false);
                PostMessageW(me->window_, WM_SYSCOMMAND, w == HTMINBUTTON ? SC_MINIMIZE : w == HTCLOSE ? SC_CLOSE : IsZoomed(me->window_) ? SC_RESTORE : SC_MAXIMIZE, l);
            }
            return 0;
        case WM_NCRBUTTONUP: return SendMessageW(me->window_, m, HTCAPTION, l);                       // the menu of the window
        default: break;
    }
    return DefWindowProcW(h, m, w, l);
}

LRESULT CALLBACK Window::hear(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCCREATE) {
        auto* const me = static_cast<Window*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
        SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(me));
        me->window_ = h;
    }
    Window* const me = reinterpret_cast<Window*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    return me && me->window_ == h ? me->on(m, w, l) : DefWindowProcW(h, m, w, l);
}

LRESULT Window::on(UINT m, WPARAM w, LPARAM l) {
    static const UINT button_made = RegisterWindowMessageW(L"TaskbarButtonCreated");
    if (m == button_made && m) {
        if (SUCCEEDED(CoCreateInstance(CLSID_TaskbarList, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&taskbar_)))) taskbar_->HrInit();
        return 0;
    }
    switch (m) {
        case WM_CREATE: {
            view_ = std::make_unique<View>(window_);
            panel_ = std::make_unique<Panel>(window_);
            view_->ready = [this] { lay_out(); };             // the ones that only feel the pointer have to lie above it
            // two windows without a picture of their own: what lies below is seen, and the pointer meets them
            for (HWND* const one : {&edge_, &keys_}) {
                *one = CreateWindowExW(WS_EX_LAYERED | WS_EX_NOREDIRECTIONBITMAP, kUnseen, L"", WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS, 0, 0, 0, 0, window_, nullptr, inst_, this);
                SetLayeredWindowAttributes(*one, 0, 255, LWA_ALPHA);
            }
            return 0;
        }
        case WM_NCCALCSIZE:
            if (w) {                                          // no caption: its place belongs to the page. Frame, shadow and round corners stay those of Windows
                RECT& r = reinterpret_cast<NCCALCSIZE_PARAMS*>(l)->rgrc[0];
                const LONG top = r.top;
                DefWindowProcW(window_, m, w, l);
                r.top = top;
                if (IsZoomed(window_)) {
                    const UINT dpi = GetDpiForWindow(window_);
                    r.top += GetSystemMetricsForDpi(SM_CYSIZEFRAME, dpi) + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi);
                    APPBARDATA bar{};                         // a taskbar that hides itself needs a line of the screen's edge to come back over
                    bar.cbSize = sizeof(bar);
                    if (SHAppBarMessage(ABM_GETSTATE, &bar) & ABS_AUTOHIDE) r.bottom -= 2;
                }
                return 0;
            }
            break;
        case WM_NCHITTEST: {
            const LRESULT d = DefWindowProcW(window_, m, w, l);
            return d == HTCLIENT ? code_at({GET_X_LPARAM(l), GET_Y_LPARAM(l)}) : d;
        }
        case WM_ERASEBKGND: {
            paint_ground(reinterpret_cast<HDC>(w));
            return 1;
        }
        case WM_GETMINMAXINFO: {
            auto& i = *reinterpret_cast<MINMAXINFO*>(l);
            i.ptMinTrackSize = {px(416), px(480)};
            return 0;
        }
        case WM_SIZE:
            lay_out();
            if (w == SIZE_MINIMIZED) {
                view_->visible(false);
                if (seen) seen(false);
            } else if (IsWindowVisible(window_)) {
                view_->visible(true);
                over(over_, false);                           // the page draws "maximise" or "restore"
                if (seen) seen(true);
            }
            return 0;
        case WM_MOVE: view_->moved(); break;
        case WM_EXITSIZEMOVE: remember(); break;
        case WM_DPICHANGED: {
            const RECT& r = *reinterpret_cast<const RECT*>(l);
            SetWindowPos(window_, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
            lay_out();
            icon();
            return 0;
        }
        case WM_ACTIVATE:
            over(over_, false);
            break;
        case WM_SETFOCUS:
            if (panel_->is_shown() && panel_->window()) SetFocus(GetNextDlgTabItem(panel_->window(), nullptr, FALSE));
            else view_->focus();
            return 0;
        case WM_CLOSE:
            if (closed) closed();
            return 0;
        case kCrashed:
            if (w && view_->trouble) view_->trouble(View::Trouble::PageCrashes);
            else if (view_->trouble) {                        // once more, where it was
                view_->close();
                if (view_->no_answer) view_->no_answer();
            }
            return 0;
        default: break;
    }
    return DefWindowProcW(window_, m, w, l);
}

// What is seen before anything else is: the ground, and the strip of the header with its line, in the colours that the page has there.
void Window::paint_ground(HDC dc) {
    RECT r;
    GetClientRect(window_, &r);
    const auto fill = [dc](const RECT& at, unsigned rgb) {
        const HBRUSH b = CreateSolidBrush(RGB(rgb >> 16, rgb >> 8 & 255, rgb & 255));
        FillRect(dc, &at, b);
        DeleteObject(b);
    };
    const LONG high = px(header_ * zoom_), line = std::max(1, px(1));
    for (LONG y = 0; y < high - line; ++y) {
        const float at = static_cast<float>(y) / static_cast<float>(high);
        size_t i = 1;
        while (i + 1 < theme_->head.size() && theme_->head[i].at < at) ++i;
        const draw::Stop &a = theme_->head[i - 1], &b = theme_->head[i];
        const float part = std::clamp((at - a.at) / (b.at - a.at), 0.f, 1.f);
        const auto mix = [&](int s) { return static_cast<unsigned>(std::lround(static_cast<float>(a.rgb >> s & 255) * (1 - part) + static_cast<float>(b.rgb >> s & 255) * part)) << s; };
        fill({0, y, r.right, y + 1}, mix(16) | mix(8) | mix(0));
    }
    fill({0, high - line, r.right, high}, theme_->head_line);
    fill({0, high, r.right, r.bottom}, theme_->ground);
}

void Window::show_progress(State state, std::optional<double> percent, const std::wstring& title) {
    if (!window_) return;
    SetWindowTextW(window_, title.c_str());
    if (!taskbar_) return;
    if (in_front()) came_ = false;
    if (const int sign = state == State::Failed ? IDI_OVERLAY_FAILED : state == State::Paused ? IDI_OVERLAY_PAUSED : came_ ? IDI_OVERLAY_DONE : 0; sign != overlay_of_) {
        const HICON old = overlay_;
        overlay_of_ = sign;
        overlay_ = sign ? icon_of(sign, GetSystemMetricsForDpi(SM_CXSMICON, GetDpiForWindow(window_))) : nullptr;
        taskbar_->SetOverlayIcon(window_, overlay_, title.c_str());
        if (old) DestroyIcon(old);
    }
    const TBPFLAG flag = state == State::Failed ? TBPF_ERROR : percent ? TBPF_NORMAL : TBPF_NOPROGRESS;
    taskbar_->SetProgressState(window_, flag);
    if (flag != TBPF_NOPROGRESS) taskbar_->SetProgressValue(window_, static_cast<ULONGLONG>(flag == TBPF_ERROR ? 100 : std::max(1.0, *percent)), 100);
}

void Window::came() { came_ = window_ && !in_front(); }

}  // namespace bfuzed::studio
