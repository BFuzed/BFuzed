#include "says.hpp"

#include <dwmapi.h>

#include <algorithm>
#include <cmath>
#include <optional>

#include "../res/resource.h"
#include "names.hpp"
#include "panel.hpp"

namespace bfuzed::studio {
namespace {
constexpr const wchar_t* kClass = L"BFuzed.Says";
constexpr int kWide = 520, kHigh = 372;

struct Open {
    std::optional<Panel> panel;
    std::optional<int> answer;
};

LRESULT CALLBACK hear(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCCREATE) SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams));
    Open* const me = reinterpret_cast<Open*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (!me || !me->panel) return DefWindowProcW(h, m, w, l);
    switch (m) {
        case WM_ERASEBKGND: return 1;
        case WM_CLOSE: me->answer = -1; return 0;
        case WM_SETFOCUS: SetFocus(GetWindow(me->panel->window(), GW_CHILD)); return 0;
        case WM_DPICHANGED: {
            const RECT& r = *reinterpret_cast<const RECT*>(l);
            SetWindowPos(h, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
            return 0;
        }
        case WM_SIZE: {
            RECT r;
            GetClientRect(h, &r);
            me->panel->lie(r);
            return 0;
        }
        default: return DefWindowProcW(h, m, w, l);
    }
}

}  // namespace

int ask(const std::string& title, const std::string& text, const std::vector<std::string>& keys, const Theme& t) {
    WNDCLASSEXW c{};
    c.cbSize = sizeof(c);
    c.lpfnWndProc = hear;
    c.hInstance = GetModuleHandleW(nullptr);
    c.hIcon = LoadIconW(c.hInstance, MAKEINTRESOURCEW(IDI_STUDIO));
    c.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    c.lpszClassName = kClass;
    RegisterClassExW(&c);

    Open open;
    constexpr DWORD kStyle = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU;
    DWORD more = WS_EX_APPWINDOW;
    POINT p{};
    GetCursorPos(&p);
    MONITORINFO m{};
    m.cbSize = sizeof(m);
    GetMonitorInfoW(MonitorFromPoint(p, MONITOR_DEFAULTTONEAREST), &m);
    const HWND h = CreateWindowExW(more, kClass, kProgramName, kStyle, m.rcWork.left, m.rcWork.top, 100, 100, nullptr, nullptr, c.hInstance, &open);
    if (!h) return MessageBoxW(nullptr, widen(title + "\n\n" + text).c_str(), kProgramName, MB_OK), -1;
    const UINT dpi = GetDpiForWindow(h);
    RECT r = {0, 0, MulDiv(kWide, dpi, 96), MulDiv(kHigh, dpi, 96)};
    AdjustWindowRectExForDpi(&r, kStyle, FALSE, more, dpi);
    const int w = r.right - r.left, high = r.bottom - r.top;
    const BOOL dark = t.dark;
    DwmSetWindowAttribute(h, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));

    open.panel.emplace(h);
    open.panel->keys(-1, false, false, 0, 0);
    Panel::Says says{.state = State::Failed, .title = title, .text = text};
    for (size_t i = 0; i < keys.size(); ++i) says.keys.push_back({keys[i], [&open, i] { open.answer = static_cast<int>(i); }});
    SetWindowPos(h, nullptr, m.rcWork.left + (m.rcWork.right - m.rcWork.left - w) / 2, m.rcWork.top + (m.rcWork.bottom - m.rcWork.top - high) / 2, w, high, SWP_NOZORDER | SWP_NOACTIVATE);
    open.panel->show(std::move(says), t);
    ShowWindow(h, SW_SHOW), SetForegroundWindow(h);
    MSG msg;
    while (!open.answer && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE) open.answer = -1;
        else if (!IsDialogMessageW(open.panel->window(), &msg)) TranslateMessage(&msg), DispatchMessageW(&msg);
    }
    open.panel.reset();
    DestroyWindow(h);
    return open.answer.value_or(-1);
}

}  // namespace bfuzed::studio
