#include "tray.hpp"

#include <commctrl.h>

#include <algorithm>

#include "../res/resource.h"
#include "look.hpp"

namespace bfuzed::studio {
namespace {
int picture_of(State s) {
    switch (s) {
        case State::Working: return IDI_TRAY_WORKING;
        case State::Ready: return IDI_TRAY_READY;
        case State::Loading:
        case State::Updating: return IDI_TRAY_LOADING;
        case State::Paused: return IDI_TRAY_PAUSED;
        case State::Failed: return IDI_TRAY_FAILED;
        case State::Ended:
        case State::Starting: return IDI_TRAY_ENDED;
        default: return IDI_TRAY_UNLOADED;
    }
}

HWND taskbar() { return FindWindowW(L"Shell_TrayWnd", nullptr); }

}  // namespace

HICON icon_of(int resource, int dots) {
    HICON icon = nullptr;
    LoadIconWithScaleDown(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(resource), dots, dots, &icon);
    return icon;
}

NOTIFYICONDATAW Tray::data(UINT flags) const {
    NOTIFYICONDATAW d{};
    d.cbSize = sizeof(d);
    d.hWnd = window_;
    d.uID = 1;                                                // (no GUID: Windows ties one to the place of the program, and this folder may be moved)
    d.uFlags = flags;
    d.uCallbackMessage = kTray;
    d.hIcon = icon_;
    d.uVersion = NOTIFYICON_VERSION_4;
    wcsncpy_s(d.szTip, tip_.c_str(), _TRUNCATE);
    return d;
}

void Tray::put() {
    NOTIFYICONDATAW d = data(NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP);
    if (there_ && Shell_NotifyIconW(NIM_MODIFY, &d)) return;
    there_ = Shell_NotifyIconW(NIM_ADD, &d) != FALSE;
    if (there_) Shell_NotifyIconW(NIM_SETVERSION, &d);
    else SetTimer(window_, kTrayAgain, 3000, nullptr);        // while somebody signs in the taskbar is not there yet
}

void Tray::show(State state, const std::wstring& tip) {
    const bool same = icon_ && picture_of(state) == picture_of(state_);
    if (same && tip == tip_ && there_) return;
    state_ = state;
    tip_ = tip;
    const HICON old = same ? nullptr : icon_;
    if (!same) {
        const HWND bar = taskbar();
        icon_ = icon_of(picture_of(state) + (taskbar_is_dark() ? 0 : 1), GetSystemMetricsForDpi(SM_CXSMICON, bar ? GetDpiForWindow(bar) : 96));
    }
    put();
    if (old) DestroyIcon(old);
}

void Tray::again() {
    if (icon_) DestroyIcon(icon_);
    icon_ = nullptr;
    const std::wstring tip = tip_;
    show(state_, tip);
}

void Tray::leave() {
    if (there_) {
        NOTIFYICONDATAW d = data(0);
        Shell_NotifyIconW(NIM_DELETE, &d);
    }
    there_ = false;
    if (icon_) DestroyIcon(icon_);
    icon_ = nullptr;
}

void Tray::balloon(const std::wstring& title, const std::wstring& text, bool silent) {
    if (!there_) return;
    NOTIFYICONDATAW d = data(NIF_INFO);
    wcsncpy_s(d.szInfoTitle, title.c_str(), _TRUNCATE);
    wcsncpy_s(d.szInfo, text.c_str(), _TRUNCATE);
    d.dwInfoFlags = NIIF_USER | NIIF_LARGE_ICON | NIIF_RESPECT_QUIET_TIME | (silent ? NIIF_NOSOUND : 0);
    d.hBalloonIcon = icon_of(IDI_STUDIO, GetSystemMetrics(SM_CXICON));
    Shell_NotifyIconW(NIM_MODIFY, &d);
    if (d.hBalloonIcon) DestroyIcon(d.hBalloonIcon);
}

RECT Tray::place() const {
    NOTIFYICONIDENTIFIER id{};
    id.cbSize = sizeof(id);
    id.hWnd = window_;
    id.uID = 1;
    RECT r{};
    return SUCCEEDED(Shell_NotifyIconGetRect(&id, &r)) ? r : RECT{};
}

}  // namespace bfuzed::studio
