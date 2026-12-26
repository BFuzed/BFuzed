#pragma once
// Windows as this program uses it: one place that includes it, and the small things every file needs.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <windows.h>
#include <windowsx.h>
#include <wrl/client.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace bfuzed::studio {
using Microsoft::WRL::ComPtr;

inline std::wstring widen(std::string_view s) {
    std::wstring w(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
    return w;
}
inline std::string narrow(std::wstring_view w) {
    std::string s(static_cast<size_t>(WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), static_cast<int>(s.size()), nullptr, nullptr);
    return s;
}

// A handle that closes itself.
class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE h) : h_(h == INVALID_HANDLE_VALUE ? nullptr : h) {}
    Handle(Handle&& o) noexcept : h_(o.h_) { o.h_ = nullptr; }
    Handle& operator=(Handle&& o) noexcept {
        if (this != &o) reset(), h_ = o.h_, o.h_ = nullptr;
        return *this;
    }
    ~Handle() { reset(); }
    void reset() {
        if (h_) CloseHandle(h_);
        h_ = nullptr;
    }
    HANDLE get() const { return h_; }
    explicit operator bool() const { return h_ != nullptr; }

private:
    HANDLE h_ = nullptr;
};

// Tells the window when something (a process, an event) is signalled. The system waits, no thread of ours does.
class Waiting {
public:
    Waiting() = default;
    ~Waiting() { stop(); }
    Waiting(const Waiting&) = delete;
    Waiting& operator=(const Waiting&) = delete;
    // `message` with `w` arrives at `window` once; the thing must stay open until stop()
    bool start(HANDLE thing, HWND window, UINT message, WPARAM w) {
        stop();
        to_ = {window, message, w};
        return RegisterWaitForSingleObject(&wait_, thing, [](void* p, BOOLEAN) {
            const To t = *static_cast<To*>(p);
            PostMessageW(t.window, t.message, t.w, 0);
        }, &to_, INFINITE, WT_EXECUTEONLYONCE | WT_EXECUTEINWAITTHREAD) != 0;
    }
    void stop() {
        if (wait_) UnregisterWaitEx(wait_, INVALID_HANDLE_VALUE);                                    // comes back when nobody is in it any more
        wait_ = nullptr;
    }

private:
    struct To { HWND window; UINT message; WPARAM w; } to_{};
    HANDLE wait_ = nullptr;
};

// What the one window of this program that is never shown hears from its parts (app.cpp hands it on).
enum Message : UINT {
    kSocket = WM_APP + 1,                                     // link: w = the socket, l = what happened
    kPipe,                                                    // server: it has said something
    kServerGone,                                              // server: its process has ended; w = which start
    kTray,                                                    // tray: the icon was used
    kGameGone,                                                // games: a program has ended; w = its number
    kLater,                                                   // app: something that is to be done when the message in hand is finished
    kReport,                                                  // report: w = which one, l = its word
};

// Timers of that window: each for one time, none runs in the tray.
enum Timer : UINT_PTR { kViewSleeps = 1, kServerAgain, kGameLook, kGameOver, kCallTooLong, kTrayAgain, kOptionsSoon, kLoadAtRest, kPanelSays, kForce, kTipOver, kListenAgain, kNothingSeen, kTellGame, kWriteSoon, kRests };

}  // namespace bfuzed::studio
