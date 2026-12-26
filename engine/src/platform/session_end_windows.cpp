#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#pragma comment(lib, "user32.lib")

#include "platform/session_end.hpp"

#include <thread>
#include <utility>

namespace bfuzed {
namespace {
constexpr DWORD kLongest_ms = 20000;
constexpr const wchar_t* kClass = L"BFuzed.SessionEnd";

std::wstring widen(const std::string& s) {
    std::wstring w(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
    return w;
}

}  // namespace

struct SessionEnd::Impl {
    std::function<void()> begin;
    std::wstring shown;
    HANDLE done = CreateEventW(nullptr, TRUE, FALSE, nullptr), up = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HWND window = nullptr;
    std::thread thread;

    ~Impl() {
        CloseHandle(done);
        CloseHandle(up);
    }

    static LRESULT CALLBACK hear(HWND h, UINT m, WPARAM w, LPARAM l) {
        if (m == WM_NCCREATE) SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams));
        Impl* const me = reinterpret_cast<Impl*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        switch (m) {
            case WM_QUERYENDSESSION:                          // it may still be called off; without a reason to show the system waits five seconds only
                ShutdownBlockReasonCreate(h, me->shown.c_str());
                return TRUE;
            case WM_ENDSESSION:
                if (w && me->begin) {
                    std::exchange(me->begin, nullptr)();
                    WaitForSingleObject(me->done, kLongest_ms);                                         // when this returns the system may end the process at any moment
                }
                ShutdownBlockReasonDestroy(h);
                return 0;
            case WM_CLOSE: DestroyWindow(h); return 0;
            case WM_DESTROY: PostQuitMessage(0); return 0;
            default: return DefWindowProcW(h, m, w, l);
        }
    }

    void run() {
        WNDCLASSW c{};
        c.lpfnWndProc = hear;
        c.hInstance = GetModuleHandleW(nullptr);
        c.lpszClassName = kClass;
        RegisterClassW(&c);
        window = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, kClass, L"", WS_POPUP, 0, 0, 0, 0, nullptr, nullptr, c.hInstance, this);    // (one for messages only would not be told)
        SetEvent(up);
        MSG m;
        while (window && GetMessageW(&m, nullptr, 0, 0) > 0) DispatchMessageW(&m);
    }
};

SessionEnd::SessionEnd(std::function<void()> begin, std::string shown) : d_(std::make_unique<Impl>()) {
    d_->begin = std::move(begin);
    d_->shown = widen(shown);
    d_->thread = std::thread([d = d_.get()] { d->run(); });
    WaitForSingleObject(d_->up, INFINITE);
}

SessionEnd::~SessionEnd() {
    SetEvent(d_->done);
    if (d_->window) PostMessageW(d_->window, WM_CLOSE, 0, 0);
    d_->thread.join();
}

void SessionEnd::done() { SetEvent(d_->done); }

}  // namespace bfuzed
#endif
