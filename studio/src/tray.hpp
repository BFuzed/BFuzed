#pragma once
// The icon beside the clock: its picture is the state, its tip says it in two lines. Still pictures only, and a new one only when something has changed.
#include "win.hpp"

#include <shellapi.h>

#include <string>

#include "glance.hpp"

namespace bfuzed::studio {
class Tray {
public:
    explicit Tray(HWND window) : window_(window) {}
    ~Tray() { leave(); }
    Tray(const Tray&) = delete;
    Tray& operator=(const Tray&) = delete;

    void show(State state, const std::wstring& tip);
    void again();                                             // Explorer is new, or the taskbar has other colours or another size
    void leave();
    // By the icon itself, when Windows shows no notification of ours: no keys, a click on it comes as NIN_BALLOONUSERCLICK.
    void balloon(const std::wstring& title, const std::wstring& text, bool silent);
    RECT place() const;                                       // of the icon on the screen; empty when it lies behind the arrow

private:
    NOTIFYICONDATAW data(UINT flags) const;
    void put();
    HWND window_;
    HICON icon_ = nullptr;
    State state_ = State::Starting;
    std::wstring tip_;
    bool there_ = false;
};

// A picture out of the program file, for so many dots; the caller destroys it.
HICON icon_of(int resource, int dots);

}  // namespace bfuzed::studio
