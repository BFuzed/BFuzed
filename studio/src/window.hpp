#pragma once
// The main window. It has no title bar: the header of the page is it. The page also draws the four keys at its right end (mini window, minimise, maximise, close); above them lies a window that nobody sees and
// that only feels the pointer, so Windows treats them as what they are: snap layouts open over "maximise", and the keys work while the page hangs.
#include <functional>
#include <memory>
#include <string>

#include "panel.hpp"
#include "places.hpp"
#include "view.hpp"

struct ITaskbarList3;

namespace bfuzed::studio {
class Window {
public:
    Window(HINSTANCE inst, Places& places);
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    std::function<void()> closed;                             // the user wants it gone
    std::function<void()> to_mini;                            // the key for the mini window
    std::function<void(bool visible)> seen;                   // minimised, shown again

    void open(bool in_front);                                 // makes it when there is none
    void hide();
    void destroy();
    HWND handle() const { return window_; }
    bool is_open() const { return window_ && IsWindowVisible(window_); }
    bool is_minimised() const { return window_ && IsIconic(window_); }
    bool in_front() const { return window_ && GetForegroundWindow() == window_ && !IsIconic(window_); }

    View& view() { return *view_; }
    Panel& panel() { return *panel_; }
    bool draws() const { return panel_ && panel_->is_shown(); }                                       // by itself, instead of the page
    void look(const Theme& t);                                // colours of the frame and of what is seen before the page
    const Theme& theme() const { return *theme_; }
    void zoom(double z);
    void show_progress(State state, std::optional<double> percent, const std::wstring& title);        // on the taskbar button
    void came();                                              // a download is finished: a sign on that button until somebody looks
    void remember();                                          // where it stands

private:
    static LRESULT CALLBACK hear(HWND h, UINT m, WPARAM w, LPARAM l);
    static LRESULT CALLBACK feel(HWND h, UINT m, WPARAM w, LPARAM l);                                 // the two that lie above the page
    LRESULT on(UINT m, WPARAM w, LPARAM l);
    int code_at(POINT screen) const;
    void lay_out();
    void tip();                                               // of the key for the mini window
    void icon();                                              // of the taskbar button
    void over(int key, bool down);
    void paint_ground(HDC dc);
    int px(double v) const { return static_cast<int>(v * GetDpiForWindow(window_) / 96 + .5); }
    int key_wide() const { return px(46 * zoom_); }

    HINSTANCE inst_;
    Places& places_;
    HWND window_ = nullptr, keys_ = nullptr, edge_ = nullptr, tip_ = nullptr;
    std::unique_ptr<View> view_;
    std::unique_ptr<Panel> panel_;
    const Theme* theme_ = &kDark;
    double header_ = 56, zoom_ = 1;                           // of the page: the height of its header, how it is zoomed
    int over_ = -1, pressed_ = 0;                             // the key under the pointer, the one that is held down
    bool shown_once_ = false, came_ = false;
    ComPtr<ITaskbarList3> taskbar_;
    HICON icon_ = nullptr, overlay_ = nullptr;                // the taskbar button, and the sign on it
    int overlay_of_ = 0;
};

}  // namespace bfuzed::studio
