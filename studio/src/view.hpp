#pragma once
// The interface in our window: a web view of Windows (WebView2) that shows the pages of our own server and nothing else.
//
// It draws without the card: a window of this size would hold 90 to 300 MB of its memory, which belongs to the model, and it opens twice as fast. Nothing of a browser is to be noticed: no menus, keys or messages
// of one, links open in the user's browser. In the tray there is no web view at all: closed for good it gives back 75 MB and six programs.
#include "win.hpp"

#include <WebView2.h>

#include <functional>
#include <string>
#include <vector>

#include "glance.hpp"

namespace bfuzed::studio {
class View {
public:
    enum class Trouble { NoRuntime, NotMade, PageCrashes };

    explicit View(HWND parent) : parent_(parent) {}
    ~View() { close(); }

    std::function<void(const Json& message, const std::vector<std::wstring>& files)> said;            // by the page; `files`: dropped on it
    std::function<void()> ready;                              // its window is there, above all others in ours
    std::function<void()> shown;                              // the first picture of the page is there
    std::function<void(Trouble)> trouble;
    std::function<void()> no_answer;                          // the page could not be fetched
    std::function<void(double)> zoomed;
    std::function<void(const std::string&)> went;             // the place in the interface has changed: "#models/qwen4-35b"

    struct Look { bool dark = true; unsigned ground = 0; double zoom = 1; };
    void look(const Look& l);
    // address: "http://127.0.0.1:50123/"; cookie: "name=value"; place: "#models", may be empty
    void open(const std::string& address, const std::string& cookie, const std::string& place, const std::wstring& folder);
    void close();
    bool is_open() const { return opening_ || controller_; }
    bool is_shown() const { return shown_; }                  // there is a page to be seen
    bool is_at(const std::string& address) const { return address_ == widen(address); }

    void visible(bool yes);                                   // hidden: it lets go of its stream, and is put to sleep
    void lie(const RECT& r);
    void moved() { if (controller_) controller_->NotifyParentWindowPositionChanged(); }
    void focus() { if (controller_) controller_->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC); }
    void go(const std::string& place);                        // to a place of the interface
    void tell(const std::string& json);

private:
    void make();
    void made(ICoreWebView2Controller* c);
    void apply_look();
    void set_up();
    void fetch();
    bool ours(const std::wstring& uri) const;
    void zoom(double z);

    HWND parent_;
    ComPtr<ICoreWebView2Environment> environment_;
    ComPtr<ICoreWebView2Controller> controller_;
    ComPtr<ICoreWebView2> view_;
    Look look_;
    std::wstring address_, folder_;
    std::string cookie_, place_;
    RECT rect_{};
    bool opening_ = false, shown_ = false, visible_ = true;
    unsigned life_ = 0;                                       // counts the openings: an answer that comes late belongs to none
    int tries_ = 0, crashes_ = 0;
    ULONGLONG crashed_at_ = 0;
};

// Opens an address of the web in the user's browser; anything but http and https is left alone.
void open_outside(const std::wstring& uri);

}  // namespace bfuzed::studio
